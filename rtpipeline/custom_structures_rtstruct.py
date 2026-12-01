"""Helpers for generating RS_custom.dcm without importing DVH dependencies.

Why this module exists:
`rtpipeline.dvh` imports dicompyler-core at import time. The radiomics stage often
runs in a separate environment where DVH dependencies may be absent. Custom
structures (e.g., `pelvic_bones`, `iliac_area`) must be available for radiomics
without requiring dicompyler-core. This module provides the RS_custom build and
staleness logic with minimal imports.
"""

from __future__ import annotations

from .radiomics_rasterizer import opencv_runtime_provenance

import fcntl
from .dvh_generation import output_path, staging
import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, Optional, Union

import numpy as np
import pydicom
import SimpleITK as sitk

from .custom_structures import CustomStructureProcessor
from .rtstruct_identity import assign_derived_identity, require_rtstruct_identity, validate_rtstruct_identity
from .layout import build_course_dirs
from .course_contract import CourseContractError, load_course_contract
from .utils import mask_is_cropped, sanitize_rtstruct

logger = logging.getLogger(__name__)

_RS_CUSTOM_META_VERSION = 4

# Modules whose content decides what RS_custom.dcm contains. The manual epoch
# above only invalidates a publication when someone remembers to bump it; on
# 2026-09-21 a source-scope fix (dcbb476) changed which ROIs resolve, and the
# stale RS_custom.dcm was reused anyway. It was short 28 structures per course
# -- pelvic_bones, sacrum, hip_left/right, bowel_bag among them -- and every
# course whose configuration required one aborted: 39 of 122 produced no
# radiomics at all. The epoch stays as the explicit override; this digest
# catches the changes nobody thought to declare.
RS_CUSTOM_GENERATOR_CODE_SOURCES = (
    "auto_rtstruct.py",
    "course_contract.py",
    "custom_structures.py",
    "custom_structures_rtstruct.py",
    "rtstruct_geometry.py",
    "rtstruct_identity.py",
)

_RS_CUSTOM_GENERATOR_SHA256: Optional[str] = None
_RS_CUSTOM_GENERATOR_RESOLVED = False


def rs_custom_generator_sha256() -> Optional[str]:
    """Digest of the modules that decide RS_custom.dcm, or None if unreadable.

    Identity is read afresh for every decision. None fails closed at reuse.
    """
    global _RS_CUSTOM_GENERATOR_SHA256, _RS_CUSTOM_GENERATOR_RESOLVED
    from .stage_completion import content_sha256, file_sha256

    package_root = Path(__file__).resolve().parent
    digest: Optional[str] = None
    try:
        sources = []
        for relative in sorted(set(RS_CUSTOM_GENERATOR_CODE_SOURCES)):
            source = package_root / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            sources.append({"path": relative, "sha256": file_sha256(source)})
        digest = content_sha256(sources)
    except (OSError, ValueError) as exc:
        logger.warning("Cannot establish RS_custom generator identity: %s", exc)
        digest = None
    _RS_CUSTOM_GENERATOR_SHA256 = digest
    _RS_CUSTOM_GENERATOR_RESOLVED = True
    return digest

_RTSTRUCT_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.3"

# No ROI disposition may be replaced by a segmentation mask here.
#
# A D16 disposition (a contour-encoding defect in RS_auto on an ROI this
# pipeline itself derived from a TotalSegmentator mask) is the one case where the
# mask really is the ROI's source rather than a substitute for it -- but only if
# the exact mask and the exact bytes can be identified. Neither producer records
# that link:
#
#   * ``segmentation.py`` writes ``manifest.json`` with the planning CT series
#     UID, ``source_nifti_sha256``, ``source_ct_sop_hash`` and a list of mask
#     *file names*. No per-mask content hash is recorded, so no manifest can
#     certify which bytes a named mask held when RS_auto was published.
#   * ``auto_rtstruct.build_auto_rtstruct`` publishes RS_auto's ROIs from the
#     multilabel labelmap (``*--total.dcm`` / ``*_total_multilabel.nii.gz``) with
#     names from ``*_total_segmentations.json``; the per-ROI ``total--<roi>``
#     masks are only its fallback source. Names additionally pass through
#     ``_unique_roi_name``, which renames a collision to ``<name>_dup``.
#   * ``_record_auto_resume_decision`` records RS_auto as a whole -- action,
#     reason, artefact, planning CT series UID. Nothing binds an ROI to a mask
#     file, a run directory, or a byte range.
#
# Matching the planning CT series, the derived ROI name and the physical space
# therefore shows only that *some* mask currently on disk carries that name on
# this CT. A re-segmentation of the same CT, or any rewrite of the mask bytes,
# passes the same checks. Until a producer emits a real per-ROI derivation
# record, a D16 ROI stays unavailable and its source must be regenerated.
_UNRECOVERABLE_REMEDIATION = (
    "no producer records which segmentation mask or bytes this ROI was published "
    "from; regenerate the source segmentation and automatic RTSTRUCT"
)


def load_rs_custom_outcomes(course_dir: Path) -> Dict[str, Dict[str, object]]:
    """Load per-ROI custom-stage outcomes bound to the published RTSTRUCT."""

    course_dir = Path(course_dir)
    rs_custom = output_path(course_dir, "RS_custom.dcm")
    metadata_path = output_path(course_dir, "metadata/rs_custom_meta.json")
    if not rs_custom.is_file() or not metadata_path.is_file():
        return {}
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_uid = str(payload.get("rs_custom_sop_instance_uid") or "").strip()
        published = pydicom.dcmread(str(rs_custom), stop_before_pixels=True)
        actual_uid = validate_rtstruct_identity(published)
        expected_hash = str(payload.get("rs_custom_sha256") or "")
        if expected_hash and hashlib.sha256(rs_custom.read_bytes()).hexdigest() != expected_hash:
            return {}
        outcomes = payload.get("custom_structure_outcomes")
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}
    if not expected_uid or expected_uid != actual_uid or not isinstance(outcomes, dict):
        return {}
    return {
        str(name): dict(value)
        for name, value in outcomes.items()
        if isinstance(value, dict)
    }


class CustomStructureRTStructError(RuntimeError):
    """RS_custom could not be built for the named configured ROIs."""

    def __init__(
        self,
        course_dir: Path,
        roi_names: list[str],
        cause: BaseException,
    ) -> None:
        self.course_dir = Path(course_dir)
        self.roi_names = tuple(str(name) for name in roi_names)
        self.cause = cause
        names = ", ".join(self.roi_names) if self.roi_names else "<unresolved>"
        super().__init__(
            f"configured ROI(s) [{names}] could not be built in {self.course_dir}: "
            f"{type(cause).__name__}: {cause}"
        )


def _rtstruct_builder_source(
    source: Path,
    ct_dir: Path,
    temporary_dir: Optional[Path],
) -> tuple[Path, Optional[Path]]:
    """Prune unused cross-series image references from a temporary RTSTRUCT copy.

    Some clinical RTSTRUCTs retain references to an older image series even though
    every surviving ROI contour references the contracted planning CT. rt-utils
    rejects the whole object in that case. Pruning is safe only when every contour
    image reference is present in the contracted CT. A contour outside that series
    remains a hard failure.
    """

    ct_uids: set[str] = set()
    ct_series_uids: set[str] = set()
    ct_images = []
    for path in Path(ct_dir).rglob("*"):
        if not path.is_file():
            continue
        try:
            dataset = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:
            continue
        sop_uid = str(getattr(dataset, "SOPInstanceUID", "")).strip()
        series_uid = str(getattr(dataset, "SeriesInstanceUID", "")).strip()
        if sop_uid:
            ct_uids.add(sop_uid)
            ct_images.append(dataset)
        if series_uid:
            ct_series_uids.add(series_uid)
    if not ct_uids or len(ct_series_uids) != 1:
        raise ValueError(
            f"contracted planning CT inventory is not one readable series: "
            f"instances={len(ct_uids)}, series={sorted(ct_series_uids)}"
        )

    dataset = pydicom.dcmread(source, stop_before_pixels=True)
    contour_refs = {
        str(image.ReferencedSOPInstanceUID)
        for roi_contour in getattr(dataset, "ROIContourSequence", []) or []
        for contour in getattr(roi_contour, "ContourSequence", []) or []
        for image in getattr(contour, "ContourImageSequence", []) or []
        if getattr(image, "ReferencedSOPInstanceUID", None)
    }
    missing_contour_refs = sorted(contour_refs - ct_uids)
    if missing_contour_refs:
        raise ValueError(
            "RTSTRUCT ROI contours reference image(s) outside the contracted planning "
            f"CT; first missing SOP Instance UID: {missing_contour_refs[0]}"
        )

    unbound_contours = [
        contour
        for roi_contour in getattr(dataset, "ROIContourSequence", []) or []
        for contour in getattr(roi_contour, "ContourSequence", []) or []
        if not (getattr(contour, "ContourImageSequence", None) or [])
    ]
    from .rtstruct_geometry import resolve_roi_scopes, NONVOLUMETRIC_CODES
    scopes = resolve_roi_scopes(dataset, ct_images)
    unresolved = [r for r in scopes.values() if r.code and r.code not in NONVOLUMETRIC_CODES
                  and r.code != "ROI_DECLARED_EMPTY_CONTOUR_SEQUENCE"]
    if unresolved:
        raise ValueError("RTSTRUCT retained ROI geometry is unresolved: " + unresolved[0].code)
    needs_binding = bool(unbound_contours)
    for item in getattr(dataset, "ROIContourSequence", []) or []:
        result = scopes.get(int(item.ReferencedROINumber))
        if result is not None and result.code is None:
            item.ContourSequence = pydicom.sequence.Sequence(result.contours)
    unbound_contours = []  # Every retained volumetric contour was bound above.
    referenced_images = {
        str(image.ReferencedSOPInstanceUID)
        for frame in getattr(dataset, "ReferencedFrameOfReferenceSequence", []) or []
        for study in getattr(frame, "RTReferencedStudySequence", []) or []
        for series in getattr(study, "RTReferencedSeriesSequence", []) or []
        for image in getattr(series, "ContourImageSequence", []) or []
        if getattr(image, "ReferencedSOPInstanceUID", None)
    }
    if referenced_images <= ct_uids and not needs_binding:
        return Path(source), None
    if unbound_contours:
        raise ValueError(
            "RTSTRUCT contains contour geometry without image-level references; "
            "unused cross-series references cannot be pruned safely"
        )

    planning_series_uid = next(iter(ct_series_uids))
    for frame in getattr(dataset, "ReferencedFrameOfReferenceSequence", []) or []:
        studies = []
        for study in getattr(frame, "RTReferencedStudySequence", []) or []:
            series_items = []
            for series in getattr(study, "RTReferencedSeriesSequence", []) or []:
                images = [
                    image
                    for image in getattr(series, "ContourImageSequence", []) or []
                    if str(getattr(image, "ReferencedSOPInstanceUID", "")) in ct_uids
                ]
                if not images:
                    continue
                series.SeriesInstanceUID = planning_series_uid
                series.ContourImageSequence = images
                series_items.append(series)
            if series_items:
                study.RTReferencedSeriesSequence = series_items
                studies.append(study)
        frame.RTReferencedStudySequence = studies

    remaining = {
        str(image.ReferencedSOPInstanceUID)
        for frame in getattr(dataset, "ReferencedFrameOfReferenceSequence", []) or []
        for study in getattr(frame, "RTReferencedStudySequence", []) or []
        for series in getattr(study, "RTReferencedSeriesSequence", []) or []
        for image in getattr(series, "ContourImageSequence", []) or []
        if getattr(image, "ReferencedSOPInstanceUID", None)
    }
    if not remaining or not remaining <= ct_uids:
        unresolved = sorted(remaining - ct_uids)
        raise ValueError(
            "RTSTRUCT cross-series references could not be safely restricted to the "
            f"contracted planning CT: {unresolved[:3]}"
        )

    temp_kwargs = {}
    if temporary_dir is not None:
        temporary_dir = Path(temporary_dir)
        temporary_dir.mkdir(parents=True, exist_ok=True)
        temp_kwargs["dir"] = str(temporary_dir)
    handle, name = tempfile.mkstemp(
        prefix=f".{Path(source).name}.",
        suffix=".planning-ct.dcm",
        **temp_kwargs,
    )
    os.close(handle)
    temporary = Path(name)
    try:
        assign_derived_identity(dataset, str(dataset.SOPInstanceUID), str(dataset.SOPClassUID))
        pydicom.dcmwrite(temporary, dataset, write_like_original=False)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    logger.info(
        "Prepared a temporary planning-CT-only RTSTRUCT reference copy for %s; "
        "the authoritative source was not modified",
        source,
    )
    return temporary, temporary


def _is_valid_rtstruct(path: Path) -> bool:
    """Return True only if `path` parses as a DICOM RTSTRUCT with >=1 ROI.

    A process killed mid-write leaves a truncated file: pydicom.dcmread either raises
    on it, or parses a dataset missing SOPClassUID/StructureSetROISequence. Both must
    be treated as incomplete so resume regenerates instead of accepting a truncated
    file forever (the exact class of bug 3bd8c5d fixed for segmentation masks/manifests).
    """
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception:
        return False
    if str(getattr(ds, "SOPClassUID", "")) != _RTSTRUCT_SOP_CLASS_UID:
        return False
    return bool(getattr(ds, "StructureSetROISequence", None))


def _write_rtstruct_atomic(out_path: Path, write_fn, validate_fn=None) -> None:
    """Write an RTSTRUCT by calling `write_fn(tmp_path_str)`, then atomically publish it
    at `out_path` via os.replace(), directory fsync and hash read-back.

    rt_utils' RTStruct.save() writes straight to the destination path; a process killed
    mid-write would leave a truncated RTSTRUCT that a presence-only resume check accepts
    forever.

    The temp path must end in `.dcm`: rt_utils' RTStruct.save() auto-appends `.dcm`
    to any path that doesn't already end with it, which would silently redirect the
    write to `tmp_path + ".dcm"` and make the subsequent os.replace(tmp_path, ...)
    raise FileNotFoundError.
    """
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp.dcm"
    try:
        write_fn(str(tmp_path))
        if validate_fn is not None:
            validate_fn(tmp_path)
        from .durable_progress import _fsync_dir, file_sha256, DurableProgressError
        with tmp_path.open("rb") as stream:
            os.fsync(stream.fileno())
        expected = file_sha256(tmp_path)
        os.replace(tmp_path, out_path)
        _fsync_dir(out_path.parent)
        if file_sha256(out_path) != expected:
            raise DurableProgressError("DVH_RS_CUSTOM_READBACK_FAILED")
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def _quarantine_rejected_rtstruct(path: Path, reason: str) -> Optional[Path]:
    """Revoke a rejected RS_custom before attempting its replacement."""
    if not path.exists():
        return None
    counter = 0
    while True:
        suffix = f".{os.getpid()}" if counter == 0 else f".{os.getpid()}.{counter}"
        quarantine = path.parent / f".{path.name}.rejected{suffix}"
        if not quarantine.exists():
            break
        counter += 1
    try:
        os.replace(path, quarantine)
    except OSError:
        try:
            if path.is_dir():
                import shutil
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as exc:
            raise OSError(f"could not revoke rejected RTSTRUCT {path}") from exc
        quarantine = None
    logger.info("Revoked rejected RTSTRUCT %s (%s)", path, reason)
    return quarantine


def record_rs_custom_resume_decision(course_dir: Path, action: str, reason: str) -> None:
    """Persist the RS_custom decision without making auditing a rebuild dependency."""
    try:
        from .course_contract import load_course_contract
        from .segmentation import record_segmentation_resume_decision

        contract = load_course_contract(course_dir)
        record_segmentation_resume_decision(
            course_dir,
            {
                "RS_custom": {
                    "action": action,
                    "model_run": False,
                    "artefact": "RS_custom.dcm",
                    "reason": reason,
                }
            },
            source={
                "planning_ct_series_instance_uid": str(
                    contract.planning_ct.get("series_instance_uid") or ""
                )
            },
        )
    except Exception as exc:
        logger.warning("Could not record RS_custom resume decision for %s: %s", course_dir, exc)

def _roi_numbers(rtstruct_ds) -> list[int]:
    numbers: list[int] = []
    for roi in getattr(rtstruct_ds, "StructureSetROISequence", []) or []:
        try:
            numbers.append(int(roi.ROINumber))
        except Exception:
            continue
    return numbers


def _assert_unique_roi_numbers(rtstruct_ds, context: str) -> None:
    numbers = _roi_numbers(rtstruct_ds)
    duplicates = sorted({number for number in numbers if numbers.count(number) > 1})
    if duplicates:
        raise ValueError(f"Duplicate ROI numbers in {context}: {duplicates}")


def _add_roi_with_unique_number(rtstruct, *, mask: np.ndarray, name: str, **kwargs) -> None:
    """Add an ROI while avoiding rt-utils len(sequence)+1 number collisions."""
    next_number = max(_roi_numbers(rtstruct.ds), default=0) + 1
    rtstruct.add_roi(mask=mask, name=name, **kwargs)

    rtstruct.ds.StructureSetROISequence[-1].ROINumber = next_number
    rtstruct.ds.ROIContourSequence[-1].ReferencedROINumber = next_number
    rtstruct.ds.RTROIObservationsSequence[-1].ObservationNumber = next_number
    rtstruct.ds.RTROIObservationsSequence[-1].ReferencedROINumber = next_number
    _assert_unique_roi_numbers(rtstruct.ds, f"after adding {name}")


def _rs_custom_added_rois_off_plane(rs_custom_path: Path, contract, rs_auto: Optional[Path]) -> str:
    """Why the ROIs RS_custom added are not on their CT planes; '' when they are.

    The base RTSTRUCT is chosen as the builder chooses it (contracted manual,
    else RS_auto). Its ROI numbers survive into RS_custom unchanged, and its
    contours are copied without modification, so only the other ROIs are
    checked with the scoped reader's plane test. Without an identifiable base
    every ROI is checked.
    """
    from rt_utils import image_helper
    from .rtstruct_geometry import contours_on_referenced_planes

    candidates = [contract.authoritative_rtstruct_path, rs_auto, Path(rs_custom_path).parent / "RS_auto.dcm"]
    base = next((Path(path) for path in candidates if path and Path(path).exists()), None)
    try:
        base_numbers = (
            set(_roi_numbers(pydicom.dcmread(str(base), stop_before_pixels=True)))
            if base is not None
            else set()
        )
        dataset = pydicom.dcmread(str(rs_custom_path))
        added = set(_roi_numbers(dataset)) - base_numbers
        if not any(
            getattr(item, "ContourSequence", None)
            for item in getattr(dataset, "ROIContourSequence", []) or []
            if int(item.ReferencedROINumber) in added
        ):
            return ""
        series_data = image_helper.load_sorted_image_series(str(contract.planning_ct_dir))
    except Exception as exc:
        return f"the contour plane check could not run: {exc}"
    on_planes, detail = contours_on_referenced_planes(dataset, series_data, added)
    return "" if on_planes else detail


def _is_rs_custom_stale(
    rs_custom_path: Path,
    config_path: Optional[Union[str, Path]],
    rs_manual: Optional[Path],
    rs_auto: Optional[Path],
    *,
    allow_contractless: bool = False,
) -> bool:
    """Return True when RS_custom.dcm should be regenerated.

    Production callers require the authoritative course contract.  The explicit
    ``allow_contractless`` mode is retained only for small utility callers that
    intentionally use the historical mtime-only behavior.
    """
    if not rs_custom_path.exists():
        return True

    if not _is_valid_rtstruct(rs_custom_path):
        # A process killed mid-write leaves a truncated file; mtime/metadata-based
        # staleness checks below never parse the file, so they would otherwise accept
        # it forever. Regenerate instead of trusting a file that doesn't even parse.
        logger.warning("RS_custom.dcm at %s failed to parse/validate; regenerating", rs_custom_path)
        return True

    try:
        course_dir = rs_custom_path.parent
        if not allow_contractless:
            require_rtstruct_identity(rs_custom_path, require_derived=True)
        contract = None
        if not allow_contractless:
            try:
                contract = load_course_contract(course_dir)
            except Exception as exc:
                logger.warning(
                    "Cannot establish the authoritative course contract for %s; "
                    "rejecting RS_custom.dcm: %s",
                    course_dir,
                    exc,
                )
                return True
        if contract is not None:
            planning_ct = contract.planning_ct
            planning_series_uid = str(planning_ct.get("series_instance_uid") or "").strip()
            if not planning_series_uid:
                logger.warning("Planning CT series identity is absent for %s; regenerating RS_custom.dcm", course_dir)
                return True
            try:
                from .auto_rtstruct import _seg_source_series_uids

                source_series_uids = _seg_source_series_uids(rs_custom_path)
            except Exception:
                source_series_uids = set()
            # Derived publication retains complete source-series provenance,
            # including unresolved ROIs. Identity validation above is mandatory.
            if planning_series_uid not in source_series_uids:
                logger.warning(
                    "RS_custom.dcm at %s does not reference planning CT series %s; regenerating",
                    rs_custom_path,
                    planning_series_uid,
                )
                return True
        # RS_auto_cropped.dcm has been observed to be geometrically misregistered
        # when paired with the original CT series. Many existing RS_custom.dcm
        # files were generated in workflows that preferred RS_auto_cropped, so we
        # force a one-time regeneration (tracked via a small metadata file) when
        # a cropped auto RTSTRUCT is present.
        rs_custom_meta = course_dir / "metadata" / "rs_custom_meta.json"
        # Preserve the utility mode's historical cropped-geometry threshold;
        # authoritative reuse below requires the exact current generator epoch.
        if allow_contractless and (course_dir / "RS_auto_cropped.dcm").exists():
            try:
                meta = json.loads(rs_custom_meta.read_text(encoding="utf-8")) if rs_custom_meta.exists() else {}
                if int(meta.get("version", 0) or 0) < 3:
                    logger.info("RS_custom meta missing/outdated in %s; regenerating to avoid cropped-geometry issues", course_dir)
                    return True
            except Exception:
                logger.info("Failed to read rs_custom_meta.json in %s; regenerating", course_dir)
                return True

        # A publication whose own record says an ROI was taken from a
        # segmentation mask instead of a contour cannot be reused. That
        # substitution was never verifiable -- no producer records which mask,
        # run, or bytes an ROI was published from -- and nothing else in this
        # function looks at the claim, so an mtime comparison would keep the
        # affected RS_custom forever. The record is read only when it identifies
        # this exact publication; a record describing some other instance says
        # nothing about these bytes and is itself a reason to regenerate.
        if not allow_contractless and not rs_custom_meta.exists():
            logger.info("RS_custom generator metadata missing in %s; regenerating", course_dir)
            return True
        if rs_custom_meta.exists():
            try:
                recorded = json.loads(rs_custom_meta.read_text(encoding="utf-8"))
            except Exception:
                logger.info(
                    "rs_custom_meta.json in %s is unreadable; regenerating RS_custom.dcm",
                    course_dir,
                )
                return True
            if not isinstance(recorded, dict):
                logger.info(
                    "rs_custom_meta.json in %s is not an object; regenerating RS_custom.dcm",
                    course_dir,
                )
                return True
            if not allow_contractless:
                if recorded.get("binding") != _custom_binding(course_dir, config_path, rs_manual, rs_auto).as_dict():
                    return True
                runtime = recorded.get("opencv_runtime")
                if not isinstance(runtime, dict) or runtime.get("opencv_version") != "5.0.0":
                    logger.warning("RS_custom lacks the main-runtime OpenCV 5.0.0 builder identity: %s", course_dir)
                    return True
                # The producer writes an integer epoch. Do not coerce malformed
                # values or accept unknown future semantics. Older publications
                # can contain manual-mask substitutions with no fallback field,
                # even when no cropped RTSTRUCT exists.
                version = recorded.get("version")
                if type(version) is not int or version != _RS_CUSTOM_META_VERSION:
                    logger.info("RS_custom generator epoch missing/unsupported in %s; regenerating", course_dir)
                    return True
                current_generator = rs_custom_generator_sha256()
                if current_generator is None or recorded.get(
                    "generator_code_sha256"
                ) != current_generator:
                    logger.info(
                        "RS_custom was generated by different code in %s (recorded %s, current %s); regenerating",
                        course_dir,
                        recorded.get("generator_code_sha256") or "unrecorded",
                        current_generator,
                    )
                    return True
            recorded_uid = str(recorded.get("rs_custom_sop_instance_uid") or "").strip()
            published_uid = str(
                getattr(
                    pydicom.dcmread(str(rs_custom_path), stop_before_pixels=True),
                    "SOPInstanceUID",
                    "",
                )
                or ""
            ).strip()
            if recorded_uid and recorded_uid != published_uid:
                logger.warning(
                    "rs_custom_meta.json in %s describes %s, not the published %s; regenerating",
                    course_dir,
                    recorded_uid,
                    published_uid,
                )
                return True
            substituted = recorded.get("totalseg_fallback_sources")
            if isinstance(substituted, dict) and substituted:
                logger.warning(
                    "RS_custom.dcm in %s records ROI(s) %s taken from segmentation masks "
                    "rather than contours; that source binding is not verifiable, so the "
                    "publication is rejected and must be rebuilt",
                    course_dir,
                    ", ".join(sorted(str(name) for name in substituted)),
                )
                return True

        rs_custom_mtime = rs_custom_path.stat().st_mtime

        if contract is not None:
            dependency_paths: list[Path] = []
            planning_ct_dir = contract.planning_ct_dir
            if planning_ct_dir is not None:
                dependency_paths.extend(item for item in planning_ct_dir.rglob("*") if item.is_file())
            planning_ct_nifti = contract.planning_ct_nifti
            if planning_ct_nifti is not None and planning_ct_nifti.is_file():
                dependency_paths.append(planning_ct_nifti)
            if any(item.stat().st_mtime > rs_custom_mtime for item in dependency_paths):
                logger.info("Contracted planning CT input is newer than RS_custom.dcm, regenerating")
                return True

        # Authoritative reuse already compared the exact scientific binding
        # above. A worker-only edit changes mtime without changing that binding.
        # The contractless utility mode still needs its historical mtime check.
        if config_path and allow_contractless:
            config_path = Path(config_path)
            if config_path.exists() and config_path.stat().st_mtime > rs_custom_mtime:
                logger.info("Custom structures config is newer than RS_custom.dcm, regenerating")
                return True

        for source_rs in [rs_manual, rs_auto]:
            if source_rs and Path(source_rs).exists() and Path(source_rs).stat().st_mtime > rs_custom_mtime:
                logger.info("Source RTSTRUCT %s is newer than RS_custom.dcm, regenerating", Path(source_rs).name)
                return True

        seg_root = course_dir / "Segmentation_TotalSegmentator"
        if seg_root.exists():
            for item in seg_root.rglob("*.nii.gz"):
                if item.stat().st_mtime > rs_custom_mtime:
                    logger.info("TotalSegmentator output is newer than RS_custom.dcm, regenerating")
                    return True

        # Also check CustomModels outputs for staleness (cardiac_STOPSTORM, etc.)
        custom_seg_root = course_dir / "Segmentation_CustomModels"
        if custom_seg_root.exists():
            for item in custom_seg_root.rglob("*.nii.gz"):
                if item.stat().st_mtime > rs_custom_mtime:
                    logger.info("CustomModel output is newer than RS_custom.dcm, regenerating")
                    return True

        if contract is not None:
            # Earlier builds wrote added ROIs with rt-utils' uniform slice step;
            # on a CT with mixed slice spacing the scoped reader holds them.
            off_plane = _rs_custom_added_rois_off_plane(rs_custom_path, contract, rs_auto)
            if off_plane:
                logger.warning(
                    "RS_custom.dcm in %s has added ROIs off the planning CT planes (%s); regenerating",
                    course_dir,
                    off_plane,
                )
                return True

        logger.debug("RS_custom.dcm is up-to-date, reusing existing file")
        if contract is not None:
            try:
                from .segmentation import record_segmentation_resume_decision

                record_segmentation_resume_decision(
                    course_dir,
                    {
                        "RS_custom": {
                            "action": "reused",
                            "model_run": False,
                            "artefact": "RS_custom.dcm",
                            "reason": "valid RTSTRUCT references the contracted planning CT series and inputs are current",
                        }
                    },
                    source={
                        "planning_ct_series_instance_uid": str(
                            contract.planning_ct.get("series_instance_uid") or ""
                        ),
                        "artifact": "RS_custom.dcm",
                    },
                )
            except Exception as exc:
                logger.warning("Could not record RS_custom reuse for %s: %s", course_dir, exc)
        return False
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Failed to check RS_custom.dcm staleness (%s); regenerating", exc)
        return True


# Keep packed sources and completed structures in the same bounded spool.
# Completed masks may be dependencies, and duplicate configuration names
# replace their value at the first successful configuration's position.
_MASK_SPOOL_LIMIT_BYTES = 16 * 1024**2


@dataclass
class _PackedMask:
    shape: tuple[int, ...]
    box: tuple[slice, ...]
    offset: int
    size: int
    spool: BinaryIO

    @classmethod
    def write(cls, mask: np.ndarray, spool: BinaryIO) -> _PackedMask:
        box = []
        for axis in range(mask.ndim):
            indices = np.flatnonzero(np.any(mask, axis=tuple(i for i in range(mask.ndim) if i != axis)))
            box.append(slice(int(indices[0]), int(indices[-1]) + 1))
        box = tuple(box)
        packed = np.packbits(mask[box].astype(bool, copy=False), axis=None)
        offset = spool.seek(0, os.SEEK_END)
        spool.write(packed)
        return cls(mask.shape, box, offset, packed.size, spool)

    def any(self, axis=None, out=None):
        # The processor checks np.any on each source. Only nonempty masks are packed.
        return True

    def unpack(self) -> np.ndarray:
        cropped_shape = tuple(axis.stop - axis.start for axis in self.box)
        self.spool.seek(self.offset)
        packed = np.frombuffer(self.spool.read(self.size), dtype=np.uint8)
        result = np.zeros(self.shape, dtype=bool)
        result[self.box] = np.unpackbits(packed, count=int(np.prod(cropped_shape))).reshape(cropped_shape)
        return result


class _RTStructCustomStructureProcessor(CustomStructureProcessor):
    """Apply the existing full-grid operations in rt-utils' (Y, X, Z) order."""

    @staticmethod
    def _combine(masks, operation):
        result = masks[0].unpack()
        for packed in masks[1:]:
            operand = packed.unpack()
            operation(result, operand, out=result)
            del operand
        return result

    def union(self, masks):
        return self._combine(masks, np.logical_or)

    def intersection(self, masks):
        return self._combine(masks, np.logical_and)

    def subtract(self, masks):
        if len(masks) < 2:
            raise ValueError("Subtract operation requires at least 2 masks")

        def difference(result, operand, *, out):
            np.logical_not(operand, out=operand)
            np.logical_and(result, operand, out=out)

        return self._combine(masks, difference)

    def xor(self, masks):
        return self._combine(masks, np.logical_xor)


def _check_unselected_roi(builder, number, *, export: bool) -> tuple[bool, np.ndarray | None]:
    """Check a scoped ROI one plane at a time, retaining a mask only for export."""
    from rt_utils import ds_helper, image_helper
    from .rtstruct_geometry import (
        ROIContourDisposition,
        _slice_geometries,
        rtstruct_contours_to_mask,
        rtutils_requires_geometry_adapter,
    )

    result = builder.scopes[number]
    if result.code:
        raise ROIContourDisposition(result)
    series = builder.series_data
    contours = ds_helper.get_contour_sequence_by_roi_number(builder.builder.ds, number)
    adapter = rtutils_requires_geometry_adapter(series)
    if adapter:
        # Validate every slice just as the full-volume rasterizer does.
        shape = _slice_geometries(series)[0][:2]
    else:
        shape = (int(series[0].Columns), int(series[0].Rows))
        transform = image_helper.get_patient_to_pixel_transformation_matrix(series)

    has_voxels = False
    mask = None
    for k, image in enumerate(series):
        data = image_helper.get_slice_contour_data(image, contours)
        if not data:
            continue
        if adapter:
            plane = rtstruct_contours_to_mask((image,), contours)[:, :, 0]
        else:
            plane = image_helper.get_slice_mask_from_slice_contour_data(image, data, transform)
            if plane.shape != shape:
                # Retain assignment semantics, including the reader's error
                # message if inconsistent dimensions cannot broadcast.
                assigned = np.empty(shape, dtype=bool)
                assigned[...] = plane
                plane = assigned
        if plane.any():
            has_voxels = True
            if export:
                if mask is None:
                    mask = np.zeros((*shape, len(series)), dtype=bool)
                mask[:, :, k] = plane
    return has_voxels, mask


def _create_custom_structures_rtstruct_unlocked(
    course_dir: Path,
    config_path: Optional[Union[str, Path]] = None,
    rs_manual: Optional[Path] = None,
    rs_auto: Optional[Path] = None,
) -> Optional[Path]:
    """Create a new RTSTRUCT with custom structures from boolean operations."""
    contract = load_course_contract(course_dir)
    contracted_manual = contract.authoritative_rtstruct_path
    if rs_manual is not None and contracted_manual is not None:
        if Path(rs_manual).resolve(strict=False) != contracted_manual.resolve(strict=False):
            raise CourseContractError(
                "custom-structure caller RTSTRUCT disagrees with the authoritative course contract"
            )
    # Keep the caller-provided paths: the contract decides the base, but a
    # provided non-base RTSTRUCT remains available as fallback evidence.
    provided_manual = Path(rs_manual) if rs_manual else None
    provided_auto = Path(rs_auto) if rs_auto else None
    rs_manual = contracted_manual
    try:
        from rt_utils import RTStructBuilder
    except ImportError as exc:
        logger.warning("rt-utils not available for custom structures: %s", exc)
        return None

    # Choose base RTSTRUCT (prefer manual over auto)
    base_rs: Optional[Path] = None
    base_source = ""
    if rs_manual and Path(rs_manual).exists():
        base_rs = Path(rs_manual)
        base_source = "manual"
    elif rs_auto and Path(rs_auto).exists():
        base_rs = Path(rs_auto)
        base_source = "auto"
    else:
        logger.warning("No base RTSTRUCT available for custom structures")
        return None

    course_dirs = build_course_dirs(course_dir)
    ct_dir = contract.planning_ct_dir
    if ct_dir is None:
        logger.warning("Course contract has no planning CT for custom structures")
        return None

    processor = _RTStructCustomStructureProcessor()
    if config_path:
        processor.load_config(config_path)
    spool = tempfile.SpooledTemporaryFile(max_size=_MASK_SPOOL_LIMIT_BYTES)
    try:
        needed_sources = {source for config in processor.custom_configs for source in config.source_structures}
        normalized_sources = {processor._normalize_name(source) for source in needed_sources} - {""}

        def is_source(name: str) -> bool:
            return name in needed_sources or any(
                processor._normalize_name(alias) in normalized_sources
                for alias in processor._alias_candidates(name)
            )

        # rt-utils rejects any cross-series image reference, even an unused
        # historical series. The scoped reader resolves each ROI against the
        # contracted planning CT on a copy, leaving the source bytes untouched and
        # dispositioning only the ROIs whose own geometry cannot be bound.
        from .rtstruct_geometry import (
            create_scoped_rtstruct,
            image_array_for_rtstruct,
            place_added_rois_on_planes,
            ROIContourDisposition,
            ScopedRTStruct,
            ambiguous_roi_names,
            rtstruct_roi_entries,
            rtstruct_roi_mask,
            rtstruct_roi_number,
        )
        rtstruct = create_scoped_rtstruct(ct_dir, base_rs)
        # Base ROIs are copied from the source unchanged; only ROIs added here
        # are placed on the planning CT planes before publication.
        base_roi_numbers = set(_roi_numbers(rtstruct.ds))
        source_scope_outcomes = {
            result.roi_name: {"code": result.code, "source_series_uids": list(result.source_series_uids), "detail": result.detail}
            for result in rtstruct.scopes.values() if result.code
        }

        existing_names: set[str] = set()
        manual_roi_names: set[str] = set()
        # Keep names of other readable ROIs for the processor's diagnostics.
        available_masks: Dict[str, Optional[_PackedMask]] = {}
        custom_model_mask_cache: Dict[str, Optional[_PackedMask]] = {}
        ct_image: Optional[sitk.Image] = None
        # Every ROI an integration source offered but this stage could not read,
        # with the reason. These stay unavailable: recording them is what keeps a
        # degraded structure honestly partial instead of silently automatic.
        unread_source_rois: Dict[str, Dict[str, str]] = {}
        ambiguous_dependencies: Dict[str, list[str]] = {}

        def _ensure_ct_image() -> Optional[sitk.Image]:
            nonlocal ct_image
            if ct_image is not None:
                return ct_image
            reader = sitk.ImageSeriesReader()
            series_ids = reader.GetGDCMSeriesIDs(str(ct_dir))
            if not series_ids:
                logger.warning("No CT series found for spacing calculation")
                return None
            dicom_files = reader.GetGDCMSeriesFileNames(str(ct_dir), series_ids[0])
            reader.SetFileNames(dicom_files)
            try:
                ct_image = reader.Execute()
            except Exception as exc:
                logger.warning("Failed to load CT series for %s: %s", course_dir, exc)
                ct_image = None
            return ct_image

        def _custom_model_mask(roi_name: str, model_name: str) -> Optional[_PackedMask]:
            """Load a mask from Segmentation_CustomModels/<model_name>/<mask_name>.nii.gz"""
            cache_key = f"{model_name}:{roi_name}".lower()
            if cache_key in custom_model_mask_cache:
                return custom_model_mask_cache[cache_key]

            custom_seg_root = course_dir / "Segmentation_CustomModels" / model_name
            if not custom_seg_root.exists():
                custom_model_mask_cache[cache_key] = None
                return None

            # Look for mask file matching roi_name
            mask_path: Optional[Path] = None
            roi_lower = roi_name.strip().lower()

            for nii_file in custom_seg_root.glob("*.nii.gz"):
                # Custom model masks are typically named directly as structure name
                file_stem = nii_file.stem.replace(".nii", "").strip().lower()
                if file_stem == roi_lower:
                    mask_path = nii_file
                    break

            if not mask_path:
                custom_model_mask_cache[cache_key] = None
                return None

            try:
                img = sitk.ReadImage(str(mask_path))
                # Sample on the exact DICOM planes, one per planning CT slice,
                # like the masks the scoped reader returns. SimpleITK's series
                # image regularizes mixed slice spacing.
                mask = image_array_for_rtstruct(img, rtstruct.series_data).astype(bool)
            except Exception as exc:
                logger.warning("CustomModel mask loading failed for %s/%s: %s", model_name, roi_name, exc)
                custom_model_mask_cache[cache_key] = None
                return None

            packed = _PackedMask.write(mask, spool) if np.any(mask) else None
            custom_model_mask_cache[cache_key] = packed
            return packed

        def _harvest_custom_model_masks() -> None:
            """Harvest all masks from Segmentation_CustomModels and add to RS_custom.dcm"""
            nonlocal existing_names

            custom_seg_root = course_dir / "Segmentation_CustomModels"
            if not custom_seg_root.exists():
                return

            for model_dir in sorted(custom_seg_root.iterdir()):
                if not model_dir.is_dir():
                    continue
                model_name = model_dir.name

                for nii_file in sorted(model_dir.glob("*.nii.gz")):
                    roi_name = nii_file.stem.replace(".nii", "")
                    # Prefix with model name to avoid collisions (e.g., STOPSTORM_Heart)
                    prefixed_name = f"{model_name}_{roi_name}"

                    if prefixed_name in existing_names:
                        logger.debug("CustomModel ROI %s already exists, skipping", prefixed_name)
                        continue

                    packed = _custom_model_mask(roi_name, model_name)
                    if packed is None:
                        logger.debug("CustomModel mask %s/%s is empty, skipping", model_name, roi_name)
                        continue

                    try:
                        mask = packed.unpack()
                        cropped_flag = mask_is_cropped(mask)
                        final_name = prefixed_name
                        if cropped_flag:
                            logger.warning("CustomModel structure %s is cropped at image boundary; marking as partial", prefixed_name)
                            final_name = f"{final_name}__partial"

                        _add_roi_with_unique_number(
                            rtstruct,
                            mask=mask,
                            name=final_name,
                            color=[0, 128, 255],
                        )
                        existing_names.add(final_name)
                        available_masks[final_name] = packed if is_source(final_name) else None
                        logger.info("Added CustomModel structure: %s from %s", final_name, model_name)
                    except Exception as exc:
                        logger.warning("Failed to add CustomModel ROI %s: %s", prefixed_name, exc)
                    finally:
                        mask = None

        def _record_unread(roi_name: str, label: str, code: str, detail: str) -> None:
            """Keep the first reason an ROI could not be read from a source."""
            if roi_name in available_masks or roi_name in unread_source_rois:
                return
            unread_source_rois[roi_name] = {
                "label": label,
                "code": code,
                "detail": detail,
                "remediation": _UNRECOVERABLE_REMEDIATION,
            }

        def _harvest_masks(
            builder: "RTStructBuilder",
            label: str,
            add_missing: bool = False,
        ) -> None:
            nonlocal existing_names, available_masks
            dataset = getattr(builder, "ds", None)
            entries = (rtstruct_roi_entries(builder) if hasattr(dataset, "StructureSetROISequence")
                       else [(None, name) for name in builder.get_roi_names()])
            by_name = {name: group for group in ambiguous_roi_names(dataset).values()
                       for _, name in group}
            if label in {"base:manual", "manual"}:
                manual_roi_names.update(name.strip().casefold() for _, name in entries)
            for roi_number, roi_name in entries:
                if label in {"base:auto", "auto"} and roi_name.strip().casefold() in manual_roi_names:
                    # A same-name automatic contour cannot displace manual authority.
                    continue
                if roi_name in by_name:
                    candidates = [f"{name} (ROI {number})" for number, name in by_name[roi_name]]
                    for alias in processor._alias_candidates(roi_name):
                        ambiguous_dependencies[processor._normalize_name(alias)] = candidates
                    _record_unread(roi_name, label, "CUSTOM_SOURCE_AMBIGUOUS_NAME", ", ".join(candidates))
                    if label.startswith("base:"):
                        existing_names.add(roi_name)
                    continue
                selected = is_source(roi_name)
                already_present = roi_name in existing_names
                export = add_missing and not already_present
                mask = None
                try:
                    by_number = getattr(builder, "get_roi_mask_by_number", None)
                    if (not selected
                            and getattr(by_number, "__func__", None) is ScopedRTStruct.get_roi_mask_by_number):
                        # Other base ROIs need only a read disposition. Other
                        # integration ROIs still need their legacy contour export.
                        has_voxels, mask = _check_unselected_roi(builder, roi_number, export=export)
                    else:
                        mask = rtstruct_roi_mask(builder, roi_name, roi_number=roi_number)
                        has_voxels = mask is not None and np.any(mask)
                except Exception as exc:
                    # A disposition is a statement about this ROI's own geometry
                    # and an unexpected error is a failure to read it. Neither is
                    # an empty structure, and neither may be replaced by a
                    # segmentation mask that merely shares the ROI's name: no
                    # producer records which mask, run or bytes an ROI was
                    # published from (see _UNRECOVERABLE_REMEDIATION).
                    if isinstance(exc, ROIContourDisposition):
                        _record_unread(roi_name, label, str(exc.result.code), str(exc.result.detail))
                    else:
                        logger.warning(
                            "Failed to fetch mask for %s from %s; leaving it unavailable: %s",
                            roi_name, label, exc,
                        )
                        _record_unread(
                            roi_name, label, "ROI_MASK_READ_FAILED",
                            f"{type(exc).__name__}: {exc}",
                        )
                    continue
                if not has_voxels:
                    # An empty rasterisation of a bound contour is an unread ROI,
                    # not a measured absence, so it is reported rather than filled
                    # in from a same-name automatic mask.
                    logger.warning(
                        "ROI %s from %s rasterised to no voxels; leaving it unavailable",
                        roi_name, label,
                    )
                    _record_unread(
                        roi_name, label, "ROI_RASTERISED_EMPTY",
                        "the bound contour produced no voxels on the planning CT grid",
                    )
                    continue
                unread_source_rois.pop(roi_name, None)
                if roi_name not in available_masks:
                    available_masks[roi_name] = _PackedMask.write(mask, spool) if selected else None
                if export:
                    try:
                        _add_roi_with_unique_number(rtstruct, mask=mask.astype(bool, copy=False), name=roi_name)
                        existing_names.add(roi_name)
                    except Exception as exc:
                        logger.debug("Unable to add ROI %s from %s: %s", roi_name, label, exc)
                elif not already_present:
                    existing_names.add(roi_name)

        # Harvest base masks first (manual preferred)
        _harvest_masks(rtstruct, f"base:{base_source}")

        # Integrate additional sources to enable custom ops that reference them.
        # These use the same per-ROI-scoped reader as the base harvest: one ROI
        # whose geometry cannot be resolved holds back that ROI alone, never the
        # whole structure set. An all-or-nothing reader here silently discarded
        # every clean dependency contour in the same RTSTRUCT.
        if rs_manual and Path(rs_manual).exists() and base_source != "manual":
            try:
                manual_builder = create_scoped_rtstruct(ct_dir, Path(rs_manual))
                _harvest_masks(manual_builder, "manual", add_missing=True)
                del manual_builder
            except Exception as exc:
                logger.warning("Failed to integrate manual structures: %s", exc)

        if rs_auto and Path(rs_auto).exists() and base_source != "auto":
            try:
                auto_builder = create_scoped_rtstruct(ct_dir, Path(rs_auto))
                _harvest_masks(auto_builder, "auto", add_missing=True)
                del auto_builder
            except Exception as exc:
                logger.warning("Failed to integrate auto structures: %s", exc)

        # Harvest masks from custom models (cardiac_STOPSTORM, etc.) and add to RS_custom
        _harvest_custom_model_masks()

        # Fallback completion for custom sources. A source whose base geometry
        # verdict says unusable (unparseable or unresolvable contours) may
        # still be readable from the non-base RTSTRUCT. Harvesting that
        # segment completes the derived union instead of voiding the course.
        # This is not the forbidden silent substitution: read failures and
        # declared-empty (undrawn) sources are never completed, the base
        # unread disposition is preserved, the fallback mask is never
        # republished as the base ROI, and the segment origin is recorded per
        # structure below. On 2026-09-22 one Kopernik course lost all
        # radiomics because two clinician iliac-vessel contours were partially
        # unparseable while the automatic same-name contours were clean.
        custom_source_fallback_origins: Dict[str, Dict[str, str]] = {}
        _FALLBACK_ELIGIBLE_BASE_CODES = {
            "ROI_CONTOUR_PARTIALLY_UNPARSEABLE",
            "ROI_UNRESOLVED_SOURCE_SCOPE",
        }
        if base_source == "manual" and provided_auto and provided_auto.exists():
            fallback_label = "auto"
            fallback_file: Optional[Path] = provided_auto
        elif base_source == "auto" and provided_manual and provided_manual.exists():
            fallback_label = "manual"
            fallback_file = provided_manual
        else:
            fallback_label = ""
            fallback_file = None
        if fallback_file is not None:
            try:
                fallback_builder = create_scoped_rtstruct(ct_dir, fallback_file)
            except Exception as exc:
                logger.warning(
                    "Failed to open fallback custom-source %s: %s", fallback_label, exc
                )
                fallback_builder = None
            if fallback_builder is not None:
                fallback_mask = None
                for source_name in sorted(needed_sources):
                    fallback_mask = None
                    if source_name in available_masks:
                        continue
                    base_outcome = source_scope_outcomes.get(source_name, {})
                    if base_outcome.get("code") not in _FALLBACK_ELIGIBLE_BASE_CODES:
                        continue
                    try:
                        if hasattr(getattr(fallback_builder, "ds", None), "StructureSetROISequence"):
                            number = rtstruct_roi_number(fallback_builder, source_name)
                            fallback_mask = rtstruct_roi_mask(fallback_builder, roi_number=number)
                        else:
                            fallback_mask = rtstruct_roi_mask(fallback_builder, source_name)
                    except Exception as exc:
                        logger.debug(
                            "Fallback custom source %s unreadable from %s: %s",
                            source_name, fallback_label, exc,
                        )
                        continue
                    if fallback_mask is None or not np.any(fallback_mask):
                        continue
                    available_masks[source_name] = _PackedMask.write(fallback_mask, spool)
                    custom_source_fallback_origins[source_name] = {
                        "origin": str(fallback_label),
                        "base_code": str(base_outcome.get("code") or ""),
                        "base_detail": str(base_outcome.get("detail") or ""),
                    }
                    logger.warning(
                        "Custom source %s completed from %s segmentation "
                        "(base %s %s); segment origin recorded",
                        source_name, fallback_label, base_source,
                        base_outcome.get("code") or "absent",
                    )
                del fallback_builder, fallback_mask

        ct_image = _ensure_ct_image()
        if ct_image is None:
            return None
        spacing = ct_image.GetSpacing()

        processor.spacing = spacing

        unresolved_names = {name for name, outcome in source_scope_outcomes.items()
                            if outcome["code"] not in {"ROI_DECLARED_EMPTY_CONTOUR_SEQUENCE"}}
        for custom_config in processor.custom_configs:
            unavailable = sorted(
                {
                    source
                    for source in custom_config.source_structures
                    if source in unresolved_names and source not in available_masks
                    and processor._normalize_name(source) not in ambiguous_dependencies
                }
            )
            if unavailable:
                raise ValueError(
                    "CUSTOM_SOURCE_GEOMETRY_UNRESOLVED: " + custom_config.name
                    + " (unavailable in every source: " + ", ".join(unavailable) + ")"
                )
        custom_masks = {}
        for config in processor.custom_configs:
            mask = processor.process_custom_structure(
                config, available_masks, ambiguous_roi_names=ambiguous_dependencies
            )
            if mask is not None:
                packed = _PackedMask.write(mask, spool)
                custom_masks[config.name] = available_masks[config.name] = packed
            del mask
        partial_map = getattr(processor, "partial_structures", {})
        structure_outcomes = {
            str(name): dict(value)
            for name, value in getattr(processor, "structure_outcomes", {}).items()
        }
        if custom_source_fallback_origins:
            config_sources = {
                str(config.name): [str(source) for source in config.source_structures]
                for config in processor.custom_configs
            }
            for custom_name, outcome in structure_outcomes.items():
                used_fallbacks = {
                    source: custom_source_fallback_origins[source]
                    for source in config_sources.get(str(custom_name), [])
                    if source in custom_source_fallback_origins
                }
                if used_fallbacks:
                    outcome["fallback_segment_origins"] = used_fallbacks
        warning_entries = []

        for name, packed in custom_masks.items():
            mask = packed.unpack()
            missing_sources = partial_map.get(name, [])
            cropped_flag = mask_is_cropped(mask)
            final_name = name
            if missing_sources:
                logger.warning(
                    "Custom structure %s built with missing sources %s; marking as partial",
                    name,
                    ", ".join(missing_sources),
                )
                final_name = f"{final_name}__partial"
            if cropped_flag and not final_name.endswith("__partial"):
                logger.warning("Custom structure %s is cropped at image boundary; marking as partial", name)
                final_name = f"{final_name}__partial"
            if missing_sources or cropped_flag:
                warning_entries.append(
                    {
                        "structure": final_name,
                        "original_structure": name,
                        "missing_sources": missing_sources,
                        "cropped": bool(cropped_flag),
                    }
                )
            outcome = structure_outcomes.setdefault(name, {})
            outcome["realized_name"] = final_name
            outcome["cropped"] = bool(cropped_flag)
            if cropped_flag and outcome.get("status") == "generated":
                outcome["status"] = "generated_partial"
            try:
                _add_roi_with_unique_number(
                    rtstruct,
                    mask=mask,
                    name=final_name,
                    color=[255, 0, 0],
                )
                logger.info("Added custom structure: %s", final_name)
            except Exception as exc:
                outcome["status"] = "failed_generation"
                outcome["detail"] = f"RTSTRUCT publication failed: {type(exc).__name__}: {exc}"
                outcome["realized_name"] = None
                logger.warning("Failed to add custom structure %s: %s", final_name, exc)
            finally:
                del mask

        if warning_entries:
            try:
                meta_dir = output_path(course_dir, "metadata")
                meta_dir.mkdir(parents=True, exist_ok=True)
                flag_path = meta_dir / "custom_structure_warnings.json"
                payload = {
                    "note": "Custom structures generated with incomplete inputs or cropped masks; treat listed structures as partial",
                    "entries": warning_entries,
                }
                flag_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning("Failed to record custom structure warnings: %s", exc)
        else:
            try:
                flag_path = output_path(course_dir, "metadata/custom_structure_warnings.json")
                flag_path.unlink(missing_ok=True)
            except Exception:
                pass

        out_path = output_path(course_dir, "RS_custom.dcm")
        _assert_unique_roi_numbers(rtstruct.ds, f"RS_custom before save for {course_dir}")
        # rt-utils add_roi places mask slices on a uniform grid; on a CT with
        # mixed slice spacing the added contours miss the planes they reference
        # and the scoped reader holds them. Never publish them off-plane.
        added_roi_numbers = set(_roi_numbers(rtstruct.ds)) - base_roi_numbers
        moved = place_added_rois_on_planes(rtstruct.ds, rtstruct.series_data, added_roi_numbers)
        if moved:
            logger.info("RS_custom: placed %d contours on their referenced CT planes", moved)

        def _validate_temporary_publication(path: Path) -> None:
            try:
                sanitize_rtstruct(path)
            except Exception as exc:
                logger.debug("Sanitising temporary RS_custom failed for %s: %s", path, exc)
            dataset = pydicom.dcmread(str(path))
            if str(getattr(dataset, "SOPClassUID", "")) != _RTSTRUCT_SOP_CLASS_UID:
                raise ValueError(f"temporary RS_custom is not an RTSTRUCT: {path}")
            if not getattr(dataset, "StructureSetROISequence", None):
                raise ValueError(f"temporary RS_custom has no named ROIs: {path}")
            _assert_unique_roi_numbers(dataset, f"temporary RS_custom for {course_dir}")
            parent = pydicom.dcmread(base_rs, stop_before_pixels=True)
            assign_derived_identity(dataset, str(parent.SOPInstanceUID), str(parent.SOPClassUID))
            pydicom.dcmwrite(path, dataset, write_like_original=False)
            require_rtstruct_identity(path, require_derived=True)

        _write_rtstruct_atomic(
            out_path,
            rtstruct.save,
            validate_fn=_validate_temporary_publication,
        )

        # Record generator metadata to enable safe/stable staleness checks.
        try:
            meta_dir = output_path(course_dir, "metadata")
            meta_dir.mkdir(parents=True, exist_ok=True)
            published_dataset = pydicom.dcmread(str(out_path), stop_before_pixels=True)
            config_sha256 = ""
            if config_path and Path(config_path).is_file():
                config_sha256 = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
            meta_payload = {
                "opencv_runtime": opencv_runtime_provenance(),
                "version": _RS_CUSTOM_META_VERSION,
                "generator_code_sha256": rs_custom_generator_sha256(),
                "binding": _custom_binding(course_dir, config_path, provided_manual, provided_auto).as_dict(),
                "base_source": base_source,
                "parent_sop_instance_uid": str(published_dataset.PredecessorStructureSetSequence[0].ReferencedSOPInstanceUID),
                "rs_custom_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                "identity_scheme": "rtpipeline-rtstruct-sha256-v1",
                "base_rtstruct": str(base_rs.name if base_rs else ""),
                "rs_manual_present": bool(rs_manual and Path(rs_manual).exists()),
                "rs_auto_present": bool(rs_auto and Path(rs_auto).exists()),
                "rs_custom_sop_instance_uid": str(
                    getattr(published_dataset, "SOPInstanceUID", "") or ""
                ),
                "planning_ct_series_instance_uid": str(
                    contract.planning_ct.get("series_instance_uid") or ""
                ),
                "custom_config_sha256": config_sha256,
                "custom_structure_outcomes": structure_outcomes,
                "source_roi_scope_outcomes": source_scope_outcomes,
                "unread_source_rois": unread_source_rois,
                "note": "Generated in CT DICOM coordinates; do not rely on RS_auto_cropped.dcm for radiomics",
            }
            (meta_dir / "rs_custom_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        except Exception as exc:
            raise RuntimeError("RS_CUSTOM_METADATA_WRITE_FAILED") from exc
        try:
            from .segmentation import record_segmentation_resume_decision

            record_segmentation_resume_decision(
                course_dir,
                {
                    "RS_custom": {
                        "action": "rebuilt",
                        "model_run": False,
                        "artefact": "RS_custom.dcm",
                        "reason": "rebuilt from current contracted RTSTRUCT and source masks",
                    }
                },
                source={
                    "planning_ct_series_instance_uid": str(
                        contract.planning_ct.get("series_instance_uid") or ""
                    ),
                    "artifact": "RS_custom.dcm",
                },
            )
        except Exception as exc:
            logger.warning("Could not record RS_custom rebuild for %s: %s", course_dir, exc)
        return out_path

    except Exception as exc:  # pragma: no cover - defensive
        processor_value = locals().get("processor")
        roi_names = [
            str(config.name)
            for config in getattr(processor_value, "custom_configs", [])
        ]
        if isinstance(exc, CustomStructureRTStructError):
            logger.error("Failed to create custom structures RTSTRUCT: %s", exc)
            raise
        error = CustomStructureRTStructError(course_dir, roi_names, exc)
        logger.error("Failed to create custom structures RTSTRUCT: %s", error)
        raise error from exc
    finally:
        spool.close()


def _create_custom_structures_rtstruct(
    course_dir: Path,
    config_path: Optional[Union[str, Path]] = None,
    rs_manual: Optional[Path] = None,
    rs_auto: Optional[Path] = None,
) -> Optional[Path]:
    """Serialize RS_custom production and reuse a current competing publication."""

    course_dir = Path(course_dir)
    lock_dir = course_dir / "metadata"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".rs_custom.lock"
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        out_path = output_path(course_dir, "RS_custom.dcm")
        existing = course_dir / "RS_custom.dcm"
        if staging() and existing.is_file() and not _is_rs_custom_stale(
                existing, config_path, rs_manual, rs_auto):
            import shutil
            for name in ("RS_custom.dcm", "metadata/rs_custom_meta.json", "metadata/custom_structure_warnings.json"):
                source = course_dir / name
                if source.is_file():
                    destination = output_path(course_dir, name)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
            return out_path
        if not staging() and out_path.is_file() and not _is_rs_custom_stale(
            out_path,
            config_path,
            rs_manual,
            rs_auto,
        ):
            logger.info("Reusing RS_custom published by a competing course stage: %s", out_path)
            return out_path
        from .radiomics_rasterizer import opencv_runtime_provenance
        runtime = opencv_runtime_provenance()
        if int(np.__version__.split(".")[0]) < 2 or runtime.get("opencv_version") != "5.0.0":
            raise RuntimeError(
                "Custom structures must be built in the main NumPy 2 runtime with OpenCV 5.0.0; "
                f"observed NumPy {np.__version__}, OpenCV {runtime.get('opencv_version')}"
            )
        return _create_custom_structures_rtstruct_unlocked(
            course_dir,
            config_path,
            rs_manual,
            rs_auto,
        )



def _custom_binding(course_dir, config_path, rs_manual=None, rs_auto=None):
    from .dvh_generation import binding
    contract = load_course_contract(course_dir)
    sources = {}
    for name, path in (("manual", contract.authoritative_rtstruct_path),
                       ("provided_manual", rs_manual), ("provided_auto", rs_auto),
                       ("planning_ct_nifti", getattr(contract, "planning_ct_nifti", None))):
        if path and Path(path).is_file():
            sources[name] = Path(path)
    if contract.planning_ct_dir:
        ct = Path(contract.planning_ct_dir)
        sources.update(("planning_ct/" + path.relative_to(ct).as_posix(), path)
                       for path in sorted(ct.rglob("*")) if path.is_file() and path.suffix != ".age")
    return binding(course_dir, {}, config_path, custom_only=True, extra_inputs=sorted(sources.items()))
