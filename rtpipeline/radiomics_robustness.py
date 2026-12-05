"""
Radiomics robustness analysis module.

Implements an **RTpipeline-adapted perturbation framework** inspired by
Zwanenburg et al. 2019 (Sci Rep) for feature stability assessment:

- NTCV perturbation chain (Noise + Translation + Contour + Volume)
- Rotation sensitivity analysis (optional, for Zwanenburg N/T/R/V/C parity)
- Mask perturbations (erosion/dilation with volume adaptation)
- Image noise injection (Gaussian noise in HU)
- Rigid translations (±2-4 mm shifts)
- Contour randomization (morphological boundary perturbation)
- ICC (Intraclass Correlation Coefficient) computation
- CoV (Coefficient of Variation) and QCD metrics
- Redundancy pruning (Spearman correlation clustering)
- Determinants-of-instability analysis (mixed-effects regression)
- Multi-axis robustness evaluation (segmentation perturbation, segmentation method, scan-rescan)

Note: The default NTCV chain omits **Rotation (R)** and uses **morphological**
contour perturbation rather than supervoxel-based randomization. These
differences from the original Zwanenburg 2019 N/T/R/V/C framework are
intentional simplifications documented in the package guide. Rotation
sensitivity analysis is available via
`generate_rotation_sensitivity_perturbations()`.

Based on 2023-2025 radiomics stability research:
- Zwanenburg et al. 2019 (Sci Rep): NTCV perturbation chains with ICC >0.75
- Lo Iacono et al. 2024 (SpringerLink): volume adaptation for stability
- Poirot et al. 2022 (Sci Rep): multi-method ICC with Pingouin
- Traverso et al. 2024: cross-extractor reproducibility
- OPC RobustDB 2025 (PMID: 41367878): feature stability atlas with pruning
- Perturbation count must be reported explicitly for the configured Cartesian grid
- Configurable conservative research thresholds: ICC >0.90 and CoV <10%
"""

from __future__ import annotations

import logging
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from multiprocessing import TimeoutError as MPTimeoutError
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk

from .config import PipelineConfig
from .course_contract import (
    AUTO_RTSTRUCT_SOURCE as _AUTO_RTSTRUCT_SOURCE,
    load_course_contract,
)
from .layout import build_course_dirs
from .multiprocessing_utils import configure_multiprocessing_tempdir, get_context
from .radiomics_ct_contract import read_authoritative_ct_publication
from .rt_details import DEFAULT_ROI_FAMILY_NAMES
from .robustness_completion import (
    ROBUSTNESS_NO_TARGET_OUTCOME,
    ROBUSTNESS_SELECTION_GAP_OUTCOME,
    ROBUSTNESS_NO_MATCH_OUTCOMES,
    robustness_failed_evidence_path,
    validate_robustness_failed_evidence,
)

logger = logging.getLogger(__name__)


ROBUSTNESS_MEASUREMENT_TYPE = "segmentation_perturbation"
ROBUSTNESS_SOURCE_IDENTITY_COLUMNS = (
    "patient_id",
    "course_id",
    "series_uid",
    "segmentation_source",
    "mask_identity",
    "roi_original_name",
    "stable_roi_identifier",
)
ROBUSTNESS_PERTURBATION_IDENTITY_COLUMNS = (
    "measurement_type",
    "perturbation_id",
    "perturbed_mask_identity",
)

# Row order of a published course table (measured or failed evidence). Rows
# used to follow task completion, so the bytes and the sha256 bound into the
# sidecar and receipt changed with worker count and timing. They are sorted by
# the string form of these columns, a missing value after every present one;
# rows equal on all of them (none are expected) are ordered by their full
# content. Only the order changes: every row and value is kept.
ROBUSTNESS_TABLE_ROW_ORDER = (
    "segmentation_source",
    "mask_identity",
    "stable_roi_identifier",
    "structure",
    "perturbation_id",
    "extraction_arm",
    "measurement_type",
    "feature_name",
)

# A feature that one perturbation-arm lacks while other perturbations of the
# same ROI and arm measure it. Such a gap is published as an explicit row with
# this status, never as a silently shorter feature set, and only when the CT
# extractor itself declared the reason for that exact perturbation-arm:
#
# - the primary arm fell below minimumROISize/minimumROIDimensions after HU
#   resegmentation, so the producer returned shape features only; every
#   missing non-shape feature of that perturbation-arm is then explained;
# - the extractor returned a non-finite value for a feature with an approved
#   undefined-value contract (radiomics_ct_contract.ALLOWED_UNDEFINED_FEATURE_SUFFIXES)
#   and named it in radiomics_undefined_features_json.
#
# Any other gap, or a gap in a ROI that also has an unexplained one, is left
# as it is and fails validation as "feature columns differ across
# perturbations". The row carries no value, and cohort aggregation reports its
# ROI-arm-feature as not evaluable instead of estimating over fewer conditions.
ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS = "feature_not_evaluable"
ROBUSTNESS_PRIMARY_BELOW_MINIMUM_REASONS = {
    "below_minimum_voxels": "primary_resegmented_below_minimum_voxels",
    "below_minimum_dimensions": "primary_resegmented_below_minimum_dimensions",
}
ROBUSTNESS_UNDEFINED_FEATURE_REASON = "extractor_declared_undefined_feature"
ROBUSTNESS_FEATURE_NOT_EVALUABLE_REASONS = frozenset(
    {*ROBUSTNESS_PRIMARY_BELOW_MINIMUM_REASONS.values(), ROBUSTNESS_UNDEFINED_FEATURE_REASON}
)
ROBUSTNESS_FEATURE_EVALUABILITY_EVIDENCE_COLUMN = "feature_evaluability_evidence"


class RobustnessIdentityError(RuntimeError):
    """An individual robustness result cannot be traced to its source ROI."""


class RobustnessPartialExtractionError(RuntimeError):
    """A failed run preserved partial rows outside the measurement namespace."""

    def __init__(self, message: str, *, run_identifier: str, evidence_path: Path):
        super().__init__(message)
        self.run_identifier = run_identifier
        self.evidence_path = evidence_path


@dataclass(frozen=True)
class RobustnessRoiIdentity:
    """Original ROI identity copied from the authoritative CT publication."""

    patient_id: str
    course_id: str
    series_uid: str
    segmentation_source: str
    mask_identity: str
    roi_original_name: str
    stable_roi_identifier: str

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RobustnessRoiIdentity":
        normalized = {
            column: str(values.get(column) or "").strip()
            for column in ROBUSTNESS_SOURCE_IDENTITY_COLUMNS
        }
        missing = sorted(
            column
            for column, value in normalized.items()
            if not value or value.lower() in {"nan", "none", "<na>"}
        )
        if missing:
            raise ValueError(
                "Original CT ROI identity is incomplete: " + ", ".join(missing)
            )
        return cls(**normalized)

    def as_dict(self) -> Dict[str, str]:
        return {
            column: getattr(self, column)
            for column in ROBUSTNESS_SOURCE_IDENTITY_COLUMNS
        }

    @property
    def key(self) -> Tuple[str, str]:
        return self.segmentation_source, self.roi_original_name


def _perturbed_mask_identity(mask: sitk.Image) -> str:
    """Return a geometry-bound digest for one perturbed binary mask."""
    array = (sitk.GetArrayViewFromImage(mask) != 0).astype(np.uint8, copy=False)
    geometry = {
        "direction": [float(value) for value in mask.GetDirection()],
        "origin": [float(value) for value in mask.GetOrigin()],
        "size": [int(value) for value in mask.GetSize()],
        "spacing": [float(value) for value in mask.GetSpacing()],
    }
    digest = hashlib.sha256()
    digest.update(
        json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    digest.update(b"\0")
    digest.update(memoryview(array))
    return f"sha256:{digest.hexdigest()}"


def _identity_catalog_from_main_frame(
    frame: pd.DataFrame,
    *,
    expected_patient_id: str,
    expected_course_id: str,
    expected_series_uid: str,
) -> Tuple[
    Dict[Tuple[str, str], RobustnessRoiIdentity],
    Dict[Tuple[str, str], Dict[str, str]],
]:
    """Build a unique original-ROI catalog from main CT radiomics output."""
    missing = sorted(set(ROBUSTNESS_SOURCE_IDENTITY_COLUMNS) - set(frame.columns))
    if missing:
        raise RuntimeError(
            "Authoritative CT radiomics publication lacks identity columns: "
            + ", ".join(missing)
        )

    catalog: Dict[Tuple[str, str], RobustnessRoiIdentity] = {}
    issues: Dict[Tuple[str, str], Dict[str, str]] = {}
    grouped = frame.groupby(
        ["segmentation_source", "roi_original_name"],
        sort=False,
        dropna=False,
    )
    for raw_key, group in grouped:
        key = tuple(str(value or "").strip() for value in raw_key)
        try:
            identities = {
                RobustnessRoiIdentity.from_mapping(row)
                for row in group[list(ROBUSTNESS_SOURCE_IDENTITY_COLUMNS)].to_dict(
                    "records"
                )
            }
        except ValueError as exc:
            issues[key] = {
                "reason_code": "main_radiomics_identity_incomplete",
                "reason_detail": str(exc),
            }
            continue
        if len(identities) != 1:
            issues[key] = {
                "reason_code": "main_radiomics_identity_ambiguous",
                "reason_detail": (
                    f"Main CT radiomics has {len(identities)} original identities "
                    f"for {key[0]}/{key[1]}"
                ),
            }
            continue
        identity = next(iter(identities))
        expected = {
            "patient_id": str(expected_patient_id),
            "course_id": str(expected_course_id),
            "series_uid": str(expected_series_uid),
        }
        mismatches = [
            f"{column}={getattr(identity, column)!r} expected {value!r}"
            for column, value in expected.items()
            if getattr(identity, column) != value
        ]
        if mismatches:
            issues[key] = {
                "reason_code": "main_radiomics_identity_course_mismatch",
                "reason_detail": "; ".join(mismatches),
            }
            continue
        catalog[key] = identity
    return catalog, issues


def _load_main_ct_identity_catalog(
    course_dir: Path,
    *,
    expected_series_uid: str,
) -> Tuple[
    Dict[Tuple[str, str], RobustnessRoiIdentity],
    Dict[Tuple[str, str], Dict[str, str]],
]:
    publication_path = course_dir / "radiomics_ct.parquet"
    frame = read_authoritative_ct_publication(publication_path)
    return _identity_catalog_from_main_frame(
        frame,
        expected_patient_id=course_dir.parent.name,
        expected_course_id=course_dir.name,
        expected_series_uid=expected_series_uid,
    )


def _write_robustness_identity_ledger(
    course_dir: Path,
    *,
    selected_count: int,
    rows: List[Dict[str, Any]],
) -> Path:
    """Atomically record resolved and excluded robustness ROI identities."""
    path = course_dir / "metadata" / "radiomics_robustness_identity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "patient_id": course_dir.parent.name,
        "course_id": course_dir.name,
        "identity_source": "radiomics_ct.parquet",
        "selected_roi_count": int(selected_count),
        "identity_resolved_roi_count": sum(
            row.get("identity_status") == "resolved" for row in rows
        ),
        "identity_excluded_roi_count": sum(
            row.get("identity_status") == "excluded" for row in rows
        ),
        "rows": rows,
    }
    fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        from .durable_progress import final_result_writer
        final_result_writer(path, Path(temp_name).read_bytes())
        os.unlink(temp_name)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return path


# ============================================================================
# Robustness source dispositions: terminal, non-technical RTSTRUCT source
# outcomes observed while the robustness pass collected masks.
# ============================================================================

ROBUSTNESS_SOURCE_DISPOSITIONS_FILENAME = "radiomics_robustness_source_dispositions.json"
ROBUSTNESS_SOURCE_DISPOSITIONS_KIND = "robustness_source_dispositions"
ROBUSTNESS_SOURCE_DISPOSITIONS_SCHEMA_VERSION = 1

# Only terminal, non-technical source dispositions may ever be published here.
# A technical read failure fails the course, so a row claiming a measurement
# ("success"/"measured") or an unresolved technical failure ("failed") is a
# corrupt artifact, not a weaker but acceptable record.
ROBUSTNESS_SOURCE_DISPOSITION_STATUSES = frozenset({
    "nonvolumetric_nonmeasurement", "structural_nonmeasurement",
})
ROBUSTNESS_SOURCE_DISPOSITION_ROW_FIELDS = (
    "segmentation_source",
    "source_path",
    "rtstruct_sop_instance_uid",
    "roi_name",
    "roi_number",
    "status",
    "failure_kind",
    "structural_code",
    "reason",
)
# One published row per ROI identity within one RTSTRUCT source.
ROBUSTNESS_SOURCE_DISPOSITION_ROW_IDENTITY = (
    "segmentation_source",
    "source_path",
    "rtstruct_sop_instance_uid",
    "roi_number",
    "roi_name",
)
ROBUSTNESS_SOURCE_BINDING_FIELDS = (
    "segmentation_source",
    "source_path",
    "rtstruct_sop_instance_uid",
    "sha256",
)
ROBUSTNESS_MEASURED_OUTCOME = "measured"
# A source ROI that the run actually selected exists and is non-volumetric.
ROBUSTNESS_SOURCE_ONLY_OUTCOME = "source_only_nonvolumetric"
# GEC-ESTRO cervix brachytherapy names its clinical target volumes by risk
# level before the volume type (HR-CTV, IR-CTV). Selection patterns are
# matched against the whole ROI name, so the CTV* family pattern misses them
# and a course whose only targets carry these names closes as an unmatched
# selection. These are the only spellings in the campaign ROI inventory. They
# are opt-in: adding them changes the recorded robustness configuration, and
# most brachytherapy courses already select other targets.
BRACHYTHERAPY_CTV_PATTERNS: Tuple[str, ...] = ("HR-CTV*", "IR-CTV*")


def with_brachytherapy_ctv_patterns(selection: Any) -> List[str]:
    """Return ``selection`` plus the brachytherapy CTV patterns it lacks."""
    patterns = [str(pattern) for pattern in (selection or [])]
    present = {pattern.upper() for pattern in patterns}
    patterns.extend(p for p in BRACHYTHERAPY_CTV_PATTERNS if p.upper() not in present)
    return patterns


def classify_robustness_roi(
    segmentation_source: str, roi_name: Any, *, has_contours: bool = True,
    volumetric: bool = True, interpreted_types: Any = (), custom_provenance: Any = None,
) -> Dict[str, Any]:
    """One governed decision for selection, inventories and receipt admission.

    Presence describes the stored source, before CT-grid rasterization. A
    publication-ineligible helper cannot become a target through name or type.
    Unmapped names retain the TG-263 token/type fallback.
    """
    import re
    from .radiomics_ct_contract import FEATURE_POLICY_INVENTORY_ONLY, classify_ct_roi

    name = str(roi_name or "")
    decision = classify_ct_roi(segmentation_source, name, custom_provenance=custom_provenance)
    if decision.map_entry_source == "TotalSegmentator:unrecognized_name":
        # Noncanonical exports can still carry governed planning-helper names.
        named = classify_ct_roi("Manual", name)
        if named.map_entry_source != "manual_custom_crosswalk:unlisted_exact_name":
            decision = named
    keep = decision.feature_publication_policy != FEATURE_POLICY_INVENTORY_ONLY
    volume = bool(has_contours and volumetric and keep)
    mapped = decision.map_entry_source not in {"manual_custom_crosswalk:unlisted_exact_name",
                                                "TotalSegmentator:unrecognized_name"}
    deciding_rule = (f"class_map:{decision.map_entry_source}:{decision.roi_class}"
                     if mapped else "token_or_interpreted_type_fallback")
    rules = []
    if volume and mapped:
        if decision.roi_class == "target":
            rules.append(f"class_map:{decision.map_entry_source}:target")
    elif volume:
        for match in re.finditer(r"(?:^|[ ._/-])(?:GTV|CTV|PTV|ITV)(?:[pnm](?=$|[0-9 ._/-]))?", name, re.IGNORECASE | re.ASCII):
            if match.end() == len(name) or not name[match.end()].isalpha():
                rules.append("name_token")
                break
        if isinstance(interpreted_types, str):
            interpreted_types = [interpreted_types]
        types = {str(kind).strip().upper() for kind in (interpreted_types or [])}
        rules.extend(f"RTROIInterpretedType:{kind}" for kind in sorted(types & {"GTV", "CTV", "PTV", "ITV"}))
    return {
        "roi_class": str(decision.roi_class), "in_publication_base": keep,
        "publication_reason": ("published measurement base" if keep else
                               f"ROI class {decision.roi_class} is retained for inventory only "
                               "by main radiomics; robustness measures published measurements only."),
        "volumetric": volume, "detector_rules": rules, "classification_rule": deciding_rule,
    }


def detect_robustness_target(
    roi_name: Any, interpreted_types: Any = (), *, segmentation_source: str = "Manual",
    custom_provenance: Any = None,
) -> Tuple[str, ...]:
    return tuple(classify_robustness_roi(
        segmentation_source, roi_name, interpreted_types=interpreted_types,
        custom_provenance=custom_provenance,
    )["detector_rules"])


def _robustness_classification_rule(
    name: str, *, segmentation_source: str = "Manual", custom_provenance: Any = None,
) -> str:
    return classify_robustness_roi(
        segmentation_source, name, custom_provenance=custom_provenance,
    )["classification_rule"]


def _robustness_target_inventory(binding: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Read only ROI names, numbers and interpreted types from a bound source."""
    import pydicom

    ds = pydicom.dcmread(binding["source_path"], specific_tags=[
        "StructureSetROISequence", "RTROIObservationsSequence", "ROIContourSequence",
    ])
    types: Dict[str, set] = {}
    for observation in getattr(ds, "RTROIObservationsSequence", []):
        number = str(getattr(observation, "ReferencedROINumber", ""))
        kind = str(getattr(observation, "RTROIInterpretedType", "")).strip().upper()
        if kind:
            types.setdefault(number, set()).add(kind)
    contours = {}
    for item in getattr(ds, "ROIContourSequence", []):
        contours.setdefault(str(getattr(item, "ReferencedROINumber", "")), []).extend(
            getattr(item, "ContourSequence", [])
        )
    rows = []
    for roi in getattr(ds, "StructureSetROISequence", []):
        name = str(getattr(roi, "ROIName", ""))
        number = str(getattr(roi, "ROINumber", ""))
        interpreted = sorted(types.get(number, set()))
        items = contours.get(number, [])
        has_contours = any(bool(getattr(item, "ContourData", [])) for item in items)
        volumetric = has_contours and any(
            str(getattr(item, "ContourGeometricType", "")).upper() in {"CLOSED_PLANAR", "CLOSEDPLANAR_XOR"}
            and len(getattr(item, "ContourData", [])) >= 9 for item in items
        )
        if binding.get("roi_names") is not None and name not in binding["roi_names"]:
            continue
        classification = classify_robustness_roi(
            binding["segmentation_source"], name, has_contours=has_contours, volumetric=volumetric,
            interpreted_types=interpreted, custom_provenance=binding.get("custom_provenance"),
        )
        rows.append({
            "has_contours": has_contours, "volumetric": classification["volumetric"],
            "classification_rule": classification["classification_rule"],
            "segmentation_source": binding["segmentation_source"],
            "source_path": binding["source_path"],
            "roi_number": number, "roi_name": name,
            "interpreted_types": interpreted,
            "detector_rules": classification["detector_rules"],
        })
    return sorted(rows, key=lambda row: (row["roi_number"], row["roi_name"]))


def _robustness_voxel_target_inventory(
    bindings: List[Dict[str, Any]], *, selection=None, target_selection="patterns", exclude_structures=(),
    configuration=None, planning_image=None,
) -> List[Dict[str, Any]]:
    """Name-only evidence for evaluated NIfTI sources, bound to their bytes."""
    if configuration is not None:
        cfg = configuration.get("robustness", {})
        selection = cfg.get("perturbation", {}).get("apply_to_structures", [])
        target_selection = cfg.get("target_selection", "patterns")
        exclude_structures = cfg.get("perturbation", {}).get("exclude_structures", [])
    rows = []
    for binding in bindings:
        path = Path(binding["source_path"])
        name = _voxel_roi_name(binding)
        # Re-read the bound bytes: a zero mask is inventory, never a target.
        unreadable = False
        try:
            if "Segmentation_Original" in path.parts:
                from .original_segmentation import require_current_original_mask
                require_current_original_mask(path)
            image = sitk.ReadImage(str(path))
            if not binding.get("inventory_only") and planning_image is not None:
                has_voxels = bool(_nifti_mask_in_reference_order(image, planning_image).any())
            else:
                has_voxels = bool(sitk.GetArrayFromImage(image).any())
        except Exception as exc:
            candidate = classify_robustness_roi(binding["segmentation_source"], name,
                                                custom_provenance=binding.get("custom_provenance"))
            if (not binding.get("inventory_only") or selection is None or candidate["detector_rules"]
                    or (candidate["in_publication_base"] and robustness_selection_matches(
                        name, selection, target_selection=target_selection, exclude_structures=exclude_structures,
                        segmentation_source=binding["segmentation_source"], custom_provenance=binding.get("custom_provenance")))):
                raise RuntimeError(f"Unreadable robustness NIfTI source {path}: {exc}") from exc
            has_voxels = None
            unreadable = True
        classification = classify_robustness_roi(
            binding["segmentation_source"], name, has_contours=has_voxels, volumetric=has_voxels,
            custom_provenance=binding.get("custom_provenance"),
        )
        rows.append({
            "has_contours": has_voxels, "volumetric": classification["volumetric"],
            "classification_rule": classification["classification_rule"],
            "segmentation_source": binding["segmentation_source"],
            "source_path": str(path), "roi_number": "", "roi_name": name,
            "interpreted_types": [], "detector_rules": classification["detector_rules"],
            **({"read_status": "unreadable"} if unreadable else {}),
        })
    return rows


def _scope_custom_robustness_binding(binding, preceding_inventory, independent_names=()):
    """Only a contoured standard-source declaration establishes copied support."""
    if binding["segmentation_source"] != "Custom":
        return dict(binding)
    declared = _robustness_target_inventory({k: v for k, v in binding.items() if k != "roi_names"})
    copied = {roi["roi_name"] for roi in preceding_inventory
              if roi["segmentation_source"] != "Custom"
              and not roi["segmentation_source"].startswith("CustomModel:")
              and roi["has_contours"]}
    names = set(independent_names) | set(binding.get("custom_provenance", {}))
    names.update(roi["roi_name"] for roi in declared if roi["roi_name"] not in copied)
    return {**binding, "roi_names": sorted(names)}


def _robustness_bound_inventory(bindings, voxel_bindings=(), *, independent_custom_names=(), configuration=None, planning_image=None):
    inventory = []
    for binding in bindings:
        scoped = (binding if "roi_names" in binding else
                  _scope_custom_robustness_binding(binding, inventory, independent_custom_names))
        inventory.extend(_robustness_target_inventory(scoped))
    identities = {(roi["segmentation_source"], roi["roi_name"]) for roi in inventory}
    config = (configuration or {}).get("robustness", {})
    perturbation = config.get("perturbation", {})
    for roi in _robustness_voxel_target_inventory(
        voxel_bindings, selection=perturbation.get("apply_to_structures", []),
        target_selection=config.get("target_selection", "patterns"),
        exclude_structures=perturbation.get("exclude_structures", []), planning_image=planning_image,
    ):
        key = (roi["segmentation_source"], roi["roi_name"])
        if key not in identities:
            inventory.append(roi)
            identities.add(key)
    return inventory


def _validate_target_selection(mode: Any) -> str:
    if mode not in ("patterns", "targets"):
        raise ValueError("robustness.target_selection must be 'patterns' or 'targets'")
    return mode


def _validate_exclude_structures(patterns: Any) -> List[str]:
    if not isinstance(patterns, list) or any(
        not isinstance(pattern, str) or not pattern.strip() for pattern in patterns
    ):
        raise ValueError("robustness.segmentation_perturbation.exclude_structures must be a list of non-empty strings")
    return patterns


def _robustness_exclusion_matches(roi_name: Any, patterns: Any = ()) -> bool:
    """Case-insensitive whole-name fnmatch, without changing source names."""
    from fnmatch import fnmatch

    return any(fnmatch(str(roi_name).upper(), pattern.upper()) for pattern in patterns)


def _excluded_robustness_inventory(inventory: List[Dict[str, Any]], patterns: Any) -> List[Dict[str, Any]]:
    return [roi for roi in inventory if _robustness_exclusion_matches(roi["roi_name"], patterns)]


def robustness_selection_matches(
    roi_name: Any, selection: Any, *, target_selection: str = "patterns", interpreted_types: Any = (),
    exclude_structures: Any = (), segmentation_source: str = "Manual", custom_provenance: Any = None,
) -> bool:
    """Select by patterns and optional target detection, then apply exclusions."""
    from fnmatch import fnmatch

    _validate_target_selection(target_selection)
    name = str(roi_name).upper()
    selected = (any(fnmatch(name, str(pattern).upper()) for pattern in (selection or []))
                or (target_selection == "targets" and bool(detect_robustness_target(roi_name, interpreted_types, segmentation_source=segmentation_source, custom_provenance=custom_provenance))))
    return selected and not _robustness_exclusion_matches(roi_name, exclude_structures)


# The extraction run was refused or failed (exception inside
# robustness_for_course) after the previous sidecar was invalidated. This is
# a terminal run outcome, not a measurement: it certifies that the run
# attempted and failed, so the course can be closed with evidence instead of
# stopping the workflow. It must never masquerade as measured.
ROBUSTNESS_FAILED_OUTCOME = "failed_extraction"
# The course contract declares no planning CT, so upstream CT radiomics closed
# as not applicable and there is nothing to perturb. This is a governed
# terminal outcome, neither a measurement nor a failure. It binds no source and
# no row, and is admitted only while the upstream not-applicable radiomics
# completion still revalidates (added 2026-09-25).
ROBUSTNESS_NOT_APPLICABLE_OUTCOME = "not_applicable_no_planning_ct"
ROBUSTNESS_NONMEASURED_OUTCOMES = frozenset(
    {
        ROBUSTNESS_SOURCE_ONLY_OUTCOME,
        *ROBUSTNESS_NO_MATCH_OUTCOMES,
        ROBUSTNESS_FAILED_OUTCOME,
        ROBUSTNESS_NOT_APPLICABLE_OUTCOME,
    }
)
ROBUSTNESS_SOURCE_DISPOSITION_OUTCOMES = (
    frozenset({ROBUSTNESS_MEASURED_OUTCOME}) | ROBUSTNESS_NONMEASURED_OUTCOMES
)

# Modules whose bytes decide which source ROIs become dispositions rather than
# measurements, plus the modules that directly execute the measurement of
# every admitted robustness row. Paths are relative to the package directory.
#
# This identity is the only code binding re-checked on every admission of a
# robustness artifact (course reuse, aggregation input, manifest cohort
# admission), so it must cover each module that computes or selects a measured
# value on the robustness path, not only the disposition deciders:
#
# - radiomics_parallel.py: the isolated per-condition extractor that produces
#   the perturbation rows in the default parallel mode.
# - radiomics_ct_contract.py: CT ROI arm classification and per-arm extraction,
#   executed in both the parallel and the sequential mode.
# - robustness_mcc.py: the MCC computation installed into PyRadiomics inside
#   the extraction worker.
# - radiomics_conda.py: the helper-environment batch extraction used by the
#   sequential path when PyRadiomics is not importable natively.
#
# Deliberately excluded: robustness_watchdog.py (progress instrumentation and
# supervision; it returns extractor results unchanged and its technical-row
# typing only describes runs that never publish a sidecar) and
# radiomics_resource_guard.py (admission/failure classification that produces
# no admitted value). This list binds on-disk content only; it does not prove
# which bytes the interpreter executed.
ROBUSTNESS_DISPOSITION_CODE_SOURCES = (
    "config.py",
    "custom_structures_rtstruct.py",
    "radiomics_robustness.py",
    "radiomics_robustness_outcomes.py",
    "radiomics.py",
    "radiomics_rasterizer.py",
    "rtstruct_geometry.py",
    "nonuniform_ct_conversion.py",
    "radiomics_parallel.py",
    "radiomics_ct_contract.py",
    "robustness_mcc.py",
    "radiomics_conda.py",
    "original_segmentation.py",
    "extraction_progress.py",
    "durable_progress.py",
    "acquisition_scale.py",
    "ibsi_preprocessing.py",
    "radiomics_params.yaml",
    "roi_class_map_v1.yaml",
)


def _current_robustness_code_identity() -> Dict[str, Any]:
    """Content identity of the deciding modules *as they are on disk now*.

    A Git revision alone cannot certify a dirty worktree, so the binding is the
    actual file content. Nothing is memoized: a value cached on first use cannot
    notice a module that changed afterwards, and would let a stale artifact keep
    passing in an interpreter that has since seen the code change.
    """
    package_root = Path(__file__).resolve().parent
    sources = []
    for relative in sorted(set(ROBUSTNESS_DISPOSITION_CODE_SOURCES)):
        source = package_root / relative
        if not source.is_file():
            raise RuntimeError(
                f"robustness disposition code source is absent: {source}"
            )
        sources.append({"path": relative, "sha256": _file_sha256(source)})
    return {
        "pipeline_version": str(_pipeline_version()),
        "sources": sources,
        "sources_sha256": _content_sha256(sources),
    }


def _robustness_nifti_sources(course_dir: Path, *, voxel_only_models: bool = False):
    """Mirror main's flat-before-nested fallback and model source precedence."""
    sources = []
    if not voxel_only_models:
        seg_dir = course_dir / "Segmentation_TotalSegmentator"
        files = sorted(seg_dir.glob("*.nii.gz")) or sorted(seg_dir.glob("*/*.nii.gz"))
        sources.extend(("AutoRTS_total", path) for path in files if "_cropped" not in path.name)
    sources.extend((f"CustomModel:{path.parent.name}", path)
                   for path in sorted((course_dir / "Segmentation_CustomModels").glob("*/*.nii.gz"))
                   if not voxel_only_models or not (path.parent / "rtstruct.dcm").exists())
    return sources


def _current_dicom_robustness_sources(course_dir: Path, contract):
    """Re-enumerate evaluated sources; a receipt never defines this set."""
    from .radiomics import _standard_rtstruct_sources
    from .custom_models import list_custom_model_outputs

    sources = [(source, path) for source, path, _ in _standard_rtstruct_sources(contract, course_dir)]
    custom = course_dir / "RS_custom.dcm"
    if custom.exists():
        sources.append(("Custom", custom))
    sources.extend((f"CustomModel:{name}", directory / "rtstruct.dcm")
                   for name, directory in list_custom_model_outputs(course_dir))
    return sources


def _is_robustness_rs_custom_stale(rs_custom_path, config_path, rs_manual, rs_auto):
    """Apply shared currency checks and any recorded configuration-content binding.

    Metadata without a configuration digest retains the shared check's result.
    The additional binding governs robustness reuse only.
    """
    from .custom_structures_rtstruct import _is_rs_custom_stale

    if _is_rs_custom_stale(rs_custom_path, config_path, rs_manual, rs_auto):
        return True
    metadata = Path(rs_custom_path).parent / "metadata/rs_custom_meta.json"
    if not metadata.is_file():
        return False
    try:
        recorded = json.loads(metadata.read_text())
        if "custom_config_sha256" not in recorded:
            return False
        if isinstance(recorded.get("binding"), dict):
            # The shared current-generation check above already compared the
            # exact scientific configuration, excluding only worker budgets.
            return False
        active_digest = _file_sha256(Path(config_path)) if config_path else ""
        return recorded["custom_config_sha256"] != active_digest
    except (OSError, ValueError, TypeError):
        return True


def _evaluated_robustness_sources(
    course_dir, *, configuration, custom_structures_config=None, contract=None,
    evaluated_voxels=False, planning_image=None, independent_custom_names=None, best_effort=False,
    payload=None, require_custom=False, custom_error=ValueError,
):
    """Enumerate the producer's evaluated sources, scope and byte provenance.

    DICOM measurements inventory only voxel-only models. NIfTI CT and mask
    fallback evaluate all voxel sources on the planning grid. Failure records
    retain readable sources and digest-bound errors without repeating a crash.
    """
    course_dir = Path(course_dir)
    if payload is not None:
        evaluated_voxels = any(not b.get("inventory_only") for b in payload.get("voxel_source_bindings", []))
        if custom_structures_config is None:
            custom_structures_config = next((Path(b["custom_structures_config"]["path"])
                for b in payload.get("source_bindings", []) if b.get("custom_structures_config")), None)
    if evaluated_voxels and planning_image is None and not best_effort:
        planning_image = _planning_robustness_image(course_dir)
    bindings, voxels, inventory, errors = [], [], [], []

    def failed(source, path, exc):
        if not best_effort:
            raise exc
        entry = {"segmentation_source": source, "source_path": str(path),
                 "error_type": type(exc).__name__, "reason": str(exc)[:500]}
        try:
            entry["sha256"] = _file_sha256(Path(path))
        except OSError:
            pass
        errors.append(entry)

    if contract is None:
        try:
            contract = load_course_contract(course_dir)
        except Exception as exc:
            failed("course_contract", course_dir / "metadata/case_metadata.json", exc)
    try:
        sources = _current_dicom_robustness_sources(course_dir, contract) if contract is not None else []
    except Exception as exc:
        failed("source_resolver", course_dir, exc)
        sources = []
    if best_effort:
        # Contract failure must not hide other readable files in the failure record.
        sources = list(dict.fromkeys([*sources, *((label, course_dir / name)
            for label, name in (("Manual", "RS.dcm"), ("AutoRTS_total", "RS_auto.dcm"), ("Custom", "RS_custom.dcm"))
            if (course_dir / name).is_file()),
            *((f"CustomModel:{path.parent.name}", path)
              for path in sorted((course_dir / "Segmentation_CustomModels").glob("*/rtstruct.dcm")))]))
    catalog = None
    if independent_custom_names is None and not best_effort and any(label == "Custom" for label, _ in sources):
        catalog, _ = _load_main_ct_identity_catalog(
            course_dir, expected_series_uid=str(contract.planning_ct["series_instance_uid"]),
        )
        independent_custom_names = [name for label, name in catalog if label == "Custom"]
    independent_custom_names = independent_custom_names or ()
    active = Path(custom_structures_config) if custom_structures_config else None
    if active and not (course_dir / "RS_custom.dcm").is_file() and not best_effort:
        raise custom_error("RS_custom is missing under the active custom-structure configuration")
    rs_custom = course_dir / "RS_custom.dcm"
    if not best_effort and (active or require_custom or rs_custom.exists()):
        if _is_robustness_rs_custom_stale(
            rs_custom, active, contract.authoritative_rtstruct_path, course_dir / "RS_auto.dcm",
        ):
            raise custom_error("RS_custom is stale under the active custom-structure configuration")
    for source, path in sources:
        if not Path(path).is_file():
            continue
        try:
            binding = _rtstruct_source_binding(source, path)
            if source == "Custom" and active:
                try:
                    from .radiomics_ct_contract import load_custom_structure_provenance
                    meta = json.loads((course_dir / "metadata/rs_custom_meta.json").read_text())
                    if "custom_config_sha256" not in meta:
                        raise ValueError("active custom-structure configuration is unbound in RS_custom metadata")
                    configured = {"path": str(active.resolve()),
                                  "sha256": _custom_configuration_digest(active)}
                    # Preserve the historical bytes when the scientific digest
                    # already is the whole-file digest. Label the digest only
                    # when operational worker lines actually were excluded.
                    if configured['sha256'] != _file_sha256(active):
                        configured['digest_kind'] = 'custom-scientific-bytes-v1'
                    binding.update(custom_provenance=load_custom_structure_provenance(active),
                                   custom_structures_config=configured)
                except Exception as exc:
                    failed(source, path, exc)
            binding = _scope_custom_robustness_binding(binding, inventory, independent_custom_names)
            source_inventory = _robustness_target_inventory(binding)
            bindings.append(binding)
            inventory.extend(source_inventory)
        except Exception as exc:
            failed(source, path, exc)
    for source, path in _robustness_nifti_sources(course_dir, voxel_only_models=not evaluated_voxels):
        try:
            binding = {"segmentation_source": source, "source_path": str(path), "sha256": _file_sha256(path)}
            if not evaluated_voxels:
                binding["inventory_only"] = True
            # Failure records bind readable bytes even if the image cannot load.
            if not best_effort:
                _robustness_voxel_target_inventory([binding], configuration=configuration, planning_image=planning_image)
            voxels.append(binding)
        except Exception as exc:
            failed(source, path, exc)
    if evaluated_voxels and not best_effort and contract.planning_ct_dir is None:
        # The physical export is evaluated only for a selected, published
        # RTSTRUCT ROI without a voxel counterpart. Validate relocated sources
        # through the export contract, and ignore stale sibling exports.
        from .original_segmentation import require_current_original_mask
        if catalog is None:
            catalog, _ = _load_main_ct_identity_catalog(
                course_dir, expected_series_uid=str(contract.planning_ct["series_instance_uid"]),
            )
        config = configuration.get("robustness", {})
        perturbation = config.get("perturbation", {})
        existing = {(b["segmentation_source"], _voxel_roi_name(b)) for b in voxels}
        for roi in inventory:
            key = (roi["segmentation_source"], roi["roi_name"])
            if (key not in catalog or key in existing or not roi["volumetric"]
                    or not robustness_selection_matches(
                        roi["roi_name"], perturbation.get("apply_to_structures", []),
                        segmentation_source=roi["segmentation_source"],
                        target_selection=config.get("target_selection", "patterns"),
                        interpreted_types=roi["interpreted_types"],
                        exclude_structures=perturbation.get("exclude_structures", []))):
                continue
            candidates = []
            for metadata in sorted((course_dir / "Segmentation_Original").glob("*/metadata.json")):
                try:
                    manifest = json.loads(metadata.read_text())
                    contract_path = course_dir / "metadata/case_metadata.json"
                    source_rs = (course_dir / json.loads(contract_path.read_text())["course_contract"]["authoritative_rtstruct"]["path"]
                                 if contract_path.exists() else Path(manifest["source_rtstruct"]))
                    if source_rs.resolve() != Path(roi["source_path"]).resolve():
                        continue
                    for entry in manifest.get("structures", []):
                        numbered = entry.get("roi_number") is not None
                        matches = (str(entry["roi_number"]) == str(roi["roi_number"]) if numbered
                                   else entry.get("roi_name") == roi["roi_name"])
                        if matches:
                            if entry.get("roi_name") != roi["roi_name"]:
                                raise ValueError("ROI_NAME_NUMBER_MISMATCH: original export")
                            path = metadata.parent.parent / entry["mask"]
                            require_current_original_mask(path)
                            candidates.append(path)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    continue
            if len(candidates) == 1:
                path = candidates[0]
                voxels.append({"segmentation_source": roi["segmentation_source"], "roi_name": roi["roi_name"],
                               "source_path": str(path), "sha256": _file_sha256(path)})
    return {"source_bindings": bindings, "voxel_source_bindings": voxels,
            "source_errors": errors, "planning_image": planning_image}


def _voxel_roi_name(binding):
    name = binding.get("roi_name") or Path(binding["source_path"]).name.removesuffix(".nii.gz")
    return name.removeprefix("total--") if binding["segmentation_source"] == "AutoRTS_total" else name


def _planning_robustness_image(course_dir):
    from .nonuniform_ct_conversion import planning_ct_equalization
    from .radiomics import _load_contracted_series_image, _load_equalized_ct, _load_series_image

    contract = load_course_contract(Path(course_dir))
    if contract.planning_ct_dir is not None:
        series_uid = str(contract.planning_ct.get("series_instance_uid") or "").strip() or None
        equalized_nifti, _ = planning_ct_equalization(contract)
        if equalized_nifti:
            return _load_equalized_ct(equalized_nifti, contract.planning_ct_dir, series_uid)
        return _load_contracted_series_image(_load_series_image, contract.planning_ct_dir, series_uid)
    return sitk.ReadImage(str(contract.planning_ct_nifti))


def _compatible_main_measured_code(
    payload: Mapping[str, Any], current: Mapping[str, Any], *, course_dir: Optional[Path] = None,
    custom_structures_config: Optional[Path] = None,
) -> bool:
    """Check whether a historical producer meets the code compatibility certificate.

    This preserves original code attribution. Admission separately requires
    current measurement input bindings.
    """
    from .nonuniform_ct_conversion import planning_ct_equalization

    try:
        certificate = json.loads((Path(__file__).parent / "robustness_main_compatibility.json").read_text())
    except (OSError, ValueError):
        return False
    config = payload.get("effective_configuration", {}).get("robustness", {})
    eligible = (
        payload.get("measurement_outcome") == ROBUSTNESS_MEASURED_OUTCOME
        and config.get("target_selection", "patterns") == "patterns"
        and not config.get("perturbation", {}).get("exclude_structures")
        and payload.get("code_identity", {}).get("sources_sha256") == certificate.get("main_sources_sha256")
        and current.get("sources_sha256") == certificate.get("compatible_sources_sha256")
        and "dicom_ct_rtstruct" in certificate.get("course_classes", [])
    )
    if not eligible or course_dir is None:
        return False
    try:
        contract = load_course_contract(course_dir)
        # Main did not bind RTSTRUCT sources on NIfTI CT, or voxel sources on
        # fallback courses. Neither class can inherit this exception.
        if contract.planning_ct_dir is None:
            return False
        _, conversion = planning_ct_equalization(contract)
        if conversion is not None:
            return False
        ct_dir = Path(contract.planning_ct_dir)
        if (not str(contract.planning_ct.get("series_instance_uid") or "").strip()
                or not ct_dir.is_dir() or not any(path.is_file() for path in ct_dir.iterdir())):
            return False
        output = payload["measured_output"]
        table = course_dir / output["path"]
        if table.name != payload["output_path"] or _file_sha256(table) != output["sha256"]:
            return False
        frame = pd.read_parquet(table, columns=["rasterizer_backend", "segmentation_source", "roi_original_name"])
        if frame.empty or not frame.rasterizer_backend.eq("rt-utils/cv2.fillPoly").all():
            return False
        enumeration = _evaluated_robustness_sources(
            course_dir, contract=contract, configuration=payload["effective_configuration"],
            custom_structures_config=custom_structures_config,
        )
        bindings = enumeration["source_bindings"]
        voxel_bindings = enumeration["voxel_source_bindings"]

        def identities(entries):
            return sorted((entry["segmentation_source"], entry["source_path"], entry["sha256"])
                          for entry in entries)

        if identities(bindings) != identities(payload["source_bindings"]):
            return False
        if ("voxel_source_bindings" in payload
                and identities(voxel_bindings) != identities(payload["voxel_source_bindings"])):
            return False
        # A newly discovered source, including malformed DICOM, needs a new
        # producer run. Parse only after equality with the recorded bytes.
        catalog, _ = _load_main_ct_identity_catalog(
            course_dir, expected_series_uid=str(contract.planning_ct["series_instance_uid"]),
        )
        inventory = []
        for binding in bindings:
            # Historical name-keyed measurements are equivalent only when
            # every source declaration has an unambiguous identity.
            import pydicom
            from .rtstruct_geometry import ambiguous_roi_names, rtstruct_roi_entries
            dataset = pydicom.dcmread(binding["source_path"], stop_before_pixels=True)
            rtstruct_roi_entries(dataset)
            if ambiguous_roi_names(dataset):
                return False
            if binding["segmentation_source"] == "Custom":
                from .radiomics_ct_contract import load_custom_structure_provenance

                recorded = next(b for b in payload["source_bindings"] if b["segmentation_source"] == "Custom")
                configured = recorded.get("custom_structures_config")
                custom_cfg = Path(custom_structures_config) if custom_structures_config else (
                    Path(configured["path"]) if isinstance(configured, dict) else None)
                if isinstance(configured, dict) and (
                    _custom_configuration_digest(Path(configured["path"]), configured) != configured["sha256"]
                    or (custom_cfg and _custom_configuration_digest(custom_cfg, configured) != configured["sha256"])
                ):
                    return False
                provenance = load_custom_structure_provenance(custom_cfg)
                if configured and provenance != recorded.get("custom_provenance"):
                    return False
                binding["custom_provenance"] = provenance
                # Main's unconfigured classification is safe to reuse only
                # where the active classifier agrees with main's publication.
                for roi in _robustness_target_inventory(binding):
                    classification = classify_robustness_roi(
                        "Custom", roi["roi_name"], custom_provenance=provenance,
                        has_contours=roi["has_contours"], volumetric=roi["volumetric"],
                    )
                    publishable = classification["in_publication_base"] and classification["volumetric"]
                    published = ("Custom", roi["roi_name"]) in catalog
                    if publishable != published:
                        return False
                    if not publishable and ((frame.segmentation_source == "Custom")
                                            & (frame.roi_original_name == roi["roi_name"])).any():
                        return False
                scoped = _scope_custom_robustness_binding(
                    binding, inventory, (name for label, name in catalog if label == "Custom"),
                )
                if any(row.get("segmentation_source") == "Custom"
                       and row.get("roi_name") not in scoped["roi_names"] for row in payload.get("rows", [])):
                    return False
                binding = scoped
            inventory.extend(_robustness_target_inventory(binding))
        voxel_inventory = _robustness_voxel_target_inventory(voxel_bindings, configuration=payload["effective_configuration"])
        requested = config.get("perturbation", {}).get("apply_to_structures", [])
        # Main omitted voxel-only model inventories. Admit this omission only
        # when no file could supply a selected measurement or a detected target.
        if "voxel_source_bindings" not in payload and any(
            roi["volumetric"] and (roi["detector_rules"] or robustness_selection_matches(
                roi["roi_name"], requested, segmentation_source=roi["segmentation_source"],
            )) for roi in voxel_inventory
        ):
            return False
        inventory.extend(voxel_inventory)
        return not any(roi["detector_rules"] and not robustness_selection_matches(
            roi["roi_name"], requested, interpreted_types=roi["interpreted_types"],
            segmentation_source=roi["segmentation_source"],
        ) for roi in inventory)
    except Exception:
        # An unsupported or changed course is stale work, not a failed run.
        return False


def _capture_robustness_code_identity() -> Dict[str, Any]:
    """Capture the deciding modules once, before a run processes anything.

    The captured value is this run's own record. It is re-verified against the
    current on-disk content before anything is published, so a module edited
    while the run was working can never be cited as the code that decided it.

    Assurance and its limit. This binds the *on-disk* content of the deciding
    modules from before processing to publication, and rechecks it on load. It
    does not prove which bytes the interpreter executed: modules already
    imported, reloaded or shadowed can differ from the files on disk. Exact
    executed-code proof needs a frozen execution environment, which is outside
    this module.
    """
    return _current_robustness_code_identity()


def _verify_robustness_code_identity(
    captured: Mapping[str, Any], *, context: str
) -> Dict[str, Any]:
    """Fail closed when the deciding code changed since it was captured."""
    current = _current_robustness_code_identity()
    recorded_digest = str(captured.get("sources_sha256") or "")
    if recorded_digest != current["sources_sha256"]:
        raise RuntimeError(
            f"{context}: the deciding code changed on disk during this run "
            f"(captured {recorded_digest!r}, current "
            f"{current['sources_sha256']!r}); nothing this run produced can "
            "cite code that was not on disk while it ran"
        )
    return current


def _pipeline_version() -> str:
    from . import __version__

    return __version__


def _file_sha256(path: Path) -> str:
    from .stage_completion import file_sha256

    return file_sha256(Path(path))


def _custom_configuration_digest(path, record=None):
    from .config_dependencies import scientific_custom_config_sha256
    scientific = scientific_custom_config_sha256(path)
    if (record is None or record.get("digest_kind") == "custom-scientific-bytes-v1"
            or record.get('sha256') == scientific):
        # An originally worker-free file needs no new serialized field to
        # remain valid after adding only an operational worker budget.
        return scientific
    return _file_sha256(Path(path))


def _content_sha256(value: Any) -> str:
    from .stage_completion import content_sha256

    return content_sha256(value)


def _bind_configuration_values(value: Any) -> Any:
    """Bind a configuration value to whatever actually governs a disposition.

    ``RobustnessConfig`` declares no path-valued setting today (its fields are
    flags, counts, magnitudes, names and thresholds), but this snapshot also
    accepts foreign configuration objects. For those, a file path is not the
    setting: two runs can name the same file and be governed by different bytes.
    A path is therefore recorded together with the content digest of the file it
    currently names, and an absent or non-file path is recorded as such rather
    than passing as content. Any other non-JSON value keeps its qualified type
    so that two different objects cannot collapse into one string.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _bind_configuration_values(item)
            for key, item in value.items()
        }
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_bind_configuration_values(item) for item in value), key=repr
        )
    if isinstance(value, (list, tuple)):
        return [_bind_configuration_values(item) for item in value]
    if isinstance(value, os.PathLike):
        path = Path(value)
        if path.is_file():
            return {
                "__path__": str(path),
                "content_state": "file",
                "sha256": _file_sha256(path),
            }
        return {
            "__path__": str(path),
            "content_state": "directory" if path.is_dir() else "absent",
            "sha256": None,
        }
    return {
        "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value),
    }


def effective_robustness_configuration(
    rob_config: "RobustnessConfig",
    *,
    output_name: str,
) -> Dict[str, Any]:
    """Normalized snapshot of the configuration that governs one robustness run.

    The measured table and the disposition sidecar are only comparable across
    runs when the perturbation grid, thresholds and output identity are the
    same, so the snapshot is bound into the artifact and rechecked on load.
    """
    if is_dataclass(rob_config) and not isinstance(rob_config, type):
        declared = asdict(rob_config)
    else:
        declared = {
            key: value
            for key, value in vars(rob_config).items()
            if not key.startswith("_")
        }
    payload = {
        "measurement_type": ROBUSTNESS_MEASUREMENT_TYPE,
        "output_name": str(output_name),
        "robustness": _bind_configuration_values(declared),
    }
    payload["robustness"]["target_selection"] = _validate_target_selection(
        getattr(rob_config, "target_selection", "patterns")
    )
    if payload["robustness"]["target_selection"] == "patterns":
        payload["robustness"].pop("target_selection")
    declared_perturbation = declared.get("perturbation")
    if isinstance(declared_perturbation, Mapping):
        exclusions = _validate_exclude_structures(declared_perturbation.get("exclude_structures", []))
        if not exclusions:
            # Empty and absent retain the exact configuration bytes of S11b.
            payload["robustness"]["perturbation"].pop("exclude_structures", None)
        if not bool(declared_perturbation.get("course_specific_seeds", False)):
            # Default False and absent retain the exact configuration bytes of Main/S11b.
            payload["robustness"].get("perturbation", {}).pop("course_specific_seeds", None)
    # Normalize through JSON so the digest is stable for equal configurations
    # expressed with different (but equivalent) container types. No ``default``
    # coercion: a value that only survives as ``str(value)`` would let two
    # different settings share one fingerprint.
    return json.loads(json.dumps(payload, sort_keys=True))


def _robustness_configured_parameter_hash(extraction_hash: str, mode: str, exclude_structures: Any = ()) -> str:
    """Bind extraction settings, selection mode and non-empty exclusions."""
    if _validate_target_selection(mode) == "patterns" and not exclude_structures:
        return str(extraction_hash)
    payload = {
        "extraction_configured_parameter_hash": str(extraction_hash),
        "target_selection": _validate_target_selection(mode),
    }
    if exclude_structures:
        payload["exclude_structures"] = list(exclude_structures)
    return _content_sha256(payload)


def _selection_bound_parameter_hashes(values: pd.Series, mode: str, exclude_structures: Any = ()) -> pd.Series:
    text = values.astype("string").fillna("")
    hashes = {value: _robustness_configured_parameter_hash(value, mode, exclude_structures) for value in text.unique()}
    return text.map(hashes)


def _rtstruct_source_binding(segmentation_source: str, rtstruct_path: Path) -> Dict[str, str]:
    """Capture RTSTRUCT identity and content *before* its masks are read."""
    from .rtstruct_identity import require_rtstruct_identity

    path = Path(rtstruct_path)
    return {
        "segmentation_source": str(segmentation_source),
        "source_path": str(path),
        "rtstruct_sop_instance_uid": str(require_rtstruct_identity(path)),
        "sha256": _file_sha256(path),
    }


def _verify_rtstruct_source_bindings(
    bindings: List[Dict[str, str]],
    *,
    error: type[Exception],
    context: str,
) -> None:
    """Fail closed when a captured RTSTRUCT source no longer has its bytes."""
    for binding in bindings:
        path = Path(str(binding.get("source_path") or ""))
        if not path.is_file():
            raise error(
                f"{context}: RTSTRUCT source {path} recorded for "
                f"{binding.get('segmentation_source')!r} is no longer readable"
            )
        current = _file_sha256(path)
        if current != str(binding.get("sha256") or ""):
            raise error(
                f"{context}: RTSTRUCT source {path} content changed "
                f"(recorded sha256 {binding.get('sha256')!r}, current {current!r}); "
                "an unchanged SOPInstanceUID does not certify unchanged content"
            )


def _present(value: Any) -> bool:
    """A required identity field is present when it carries readable text."""
    return value is not None and bool(str(value).strip())


def _validate_source_disposition_rows(
    rows: Any,
    *,
    bindings: List[Dict[str, str]],
    error: type[Exception],
) -> List[Dict[str, Any]]:
    """Validate row type, required identity, status and uniqueness."""
    if not isinstance(rows, list):
        raise error("robustness source disposition rows must be a list")
    bound_sources = {
        (
            str(binding.get("segmentation_source")),
            str(binding.get("source_path")),
            str(binding.get("rtstruct_sop_instance_uid", "not_applicable_voxel_source")),
        )
        for binding in bindings
    }
    voxel_origins = {
        (str(b["segmentation_source"]), str(b["source_path"]), "not_applicable_voxel_source")
        for b in bindings if "rtstruct_sop_instance_uid" not in b and not b.get("inventory_only")
    }
    from .radiomics import (
        _CONTOURLESS_STRUCTURAL_CODES,
        _SOURCE_SCOPE_STRUCTURAL_CODES,
        _UNMEASURABLE_CONTOUR_STRUCTURAL_CODES,
    )
    from .rtstruct_geometry import NONVOLUMETRIC_CODES

    # The only structural non-measurements the mask reader may record: a name
    # declared without contour data, a selected ROI whose contour data the
    # source inventory found unreadable as one volume, or a selected ROI whose
    # contours the scoped reader could not bind to the planning CT series.
    governed_structural = {
        "declared_without_contour_data": _CONTOURLESS_STRUCTURAL_CODES,
        "unmeasurable_source_contour": _UNMEASURABLE_CONTOUR_STRUCTURAL_CODES,
        "unresolved_source_scope": set(_SOURCE_SCOPE_STRUCTURAL_CODES) | {"NIFTI_EMPTY_ON_PLANNING_CT_GRID"},
    }
    seen: set[Tuple[str, ...]] = set()
    validated: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise error(
                f"robustness source disposition row {index} is "
                f"{type(row).__name__}, not a record"
            )
        missing = [
            field_name
            for field_name in ROBUSTNESS_SOURCE_DISPOSITION_ROW_FIELDS
            if not _present(row.get(field_name))
        ]
        if missing:
            raise error(
                f"robustness source disposition row {index} is missing required "
                f"identity: {', '.join(sorted(missing))}"
            )
        status = str(row["status"])
        if status not in ROBUSTNESS_SOURCE_DISPOSITION_STATUSES:
            raise error(
                f"robustness source disposition row {index} has status {status!r}, "
                f"which is not a terminal source disposition "
                f"({', '.join(sorted(ROBUSTNESS_SOURCE_DISPOSITION_STATUSES))})"
            )
        if status == "structural_nonmeasurement":
            # Mirror the mask reader's governed structural findings exactly,
            # never an arbitrary structural or technical failure.
            if row["structural_code"] not in governed_structural.get(
                str(row["failure_kind"]), frozenset()
            ):
                raise error(
                    f"robustness source disposition row {index} is not a "
                    "governed structural disposition (declared without contour "
                    "data, unmeasurable source contour, or unresolved source "
                    "scope)"
                )
        elif str(row["structural_code"]) not in NONVOLUMETRIC_CODES:
            raise error(
                f"robustness source disposition row {index} has structural code "
                f"{row['structural_code']!r}, which is not a non-volumetric geometry"
            )
        origin = (
            str(row["segmentation_source"]),
            str(row["source_path"]),
            str(row["rtstruct_sop_instance_uid"]),
        )
        if (row["structural_code"] == "NIFTI_EMPTY_ON_PLANNING_CT_GRID"
                and origin not in voxel_origins):
            raise error("empty-on-grid disposition must bind a voxel source")
        if origin not in bound_sources:
            raise error(
                f"robustness source disposition row {index} cites unbound source "
                f"{origin!r}"
            )
        identity = tuple(
            str(row[field_name])
            for field_name in ROBUSTNESS_SOURCE_DISPOSITION_ROW_IDENTITY
        )
        if identity in seen:
            raise error(
                "duplicate robustness source disposition for "
                f"{identity!r}; one ROI identity has exactly one disposition"
            )
        seen.add(identity)
        validated.append(row)
    return validated


def _compute_ct_source_binding(contract: Any) -> Optional[Dict[str, Any]]:
    """Bind the ordered files selected by the planning CT reader."""
    from .course_manifest import require_no_output_symlinks
    from .nonuniform_ct_conversion import planning_ct_equalization
    from .radiomics import _dicom_series_content_sha256

    series_uid = str((getattr(contract, "planning_ct", None) or {}).get(
        "series_instance_uid"
    ) or "").strip()
    ct_dir = getattr(contract, "planning_ct_dir", None)
    if ct_dir is not None:
        reader = sitk.ImageSeriesReader()
        if not series_uid or series_uid not in (reader.GetGDCMSeriesIDs(str(ct_dir)) or ()):
            return None
        files = reader.GetGDCMSeriesFileNames(str(ct_dir), series_uid)
        if not files:
            return None
        for filename in files:
            require_no_output_symlinks(Path(filename))
        binding = {
            "kind": "dicom_series",
            "series_uid": series_uid,
            "directory": str(Path(ct_dir).resolve()),
            "file_count": len(files),
            "files_sha256": _dicom_series_content_sha256(files),
        }
        equalized_nifti, _ = planning_ct_equalization(contract)
        if equalized_nifti:
            require_no_output_symlinks(equalized_nifti)
            binding["equalized_nifti_sha256"] = _file_sha256(equalized_nifti)
        return binding
    ct_nifti = getattr(contract, "planning_ct_nifti", None)
    if ct_nifti is None:
        return None
    nifti_path = Path(ct_nifti)
    require_no_output_symlinks(nifti_path)
    return {
        "kind": "nifti",
        "series_uid": series_uid,
        "path": str(nifti_path.resolve()),
        "sha256": _file_sha256(nifti_path),
    }


def _compute_baseline_ct_publication_binding(course_dir: Path) -> Dict[str, Any]:
    """Bind the exact upstream CT publication and its completion receipt."""
    from .course_manifest import require_no_output_symlinks

    binding = {}
    for name in ("radiomics_ct.parquet", ".radiomics_done"):
        path = course_dir / name
        require_no_output_symlinks(path)
        binding[name] = _file_sha256(path) if path.is_file() else None
    return binding


def _verify_measurement_inputs(
    course_dir: Path,
    ct_source_binding: Optional[Mapping[str, Any]],
    baseline_ct_publication: Optional[Mapping[str, Any]],
    *,
    measured: bool,
    error: type[Exception],
    contract: Any,
) -> None:
    current_ct = _compute_ct_source_binding(contract)
    if current_ct != ct_source_binding:
        raise error("robustness planning CT source, series membership or bytes changed or are unbound")
    if baseline_ct_publication is not None or measured:
        current_baseline = _compute_baseline_ct_publication_binding(course_dir)
        if current_baseline != baseline_ct_publication and (
            baseline_ct_publication is not None or any(current_baseline.values())
        ):
            raise error("robustness baseline radiomics_ct.parquet or .radiomics_done changed or is unbound")


def _compute_extraction_parameters_binding(config: Any) -> Optional[Dict[str, Any]]:
    """Capture byte digest of the active CT PyRadiomics parameter file."""
    from .course_manifest import require_no_output_symlinks
    from .radiomics import _get_params_file

    configured = getattr(config, "radiomics_params_file", None)
    params_path = Path(configured) if configured else _get_params_file(None, "CT")
    if params_path is None:
        return None
    p = Path(params_path)
    if p.is_symlink() or not p.is_file():
        return None
    require_no_output_symlinks(p)
    return {
        "path": str(p.resolve()),
        "configured_path": str(configured) if configured else None,
        "sha256": _file_sha256(p),
        "size_bytes": int(p.stat().st_size),
    }


def _verify_extraction_parameters_binding(
    binding: Mapping[str, Any],
    *,
    error: type[Exception],
    context: str,
    active_path: Optional[Path] = None,
) -> None:
    from .course_manifest import require_no_output_symlinks

    if not isinstance(binding, Mapping):
        raise error(f"{context}: invalid extraction parameters binding")
    p = Path(str(binding.get("path") or ""))
    require_no_output_symlinks(p)
    if not p.is_file():
        raise error(f"{context}: bound CT parameter file is missing: {p}")
    expected_sha = str(binding.get("sha256") or "")
    expected_size = int(binding.get("size_bytes", -1))
    if _file_sha256(p) != expected_sha or int(p.stat().st_size) != expected_size:
        raise error(f"{context}: CT parameter file bytes changed: {p}")
    configured_raw = binding.get("configured_path")
    if configured_raw:
        cfg_p = Path(str(configured_raw))
        require_no_output_symlinks(cfg_p)
        if not cfg_p.is_file():
            raise error(f"{context}: configured CT parameter file is missing: {cfg_p}")
        if _file_sha256(cfg_p) != expected_sha or int(cfg_p.stat().st_size) != expected_size:
            raise error(f"{context}: configured CT parameter file bytes changed: {cfg_p}")
    if active_path is not None:
        require_no_output_symlinks(active_path)
        if not active_path.is_file() or _file_sha256(active_path) != expected_sha:
            raise error(f"configured CT parameter file does not match the robustness run: {active_path}")


def _configured_ct_parameter_hashes(params_path, decision) -> Dict[str, str]:
    from .radiomics_ct_contract import CT_EXTRACTION_ARMS, PRIMARY_ARM, configured_parameter_hash

    return {
        arm: configured_parameter_hash(
            params_path,
            arm=arm,
            window=decision.primary_resegment_range_hu if arm == PRIMARY_ARM else None,
            large_roi=False,
        )
        for arm in CT_EXTRACTION_ARMS
    }


def _verify_baseline_ct_parameter_hashes(
    baseline_path, selected_structures, params_path, custom_provenance,
) -> None:
    from .radiomics_ct_contract import classify_ct_roi

    keys = ["segmentation_source", "roi_original_name", "extraction_arm"]
    field = "configured_parameter_hash"
    baseline_hashes = pd.read_parquet(baseline_path, columns=[*keys, field]).set_index(keys)[field]
    for roi_name, source in selected_structures:
        decision = classify_ct_roi(source, roi_name, custom_provenance=custom_provenance)
        for arm, expected in _configured_ct_parameter_hashes(params_path, decision).items():
            observed = baseline_hashes.get((source, roi_name, arm))
            if not isinstance(observed, str) or observed != expected:
                raise RuntimeError(
                    f"baseline CT radiomics configured_parameter_hash does not match "
                    f"active extraction parameters for {source}/{roi_name}/{arm}"
                )


def _write_robustness_source_dispositions(
    course_dir: Path,
    *,
    run_identifier: str,
    rows: List[Dict[str, Any]],
    source_bindings: List[Dict[str, str]],
    effective_configuration: Dict[str, Any],
    code_identity: Mapping[str, Any],
    output_path: Path,
    measured_output: Optional[Path],
    nonmeasured_outcome: str = ROBUSTNESS_SOURCE_ONLY_OUTCOME,
    source_only_basis: Optional[Dict[str, Any]] = None,
    tolerated_failures: Optional[List[Dict[str, Any]]] = None,
    failed_evidence: Optional[Path] = None,
    voxel_source_bindings: Optional[List[Dict[str, Any]]] = None,
    source_errors: Optional[List[Dict[str, Any]]] = None,
    translation_realizations: Optional[List[Dict[str, Any]]] = None,
    ct_source_binding: Optional[Dict[str, Any]] = None,
    baseline_ct_publication: Optional[Dict[str, Any]] = None,
    extraction_parameters_binding: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically publish the terminal RTSTRUCT source dispositions of one run.

    The sidecar preserves explicit source/ROI/RTSTRUCT identity for structural
    dispositions (e.g. non-volumetric ROIs) observed while robustness collected
    masks. It is distinct from the 81-condition measurement table: it carries no
    voxel or feature values and never claims a measurement. It is published only
    after the run reached a terminal, non-technical outcome, and it is bound to
    the run identifier, the source bytes, the deciding code, the effective
    configuration and the measured output (when one exists).
    """
    for binding in source_bindings:
        missing = [
            field_name
            for field_name in ROBUSTNESS_SOURCE_BINDING_FIELDS
            if not _present(binding.get(field_name))
        ]
        if missing:
            raise RuntimeError(
                "robustness source binding is incomplete: " + ", ".join(sorted(missing))
            )
    # Re-read the sources now: masks were read from these bytes, and a source
    # that changed during the run cannot certify the dispositions it produced.
    _verify_rtstruct_source_bindings(
        source_bindings,
        error=RuntimeError,
        context="refusing to publish robustness source dispositions",
    )
    voxel_bindings = list(voxel_source_bindings or [])
    _verify_rtstruct_source_bindings(voxel_bindings, error=RuntimeError,
                                    context="robustness voxel source changed during processing")
    _validate_source_disposition_rows(
        rows, bindings=[*source_bindings, *voxel_bindings], error=RuntimeError
    )
    tolerated = []
    for index, raw in enumerate(tolerated_failures or []):
        if not isinstance(raw, dict):
            raise RuntimeError(
                f"robustness tolerated failure {index} is "
                f"{type(raw).__name__}, not a record"
            )
        entry = dict(raw)
        for field_name in (
            "roi_name",
            "structural_code",
            "segmentation_source",
            "source_path",
            "rtstruct_sop_instance_uid",
        ):
            if not _present(entry.get(field_name)):
                raise RuntimeError(
                    f"robustness tolerated failure {index} is missing required "
                    f"identity {field_name!r}"
                )
        tolerated.append(entry)
    seen_tolerated: set[Tuple[str, str, str]] = set()
    for entry in tolerated:
        key = (
            str(entry["segmentation_source"]),
            str(entry["source_path"]),
            str(entry["roi_name"]),
        )
        if key in seen_tolerated:
            raise RuntimeError(
                f"duplicate robustness tolerated failure for {key!r}; one ROI "
                "identity has exactly one tolerated record"
            )
        seen_tolerated.add(key)
    # The code captured before processing must still be the code on disk.
    _verify_robustness_code_identity(
        code_identity,
        context="refusing to publish robustness source dispositions",
    )

    if measured_output is not None:
        outcome = ROBUSTNESS_MEASURED_OUTCOME
    else:
        outcome = str(nonmeasured_outcome)
        if outcome not in ROBUSTNESS_NONMEASURED_OUTCOMES:
            raise RuntimeError(
                f"refusing to publish robustness outcome {outcome!r}, which is "
                "not a terminal non-measured outcome "
                f"({', '.join(sorted(ROBUSTNESS_NONMEASURED_OUTCOMES))})"
            )
        if outcome == ROBUSTNESS_SOURCE_ONLY_OUTCOME and not rows:
            raise RuntimeError(
                "refusing to publish a non-volumetric source-only robustness "
                "outcome with no source disposition to evidence it"
            )
    output_entry: Optional[Dict[str, Any]] = None
    if measured_output is not None:
        measured_output = Path(measured_output)
        if not measured_output.is_file():
            raise RuntimeError(
                "refusing to publish robustness source dispositions: measured "
                f"output {measured_output} is absent"
            )
        output_entry = {
            "path": measured_output.name,
            "sha256": _file_sha256(measured_output),
            "size_bytes": int(measured_output.stat().st_size),
        }
    elif Path(output_path).exists():
        # A source-only outcome measured nothing, so no table may stand for it.
        raise RuntimeError(
            "refusing to publish a source-only robustness disposition beside an "
            f"existing measurement table {output_path}"
        )

    failed_entry = None
    if failed_evidence is not None:
        failed_evidence = Path(failed_evidence)
        if failed_evidence != robustness_failed_evidence_path(Path(output_path)):
            raise RuntimeError("robustness failed evidence has a foreign path")
        from .course_manifest import require_no_output_symlinks

        require_no_output_symlinks(failed_evidence)
        failed_entry = {
            "path": failed_evidence.name,
            "sha256": _file_sha256(failed_evidence),
            "size_bytes": failed_evidence.stat().st_size,
        }
        validate_robustness_failed_evidence(
            failed_entry, output_path=Path(output_path), outcome=outcome, error=RuntimeError
        )

    from .radiomics_rasterizer import active_radiomics_rasterizer
    from .stage_completion import execution_environment_fingerprint

    planning_image = (_planning_robustness_image(course_dir)
                      if any(not b.get("inventory_only") for b in voxel_bindings)
                      and outcome != ROBUSTNESS_FAILED_OUTCOME else None)
    inventory = ([] if outcome == ROBUSTNESS_FAILED_OUTCOME else _robustness_bound_inventory(
        source_bindings, voxel_bindings, configuration=effective_configuration, planning_image=planning_image,
    ))
    path = Path(course_dir) / "metadata" / ROBUSTNESS_SOURCE_DISPOSITIONS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": ROBUSTNESS_SOURCE_DISPOSITIONS_SCHEMA_VERSION,
        "artifact_kind": ROBUSTNESS_SOURCE_DISPOSITIONS_KIND,
        "patient_id": course_dir.parent.name,
        "course_id": course_dir.name,
        "measurement_type": ROBUSTNESS_MEASUREMENT_TYPE,
        "robustness_run_identifier": str(run_identifier),
        "measurement_outcome": outcome,
        "row_count": len(rows),
        "rows": rows,
        "rows_sha256": _content_sha256(rows),
        "tolerated_source_failures": tolerated,
        "tolerated_source_failure_count": len(tolerated),
        "tolerated_source_failures_sha256": _content_sha256(tolerated),
        "source_bindings": source_bindings,
        "code_identity": dict(code_identity),
        "environment_fingerprint": execution_environment_fingerprint(),
        "rasterizer": active_radiomics_rasterizer(),
        "effective_configuration": effective_configuration,
        "effective_configuration_sha256": _content_sha256(effective_configuration),
        "output_path": Path(output_path).name,
        "measured_output": output_entry,
        "failed_evidence": failed_entry,
        "source_only_basis": source_only_basis,
        "target_selection": effective_configuration["robustness"].get("target_selection", "patterns"),
        "voxel_source_bindings": voxel_bindings,
        "target_inventory": inventory,
        **({"translation_realizations": list(translation_realizations)}
           if translation_realizations is not None else {}),
        **({"ct_source_binding": ct_source_binding}
           if ct_source_binding is not None else {}),
        **({"baseline_ct_publication": baseline_ct_publication}
           if baseline_ct_publication is not None else {}),
        **({"extraction_parameters_binding": extraction_parameters_binding}
           if extraction_parameters_binding is not None else {}),
    }
    if ct_source_binding is not None or baseline_ct_publication is not None:
        _verify_measurement_inputs(
            course_dir, ct_source_binding, baseline_ct_publication,
            measured=measured_output is not None, error=RuntimeError,
            contract=load_course_contract(course_dir),
        )
    if extraction_parameters_binding is not None:
        _verify_extraction_parameters_binding(
            extraction_parameters_binding,
            error=RuntimeError,
            context="refusing to publish robustness source dispositions",
        )
    selection = effective_configuration["robustness"].get("perturbation", {}).get("apply_to_structures", [])
    missed_targets = [roi for roi in payload["target_inventory"] if roi["detector_rules"]
                      and not robustness_selection_matches(
                          roi["roi_name"], selection, segmentation_source=roi["segmentation_source"],
                          custom_provenance=next((b.get("custom_provenance") for b in source_bindings if b["source_path"] == roi["source_path"]), None),
                          target_selection=effective_configuration["robustness"].get("target_selection", "patterns"),
                          interpreted_types=roi["interpreted_types"],
                          exclude_structures=effective_configuration["robustness"].get("perturbation", {}).get("exclude_structures", []))
                      and not _robustness_exclusion_matches(roi["roi_name"], effective_configuration["robustness"].get("perturbation", {}).get("exclude_structures", []))]
    if outcome == ROBUSTNESS_MEASURED_OUTCOME and missed_targets:
        payload["selection_gap_targets"] = missed_targets
    benign_inventory_voxels = (bool(voxel_bindings) and not tolerated and all(
        "Segmentation_CustomModels" in Path(binding["source_path"]).parts
        and not (Path(binding["source_path"]).parent / "rtstruct.dcm").exists()
        for binding in voxel_bindings
    ) and measured_output is not None and pd.read_parquet(
        measured_output, columns=["rasterizer_backend"],
    ).rasterizer_backend.eq("rt-utils/cv2.fillPoly").all() and not any(
        roi["volumetric"] and (roi["detector_rules"] or robustness_selection_matches(
            roi["roi_name"], selection, segmentation_source=roi["segmentation_source"],
        )) for roi in _robustness_voxel_target_inventory(voxel_bindings, configuration=effective_configuration)
    ))
    if (outcome not in ROBUSTNESS_NO_MATCH_OUTCOMES and not missed_targets
            and effective_configuration["robustness"].get("target_selection", "patterns") == "patterns"
            and not effective_configuration["robustness"].get("perturbation", {}).get("exclude_structures")):
        payload.pop("target_selection")
        # Historical DICOM artifacts keep their schema. A course that actually
        # evaluates voxel files must bind them; main's fallback omitted these
        # inputs, so that class deliberately requires recomputation.
        if not voxel_bindings or benign_inventory_voxels:
            for field in ("voxel_source_bindings", "target_inventory"):
                payload.pop(field)
        payload["source_bindings"] = [{key: value for key, value in binding.items() if key != "roi_names"}
                                      for binding in source_bindings]
    exclusions = effective_configuration["robustness"].get("perturbation", {}).get("exclude_structures", [])
    if exclusions:
        payload["exclude_structures"] = exclusions
        payload["excluded_by_configuration"] = _excluded_robustness_inventory(payload["target_inventory"], exclusions)
    if outcome == ROBUSTNESS_FAILED_OUTCOME:
        payload["source_errors"] = list(source_errors or [])
        payload["source_errors_sha256"] = _content_sha256(payload["source_errors"])
        if any(row.get("structural_code") == "RTSTRUCT_AMBIGUOUS_ROI_NAME" for row in payload["source_errors"]):
            payload.update(reason_code="RTSTRUCT_AMBIGUOUS_ROI_NAME",
                           failure_kind="ambiguous_roi_identity", identity_refusal=True, technical_exclusion=False)
    inventory_path = path.with_name("radiomics_robustness_target_inventory.json")
    inventory_payload = {
        "robustness_run_identifier": str(run_identifier),
        "source_bindings": source_bindings, "voxel_source_bindings": voxel_bindings,
        "target_inventory": inventory,
    }
    from .course_manifest import require_no_output_symlinks
    from .stage_completion import _atomic_json
    require_no_output_symlinks(inventory_path)
    _atomic_json(inventory_path, inventory_payload)
    fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        from .durable_progress import final_result_writer
        final_result_writer(path, Path(temp_name).read_bytes())
        os.unlink(temp_name)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return path


def write_robustness_failure_dispositions(
    course_dir: Path,
    *,
    rob_config: "RobustnessConfig",
    output_name: str,
    run_identifier: Optional[str] = None,
    failed_evidence: Optional[Path] = None,
    custom_structures_config: Optional[Path] = None,
    failure_detail: Optional[str] = None,
) -> Path:
    """Publish a failure disposition sidecar for a run that died technically.

    ``failure_detail`` is the producer's exception text. When given, a
    collision in RS_custom is recorded as the cause only if that text names it
    for that file: the producer refuses such a collision alone when none of
    its declarations is selected, so it need not have ended the run.

    The producer invalidates the previous sidecar before doing anything that
    can fail. Identity refusals persist source errors before raising; other
    technical failures may leave no sidecar. This helper supports campaign-mode
    course closure: it binds the sources
    as they stand, records zero measurement rows under the
    ``failed_extraction`` outcome, and returns the sidecar path for the
    completion receipt. It performs no measurement and fabricates none.

    Source bindings are opportunistic: whatever standard sources exist on
    disk are bound; a course with no readable sources still gets a valid
    (empty) failure record rather than a second exception obscuring the
    first. A stale measurement table beside a failure outcome would be
    evidence confusion, so it is refused here instead of being published
    around. A partial extraction may instead bind its dedicated failed-evidence
    file, supplied explicitly by the producer's exception with its run identity.
    An older file found on disk alone never establishes evidence for this run.
    """
    from .radiomics_ct_contract import new_run_identifier

    course_dir = Path(course_dir)
    output_name = str(output_name)
    if run_identifier is None:
        run_identifier = new_run_identifier()
    run_identifier = str(run_identifier)

    output_path = course_dir / output_name
    if output_path.exists():
        raise RuntimeError(
            "refusing to record a robustness failure beside an existing "
            f"measurement table {output_path}; withdraw it first"
        )

    enumeration = _evaluated_robustness_sources(
        course_dir, configuration=effective_robustness_configuration(rob_config, output_name=output_name),
        custom_structures_config=custom_structures_config, best_effort=True, evaluated_voxels=True,
    )
    # Campaign closure replaces the producer's failure sidecar. Re-establish
    # every ambiguous declaration from the bound source bytes, so closure
    # cannot erase the identity refusals that caused the course to fail.
    import pydicom
    from .rtstruct_geometry import ambiguous_roi_names
    for binding in enumeration["source_bindings"]:
        try:
            dataset = pydicom.dcmread(binding["source_path"], stop_before_pixels=True)
            ambiguous = ambiguous_roi_names(dataset)
        except Exception as exc:
            enumeration["source_errors"].append({
                **{field: binding[field] for field in ROBUSTNESS_SOURCE_BINDING_FIELDS},
                "error_type": type(exc).__name__, "reason": str(exc)[:500],
            })
            continue
        if (ambiguous and failure_detail is not None and binding["segmentation_source"] == "Custom"
                and not ("RTSTRUCT_AMBIGUOUS_ROI_NAME" in failure_detail
                         and binding["source_path"] in failure_detail)):
            continue
        detail = f"RTSTRUCT_AMBIGUOUS_ROI_NAME: {sorted(ambiguous)!r} in {binding['source_path']}"
        for declarations in ambiguous.values():
            for number, name in declarations:
                enumeration["source_errors"].append({
                    **{field: binding[field] for field in ROBUSTNESS_SOURCE_BINDING_FIELDS},
                    "roi_name": name, "roi_number": str(number), "status": "failed",
                    "failure_kind": "ambiguous_roi_identity",
                    "structural_code": "RTSTRUCT_AMBIGUOUS_ROI_NAME",
                    "error_type": "RadiomicsCourseExtractionError", "reason": detail,
                })

    return _write_robustness_source_dispositions(
        course_dir,
        run_identifier=run_identifier,
        rows=[],
        source_bindings=enumeration["source_bindings"],
        voxel_source_bindings=enumeration["voxel_source_bindings"],
        source_errors=enumeration["source_errors"],
        effective_configuration=effective_robustness_configuration(
            rob_config, output_name=output_name
        ),
        code_identity=_capture_robustness_code_identity(),
        output_path=output_path,
        measured_output=None,
        nonmeasured_outcome=ROBUSTNESS_FAILED_OUTCOME,
        failed_evidence=failed_evidence,
    )


def _require_upstream_radiomics_not_applicable(course_dir: Path, error: type[Exception]) -> None:
    from .radiomics_ct_contract import validate_not_applicable_completion_sentinel

    try:
        validate_not_applicable_completion_sentinel(Path(course_dir))
    except Exception as exc:
        raise error(
            "a not-applicable robustness outcome requires a valid not-applicable "
            f"upstream radiomics completion: {exc}"
        ) from exc


def write_robustness_not_applicable_dispositions(
    course_dir: Path,
    *,
    rob_config: "RobustnessConfig",
    output_name: str,
    run_identifier: Optional[str] = None,
) -> Path:
    """Publish the sidecar of a course with no planning CT to perturb.

    Upstream radiomics closed the course as not applicable because its contract
    declares no planning CT. This records that outcome with zero rows and no
    source bindings; it performs and fabricates no measurement. It is refused
    unless the upstream not-applicable completion revalidates, so a course with
    a planning CT can never receive it.
    """
    from .radiomics_ct_contract import new_run_identifier

    course_dir = Path(course_dir)
    _require_upstream_radiomics_not_applicable(course_dir, RuntimeError)
    output_path = course_dir / str(output_name)
    if output_path.exists():
        raise RuntimeError(
            "refusing to record a not-applicable robustness outcome beside an "
            f"existing measurement table {output_path}; withdraw it first"
        )
    return _write_robustness_source_dispositions(
        course_dir,
        run_identifier=str(run_identifier or new_run_identifier()),
        rows=[],
        source_bindings=[],
        effective_configuration=effective_robustness_configuration(
            rob_config, output_name=str(output_name)
        ),
        code_identity=_capture_robustness_code_identity(),
        output_path=output_path,
        measured_output=None,
        nonmeasured_outcome=ROBUSTNESS_NOT_APPLICABLE_OUTCOME,
    )


def robustness_source_dispositions_path(course_dir: Path) -> Path:
    return Path(course_dir) / "metadata" / ROBUSTNESS_SOURCE_DISPOSITIONS_FILENAME


def invalidate_robustness_source_dispositions(course_dir: Path) -> None:
    """Drop a previous run's sidecar so it can never describe a later run."""
    robustness_source_dispositions_path(course_dir).unlink(missing_ok=True)
    robustness_source_dispositions_path(course_dir).with_name("radiomics_robustness_target_inventory.json").unlink(missing_ok=True)


@dataclass(frozen=True)
class RobustnessSourceDispositionInspection:
    """What one disposition sidecar says, and how far that was verified.

    This is an inspection result, not an admission decision. ``rows`` are the
    recorded dispositions after every run, source, code, digest, outcome and
    output check; ``configuration_verified`` says whether they were also
    checked against a caller-supplied current configuration. A result with
    ``configuration_verified`` false has only been shown to be internally
    consistent, and must not be used as if the current run's perturbation grid
    and thresholds had been confirmed.
    """

    course_dir: Path
    run_identifier: str
    measurement_outcome: str
    configuration_verified: bool
    rows: List[Dict[str, Any]]



def _read_robustness_source_dispositions(
    course_dir: Path,
    *,
    run_identifier: str,
    rob_config: Optional["RobustnessConfig"],
    output_name: Optional[str],
    snapshot: Optional[bytes] = None,
    custom_structures_config: Optional[Path] = None,
    evaluated_sources=None,
    active_ct_parameters_path: Optional[Path] = None,
) -> RobustnessSourceDispositionInspection:
    """Read the run-bound disposition sidecar, rejecting stale or foreign bytes.

    Every binding except the current configuration is checked unconditionally.
    ``rob_config``, when supplied, additionally requires the recorded effective
    configuration to equal the one the caller is acting under, which detects a
    sidecar produced under a different perturbation grid or thresholds.
    ``output_name`` defaults to the recorded output name.
    """
    from .course_manifest import require_no_output_symlinks

    course_dir = Path(course_dir)
    path = robustness_source_dispositions_path(course_dir)
    require_no_output_symlinks(path)
    if not path.exists():
        raise FileNotFoundError(
            f"no robustness source dispositions artifact in {course_dir}"
        )
    payload = json.loads(path.read_bytes() if snapshot is None else snapshot)
    if not isinstance(payload, dict):
        raise ValueError(
            "robustness source dispositions artifact is not a record: "
            f"{type(payload).__name__}"
        )
    if payload.get("artifact_kind") != ROBUSTNESS_SOURCE_DISPOSITIONS_KIND:
        raise ValueError(
            "unexpected robustness source dispositions artifact kind: "
            f"{payload.get('artifact_kind')!r}"
        )
    version = payload.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(
            "robustness source dispositions schema version must be an integer, "
            f"not {version!r}"
        )
    if version != ROBUSTNESS_SOURCE_DISPOSITIONS_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported robustness source dispositions schema version {version!r}; "
            f"this build reads version {ROBUSTNESS_SOURCE_DISPOSITIONS_SCHEMA_VERSION}"
        )
    if (
        payload.get("patient_id") != course_dir.parent.name
        or payload.get("course_id") != course_dir.name
    ):
        raise ValueError(
            "robustness source dispositions artifact does not belong to this course"
        )
    if payload.get("measurement_type") != ROBUSTNESS_MEASUREMENT_TYPE:
        raise ValueError(
            "robustness source dispositions artifact has measurement type "
            f"{payload.get('measurement_type')!r}"
        )
    if str(payload.get("robustness_run_identifier")) != str(run_identifier):
        raise ValueError(
            "stale robustness source dispositions artifact: run identifier "
            f"{payload.get('robustness_run_identifier')!r} does not match "
            f"current run {run_identifier!r}"
        )

    bindings = payload.get("source_bindings")
    if not isinstance(bindings, list) or not all(
        isinstance(binding, dict) for binding in bindings
    ):
        raise ValueError(
            "robustness source dispositions artifact has no readable source bindings"
        )
    for binding in bindings:
        missing = [
            field_name
            for field_name in ROBUSTNESS_SOURCE_BINDING_FIELDS
            if not _present(binding.get(field_name))
        ]
        if missing:
            raise ValueError(
                "robustness source binding is incomplete: " + ", ".join(sorted(missing))
            )
    _verify_rtstruct_source_bindings(
        bindings,
        error=ValueError,
        context="robustness source dispositions do not describe the current sources",
    )

    voxel_bindings = payload.get("voxel_source_bindings", [])
    if not isinstance(voxel_bindings, list) or not all(
        isinstance(binding, dict) and all(_present(binding.get(key))
                                         for key in ("segmentation_source", "source_path", "sha256"))
        for binding in voxel_bindings
    ):
        raise ValueError("robustness voxel source bindings are invalid")
    _verify_rtstruct_source_bindings(voxel_bindings, error=ValueError,
                                    context="robustness voxel source evidence is stale")
    rows = payload.get("rows")
    if not isinstance(rows, list) or payload.get("row_count") != len(rows):
        raise ValueError(
            "corrupt robustness source dispositions artifact: row_count "
            f"{payload.get('row_count')!r} does not match the recorded rows"
        )
    _validate_source_disposition_rows(rows, bindings=[*bindings, *voxel_bindings], error=ValueError)
    recorded_rows_digest = str(payload.get("rows_sha256") or "")
    if recorded_rows_digest != _content_sha256(rows):
        raise ValueError(
            "robustness source disposition rows do not match their recorded digest"
        )
    # The tolerated-failure list is digest-bound like the rows (NB-A): an
    # artifact whose tolerated records were edited after publication must
    # not read. Sidecars predating the list carry neither key and pass.
    tolerated = payload.get("tolerated_source_failures", [])
    if "tolerated_source_failures" in payload:
        if not isinstance(tolerated, list) or payload.get(
            "tolerated_source_failure_count"
        ) != len(tolerated):
            raise ValueError(
                "corrupt robustness tolerated failures: count "
                f"{payload.get('tolerated_source_failure_count')!r} does not "
                "match the recorded entries"
            )
        if str(payload.get("tolerated_source_failures_sha256") or "") != (
            _content_sha256(tolerated)
        ):
            raise ValueError(
                "robustness tolerated failures do not match their recorded digest"
            )

    recorded_code = payload.get("code_identity")
    current_code = _current_robustness_code_identity()
    if isinstance(recorded_code, dict):
        recorded_sources = recorded_code.get("sources")
        if not isinstance(recorded_sources, list) or _content_sha256(
            recorded_sources
        ) != str(recorded_code.get("sources_sha256") or ""):
            raise ValueError(
                "robustness code identity does not match its own per-file digests"
            )
    if (not isinstance(recorded_code, dict)
            or recorded_code.get("sources_sha256") != current_code["sources_sha256"]):
        if not _compatible_main_measured_code(
            payload, current_code, course_dir=course_dir,
            custom_structures_config=custom_structures_config,
        ):
            raise ValueError(
                "robustness source dispositions were produced by different code "
                f"(recorded {(recorded_code or {}).get('sources_sha256')!r}, current "
                f"{current_code['sources_sha256']!r}); a matching revision does not "
                "certify a dirty worktree"
            )
    measured = payload.get("measurement_outcome") == ROBUSTNESS_MEASURED_OUTCOME
    ct_binding = payload.get("ct_source_binding")
    baseline_binding = payload.get("baseline_ct_publication")
    if measured or ct_binding is not None or baseline_binding is not None:
        _verify_measurement_inputs(
            course_dir, ct_binding, baseline_binding,
            measured=measured, error=ValueError,
            contract=load_course_contract(course_dir),
        )

    parameters_binding = payload.get("extraction_parameters_binding")
    if measured and parameters_binding is None:
        raise ValueError("measured robustness sidecar lacks an extraction parameters binding")
    if parameters_binding is not None:
        _verify_extraction_parameters_binding(
            parameters_binding,
            error=ValueError,
            context="robustness CT extraction parameters changed after run",
            active_path=active_ct_parameters_path if measured else None,
        )

    recorded_configuration = payload.get("effective_configuration")
    if not isinstance(recorded_configuration, dict):
        raise ValueError(
            "robustness source dispositions artifact records no effective configuration"
        )
    if str(payload.get("effective_configuration_sha256") or "") != _content_sha256(
        recorded_configuration
    ):
        raise ValueError(
            "robustness effective configuration does not match its recorded digest"
        )
    mode = _validate_target_selection(recorded_configuration.get("robustness", {}).get("target_selection", "patterns"))
    if payload.get("target_selection", "patterns") != mode:
        raise ValueError("robustness target_selection differs from effective configuration")
    exclusions = _validate_exclude_structures(
        recorded_configuration.get("robustness", {}).get("perturbation", {}).get("exclude_structures", [])
    )
    if payload.get("exclude_structures", []) != exclusions:
        raise ValueError("robustness exclude_structures differs from effective configuration")
    failed = payload.get("measurement_outcome") == ROBUSTNESS_FAILED_OUTCOME
    planning_image = None
    if failed or payload.get("measurement_outcome") == ROBUSTNESS_NOT_APPLICABLE_OUTCOME:
        if payload.get("source_errors_sha256") is not None and (
            not isinstance(payload.get("source_errors"), list)
            or payload["source_errors_sha256"] != _content_sha256(payload["source_errors"])
        ):
            raise ValueError("robustness failure source errors do not match their digest")
        for source_error in payload.get("source_errors", []):
            if (not isinstance(source_error, dict) or any(not _present(source_error.get(field))
                    for field in ("segmentation_source", "source_path", "error_type"))):
                raise ValueError("robustness failure source error is incomplete")
            if source_error.get("sha256") and _file_sha256(Path(source_error["source_path"])) != source_error["sha256"]:
                raise ValueError("robustness failed source bytes changed")
        inventory = []
    else:
        enumeration = evaluated_sources if evaluated_sources is not None else _evaluated_robustness_sources(
            course_dir, configuration=recorded_configuration,
            custom_structures_config=custom_structures_config, payload=payload,
        )
        planning_image = enumeration["planning_image"]
        def identities(entries):
            return sorted((b["segmentation_source"], b["source_path"], b["sha256"]) for b in entries)
        if identities(bindings) != identities(enumeration["source_bindings"]):
            raise ValueError("robustness evaluated RTSTRUCT sources changed")
        if "voxel_source_bindings" in payload:
            expected = enumeration["voxel_source_bindings"]
            if identities(voxel_bindings) != identities(expected):
                raise ValueError("robustness evaluated voxel sources changed")
        else:
            unrecorded = enumeration["voxel_source_bindings"]
            requested = recorded_configuration.get("robustness", {}).get("perturbation", {}).get("apply_to_structures", [])
            if any(roi["volumetric"] and (roi["detector_rules"] or robustness_selection_matches(
                roi["roi_name"], requested, segmentation_source=roi["segmentation_source"],
            )) for roi in _robustness_voxel_target_inventory(unrecorded, configuration=recorded_configuration)):
                raise ValueError("unrecorded voxel source requires a new robustness run")
        # Use active provenance even on historical sidecars that did not store it.
        current_bindings = enumeration["source_bindings"]
        for binding in bindings:
            configured = binding.get("custom_structures_config")
            if configured is not None:
                from .radiomics_ct_contract import load_custom_structure_provenance
                custom_path = Path(configured["path"])
                if (_custom_configuration_digest(custom_path, configured) != configured["sha256"]
                        or load_custom_structure_provenance(custom_path) != binding.get("custom_provenance")):
                    raise ValueError("robustness custom-structure provenance is stale")
        inventory = _robustness_bound_inventory(
            current_bindings, voxel_bindings, configuration=recorded_configuration,
            planning_image=planning_image,
        )
        bindings = current_bindings
    for row in rows:
        if row["structural_code"] == "NIFTI_EMPTY_ON_PLANNING_CT_GRID":
            if planning_image is None:
                raise ValueError("empty-on-grid disposition requires the planning CT grid")
            image = sitk.ReadImage(row["source_path"])
            if (not sitk.GetArrayViewFromImage(image).any()
                    or _nifti_mask_in_reference_order(image, planning_image).any()):
                raise ValueError("empty-on-grid disposition differs from voxel evidence")
    if "target_inventory" in payload and payload["target_inventory"] != inventory:
        raise ValueError("robustness target inventory differs from bound source evidence")
    if payload.get("measurement_outcome") == ROBUSTNESS_MEASURED_OUTCOME:
        requested = recorded_configuration.get("robustness", {}).get("perturbation", {}).get("apply_to_structures", [])
        expected_gaps = [roi for roi in inventory if roi["detector_rules"]
                         and not _robustness_exclusion_matches(roi["roi_name"], exclusions)
                         and not robustness_selection_matches(roi["roi_name"], requested, target_selection=mode, segmentation_source=roi["segmentation_source"],
                                                              custom_provenance=next((b.get("custom_provenance") for b in bindings if b["source_path"] == roi["source_path"]), None),
                                                              interpreted_types=roi["interpreted_types"], exclude_structures=exclusions)]
        if payload.get("selection_gap_targets", []) != expected_gaps:
            raise ValueError("measured robustness target selection gap evidence does not reconcile")
    excluded = _excluded_robustness_inventory(inventory, exclusions)
    if payload.get("excluded_by_configuration", []) != excluded:
        raise ValueError("robustness excluded_by_configuration differs from bound source evidence")
    configuration_verified = False
    if rob_config is not None:
        expected = effective_robustness_configuration(
            rob_config,
            output_name=str(
                output_name
                or recorded_configuration.get("output_name")
                or payload.get("output_path")
                or ""
            ),
        )
        if _content_sha256(expected) != _content_sha256(recorded_configuration):
            raise ValueError(
                "robustness source dispositions were produced under a different "
                "effective configuration than the one requested"
            )
        configuration_verified = True

    outcome = payload.get("measurement_outcome")
    if outcome not in ROBUSTNESS_SOURCE_DISPOSITION_OUTCOMES:
        raise ValueError(
            f"unknown robustness measurement outcome {outcome!r}"
        )
    # A source-only completion is admissible only when this same canonical
    # sidecar carries non-empty, explicitly non-volumetric dispositions.  Do
    # not let an integrity-valid zero-row or unrelated-outcome sidecar certify
    # a course merely because its receipt names the source artifact.
    if outcome == ROBUSTNESS_SOURCE_ONLY_OUTCOME:
        if not rows:
            raise ValueError(
                "source-only robustness dispositions must contain at least one "
                "disposition row"
            )
    if outcome == ROBUSTNESS_NOT_APPLICABLE_OUTCOME:
        if rows or bindings or payload.get("failed_evidence") is not None:
            raise ValueError(
                "not-applicable robustness dispositions must carry no rows, "
                "source bindings or failed evidence"
            )
        _require_upstream_radiomics_not_applicable(course_dir, ValueError)
    if outcome in ROBUSTNESS_NONMEASURED_OUTCOMES:

        selection = recorded_configuration.get("robustness", {}).get(
            "perturbation", {}
        ).get("apply_to_structures")
        if not isinstance(selection, list) or not all(isinstance(p, str) for p in selection):
            raise ValueError("robustness dispositions record no readable requested selection")
        matched = sum(
            robustness_selection_matches(
                row["roi_name"], selection, target_selection=mode,
                exclude_structures=exclusions, segmentation_source=row["segmentation_source"],
                custom_provenance=next((b.get("custom_provenance") for b in bindings if b["source_path"] == row["source_path"]), None),
                interpreted_types=[kind for roi in inventory
                                   if roi["segmentation_source"] == row["segmentation_source"]
                                   and roi["roi_name"] == row["roi_name"]
                                   for kind in roi["interpreted_types"]],
            ) for row in rows
        )
        if outcome == ROBUSTNESS_SOURCE_ONLY_OUTCOME and not matched:
            raise ValueError(
                "source-only robustness selection matched no source disposition; "
                "an unmatched request is not non-volumetric anatomy"
            )
        basis = payload.get("source_only_basis")
        if outcome in ROBUSTNESS_NO_MATCH_OUTCOMES:
            if (outcome == ROBUSTNESS_NO_TARGET_OUTCOME and matched) or not isinstance(basis, dict):
                raise ValueError("selection-unmatched robustness requires a zero-match selection basis")
            missed = [roi for roi in inventory if roi["detector_rules"]
                      and not _robustness_exclusion_matches(roi["roi_name"], exclusions)
                      and not robustness_selection_matches(roi["roi_name"], selection, target_selection=mode, segmentation_source=roi["segmentation_source"],
                                                          custom_provenance=next((b.get("custom_provenance") for b in bindings if b["source_path"] == roi["source_path"]), None),
                                                          interpreted_types=roi["interpreted_types"], exclude_structures=exclusions)]
            expected_outcome = ROBUSTNESS_SELECTION_GAP_OUTCOME if missed else ROBUSTNESS_NO_TARGET_OUTCOME
            if outcome != expected_outcome or basis.get("missed_targets") != missed:
                raise ValueError("no-match target evidence or outcome does not reconcile")
            if any(roi["volumetric"] and not any(
                row["segmentation_source"] == roi["segmentation_source"] and row["roi_name"] == roi["roi_name"] for row in rows
            ) and robustness_selection_matches(roi["roi_name"], selection, target_selection=mode, segmentation_source=roi["segmentation_source"],
                                                          custom_provenance=next((b.get("custom_provenance") for b in bindings if b["source_path"] == roi["source_path"]), None),
                                               exclude_structures=exclusions,
                                               interpreted_types=roi["interpreted_types"]) for roi in inventory):
                raise ValueError("no-match evidence contains a selected source ROI")
            for key in ("selected_structure_count", "unresolved_identity_count"):
                if type(basis.get(key)) is not int or basis[key] != 0:
                    raise ValueError(f"selection-unmatched robustness basis {key} must be zero")
            for key in ("source_disposition_count", "requested_selection"):
                if key not in basis:
                    raise ValueError(f"selection-unmatched robustness basis requires {key}")
            if not isinstance(basis.get("reason"), str) or not basis["reason"].strip():
                raise ValueError("selection-unmatched robustness requires a nonmeasurement reason")
        if basis is not None:
            if not isinstance(basis, dict):
                raise ValueError("robustness source-only basis must be a record")
            expected_basis = {
                "source_disposition_count": len(rows),
                "selection_matched_nonvolumetric_count": matched,
                "requested_selection": sorted(selection),
            }
            for key, expected_value in expected_basis.items():
                if key in basis and (
                    basis[key] != expected_value
                    or (isinstance(expected_value, int) and type(basis[key]) is not int)
                ):
                    raise ValueError(f"robustness source-only basis {key} does not reconcile")
    recorded_output_name = str(payload.get("output_path") or "").strip()
    if not recorded_output_name:
        raise ValueError(
            "robustness source dispositions artifact records no output identity"
        )
    if Path(recorded_output_name).name != recorded_output_name or recorded_output_name in {".", ".."}:
        raise ValueError("robustness output identity must be a plain filename")
    if output_name is not None and recorded_output_name != output_name:
        raise ValueError("robustness sidecar output identity differs from requested output")
    require_no_output_symlinks(course_dir / recorded_output_name)
    measured_output = payload.get("measured_output")
    if outcome == ROBUSTNESS_MEASURED_OUTCOME:
        if not isinstance(measured_output, dict):
            raise ValueError(
                "measured robustness dispositions record no measured output binding"
            )
        output_path = course_dir / str(measured_output.get("path") or "")
        if str(measured_output.get("path") or "") != recorded_output_name:
            raise ValueError(
                "robustness measured output binding does not match the recorded "
                f"output identity {recorded_output_name!r}"
            )
        if not output_path.is_file():
            raise ValueError(
                f"measured robustness output {output_path} is absent; its source "
                "dispositions no longer describe a published measurement"
            )
        current_digest = _file_sha256(output_path)
        if current_digest != str(measured_output.get("sha256") or ""):
            raise ValueError(
                f"measured robustness output {output_path} changed after publication "
                f"(recorded sha256 {measured_output.get('sha256')!r}, current "
                f"{current_digest!r})"
            )
    else:
        if measured_output is not None:
            raise ValueError(
                "source-only robustness dispositions must not bind a measured output"
            )
        if (course_dir / recorded_output_name).exists():
            raise ValueError(
                "source-only robustness dispositions stand beside an existing "
                f"measurement table {course_dir / recorded_output_name}"
            )
    validate_robustness_failed_evidence(
        payload.get("failed_evidence"),
        output_path=course_dir / recorded_output_name,
        outcome=str(outcome),
        error=ValueError,
    )
    return RobustnessSourceDispositionInspection(
        course_dir=course_dir,
        run_identifier=str(run_identifier),
        measurement_outcome=str(outcome),
        configuration_verified=configuration_verified,
        rows=list(rows),
    )


def inspect_robustness_source_dispositions(
    course_dir: Path,
    *,
    run_identifier: str,
    rob_config: Optional["RobustnessConfig"] = None,
    output_name: Optional[str] = None,
) -> RobustnessSourceDispositionInspection:
    """Inspect a disposition sidecar for integrity, without admitting its rows.

    Use this to look at an artifact (diagnostics, audits, reporting) when the
    caller has no current configuration to check it against. The typed result
    states how far verification went, so an integrity-only read can never be
    mistaken for the validated admission :func:`load_robustness_source_dispositions`
    performs.
    """
    return _read_robustness_source_dispositions(
        course_dir,
        run_identifier=run_identifier,
        rob_config=rob_config,
        output_name=output_name,
    )


def load_robustness_source_dispositions(
    course_dir: Path,
    *,
    run_identifier: str,
    rob_config: "RobustnessConfig",
    output_name: Optional[str] = None,
    custom_structures_config: Optional[Path] = None,
    active_ct_parameters_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Admit a run's source dispositions into the caller's current context.

    ``rob_config`` is required. Admission means "these dispositions describe the
    run I am acting under", and that cannot be established without the
    configuration the caller is acting under: identical rows read under a
    different perturbation grid or thresholds are not the same evidence. Callers
    that only want to check an artifact's integrity use
    :func:`inspect_robustness_source_dispositions`, whose typed result cannot be
    confused with an admitted row list.
    """
    if rob_config is None:
        raise TypeError(
            "load_robustness_source_dispositions() requires the current "
            "rob_config; use inspect_robustness_source_dispositions() for an "
            "explicitly integrity-only read"
        )
    inspection = _read_robustness_source_dispositions(
        course_dir,
        run_identifier=run_identifier,
        rob_config=rob_config,
        output_name=output_name,
        custom_structures_config=custom_structures_config,
        active_ct_parameters_path=active_ct_parameters_path,
    )
    if not inspection.configuration_verified:
        raise RuntimeError(
            "robustness source dispositions were not verified against the "
            "current configuration"
        )
    return inspection.rows


# ============================================================================
# Configuration Dataclasses
# ============================================================================

@dataclass
class PerturbationConfig:
    """Configuration for mask perturbation (RTpipeline-adapted NTCV chain: Noise + Translation + Contour + Volume).

    Note: The original Zwanenburg 2019 framework uses N/T/R/V/C including Rotation.
    Rotation is available as a separate sensitivity analysis via rotation_angles.
    """
    apply_to_structures: List[str] = field(
        default_factory=lambda: list(DEFAULT_ROI_FAMILY_NAMES)
    )
    small_volume_changes: List[float] = field(default_factory=lambda: [-0.15, 0.0, 0.15])
    large_volume_changes: List[float] = field(default_factory=lambda: [-0.30, 0.0, 0.30])
    n_random_contour_realizations: int = 2
    max_translation_mm: float = 4.0
    contour_randomization_mm: float = 0.0  # C8 fix: independent contour noise (0 = auto from max_translation_mm/2, or 2.0 when max_translation_mm == 0)
    noise_levels: List[float] = field(default_factory=lambda: [0.0, 10.0, 20.0])  # Gaussian noise std dev in HU
    intensity: str = "standard"  # "mild", "standard", "aggressive" (standard shifts Z only; aggressive shifts X, Y, and Z)
    rotation_angles: List[float] = field(default_factory=list)  # Rotation sensitivity: e.g., [1, -1, 3, -3] degrees
    exclude_structures: List[str] = field(default_factory=list)
    course_specific_seeds: bool = False  # Opt-in deterministic per-course seed differentiation for noise & contour draws

    def __post_init__(self) -> None:
        _validate_exclude_structures(self.exclude_structures)
        if not isinstance(self.course_specific_seeds, bool):
            raise ValueError("course_specific_seeds must be a boolean")


@dataclass
class ICCConfig:
    """Configuration for ICC computation."""
    implementation: Literal["pingouin", "manual"] = "pingouin"
    icc_type: Literal["ICC1", "ICC2", "ICC3"] = "ICC3"
    ci: bool = True


@dataclass
class MetricsConfig:
    """Configuration for robustness metrics."""
    icc: ICCConfig = field(default_factory=ICCConfig)
    cov_enabled: bool = True
    qcd_enabled: bool = True


@dataclass
class RobustnessThresholds:
    """Thresholds for classifying feature robustness."""
    icc_robust: float = 0.90
    icc_acceptable: float = 0.75
    cov_robust_pct: float = 10.0
    cov_acceptable_pct: float = 20.0


@dataclass
class RobustnessConfig:
    """Main configuration for radiomics robustness analysis."""
    enabled: bool = True
    modes: List[str] = field(default_factory=lambda: ["segmentation_perturbation"])
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    thresholds: RobustnessThresholds = field(default_factory=RobustnessThresholds)
    target_selection: str = "patterns"

    def __post_init__(self) -> None:
        _validate_target_selection(self.target_selection)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RobustnessConfig":
        """Load configuration from dictionary (parsed YAML)."""
        if not data:
            return cls()

        enabled = data.get("enabled", False)
        modes = data.get("modes", ["segmentation_perturbation"])
        if isinstance(modes, str):
            modes = [modes]

        # Perturbation config
        pert_data = data.get("segmentation_perturbation", {})
        perturbation = PerturbationConfig(
            exclude_structures=pert_data.get("exclude_structures", []),
            apply_to_structures=pert_data.get(
                "apply_to_structures", list(DEFAULT_ROI_FAMILY_NAMES)
            ),
            small_volume_changes=pert_data.get("small_volume_changes", [-0.15, 0.0, 0.15]),
            large_volume_changes=pert_data.get("large_volume_changes", [-0.30, 0.0, 0.30]),
            n_random_contour_realizations=pert_data.get("n_random_contour_realizations", 2),
            max_translation_mm=pert_data.get("max_translation_mm", 4.0),
            contour_randomization_mm=pert_data.get("contour_randomization_mm", 0.0),
            noise_levels=pert_data.get("noise_levels", [0.0, 10.0, 20.0]),
            intensity=pert_data.get("intensity", "standard"),
            course_specific_seeds=pert_data.get("course_specific_seeds", False),
        )

        # Metrics config
        metrics_data = data.get("metrics", {})
        icc_data = metrics_data.get("icc", {})
        icc_config = ICCConfig(
            implementation=icc_data.get("implementation", "pingouin"),
            icc_type=icc_data.get("icc_type", "ICC3"),
            ci=icc_data.get("ci", True),
        )
        metrics = MetricsConfig(
            icc=icc_config,
            cov_enabled=metrics_data.get("cov", {}).get("enabled", True),
            qcd_enabled=metrics_data.get("qcd", {}).get("enabled", True),
        )

        # Thresholds
        thresh_data = data.get("thresholds", {})
        thresholds = RobustnessThresholds(
            icc_robust=thresh_data.get("icc", {}).get("robust", 0.90),
            icc_acceptable=thresh_data.get("icc", {}).get("acceptable", 0.75),
            cov_robust_pct=thresh_data.get("cov", {}).get("robust_pct", 10.0),
            cov_acceptable_pct=thresh_data.get("cov", {}).get("acceptable_pct", 20.0),
        )

        return cls(
            enabled=enabled,
            target_selection=data.get("target_selection", "patterns"),
            modes=modes,
            perturbation=perturbation,
            metrics=metrics,
            thresholds=thresholds,
        )


from .radiomics_robustness_outcomes import (
    GeometricNonmeasurement, GeometricNotExtractable, GEOMETRIC_REASON_CODES,
    volume_nonmeasurement, extraction_nonmeasurement, nonmeasurement_rows,
)


def _select_largest_scores_deterministically(
    candidates: np.ndarray,
    scores: np.ndarray,
    count: int,
) -> np.ndarray:
    """Select exact top-scoring indices with stable flat-index tie breaking."""
    if count <= 0:
        return np.empty(0, dtype=candidates.dtype)
    if count >= scores.size:
        return candidates.copy()
    threshold_index = scores.size - count
    threshold = np.partition(scores, threshold_index)[threshold_index]
    strict = candidates[scores > threshold]
    ties = np.sort(candidates[scores == threshold])
    needed = count - strict.size
    return np.concatenate((strict, ties[:needed]))


def _rank_volume_region(mask, arr, target_voxels):
    """Rank in a bounded region without changing Maurer's voxel coordinates.

    SimpleITK's float distance arithmetic depends on index * spacing. Moving
    the lower corner changes rounding, even if the physical distances agree.
    Keep the distance image anchored at index zero; trim only its upper ends.
    A separate candidate box can have a nonzero lower corner: its flat-index
    ordering is the same as the full array's ordering, including distance ties.
    """
    shape = np.array(arr.shape)
    spacing = np.array(mask.GetSpacing()[::-1])
    occupied = [np.flatnonzero(np.any(arr, axis=tuple(j for j in range(3) if j != i)))
                for i in range(3)]
    lower = np.array([indices[0] for indices in occupied])
    upper = np.array([indices[-1] + 1 for indices in occupied])
    original_voxels = int(np.count_nonzero(arr))
    erosion = target_voxels < original_voxels
    # Estimate an initial shell width from the requested added volume and the
    # bounding-box surface. The acceptance check below, not this estimate,
    # establishes that all possibly selected exterior voxels are present.
    extent = (upper - lower) * spacing
    surface = 2 * (extent[0]*extent[1] + extent[0]*extent[2] + extent[1]*extent[2])
    width = 0 if erosion else (target_voxels-original_voxels)*np.prod(spacing)/surface
    margin = np.maximum(1, np.ceil(width / spacing).astype(int) + (not erosion))
    while True:
        lo = np.maximum(0, lower - margin)
        hi = np.minimum(shape, upper + margin)
        region = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        distance_mask = (
            mask if np.array_equal(hi, shape)
            else mask[:int(hi[2]), :int(hi[1]), :int(hi[0])]
        )
        distance = sitk.SignedMaurerDistanceMap(
            sitk.Cast(distance_mask > 0, sitk.sitkUInt8),
            insideIsPositive=True, squaredDistance=False, useImageSpacing=True,
        )
        local = arr[region]
        distances = sitk.GetArrayViewFromImage(distance)[region]
        candidates = np.flatnonzero(local if erosion else ~local)
        count = target_voxels if erosion else target_voxels-original_voxels
        if candidates.size >= count:
            scores = distances.ravel()[candidates]
            selected = _select_largest_scores_deterministically(candidates, scores, count)
            # Every omitted voxel is beyond a box face outside the foreground.
            # Its distance is at least the corresponding gap. Leave one voxel
            # of slack, plus a float-rounding allowance, and require STRICT
            # separation so no cutoff tie can occur outside the candidate box.
            gaps = list(((lower-lo)*spacing)[lo > 0])
            gaps += list(((hi-upper)*spacing)[hi < shape])
            rounding = 8*np.finfo(np.float32).eps*float(np.max(shape*spacing))
            if (
                erosion or not gaps
                or -float(np.min(distances.ravel()[selected])) < min(gaps)-rounding
            ):
                result = np.zeros_like(local) if erosion else local.copy()
                result.ravel()[selected] = True
                return region, result
            del scores, selected
        # Release rejected maps before allocating the enlarged one.
        del distance, distances, distance_mask, candidates, local
        # Doubling eventually reaches the original full-volume algorithm.
        margin *= 2


def _robustness_course_timeout(task_count: int, workers: int) -> int:
    """Return the robustness watchdog's whole-course deadline in seconds.

    An explicit RTPIPELINE_ROBUSTNESS_COURSE_TIMEOUT wins. Otherwise the budget
    scales with the number of task waves (tasks / workers) at
    RTPIPELINE_ROBUSTNESS_TASK_BUDGET seconds per wave (default 900), never
    below the historical 4 h. A fixed 4 h closed large, still-progressing
    courses (e.g. 1,215 perturbation tasks on 9 workers) as failed extractions;
    genuine hangs are caught separately by the progress watchdog.
    """
    configured = os.environ.get("RTPIPELINE_ROBUSTNESS_COURSE_TIMEOUT", "").strip()
    if configured:
        return int(configured)
    per_wave = int(os.environ.get("RTPIPELINE_ROBUSTNESS_TASK_BUDGET", "900"))
    waves = -(-max(0, int(task_count)) // max(1, int(workers)))
    return max(14400, waves * per_wave)


def _robustness_worker_budget(config: Any) -> int:
    """The course's robustness worker budget, shared by preparation and extraction."""
    from .radiomics_parallel import _calculate_optimal_workers

    max_workers = _calculate_optimal_workers()
    # Respect global worker limit if set
    try:
        config_workers = int(getattr(config, 'effective_workers')())
        max_workers = min(max_workers, config_workers)
    except Exception:
        pass
    return max_workers


def volume_adapt_mask(mask: sitk.Image, tau: float, max_iterations: int = 20) -> Optional[sitk.Image]:
    """Adapt a binary mask to the requested voxel-count volume change.

    Voxels are ranked by a signed Maurer distance map computed in physical
    space. Erosion retains the deepest interior voxels; dilation adds the
    nearest exterior voxels. The returned mask therefore contains exactly the
    rounded target voxel count (and hence the closest representable physical
    volume) without forcing a one-voxel change through thick slices.

    Args:
        mask: Binary SimpleITK image
        tau: Target volume change ratio (e.g., 0.15 for +15%, -0.15 for -15%)
        max_iterations: Retained for API compatibility; no longer used

    Returns:
        Perturbed mask or None if unsuccessful
    """
    _ = max_iterations
    if tau <= -1.0:
        raise ValueError("tau must be greater than -1.0")
    if abs(tau) < 1e-6:
        return sitk.Image(mask)

    arr = sitk.GetArrayViewFromImage(mask) != 0
    original_voxels = int(arr.sum())
    spacing = mask.GetSpacing()
    voxel_vol_mm3 = float(np.prod(spacing))
    min_voxels = max(10, int(np.ceil(10.0 / voxel_vol_mm3)))
    if original_voxels < min_voxels:
        logger.debug(
            "Mask too small for volume adaptation (volume=%d voxels, min=%d)",
            original_voxels,
            min_voxels,
        )
        return None

    target_voxels = int(round(original_voxels * (1.0 + tau)))
    if target_voxels < min_voxels or target_voxels > arr.size:
        logger.debug(
            "Target volume is outside the representable range (target=%d, range=%d..%d)",
            target_voxels,
            min_voxels,
            arr.size,
        )
        return None
    if target_voxels == original_voxels:
        logger.debug("Requested tau=%.6f rounds to the original voxel count", tau)
        return None

    region, region_result = _rank_volume_region(mask, arr, target_voxels)
    result_arr = np.zeros_like(arr, dtype=np.uint8)
    result_arr[region] = region_result

    achieved_voxels = int(result_arr.sum())
    if achieved_voxels != target_voxels:
        raise RuntimeError(
            f"volume adaptation produced {achieved_voxels} voxels; expected {target_voxels}"
        )

    result = sitk.GetImageFromArray(result_arr)
    result.CopyInformation(mask)
    achieved_tau = (achieved_voxels - original_voxels) / original_voxels
    logger.debug(
        "Volume adaptation: target tau=%.3f, achieved tau=%.6f (voxels %d->%d)",
        tau,
        achieved_tau,
        original_voxels,
        achieved_voxels,
    )
    return result


def translate_mask(mask: sitk.Image, translation_mm: Tuple[float, float, float]) -> sitk.Image:
    """
    Apply rigid translation to mask.
    
    Args:
        mask: Binary SimpleITK image
        translation_mm: Translation vector in mm (x, y, z)
        
    Returns:
        Translated mask
    """
    # SimpleITK resampling transforms map output points back into the input
    # image. Negating the requested object displacement therefore moves the
    # foreground in the documented physical-space direction.
    transform = sitk.TranslationTransform(3, tuple(-float(v) for v in translation_mm))
    resampler = sitk.ResampleImageFilter()
    resampler.SetTransform(transform)
    resampler.SetReferenceImage(mask)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    
    return resampler.Execute(mask)


def _validate_translated_mask(
    original: sitk.Image,
    translated: sitk.Image,
    translation_mm: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Fail closed when a requested translation is clipped, zero-quantized, or not realised.

    Returns the realized physical-space centroid displacement ``(dx, dy, dz)`` in mm.
    """

    geometry_fields = (
        ("size", original.GetSize(), translated.GetSize()),
        ("spacing", original.GetSpacing(), translated.GetSpacing()),
        ("origin", original.GetOrigin(), translated.GetOrigin()),
        ("direction", original.GetDirection(), translated.GetDirection()),
    )
    for field, expected, observed in geometry_fields:
        if tuple(observed) != tuple(expected):
            raise RuntimeError(
                f"translated mask changed {field}: expected={expected}, observed={observed}"
            )

    original_binary = sitk.Cast(original > 0, sitk.sitkUInt8)
    translated_binary = sitk.Cast(translated > 0, sitk.sitkUInt8)
    original_voxels = int(np.count_nonzero(sitk.GetArrayViewFromImage(original_binary)))
    translated_voxels = int(np.count_nonzero(sitk.GetArrayViewFromImage(translated_binary)))
    if original_voxels == 0:
        raise RuntimeError("cannot translate an empty mask")
    if translated_voxels < original_voxels:
        raise GeometricNotExtractable(GeometricNonmeasurement(
            "translation_outside_image", {
                "original_voxels": original_voxels, "translated_voxels": translated_voxels,
                "translation_mm": list(translation_mm), "image_size": list(original.GetSize()),
                "detail": "translation clipped foreground at image boundary",
            },
        ))
    if translated_voxels != original_voxels:
        raise RuntimeError(
            "translation clipped or duplicated foreground voxels at the image boundary: "
            f"{original_voxels}->{translated_voxels}"
        )

    component_filter = sitk.ConnectedComponentImageFilter()
    component_filter.Execute(original_binary)
    original_components = int(component_filter.GetObjectCount())
    component_filter.Execute(translated_binary)
    translated_components = int(component_filter.GetObjectCount())
    if translated_components != original_components:
        raise RuntimeError(
            "translation changed mask topology: "
            f"components {original_components}->{translated_components}"
        )

    shape = sitk.LabelShapeStatisticsImageFilter()
    shape.Execute(original_binary)
    original_centroid = np.asarray(shape.GetCentroid(1), dtype=float)
    shape.Execute(translated_binary)
    translated_centroid = np.asarray(shape.GetCentroid(1), dtype=float)
    realized = translated_centroid - original_centroid
    requested = np.asarray(translation_mm, dtype=float)
    displacement_error = float(np.linalg.norm(realized - requested))
    # Nearest-neighbour resampling can quantise a physical shift by at most
    # half of one voxel diagonal. However, when slice spacing exceeds 2x the
    # requested shift (e.g. a 4 mm Z shift on 10 mm slices), rounding produces
    # a 0 mm displacement that still falls inside half a voxel diagonal. Both
    # zero-quantized shifts and out-of-tolerance errors are non-realizable.
    tolerance_mm = 0.5 * float(np.linalg.norm(np.asarray(original.GetSpacing(), dtype=float)))
    req_norm = float(np.linalg.norm(requested))
    projected_mm = float(np.dot(realized, requested) / req_norm) if req_norm > 0 else 0.0
    zero_quantized = any(translation_mm) and (
        float(np.linalg.norm(realized)) <= 1e-6 or projected_mm <= 1e-6
    )
    if zero_quantized or displacement_error > tolerance_mm + 1e-6:
        raise GeometricNotExtractable(GeometricNonmeasurement(
            "translation_not_realizable",
            {
                "requested_translation_mm": [float(v) for v in requested],
                "realized_translation_mm": [float(v) for v in realized],
                "displacement_error_mm": displacement_error,
                "tolerance_mm": tolerance_mm,
                "spacing": [float(v) for v in original.GetSpacing()],
                "detail": (
                    "requested physical translation rounded to zero voxel displacement"
                    if zero_quantized
                    else "requested mask translation was not realised within grid resolution"
                ),
            },
        ))
    return tuple(float(v) for v in realized)


def randomize_contour(
    mask: sitk.Image,
    randomization_mm: float,
    rng: Optional[np.random.Generator] = None,
) -> sitk.Image:
    """
    Apply a reproducible random voxel-centre erosion or dilation.

    Each realization randomly chooses a direction and a radius between 50%
    and 100% of the configured maximum. Erosion keeps foreground voxels whose
    centres are farther than the radius from every background voxel centre in
    the image. Dilation includes voxels whose centres are within the radius
    of a foreground voxel centre. Both use Euclidean distance in physical
    space. Raises ``GeometricNotExtractable`` (``contour_outside_image``) if
    dilation reaches a voxel centre beyond the image boundary.

    Args:
        mask: Binary SimpleITK image
        randomization_mm: Maximum boundary displacement in mm
        rng: Optional numpy Generator for reproducible randomization (avoids global state)

    Returns:
        Mask with randomized contour
    """
    if rng is None:
        rng = np.random.default_rng()

    if randomization_mm <= 0:
        raise ValueError("randomization_mm must be positive")

    # Keep index zero fixed for bit-identical Maurer rounding on non-clipped
    # ROIs (see _rank_volume_region). The extra voxel puts every omitted point
    # strictly beyond the largest possible outward offset, including rounding error.
    array = sitk.GetArrayViewFromImage(mask)
    occupied = [np.flatnonzero(np.any(array > 0, axis=tuple(j for j in range(3) if j != i)))
                for i in range(3)]
    has_fg = all(indices.size for indices in occupied)
    if has_fg:
        lower = np.array([indices[0] for indices in occupied])
        upper = np.array([indices[-1] + 1 for indices in occupied])
        shape_arr = np.array(array.shape, dtype=int)
        spacing_zyx = np.array(mask.GetSpacing()[::-1], dtype=float)
        margin = np.ceil(randomization_mm / spacing_zyx).astype(int) + 1
        hi = np.minimum(shape_arr, upper + margin)
        region = tuple(slice(0, int(end)) for end in hi)
        distance_mask = mask[:int(hi[2]), :int(hi[1]), :int(hi[0])]
    else:
        region = tuple(slice(None) for _ in array.shape)
        distance_mask = mask
    binary = sitk.Cast(distance_mask > 0, sitk.sitkUInt8)
    magnitude_mm = float(rng.uniform(0.5 * randomization_mm, randomization_mm))
    inward = rng.random() < 0.5
    signed_distance = sitk.SignedMaurerDistanceMap(
        binary,
        insideIsPositive=True,
        squaredDistance=False,
        useImageSpacing=True,
        backgroundValue=int(inward),
    )
    if inward:
        # With background voxels as the Maurer object, its exterior (the
        # original foreground) has negative distance to the nearest background.
        result = signed_distance < -magnitude_mm
    else:
        if has_fg:
            # An outward offset clips the image boundary iff a 1-voxel halo
            # immediately outside any boundary face lies within magnitude_mm.
            pad_lo = ((lower + 1) * spacing_zyx <= magnitude_mm + 1e-5).astype(int)
            pad_hi = ((shape_arr - upper + 1) * spacing_zyx <= magnitude_mm + 1e-5).astype(int)
            if int(pad_lo.sum()) or int(pad_hi.sum()):
                hi_chk = np.where(pad_hi > 0, shape_arr, hi)
                chk_mask = (
                    binary if np.array_equal(hi_chk, hi)
                    else sitk.Cast(mask[:int(hi_chk[2]), :int(hi_chk[1]), :int(hi_chk[0])] > 0, sitk.sitkUInt8)
                )
                padded = sitk.ConstantPad(
                    chk_mask,
                    [int(pad_lo[2]), int(pad_lo[1]), int(pad_lo[0])],
                    [int(pad_hi[2]), int(pad_hi[1]), int(pad_hi[0])],
                    0,
                )
                padded_distance = sitk.SignedMaurerDistanceMap(
                    padded,
                    insideIsPositive=True,
                    squaredDistance=False,
                    useImageSpacing=True,
                )
                padded_dist = sitk.GetArrayViewFromImage(padded_distance)
                clipped_count = 0
                uncounted = [slice(None)] * 3
                for axis in range(3):
                    if pad_lo[axis]:
                        face = uncounted.copy()
                        face[axis] = 0
                        clipped_count += int(np.count_nonzero(
                            padded_dist[tuple(face)] >= -magnitude_mm
                        ))
                    if pad_hi[axis]:
                        face = uncounted.copy()
                        face[axis] = -1
                        clipped_count += int(np.count_nonzero(
                            padded_dist[tuple(face)] >= -magnitude_mm
                        ))
                    # Edges shared by two halo faces are counted once.
                    uncounted[axis] = slice(int(pad_lo[axis]), -int(pad_hi[axis]) or None)
                if clipped_count > 0:
                    raise GeometricNotExtractable(GeometricNonmeasurement(
                        "contour_outside_image",
                        {
                            "randomization_mm": float(randomization_mm),
                            "magnitude_mm": float(magnitude_mm),
                            "clipped_boundary_voxels": int(clipped_count),
                            "image_size": [int(v) for v in mask.GetSize()],
                            "detail": "outward contour randomization clipped at image boundary",
                        },
                    ))
        result = signed_distance >= -magnitude_mm
    result_array = np.zeros(array.shape, dtype=np.uint8)
    result_array[region] = sitk.GetArrayViewFromImage(result)
    full_result = sitk.GetImageFromArray(result_array)
    full_result.CopyInformation(mask)
    return full_result


def add_noise_to_image(
    image: sitk.Image,
    noise_std_hu: float,
    rng: Optional[np.random.Generator] = None,
) -> sitk.Image:
    """
    Add Gaussian noise to image for image-based perturbation testing.

    Args:
        image: CT/MR image
        noise_std_hu: Standard deviation of Gaussian noise in HU
        rng: Optional numpy Generator for reproducible noise (avoids global state)

    Returns:
        Noisy image
    """
    if noise_std_hu <= 0:
        return image

    from .acquisition_scale import image_hu_verification_status

    hu_info = image_hu_verification_status(image)
    if not hu_info["hu_verified"]:
        raise ValueError(
            "Refusing HU Gaussian noise injection on CT image without verified HU scale "
            f"({hu_info['status']}): {hu_info['detail']}"
        )

    if rng is None:
        rng = np.random.default_rng()

    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    noise = rng.normal(0, noise_std_hu, arr.shape).astype(np.float32)
    noisy_arr = arr + noise

    noisy_img = sitk.GetImageFromArray(noisy_arr)
    noisy_img.CopyInformation(image)
    for key in ("rtpipeline_hu_verified", "rtpipeline_hu_status", "rtpipeline_hu_detail"):
        try:
            if image.HasMetaDataKey(key):
                noisy_img.SetMetaData(key, image.GetMetaData(key))
        except Exception:
            pass

    return noisy_img


def generate_perturbed_masks(
    original_mask: sitk.Image,
    volume_changes: List[float],
    structure_name: str,
) -> Dict[str, sitk.Image]:
    """
    Generate multiple perturbed versions of a mask via volume adaptation.

    Args:
        original_mask: Original binary mask
        volume_changes: List of target volume change ratios (e.g., [-0.15, 0, 0.15])
        structure_name: Structure name for logging

    Returns:
        Dictionary mapping perturbation_id to perturbed mask
    """
    perturbed = {}

    for tau in volume_changes:
        pert_id = f"tau{tau:+.2f}".replace(".", "p").replace("+", "plus").replace("-", "minus")

        if abs(tau) < 1e-6:
            # Original mask
            perturbed[pert_id] = original_mask
        else:
            pert_mask = volume_adapt_mask(original_mask, tau)
            if pert_mask is not None:
                perturbed[pert_id] = pert_mask
            else:
                perturbed[pert_id] = volume_nonmeasurement(original_mask, tau)

    return perturbed


def expected_ntcv_perturbation_count(config: PerturbationConfig) -> int:
    """Return the exact Cartesian-grid size for an NTCV configuration."""
    if config.intensity == "mild":
        volume_count = len(
            config.small_volume_changes[:2]
            if len(config.small_volume_changes) > 2
            else config.small_volume_changes
        )
        translation_count = 3 if config.max_translation_mm > 0 else 1
        contour_count = 1 + min(1, config.n_random_contour_realizations)
        noise_count = len(
            config.noise_levels[:1]
            if len(config.noise_levels) > 1
            else config.noise_levels
        )
    elif config.intensity == "aggressive":
        volume_count = len(
            dict.fromkeys(config.large_volume_changes + config.small_volume_changes)
        )
        translation_count = 7 if config.max_translation_mm > 0 else 1
        contour_count = 1 + config.n_random_contour_realizations
        noise_count = len(config.noise_levels)
    else:
        volume_count = len(config.small_volume_changes)
        translation_count = 3 if config.max_translation_mm > 0 else 1
        contour_count = 1 + config.n_random_contour_realizations
        noise_count = len(config.noise_levels)
    return volume_count * translation_count * contour_count * noise_count


def generate_ntcv_perturbations(
    original_mask: sitk.Image,
    original_image: sitk.Image,
    config: PerturbationConfig,
    structure_name: str,
    *,
    course_seed_key: Optional[str] = None,
    _noise_cache: Optional[dict] = None,
    _translation_realizations: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Generate NTCV (Noise + Translation + Contour + Volume) perturbation chain.

    This is an RTpipeline-specific chain inspired by the perturbation framework
    described by Zwanenburg et al. (2019). It is not an exact reimplementation:
    rotation is separate and contour randomization is morphological. The fixed
    order below defines RTpipeline's comparable perturbation grid.

    Perturbation Order (implementation-defined):
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    1. **N (Noise)**: Image intensity noise (Gaussian) - applied first to simulate
       acquisition variability. Applied to the IMAGE, not the mask.

    2. **T (Translation)**: Geometric shifts - simulates inter-observer ROI
       placement variability. Applied BEFORE contour randomization so that
       boundary perturbations are applied to the shifted ROI.

    3. **C (Contour)**: Boundary randomization - simulates segmentation
       uncertainty at ROI edges. Applied AFTER translation to perturb the
       already-shifted boundary.

    4. **V (Volume)**: Erosion/dilation - simulates systematic over/under-
       segmentation. Applied LAST as it represents the final morphological
       adjustment to the perturbed contour.

    Why This Order Matters:
    ~~~~~~~~~~~~~~~~~~~~~~~
    The NTCV order ensures proper propagation of uncertainty sources:
    - Noise affects feature values but not geometry
    - Translation affects geometric position before boundary uncertainty
    - Contour randomization adds edge uncertainty to translated position
    - Volume adaptation is the final morphological adjustment

    Reversing or randomizing the order would produce a different perturbation
    grid and prevent direct comparison with RTpipeline results generated under
    this contract.

    References:
        Zwanenburg et al. (2019). Assessing robustness of radiomic features by
        image perturbation. Scientific Reports, 9, 614.

    Args:
        original_mask: Original binary mask
        original_image: CT/MR image (for noise perturbations)
        config: Perturbation configuration
        structure_name: Structure name for logging

    Returns:
        Tuple of (perturbed_masks_dict, perturbed_images_dict)
        Both dictionaries map perturbation_id to SimpleITK images.
        The perturbation_id encodes the full chain: "ntcv_n{noise}_t{x}_{y}_{z}_c{idx}_v{pct}"
    """
    volume_changes, translation_steps, contour_realizations, noise_levels = _ntcv_factors(config)
    course_specific_seeds = bool(getattr(config, "course_specific_seeds", False))
    noise_images = _ntcv_noise_images(
        original_image,
        noise_levels,
        _noise_cache,
        course_seed_key=course_seed_key,
        course_specific_seeds=course_specific_seeds,
    )
    geometry_states = list(_iter_ntcv_geometry_states(
        original_mask, config, volume_changes, translation_steps,
        contour_realizations, structure_name,
        course_seed_key=course_seed_key,
        _translation_realizations=_translation_realizations,
    ))
    return _ntcv_assemble(noise_images, geometry_states, config, structure_name)


def _ntcv_factors(config: PerturbationConfig) -> Tuple[List[float], int, int, List[float]]:
    """Return (volume changes, translation steps, contour realizations, noise levels)."""
    # Determine perturbation count based on intensity level
    if config.intensity == "mild":
        # Minimal testing: 12 perturbations with the shipped NTCV defaults.
        volume_changes = config.small_volume_changes[:2] if len(config.small_volume_changes) > 2 else config.small_volume_changes
        translation_steps = 1 if config.max_translation_mm > 0 else 0
        contour_realizations = min(1, config.n_random_contour_realizations)
        noise_levels = config.noise_levels[:1] if len(config.noise_levels) > 1 else config.noise_levels
    elif config.intensity == "aggressive":
        # Comprehensive stress test: 315 unique perturbations with shipped defaults.
        # Preserve order while avoiding duplicate identifiers such as the zero
        # volume state present in both the large and small grids.
        volume_changes = list(dict.fromkeys(config.large_volume_changes + config.small_volume_changes))
        translation_steps = 2 if config.max_translation_mm > 0 else 0
        contour_realizations = config.n_random_contour_realizations
        noise_levels = config.noise_levels
    else:  # standard
        # Full standard chain: 81 perturbations with the shipped defaults.
        volume_changes = config.small_volume_changes
        translation_steps = 1 if config.max_translation_mm > 0 else 0
        contour_realizations = config.n_random_contour_realizations
        noise_levels = config.noise_levels
    return volume_changes, translation_steps, contour_realizations, noise_levels


def _format_ntcv_scalar(value: float) -> str:
    """Encode finite values without exponent notation or loss of precision."""
    from decimal import Decimal

    value = float(value)
    if value.is_integer():
        return str(int(value))
    scalar = Decimal(repr(value))
    if not scalar.is_finite():
        raise ValueError("NTCV perturbation values must be finite")
    return format(scalar, "f").replace(".", "p")


def _course_seed_offset(course_seed_key: Optional[str]) -> Tuple[int, ...]:
    """Return deterministic 31-bit seed words for opt-in course-specific draws."""
    if not course_seed_key:
        return ()
    digest = hashlib.sha256(str(course_seed_key).encode("utf-8")).digest()
    return (
        int.from_bytes(digest[:4], "big") & 0x7FFFFFFF,
        int.from_bytes(digest[4:8], "big") & 0x7FFFFFFF,
    )


def _ntcv_translation_key_for_pert_id(pert_id: str) -> str:
    """Extract the translation suffix token from an NTCV or legacy perturbation ID."""
    import re

    number = r"-?[0-9]+(?:p[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    match = re.search(rf"(_t{number}_{number}_{number})(?=(?:_c|_v|$))", str(pert_id))
    return match.group(1) if match else ""


def _ntcv_volume_suffix(tau: float) -> str:
    """Encode the requested percentage, preserving established integer IDs."""
    from decimal import Decimal

    if tau == 0:
        return "_v0"
    percent = Decimal(str(tau)).scaleb(2)
    if percent == percent.to_integral_value():
        return f"_v{int(percent):+03d}"
    return "_v" + format(percent, "+f").replace(".", "p")


def _ntcv_noise_suffix(noise_std: float) -> str:
    return f"_n{_format_ntcv_scalar(noise_std)}" if noise_std > 0 else ""


def _ntcv_noise_images(
    original_image: sitk.Image,
    noise_levels: List[float],
    _noise_cache: Optional[dict] = None,
    *,
    course_seed_key: Optional[str] = None,
    course_specific_seeds: bool = False,
) -> List[Tuple[str, sitk.Image]]:
    """Return (identifier suffix, image) per noise level, in configured order."""
    # Construct each factor once and then take the strict Cartesian product.
    # In particular, contour draws are keyed only by translation and contour
    # realization, so changing the noise or volume factor cannot silently
    # change the sampled boundary.
    # Private course-scoped cache: the input and cached images are immutable
    # throughout task preparation. Retain the source object to prevent id reuse.
    effective_seed_key = str(course_seed_key) if (course_specific_seeds and course_seed_key) else None
    if _noise_cache is not None and (
        _noise_cache.get("source") is not original_image
        or _noise_cache.get("course_seed_key") != effective_seed_key
    ):
        _noise_cache.clear()
        _noise_cache["source"] = original_image
        _noise_cache["course_seed_key"] = effective_seed_key
    seed_offset = _course_seed_offset(effective_seed_key)
    noise_images: List[Tuple[str, sitk.Image]] = []
    for noise_std in noise_levels:
        if noise_std > 0:
            noise_seed = np.random.SeedSequence(
                [42, 0, int(round(float(noise_std) * 1000.0)), *seed_offset]
            )
            noise_rng = np.random.Generator(np.random.PCG64(noise_seed))
            if _noise_cache is not None and noise_std in _noise_cache:
                noisy_image = _noise_cache[noise_std]
            else:
                noisy_image = add_noise_to_image(original_image, noise_std, rng=noise_rng)
                if _noise_cache is not None:
                    _noise_cache[noise_std] = noisy_image
        else:
            noisy_image = original_image
        noise_images.append((_ntcv_noise_suffix(noise_std), noisy_image))
    return noise_images


def _iter_ntcv_geometry_states(
    original_mask: sitk.Image,
    config: PerturbationConfig,
    volume_changes: List[float],
    translation_steps: int,
    contour_realizations: int,
    structure_name: str,
    *,
    course_seed_key: Optional[str] = None,
    _translation_realizations: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """Yield (identifier suffix, mask or geometric outcome) in grid order.

    States are produced one at a time; only the current translation's contour
    realizations are retained, so a caller that consumes each state before
    requesting the next never holds the whole geometry grid.
    """
    translation_vectors = [(0.0, 0.0, 0.0)]
    if config.max_translation_mm > 0 and translation_steps > 0:
        max_t = float(config.max_translation_mm)
        if translation_steps == 1:
            # Standard intensity translates along Z (superior-inferior) only.
            translation_vectors.extend([(0.0, 0.0, max_t), (0.0, 0.0, -max_t)])
        else:
            translation_vectors.extend([
                (max_t, 0.0, 0.0), (-max_t, 0.0, 0.0),
                (0.0, max_t, 0.0), (0.0, -max_t, 0.0),
                (0.0, 0.0, max_t), (0.0, 0.0, -max_t),
            ])

    contour_noise_mm = (
        float(config.contour_randomization_mm)
        if config.contour_randomization_mm > 0
        else (float(config.max_translation_mm) / 2.0 if config.max_translation_mm > 0 else 2.0)
    )
    seed_offset = (
        _course_seed_offset(course_seed_key)
        if bool(getattr(config, "course_specific_seeds", False)) and course_seed_key
        else ()
    )
    for translation_index, trans_vec in enumerate(translation_vectors):
        if any(trans_vec):
            translated_mask = translate_mask(original_mask, trans_vec)
            translation_outcome = None
            realized_vec: Optional[Tuple[float, float, float]] = None
            try:
                realized_vec = _validate_translated_mask(original_mask, translated_mask, trans_vec)
            except GeometricNotExtractable as exc:
                translation_outcome = exc.outcome
                if exc.outcome.reason_code == "translation_not_realizable":
                    raw_real = exc.outcome.evidence.get("realized_translation_mm")
                    if raw_real is not None:
                        realized_vec = tuple(float(v) for v in raw_real)
            trans_suffix = (
                f"_t{_format_ntcv_scalar(trans_vec[0])}"
                f"_{_format_ntcv_scalar(trans_vec[1])}"
                f"_{_format_ntcv_scalar(trans_vec[2])}"
            )
            if _translation_realizations is not None:
                _translation_realizations[trans_suffix] = {
                    "requested_translation_mm": [float(v) for v in trans_vec],
                    "realized_translation_mm": (
                        [float(v) for v in realized_vec] if realized_vec is not None else None
                    ),
                }
        else:
            translated_mask = original_mask
            trans_suffix = ""
            translation_outcome = None
            if _translation_realizations is not None:
                _translation_realizations[trans_suffix] = {
                    "requested_translation_mm": [0.0, 0.0, 0.0],
                    "realized_translation_mm": [0.0, 0.0, 0.0],
                }

        if translation_outcome is not None:
            for contour_index in range(contour_realizations + 1):
                contour_suffix = f"_c{contour_index}" if contour_index else ""
                for tau in volume_changes:
                    vol_suffix = _ntcv_volume_suffix(tau)
                    yield (f"{trans_suffix}{contour_suffix}{vol_suffix}", translation_outcome)
            continue

        contour_variants: List[Tuple[int, Any]] = [(0, translated_mask)]
        valid_masks: List[sitk.Image] = [translated_mask]
        for contour_index in range(1, contour_realizations + 1):
            contour_seed = np.random.SeedSequence(
                [42, 1, translation_index, contour_index, *seed_offset]
            )
            contour_rng = np.random.Generator(np.random.PCG64(contour_seed))
            randomized = None
            contour_outcome = None
            for _attempt in range(16):
                try:
                    candidate = randomize_contour(
                        translated_mask,
                        contour_noise_mm,
                        rng=contour_rng,
                    )
                except GeometricNotExtractable as exc:
                    contour_outcome = exc.outcome
                    break
                candidate_arr = sitk.GetArrayViewFromImage(candidate)
                if int(np.count_nonzero(candidate_arr)) < 5:
                    continue
                if any(
                    np.array_equal(
                        candidate_arr,
                        sitk.GetArrayViewFromImage(existing),
                    )
                    for existing in valid_masks
                ):
                    continue
                randomized = candidate
                break
            if contour_outcome is not None:
                contour_variants.append((contour_index, contour_outcome))
                continue
            if randomized is None:
                contour_variants.append((
                    contour_index,
                    GeometricNonmeasurement(
                        "contour_realization_unavailable",
                        {
                            "attempts": 16,
                            "contour_index": int(contour_index),
                            "contour_noise_mm": float(contour_noise_mm),
                            "minimum_voxels": 5,
                            "detail": (
                                f"could not generate unique contour realization "
                                f"{contour_index} for {structure_name} after 16 attempts"
                            ),
                        },
                    ),
                ))
                continue
            valid_masks.append(randomized)
            contour_variants.append((contour_index, randomized))

        for contour_index, contour_item in contour_variants:
            contour_suffix = f"_c{contour_index}" if contour_index > 0 else ""
            if isinstance(contour_item, GeometricNonmeasurement):
                for tau in volume_changes:
                    vol_suffix = _ntcv_volume_suffix(tau)
                    yield (f"{trans_suffix}{contour_suffix}{vol_suffix}", contour_item)
                continue
            for tau in volume_changes:
                vol_suffix = _ntcv_volume_suffix(tau)
                if abs(tau) < 1e-6:
                    final_mask = contour_item
                else:
                    final_mask = volume_adapt_mask(contour_item, tau)
                    if final_mask is None:
                        final_mask = volume_nonmeasurement(contour_item, tau)
                yield (f"{trans_suffix}{contour_suffix}{vol_suffix}", final_mask)
                del final_mask


def _ntcv_assemble(
    noise_images: List[Tuple[str, Any]],
    geometry_states: List[Tuple[str, Any]],
    config: PerturbationConfig,
    structure_name: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Cartesian noise x geometry grid keyed by perturbation identifier."""
    perturbed_masks = {}
    perturbed_images = {}
    for noise_suffix, noisy_image in noise_images:
        for geometry_suffix, final_mask in geometry_states:
            pert_id = f"ntcv{noise_suffix}{geometry_suffix}"
            if pert_id in perturbed_masks:
                raise RuntimeError(f"duplicate NTCV perturbation identifier: {pert_id}")
            perturbed_masks[pert_id] = final_mask
            perturbed_images[pert_id] = noisy_image

    pert_count = len(perturbed_masks)
    
    logger.info("Generated %d NTCV perturbations for %s (intensity=%s)",
                pert_count, structure_name, config.intensity)

    expected_count = expected_ntcv_perturbation_count(config)
    if len(perturbed_masks) != expected_count or len(perturbed_images) != expected_count:
        raise RuntimeError(
            f"incomplete NTCV grid for {structure_name}: generated "
            f"{len(perturbed_masks)} of {expected_count} perturbations"
        )

    return perturbed_masks, perturbed_images


# ============================================================================
# Radiomics Feature Extraction
# ============================================================================

def _coerce_scalar_feature_value(key: str, value: Any) -> Optional[float]:
    """Convert scalar PyRadiomics values, including zero-dimensional arrays."""

    if str(key).startswith("diagnostics_"):
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.ndarray) and value.size == 1 and np.issubdtype(
        value.dtype, np.number
    ):
        return float(value.item())
    return None


def _is_radiomics_feature_key(key: str) -> bool:
    return any(
        marker in str(key)
        for marker in (
            "_firstorder_", "_shape_", "_shape2D_", "_glcm_", "_glrlm_",
            "_glszm_", "_gldm_", "_ngtdm_",
        )
    )


def _order_robustness_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with rows in ROBUSTNESS_TABLE_ROW_ORDER, index reset."""
    columns = [column for column in ROBUSTNESS_TABLE_ROW_ORDER if column in frame.columns]
    if frame.empty or not columns:
        return frame.reset_index(drop=True)
    keys: Dict[str, Any] = {}
    for position, column in enumerate(columns):
        missing = frame[column].isna().to_numpy()
        keys[f"missing_{position}"] = missing
        keys[f"value_{position}"] = np.where(missing, "", frame[column].astype(str).to_numpy())
    ordering = pd.DataFrame(keys, index=frame.index)
    tied = frame.duplicated(subset=columns, keep=False).to_numpy()
    if tied.any():
        content = frame.loc[tied].apply(
            lambda row: json.dumps(
                {str(k): row[k] for k in sorted(frame.columns, key=str)},
                sort_keys=True, default=str,
            ),
            axis=1,
        )
        ordering["content"] = ""
        ordering.loc[tied, "content"] = content
    order = ordering.sort_values(by=list(ordering.columns), kind="mergesort").index
    return frame.loc[order].reset_index(drop=True)


ROBUSTNESS_RESOURCE_LIMIT_REASON = "resource_limit"
ROBUSTNESS_NO_SCALAR_FEATURES_REASON = "no_scalar_features"
_EMPTY_RESULT_EVIDENCE_FIELDS = (
    "extraction_arm",
    "extraction_status",
    "extraction_failure_kind",
    "roi_structural_code",
    "intensity_texture_disposition",
    "resource_guard_predicted_peak_bytes",
    "resource_guard_memory_budget_bytes",
)


def _empty_worker_result_failure(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Name the cause of a worker result that carries no scalar feature.

    ``resource_limit`` only when every arm record is the extractor's own
    resource-guard refusal; anything else is ``no_scalar_features``. The
    evidence is the records' disposition fields, never a feature value.
    """
    records = [dict(r) for r in (result.get("__records__") or []) if isinstance(r, Mapping)]
    evidence: Dict[str, Any] = {
        "record_count": len(records),
        "records": [
            {
                field: (None if record.get(field) is None else str(record.get(field)))
                for field in _EMPTY_RESULT_EVIDENCE_FIELDS
                if field in record
            }
            for record in records
        ],
    }
    resource_limited = bool(records) and all(
        str(record.get("extraction_failure_kind") or "") == ROBUSTNESS_RESOURCE_LIMIT_REASON
        for record in records
    )
    return {
        "reason_code": (
            ROBUSTNESS_RESOURCE_LIMIT_REASON
            if resource_limited
            else ROBUSTNESS_NO_SCALAR_FEATURES_REASON
        ),
        "evidence": evidence,
    }


def _feature_rows_from_worker_result(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Flatten one arm-aware worker result without dropping identity fields."""
    if "__nonmeasurement_rows__" in result:
        return [dict(row, robustness_attempts=result.get("robustness_attempts", 1),
                     robustness_retry_errors=json.dumps(result.get("robustness_retry_errors", [])))
                for row in result["__nonmeasurement_rows__"]]
    rows: List[Dict[str, Any]] = []
    for record in result.get("__records__", []):
        metadata = {
            "modality": record.get("modality", "CT"),
            "robustness_attempts": result.get("robustness_attempts", 1),
            "robustness_retry_errors": json.dumps(result.get("robustness_retry_errors", [])),
            "roi_name": result.get("roi_name", record.get("roi_name", "")),
            "perturbation_id": result.get("perturbation_id", ""),
            "extraction_arm": record.get("extraction_arm", ""),
            "measurement_type": record.get("measurement_type", ""),
            "perturbed_mask_identity": record.get(
                "perturbed_mask_identity", ""
            ),
            "roi_class": record.get("roi_class", ""),
            "roi_class_map_version": record.get("roi_class_map_version", ""),
            "roi_class_map_hash": record.get("roi_class_map_hash", ""),
            "effective_parameter_hash": record.get(
                "effective_parameter_hash", ""
            ),
            "configured_parameter_hash": record.get(
                "configured_parameter_hash", ""
            ),
            "run_identifier": record.get("run_identifier", ""),
        }
        metadata.update(
            {
                column: record.get(column, "")
                for column in ROBUSTNESS_SOURCE_IDENTITY_COLUMNS
            }
        )
        for key, value in record.items():
            if not _is_radiomics_feature_key(str(key)):
                continue
            scalar = _coerce_scalar_feature_value(str(key), value)
            if scalar is not None:
                rows.append(
                    {
                        **metadata,
                        "feature_name": str(key),
                        "value": scalar,
                    }
                )
    return rows


def _feature_declarations_from_records(
    records: Any,
) -> Dict[str, Dict[str, Any]]:
    """Per-arm producer declarations that may explain an absent feature.

    Returns only arms whose record declares something: a primary-arm
    below-minimum disposition after resegmentation, or undefined features.
    The long-format rows drop these record fields, so they travel beside the
    rows to the feature-set check.
    """
    from .radiomics_ct_contract import (
        PRIMARY_ARM,
        RADIOMICS_UNDEFINED_FEATURES_COLUMN,
        _parse_feature_name_list,
    )

    declarations: Dict[str, Dict[str, Any]] = {}
    for record in records or []:
        arm = str(record.get("extraction_arm", ""))
        disposition = str(record.get("intensity_texture_disposition") or "")
        undefined = sorted(
            _parse_feature_name_list(record.get(RADIOMICS_UNDEFINED_FEATURES_COLUMN))
        )
        below_minimum = (
            arm == PRIMARY_ARM
            and str(record.get("extraction_status") or "") == "success"
            and disposition in ROBUSTNESS_PRIMARY_BELOW_MINIMUM_REASONS
        )
        if not below_minimum and not undefined:
            continue
        evidence: Dict[str, Any] = {"intensity_texture_disposition": disposition}
        for column, kind in (
            ("resegment_after_count", int),
            ("observed_roi_dimensions_after_resegmentation", int),
            ("effective_resegment_lower_hu", float),
            ("effective_resegment_upper_hu", float),
        ):
            # The conda transport serializes NumPy scalars as text.
            try:
                number = float(record.get(column))
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                evidence[column] = kind(number)
        declarations[arm] = {
            "below_minimum": below_minimum,
            "intensity_texture_disposition": disposition,
            "undefined_features": undefined,
            "evidence": evidence,
        }
    return declarations


def _is_shape_feature_name(name: str) -> bool:
    from .radiomics_ct_contract import SHAPE_FEATURE_MARKERS

    return any(marker in str(name) for marker in SHAPE_FEATURE_MARKERS)


def _declare_not_evaluable_features(
    frame: pd.DataFrame,
    declarations: Mapping[Tuple[str, str], Mapping[str, Any]],
) -> pd.DataFrame:
    """Publish explained per-perturbation feature gaps as explicit rows.

    ``frame`` holds one ROI's rows; ``declarations`` maps (perturbation_id,
    extraction_arm) to :func:`_feature_declarations_from_records` output. The
    reference inventory of an arm is the union of the features its measured
    perturbations carry. A perturbation-arm missing part of it receives one
    ``feature_not_evaluable`` row per missing feature, carrying the identity
    of that perturbation-arm, no value, the reason code and the producer
    evidence. When any gap in the ROI is not fully explained, nothing is added
    and the caller's feature-set check fails exactly as before. A frame
    without gaps is returned unchanged (the same object).
    """
    from .radiomics_ct_contract import ALLOWED_UNDEFINED_FEATURE_SUFFIXES

    if frame.empty or not {"extraction_arm", "feature_name"} <= set(frame.columns):
        return frame
    if "robustness_status" in frame.columns:
        status = frame["robustness_status"].astype("string").fillna("measured")
    else:
        status = pd.Series("measured", index=frame.index, dtype="string")
    measured = frame.loc[status.eq("measured") & frame["feature_name"].notna()]
    if measured.empty:
        return frame
    keys = list(zip(
        measured["perturbation_id"].astype(str), measured["extraction_arm"].astype(str)
    ))
    present: Dict[Tuple[str, str], set] = {}
    templates: Dict[Tuple[str, str], Any] = {}
    for position, (key, name) in enumerate(zip(keys, measured["feature_name"].astype(str))):
        present.setdefault(key, set()).add(name)
        templates.setdefault(key, position)
    already_declared = frame.loc[status.eq(ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS)]
    for pid, arm, name in zip(
        already_declared["perturbation_id"].astype(str),
        already_declared["extraction_arm"].astype(str),
        already_declared["feature_name"].astype(str),
    ):
        present.setdefault((pid, arm), set()).add(name)

    new_rows: List[Dict[str, Any]] = []
    for arm in sorted({arm for _, arm in present}):
        reference = set().union(*(names for (_, a), names in present.items() if a == arm))
        for (pid, key_arm), names in sorted(present.items()):
            if key_arm != arm or names == reference:
                continue
            declaration = declarations.get((pid, arm))
            if declaration is None:
                return frame
            undefined = {
                name for name in declaration.get("undefined_features", ())
                if str(name).endswith(ALLOWED_UNDEFINED_FEATURE_SUFFIXES)
            }
            if (pid, arm) not in templates:
                return frame
            template = dict(measured.iloc[templates[(pid, arm)]])
            template.pop("value", None)
            for name in sorted(reference - names):
                if name in undefined:
                    reason = ROBUSTNESS_UNDEFINED_FEATURE_REASON
                    evidence = {"undefined_features": sorted(undefined)}
                elif declaration.get("below_minimum") and not _is_shape_feature_name(name):
                    reason = ROBUSTNESS_PRIMARY_BELOW_MINIMUM_REASONS[
                        declaration["intensity_texture_disposition"]
                    ]
                    evidence = dict(declaration.get("evidence") or {})
                else:
                    return frame
                new_rows.append({
                    **template,
                    "feature_name": name,
                    "value": np.nan,
                    "robustness_status": ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS,
                    "reason_code": reason,
                    ROBUSTNESS_FEATURE_EVALUABILITY_EVIDENCE_COLUMN: json.dumps(
                        evidence, sort_keys=True
                    ),
                })
    if not new_rows:
        return frame
    logger.warning(
        "Robustness %s: %d feature value(s) are not evaluable in %d "
        "perturbation-arm(s) by producer declaration (%s)",
        ", ".join(sorted({
            f"{row.get('segmentation_source')}/{row.get('roi_original_name')}"
            for row in new_rows
        })),
        len(new_rows),
        len({(row["perturbation_id"], row["extraction_arm"]) for row in new_rows}),
        ", ".join(sorted({row["reason_code"] for row in new_rows})),
    )
    return pd.concat([frame, pd.DataFrame(new_rows)], ignore_index=True)


def _validate_not_evaluable_feature_rows(
    not_evaluable: pd.DataFrame,
    measured: pd.DataFrame,
    context: str,
    *,
    expected_source_identity: Optional["RobustnessRoiIdentity"] = None,
) -> None:
    """Admit only well-formed, producer-explained feature gaps."""
    from .radiomics_ct_contract import ALLOWED_UNDEFINED_FEATURE_SUFFIXES, PRIMARY_ARM

    required = {"perturbation_id", "extraction_arm", "feature_name", "reason_code"}
    if not required <= set(not_evaluable.columns):
        raise RuntimeError(f"not-evaluable feature rows lack identity for {context}")
    if not_evaluable["value"].notna().any():
        raise RuntimeError(f"not-evaluable feature rows carry values for {context}")
    if not_evaluable["feature_name"].isna().any():
        raise RuntimeError(f"not-evaluable feature rows name no feature for {context}")
    measured_sets: Dict[Tuple[str, str], set] = {}
    for pid, arm, name in zip(
        measured["perturbation_id"].astype(str),
        measured["extraction_arm"].astype(str),
        measured["feature_name"].astype(str),
    ):
        measured_sets.setdefault((pid, arm), set()).add(name)
    seen: set = set()
    for row in not_evaluable.to_dict("records"):
        key = (str(row["perturbation_id"]), str(row["extraction_arm"]))
        name = str(row["feature_name"])
        reason = str(row["reason_code"])
        if key not in measured_sets:
            raise RuntimeError(
                f"not-evaluable feature row has no measured perturbation-arm for {context}/{key}"
            )
        if name in measured_sets[key] or (*key, name) in seen:
            raise RuntimeError(
                f"feature {name} is both measured and not evaluable for {context}/{key}"
            )
        seen.add((*key, name))
        if reason in ROBUSTNESS_PRIMARY_BELOW_MINIMUM_REASONS.values():
            if (
                key[1] != PRIMARY_ARM
                or _is_shape_feature_name(name)
                or any(not _is_shape_feature_name(m) for m in measured_sets[key])
            ):
                raise RuntimeError(
                    f"below-minimum not-evaluable row is inconsistent for {context}/{key}/{name}"
                )
        elif reason == ROBUSTNESS_UNDEFINED_FEATURE_REASON:
            if not name.endswith(ALLOWED_UNDEFINED_FEATURE_SUFFIXES):
                raise RuntimeError(
                    f"feature {name} has no approved undefined-value contract for {context}"
                )
        else:
            raise RuntimeError(f"invalid not-evaluable reason {reason!r} for {context}")
        if row.get("measurement_type") != ROBUSTNESS_MEASUREMENT_TYPE:
            raise RuntimeError(f"invalid not-evaluable measurement type for {context}/{key}")
        if expected_source_identity is not None:
            for column, value in expected_source_identity.as_dict().items():
                if str(row.get(column, "")) != value:
                    raise RuntimeError(
                        f"not-evaluable identity mismatch for {context}/{key}/{column}"
                    )


def _validate_extracted_feature_frame(
    frame, expected_perturbation_ids, context, *, expected_source_identity=None,
):
    from .robustness_watchdog import validate_technical_frame
    if "robustness_status" in frame and frame.robustness_status.eq("technical_failure").any():
        failed = frame.loc[frame.robustness_status.eq("technical_failure")]
        remaining = frame.loc[~frame.robustness_status.eq("technical_failure")]
        failed_ids = validate_technical_frame(failed, expected_perturbation_ids, context, expected_source_identity)
        if failed_ids & set(remaining.perturbation_id.astype(str)):
            raise RuntimeError(f"condition is both measured and technically failed for {context}")
        expected_perturbation_ids = set(expected_perturbation_ids) - failed_ids
        if not expected_perturbation_ids:
            if not remaining.empty:
                raise RuntimeError(f"unexpected results for {context}")
            return
        frame = remaining
    return _validate_nontechnical_feature_frame(
        frame, expected_perturbation_ids, context, expected_source_identity=expected_source_identity,
    )


def _validate_nontechnical_feature_frame(
    frame, expected_perturbation_ids, context, *, expected_source_identity=None,
):
    """Reconcile every requested condition with measured or proven impossible rows."""
    if "robustness_status" not in frame:
        return _validate_measured_feature_frame(
            frame, expected_perturbation_ids, context,
            expected_source_identity=expected_source_identity,
        )
    from .radiomics_ct_contract import CT_EXTRACTION_ARMS
    statuses = frame["robustness_status"].fillna("measured")
    if not set(statuses).issubset({
        "measured", "geometrically_impossible", ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS,
    }):
        raise RuntimeError(f"invalid robustness status for {context}")
    impossible = frame.loc[statuses == "geometrically_impossible"]
    measured = frame.loc[statuses == "measured"]
    not_evaluable = frame.loc[statuses == ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS]
    if not not_evaluable.empty:
        _validate_not_evaluable_feature_rows(
            not_evaluable, measured, context,
            expected_source_identity=expected_source_identity,
        )
    impossible_ids = set(impossible["perturbation_id"].astype(str))
    if not impossible_ids <= expected_perturbation_ids:
        raise RuntimeError(f"unexpected impossible conditions for {context}")
    if impossible_ids & set(measured["perturbation_id"].astype(str)):
        raise RuntimeError(f"condition is both measured and impossible for {context}")
    for pid, group in impossible.groupby("perturbation_id"):
        if len(group) != len(CT_EXTRACTION_ARMS) or set(group["extraction_arm"]) != set(CT_EXTRACTION_ARMS):
            raise RuntimeError(f"incomplete non-measurement arms for {context}/{pid}")
        if group["value"].notna().any() or group["feature_name"].notna().any():
            raise RuntimeError(f"non-measurement contains feature values for {context}/{pid}")
        if group["reason_code"].nunique() != 1 or group["geometry_evidence"].nunique() != 1:
            raise RuntimeError(f"discordant non-measurement arms for {context}/{pid}")
        for row in group.to_dict("records"):
            GeometricNonmeasurement(row["reason_code"], json.loads(row["geometry_evidence"]))
            if row.get("measurement_type") != ROBUSTNESS_MEASUREMENT_TYPE:
                raise RuntimeError(f"invalid non-measurement type for {context}/{pid}")
            if expected_source_identity is not None:
                for col, value in expected_source_identity.as_dict().items():
                    if str(row.get(col, "")) != value:
                        raise RuntimeError(f"non-measurement identity mismatch for {context}/{pid}/{col}")
    possible_ids = set(expected_perturbation_ids) - impossible_ids
    if possible_ids:
        _validate_measured_feature_frame(
            measured, possible_ids, context, expected_source_identity=expected_source_identity,
            not_evaluable=not_evaluable,
        )
    elif not measured.empty:
        raise RuntimeError(f"unexpected measured conditions for {context}")


def _validate_measured_feature_frame(
    frame: pd.DataFrame,
    expected_perturbation_ids: set[str],
    context: str,
    *,
    expected_source_identity: Optional[RobustnessRoiIdentity] = None,
    not_evaluable: Optional[pd.DataFrame] = None,
) -> None:
    """Fail closed when any perturbation or feature extraction is incomplete.

    ``not_evaluable`` holds validated ``feature_not_evaluable`` rows; their
    feature names count toward the perturbation-arm feature sets compared
    here, so a producer-explained gap is complete and any other gap is not.
    """
    if frame.empty:
        raise RuntimeError(f"no radiomics features were extracted for {context}")
    if "extraction_arm" in frame.columns:
        from .radiomics_ct_contract import CT_EXTRACTION_ARMS

        identity_columns = list(ROBUSTNESS_SOURCE_IDENTITY_COLUMNS) + list(
            ROBUSTNESS_PERTURBATION_IDENTITY_COLUMNS
        ) + ["extraction_arm"]
        missing_identity_columns = sorted(set(identity_columns) - set(frame.columns))
        if missing_identity_columns:
            raise RobustnessIdentityError(
                "CT robustness extraction lacks identity columns: "
                + ", ".join(missing_identity_columns)
            )
        normalized_identity = frame[identity_columns].astype(str).apply(
            lambda column: column.str.strip()
        )
        blank_identity = normalized_identity.apply(
            lambda column: column.eq("")
            | column.str.lower().isin({"nan", "none", "<na>"})
        )
        if bool(blank_identity.to_numpy().any()):
            raise RobustnessIdentityError(
                "CT robustness extraction has a blank arm-aware identity field"
            )
        measurement_types = set(normalized_identity["measurement_type"])
        if measurement_types != {ROBUSTNESS_MEASUREMENT_TYPE}:
            raise RobustnessIdentityError(
                "CT robustness rows have invalid measurement_type values: "
                f"{sorted(measurement_types)}"
            )
        invalid_perturbed_identity = ~normalized_identity[
            "perturbed_mask_identity"
        ].str.fullmatch(r"sha256:[0-9a-f]{64}")
        if bool(invalid_perturbed_identity.any()):
            raise RobustnessIdentityError(
                "CT robustness extraction has an invalid perturbed_mask_identity"
            )
        mask_identities_per_perturbation = frame.groupby("perturbation_id")[
            "perturbed_mask_identity"
        ].nunique(dropna=False)
        if bool(mask_identities_per_perturbation.ne(1).any()):
            raise RobustnessIdentityError(
                "CT robustness extraction maps one perturbation to multiple perturbed masks"
            )
        if expected_source_identity is not None:
            for column, expected_value in expected_source_identity.as_dict().items():
                observed = set(normalized_identity[column])
                if observed != {expected_value}:
                    raise RobustnessIdentityError(
                        f"CT robustness {column} disagrees with main radiomics for "
                        f"{context}: observed={sorted(observed)!r}, "
                        f"expected={expected_value!r}"
                    )

        expected_ids: set[Any] = {
            (perturbation_id, arm)
            for perturbation_id in expected_perturbation_ids
            for arm in CT_EXTRACTION_ARMS
        }
        observed_ids: set[Any] = set(
            zip(frame["perturbation_id"].astype(str), frame["extraction_arm"].astype(str))
        )
    else:
        expected_ids = set(expected_perturbation_ids)
        observed_ids = set(frame["perturbation_id"].astype(str))
    missing_ids = sorted(expected_ids - observed_ids)
    unexpected_ids = sorted(observed_ids - expected_ids)
    if missing_ids or unexpected_ids:
        raise RuntimeError(
            f"incomplete radiomics extraction for {context}: "
            f"missing perturbations/arms={missing_ids}, unexpected perturbations/arms={unexpected_ids}"
        )
    if not np.isfinite(frame["value"].to_numpy(dtype=float)).all():
        raise RuntimeError(f"non-finite radiomics values were extracted for {context}")

    group_columns = ["perturbation_id"]
    if "extraction_arm" in frame.columns:
        group_columns.append("extraction_arm")
    feature_sets = {
        tuple(str(value) for value in (key if isinstance(key, tuple) else (key,))):
        frozenset(group["feature_name"].astype(str))
        for key, group in frame.groupby(group_columns)
    }
    if any(not features for features in feature_sets.values()):
        raise RuntimeError(f"no scalar radiomics features were extracted for {context}")
    if not_evaluable is not None and not not_evaluable.empty:
        if "extraction_arm" not in frame.columns:
            raise RuntimeError(f"not-evaluable feature rows require CT arms for {context}")
        for key, group in not_evaluable.groupby(group_columns):
            key = tuple(str(value) for value in key)
            if key not in feature_sets:
                raise RuntimeError(
                    f"not-evaluable feature rows cite an unmeasured perturbation-arm "
                    f"for {context}: {key}"
                )
            feature_sets[key] = feature_sets[key] | frozenset(
                group["feature_name"].astype(str)
            )
    mismatched = []
    arms = (
        frame["extraction_arm"].astype(str).unique()
        if "extraction_arm" in frame.columns
        else [None]
    )
    for arm in arms:
        arm_sets = {
            key: features
            for key, features in feature_sets.items()
            if arm is None or key[-1] == arm
        }
        reference_features = next(iter(arm_sets.values()))
        mismatched.extend(
            key for key, features in arm_sets.items() if features != reference_features
        )
    if mismatched:
        raise RuntimeError(
            f"feature columns differ across perturbations for {context}: {sorted(mismatched)}"
        )


def extract_features_for_masks(
    image, masks, config, modality="CT", structure_name="", patient_id="",
    course_id="", perturbed_images=None, segmentation_source="Manual",
    run_identifier=None, source_identity=None, *, progress_root=None,
    progress_context=None,
) -> pd.DataFrame:
    if progress_root is None:
        return _extract_features_for_masks_uncached(image, masks, config, modality,
            structure_name, patient_id, course_id, perturbed_images,
            segmentation_source, run_identifier, source_identity)
    from .acquisition_scale import image_hu_verification_status
    from .extraction_progress import (BoundItem, image_identity, radiomics_settings,
        pack_frame, unpack_frame, restamp, code_manifest)
    progress_payload = (
        progress_context
        if progress_context is not None
        else getattr(config, "radiomics_robustness_config", None)
    )
    settings = radiomics_settings(config)
    frames, failures, declarations = [], {}, {}
    for condition, mask in masks.items():
        current_image = (perturbed_images or {}).get(condition, image)
        item = BoundItem(progress_root,
            [source_identity.as_dict() if source_identity else [patient_id, course_id,
             segmentation_source, structure_name], condition, "paired_ct_arms"],
            {"configuration": settings, "source": progress_payload},
            {"image": image_identity(current_image), "mask": image_identity(mask),
             "ct_hu": image_hu_verification_status(current_image)},
            code=code_manifest(("radiomics_robustness.py",)))
        cached = item.load()
        if cached is None:
            from copy import copy
            extraction_config = copy(config)
            extraction_config._robustness_progress_root = progress_root
            extraction_config._robustness_progress_context = progress_payload
            frame = _extract_features_for_masks_uncached(image, {condition: mask},
                extraction_config, modality, structure_name, patient_id, course_id,
                {condition: current_image}, segmentation_source, run_identifier, source_identity,
                _defer_feature_validation=True)
            if not frame.attrs.get("identity_failures"):
                item.commit(pack_frame(frame))
        else:
            from .radiomics_ct_contract import current_code_revision

            current = {"code_revision": current_code_revision()}
            if run_identifier:
                current["run_identifier"] = run_identifier
            frame = unpack_frame(restamp(cached, current))
            for column in current.keys() & set(frame.columns):
                frame[column] = current[column]
        failures.update(frame.attrs.get("identity_failures", {}))
        for pid, arm, declaration in frame.attrs.get("feature_declarations", []):
            declarations[(pid, arm)] = declaration
        frame.attrs.clear()
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined = _declare_not_evaluable_features(combined, declarations)
    valid = set(masks)
    if valid:
        _validate_extracted_feature_frame(combined, valid, structure_name,
                                          expected_source_identity=source_identity)
    combined.attrs["identity_failures"] = failures
    return combined


def _extract_features_for_masks_uncached(
    image: sitk.Image,
    masks: Dict[str, sitk.Image],
    config: PipelineConfig,
    modality: str = "CT",
    structure_name: str = "",
    patient_id: str = "",
    course_id: str = "",
    perturbed_images: Optional[Dict[str, sitk.Image]] = None,
    segmentation_source: str = "Manual",
    run_identifier: Optional[str] = None,
    source_identity: Optional[RobustnessRoiIdentity] = None,
    *, _defer_feature_validation: bool = False,
) -> pd.DataFrame:
    """
    Extract radiomics features for multiple mask variants.

    Args:
        image: CT/MR image (base image)
        masks: Dictionary of {perturbation_id: mask}
        config: Pipeline configuration
        modality: "CT" or "MR"
        structure_name: ROI name
        patient_id: Patient identifier
        course_id: Course identifier
        perturbed_images: Optional dictionary of {perturbation_id: perturbed_image} for noise perturbations
        source_identity: Original CT ROI identity from ``radiomics_ct.parquet``

    Returns:
        Tidy DataFrame with columns [patient_id, course_id, structure, perturbation_id, feature_name, value]
    """
    from .radiomics import _extractor, _get_params_file

    rows = []

    if modality == "CT" and source_identity is None:
        raise RuntimeError(
            f"CT robustness identity is unavailable for "
            f"{segmentation_source}/{structure_name}"
        )

    # Check once whether we need the conda fallback
    ext_probe = _extractor(config, modality)
    use_conda = ext_probe is None

    if modality == "CT":
        identity_failures: Dict[str, str] = {}
        from .radiomics_ct_contract import (
            CT_EXTRACTION_ARMS,
            PRIMARY_ARM,
            classify_ct_roi,
            current_code_revision,
            extract_ct_roi_arms,
            load_custom_structure_provenance,
            new_run_identifier,
        )

        assert source_identity is not None
        expected_context = {
            "patient_id": patient_id,
            "course_id": course_id,
            "segmentation_source": segmentation_source,
            "roi_original_name": structure_name,
        }
        mismatches = [
            f"{column}={getattr(source_identity, column)!r} expected {value!r}"
            for column, value in expected_context.items()
            if getattr(source_identity, column) != str(value)
        ]
        if mismatches:
            raise RuntimeError(
                "CT robustness source identity does not match extraction context: "
                + "; ".join(mismatches)
            )
        perturbed_mask_identities = {
            perturbation_id: _perturbed_mask_identity(mask)
            for perturbation_id, mask in masks.items()
        }

        params_path = _get_params_file(config, "CT")
        custom_path = getattr(config, "custom_structures_config", None)
        decision = classify_ct_roi(
            segmentation_source,
            structure_name,
            custom_provenance=(
                load_custom_structure_provenance(Path(custom_path))
                if segmentation_source == "Custom" and custom_path
                else None
            ),
        )
        configured_hashes = _configured_ct_parameter_hashes(params_path, decision)
        shared_run_id = run_identifier or new_run_identifier()
        feature_declarations: Dict[Tuple[str, str], Dict[str, Any]] = {}

        def _append_records(records: List[Dict[str, Any]], perturbation_id: str) -> None:
            for arm, declaration in _feature_declarations_from_records(records).items():
                feature_declarations[(perturbation_id, arm)] = declaration
            for record in records:
                for column, expected_value in source_identity.as_dict().items():
                    observed_value = str(record.get(column) or "").strip()
                    if observed_value != expected_value:
                        raise RobustnessIdentityError(
                            f"CT robustness worker {column} disagrees with main "
                            f"radiomics for {segmentation_source}/{structure_name}: "
                            f"observed={observed_value!r}, expected={expected_value!r}"
                        )
                metadata = {
                    **source_identity.as_dict(),
                    "modality": "CT",
                    "structure": structure_name,
                    "perturbation_id": perturbation_id,
                    "measurement_type": ROBUSTNESS_MEASUREMENT_TYPE,
                    "perturbed_mask_identity": perturbed_mask_identities[
                        perturbation_id
                    ],
                    "extraction_arm": record.get("extraction_arm", ""),
                    "roi_class": record.get("roi_class", ""),
                    "roi_map_version": record.get("roi_map_version", ""),
                    "roi_map_hash": record.get("roi_map_hash", ""),
                    "effective_parameter_hash": record.get("effective_parameter_hash", ""),
                    "configured_parameter_hash": record.get("configured_parameter_hash", ""),
                    "run_identifier": record.get("run_identifier", ""),
                }
                for key, value in record.items():
                    if not _is_radiomics_feature_key(str(key)):
                        continue
                    scalar = _coerce_scalar_feature_value(str(key), value)
                    if scalar is not None:
                        rows.append({**metadata, "feature_name": str(key), "value": scalar})

        if use_conda:
            from .radiomics_conda import extract_radiomics_batch_with_conda, check_radiomics_env
            if not check_radiomics_env():
                raise RuntimeError(
                    "radiomics conda environment is unavailable; robustness extraction cannot continue"
                )
            tmp_dir = tempfile.mkdtemp(prefix="rtpipe_robust_batch_")
            try:
                from .acquisition_scale import image_hu_verification_status

                hu_cache: Dict[int, Dict[str, Any]] = {}
                batch_tasks = []
                for perturbation_id, mask in masks.items():
                    current_image = (
                        perturbed_images.get(perturbation_id, image)
                        if perturbed_images else image
                    )
                    ct_hu = hu_cache.get(id(current_image))
                    if ct_hu is None:
                        ct_hu = image_hu_verification_status(current_image)
                        hu_cache[id(current_image)] = ct_hu
                    image_path = Path(tmp_dir) / f"image_{len(batch_tasks)}.nrrd"
                    mask_path = Path(tmp_dir) / f"mask_{len(batch_tasks)}.nrrd"
                    sitk.WriteImage(current_image, str(image_path))
                    sitk.WriteImage(sitk.Cast(mask, sitk.sitkUInt8), str(mask_path))
                    batch_tasks.append({
                        "image_path": str(image_path),
                        "mask_path": str(mask_path),
                        "roi_name": f"{structure_name}/{perturbation_id}",
                        "robustness_perturbation_id": perturbation_id,
                        "dual_arm_ct": True,
                        "roi_class_decision": {
                            "roi_class": decision.roi_class,
                            "map_version": decision.map_version,
                            "map_hash": decision.map_hash,
                            "map_entry_source": decision.map_entry_source,
                            "adjudication_status": decision.adjudication_status,
                            "primary_resegment_range_hu": decision.primary_resegment_range_hu,
                            "primary_intensity_texture_disposition": decision.primary_intensity_texture_disposition,
                            "feature_publication_policy": decision.feature_publication_policy,
                        },
                        "metadata": {
                            **source_identity.as_dict(),
                            "roi_name": structure_name,
                            "modality": "CT",
                            "_ct_hu_verified": bool(ct_hu["hu_verified"]),
                            "_ct_hu_status": str(ct_hu["status"]),
                            "_ct_hu_detail": str(ct_hu["detail"]),
                        },
                        "run_identifier": shared_run_id,
                        "code_revision": current_code_revision(),
                        "native_voxel_count": int(np.count_nonzero(sitk.GetArrayViewFromImage(mask))),
                        "required": False,
                        "configured_parameter_hashes": configured_hashes,
                    })
                batch_results = extract_radiomics_batch_with_conda(
                    batch_tasks,
                    str(params_path) if params_path else None,
                    timeout_per_roi=120,
                )
                indexed_results = {}
                for result in batch_results:
                    if not isinstance(result, dict):
                        raise RuntimeError("robustness conda worker returned no result")
                    index = result.get("__task_index__")
                    if not isinstance(index, int) or index in indexed_results:
                        raise RuntimeError("robustness conda result has missing or duplicate task identity")
                    indexed_results[index] = result
                if set(indexed_results) != set(range(len(batch_tasks))):
                    raise RuntimeError("incomplete robustness conda task results")
                for index, task in enumerate(batch_tasks):
                    result = indexed_results[index]
                    if result.get("__status__") != "success":
                        raise RuntimeError(
                            f"robustness extraction failed for {task['roi_name']}: "
                            f"{result.get('__error__', result.get('__reason__', 'unknown error'))}"
                        )
                    perturbation_id = task["robustness_perturbation_id"]
                    if "__nonmeasurement__" in result:
                        outcome = GeometricNonmeasurement(**result["__nonmeasurement__"])
                        rows.extend(nonmeasurement_rows(
                            outcome, source_identity.as_dict(), perturbation_id,
                            shared_run_id, mask_identity=perturbed_mask_identities[perturbation_id],
                        ))
                        continue
                    try:
                        _append_records(result["__records__"], perturbation_id)
                    except RobustnessIdentityError as exc:
                        identity_failures[perturbation_id] = str(exc)
                        logger.warning(
                            "Excluding robustness perturbation %s/%s for identity failure: %s",
                            structure_name,
                            perturbation_id,
                            exc,
                        )
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            from .radiomics import build_ct_extractor_from_params

            def _factory():
                return build_ct_extractor_from_params(params_path, modality="CT")

            for perturbation_id, mask in masks.items():
                current_image = (
                    perturbed_images.get(perturbation_id, image)
                    if perturbed_images else image
                )
                try:
                    records = extract_ct_roi_arms(
                        current_image, mask, factory=_factory, decision=decision,
                        common_metadata={**source_identity.as_dict(), "roi_name": structure_name, "modality": "CT"},
                        run_identifier=shared_run_id, code_revision=current_code_revision(),
                        native_voxel_count=int(np.count_nonzero(sitk.GetArrayViewFromImage(mask))),
                        required=False, configured_parameter_hashes=configured_hashes,
                        progress_root=getattr(config, "_robustness_progress_root", None),
                        progress_context=getattr(config, "_robustness_progress_context", None),
                    )
                except (TimeoutError, MemoryError):
                    raise
                except Exception:
                    outcome = extraction_nonmeasurement(current_image, mask, _factory)
                    if outcome is None:
                        raise
                    rows.extend(nonmeasurement_rows(
                        outcome, source_identity.as_dict(), perturbation_id,
                        shared_run_id, mask_identity=perturbed_mask_identities[perturbation_id],
                    ))
                    continue
                from .radiomics_robustness_outcomes import returned_geometry_nonmeasurement
                outcome = returned_geometry_nonmeasurement(records, current_image, mask, _factory)
                if outcome is not None:
                    rows.extend(nonmeasurement_rows(
                        outcome, source_identity.as_dict(), perturbation_id,
                        shared_run_id, mask_identity=perturbed_mask_identities[perturbation_id],
                    ))
                    continue
                try:
                    _append_records(records, perturbation_id)
                except RobustnessIdentityError as exc:
                    identity_failures[perturbation_id] = str(exc)
                    logger.warning(
                        "Excluding robustness perturbation %s/%s for identity failure: %s",
                        structure_name,
                        perturbation_id,
                        exc,
                    )
        if identity_failures:
            from .robustness_watchdog import technical_rows

            rows = [
                row
                for row in rows
                if str(row.get("perturbation_id", "")) not in identity_failures
            ]
            for pert_id, reason_detail in identity_failures.items():
                feature_declarations = {
                    k: v for k, v in feature_declarations.items() if k[0] != pert_id
                }
                rows.extend(technical_rows(
                    {
                        "__technical_failure__": {
                            "reason_code": "perturbation_identity_validation_failed",
                            "evidence": {"reason_detail": str(reason_detail)},
                        },
                        "roi_name": structure_name,
                        "perturbation_id": pert_id,
                    },
                    source_identity.as_dict(),
                    shared_run_id,
                    perturbed_mask_identities[pert_id],
                    {
                        "configured_parameter_hashes": configured_hashes,
                        "code_revision": current_code_revision(),
                    },
                ))
        frame = pd.DataFrame(rows)
        if not _defer_feature_validation:
            frame = _declare_not_evaluable_features(frame, feature_declarations)
        if _defer_feature_validation:
            frame.attrs["feature_declarations"] = [[pid, arm, declaration]
                for (pid, arm), declaration in feature_declarations.items()]
        valid_perturbations = set(masks)
        if valid_perturbations and not _defer_feature_validation:
            _validate_extracted_feature_frame(
                frame,
                valid_perturbations,
                structure_name,
                expected_source_identity=source_identity,
            )
        frame.attrs["identity_failures"] = dict(identity_failures)
        return frame

    if use_conda:
        from .radiomics_conda import extract_radiomics_batch_with_conda, check_radiomics_env
        if not check_radiomics_env():
            raise RuntimeError(
                "radiomics conda environment is unavailable; "
                "robustness extraction cannot continue"
            )
        params_file = _get_params_file(config, modality)
        params_file_str = str(params_file) if params_file else None
        logger.info(
            "Using conda-based batch radiomics for robustness (%d perturbations for %s)",
            len(masks), structure_name,
        )

        # Batch approach: save all images/masks to temp files, extract in single subprocess
        tmp_dir = tempfile.mkdtemp(prefix="rtpipe_robust_batch_")
        try:
            batch_tasks = []

            # Cache unique images to avoid writing duplicates
            image_cache: Dict[int, str] = {}  # id(sitk_image) -> file path

            for pert_id, mask in masks.items():
                current_image = perturbed_images.get(pert_id, image) if perturbed_images else image
                img_id = id(current_image)

                if img_id not in image_cache:
                    img_path = os.path.join(tmp_dir, f"img_{len(image_cache)}.nrrd")
                    sitk.WriteImage(current_image, img_path)
                    image_cache[img_id] = img_path

                mask_path = os.path.join(tmp_dir, f"mask_{len(batch_tasks)}.nrrd")
                sitk.WriteImage(sitk.Cast(mask, sitk.sitkUInt8), mask_path)

                batch_tasks.append({
                    "image_path": image_cache[img_id],
                    "mask_path": mask_path,
                    "roi_name": f"{structure_name}/{pert_id}",
                })

            logger.info(
                "Saved %d perturbation files (%d unique images) for %s; "
                "starting batch conda extraction",
                len(batch_tasks), len(image_cache), structure_name,
            )

            batch_results = extract_radiomics_batch_with_conda(
                tasks=batch_tasks,
                params_file=params_file_str,
                timeout_per_roi=120,
            )

            for result in batch_results:
                if result is None:
                    continue
                status = result.get("__status__", "")
                # Extract pert_id from __roi_name__ (format: "structure/pert_id")
                # instead of positional indexing to avoid misattribution
                # if batch output lines are dropped or unparseable.
                roi_name = result.get("__roi_name__", "")
                if "/" in roi_name:
                    pert_id = roi_name.split("/", 1)[1]
                else:
                    logger.debug(
                        "Batch result missing valid __roi_name__: %r", roi_name,
                    )
                    continue
                if status != "success":
                    logger.debug(
                        "Batch extraction %s for %s/%s: %s",
                        status, structure_name, pert_id,
                        result.get("__error__", result.get("__reason__", "")),
                    )
                    continue
                for key, value in result.items():
                    if key.startswith("__"):
                        continue
                    if isinstance(value, (int, float)):
                        rows.append({
                            "patient_id": patient_id,
                            "course_id": course_id,
                            "modality": modality,
                            "structure": structure_name,
                            "perturbation_id": pert_id,
                            "feature_name": str(key),
                            "value": float(value),
                        })
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        frame = pd.DataFrame(rows)
        _validate_extracted_feature_frame(frame, set(masks), structure_name)
        return frame

    # Direct PyRadiomics path (NumPy 1.x) — reuse single extractor instance
    ext = _extractor(config, modality)
    if ext is None:
        raise RuntimeError(f"no radiomics extractor is available for {structure_name}")

    for pert_id, mask in masks.items():
        try:
            current_image = perturbed_images.get(pert_id, image) if perturbed_images else image
            result = ext.execute(current_image, mask)

            for key, value in result.items():
                scalar_value = _coerce_scalar_feature_value(str(key), value)
                if scalar_value is not None:
                    rows.append({
                        "patient_id": patient_id,
                        "course_id": course_id,
                        "modality": modality,
                        "structure": structure_name,
                        "perturbation_id": pert_id,
                        "feature_name": str(key),
                        "value": scalar_value,
                    })
        except Exception as e:
            raise RuntimeError(
                f"feature extraction failed for {structure_name}/{pert_id}: {e}"
            ) from e

    frame = pd.DataFrame(rows)
    _validate_extracted_feature_frame(frame, set(masks), structure_name)
    return frame


# ============================================================================
# Robustness Metrics Computation
# ============================================================================

_PINGOUIN_OPTIONS_LOCK = Lock()
_ICC_TYPE_ALIASES = {
    "ICC1": "ICC(1,1)",
    "ICC2": "ICC(A,1)",
    "ICC3": "ICC(C,1)",
    "ICC1k": "ICC(1,k)",
    "ICC2k": "ICC(A,k)",
    "ICC3k": "ICC(C,k)",
}


def _icc_mean_squares(ratings: np.ndarray, consistency: bool):
    offsets = ratings[0].astype(np.longdouble)
    differences = ratings.astype(np.longdouble) - offsets
    span = np.max(np.abs(differences), axis=0)
    # Subtract in decimal when the float spacing at a rater offset is material
    # and the round-trip values lie on a much coarser decimal grid.
    offset_precision = np.abs(offsets) * np.finfo(ratings.dtype).eps
    at_risk = np.flatnonzero((span > 0) & (offset_precision > 1e-9 * span))
    decimal_offsets = False
    if at_risk.size:
        from decimal import Context, Decimal

        decimal_context = Context(prec=34)
        for column in at_risk:
            values = [Decimal(str(value)) for value in ratings[:, column]]
            decimal_step = 10.0 ** min(value.as_tuple().exponent for value in values)
            if decimal_step <= 16 * offset_precision[column]:
                continue
            origin = values[0]
            differences[:, column] = [
                str(decimal_context.subtract(value, origin)) for value in values
            ]
            decimal_offsets = True

    n, k = ratings.shape
    column_means = differences.mean(axis=0)
    centered = differences - column_means
    subject_effect = centered.mean(axis=1)
    residual = centered - subject_effect[:, None]
    ms_rater = np.longdouble(0)
    if not consistency:
        rater_effect = (offsets - offsets[0]) + column_means
        ms_rater = n * np.sum((rater_effect - rater_effect.mean()) ** 2) / (k - 1)
    ms_subject = k * np.sum(subject_effect**2) / (n - 1)
    ms_error = np.sum(residual**2) / ((n - 1) * (k - 1))
    return ms_subject, ms_rater, ms_error, decimal_offsets


def _icc_from_mean_squares(icc_type, n, k, ms_subject, ms_rater, ms_error, ci):
    """Pingouin's McGraw-Wong formulas, expressed without ratios to MS error."""
    from scipy.stats import f

    subject_df = n - 1
    error_df = subject_df * (k - 1)
    average = icc_type.endswith(",k)")
    if icc_type.startswith("ICC(A,"):
        subject = n * ms_subject
        error = n * ms_error
        adjustment = (
            ms_rater - ms_error if average else
            k * ms_rater + (k * n - k - n) * ms_error
        )
        if ci:
            # McGraw-Wong's effective degrees of freedom. Multiplying through
            # by MS error and collecting terms also handles zero error.
            rater_term = (ms_subject - ms_error) * ms_rater
            error_term = (subject_df * ms_subject + ms_rater) * ms_error
            ratio = np.hypot(np.sqrt(subject_df) * rater_term, error_term)
            numerator = ms_subject * (ms_rater + subject_df * ms_error)
            error_df = float(error_df * (numerator / ratio) ** 2) if ratio else np.nan
    else:
        subject = ms_subject
        error = ms_error
        if icc_type.startswith("ICC(1,"):
            error_df = n * (k - 1)
            error = (ms_rater + (n - 1) * ms_error) / n
        adjustment = 0 if average else (k - 1) * error

    def estimate(error_multiplier):
        denominator = subject + error_multiplier * adjustment
        if not np.isfinite(denominator) or denominator <= 0:
            return np.nan
        return float((subject - error_multiplier * error) / denominator)

    icc = estimate(1)
    if not ci:
        return icc, np.nan, np.nan
    if error == 0 and adjustment == 0:
        return icc, icc, icc
    lower_factor, upper_factor = f.ppf(0.975, [subject_df, error_df], [error_df, subject_df])
    if not np.isfinite([lower_factor, upper_factor]).all():
        return icc, np.nan, np.nan
    return icc, estimate(lower_factor), estimate(1 / upper_factor)


def _unrounded_pingouin_icc(pg, df, icc_type):
    # Serialize RTpipeline callers so each call restores its option snapshot.
    with _PINGOUIN_OPTIONS_LOCK:
        previous_options = pg.options.copy()
        try:
            for key in previous_options:
                if key.startswith(("round.row.", "round.column.", "round.cell.")):
                    pg.options[key] = None
            pg.options["round"] = None
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                table = pg.intraclass_corr(
                    data=df, targets="subject", raters="rater", ratings="value", nan_policy="raise",
                )
        finally:
            pg.options.clear()
            pg.options.update(previous_options)
    old_type = next(key for key, value in _ICC_TYPE_ALIASES.items() if value == icc_type)
    row = table.loc[table["Type"].isin([icc_type, old_type])].iloc[0]
    ci_column = "CI95%" if "CI95%" in row.index else "CI95"
    return (float(row["ICC"]), *map(float, row[ci_column]))


def compute_icc_pingouin(
    df: pd.DataFrame,
    icc_config: ICCConfig,
) -> Dict[str, float]:
    """
    Compute ICC and optional 95% limits using Pingouin's formulas.

    Args:
        df: DataFrame with columns ['subject', 'rater', 'value']
        icc_config: ICC configuration

    Returns:
        The ICC, its limits and subject counts. Undefined results are NaN
        with a logged reason. If ci is disabled, both limits are NaN.
    """
    import pingouin as pg

    # --- C1 fix: detect unbalanced data before ICC computation ---
    # Pingouin's nan_policy="omit" performs listwise deletion, dropping entire
    # subjects when ANY rater value is missing. This silently biases ICC upward
    # (surviving subjects are easier cases). We detect and report this explicitly.
    n_raters_expected = df["rater"].nunique()
    subject_counts = df.groupby("subject")["rater"].nunique()
    complete_subjects = (subject_counts == n_raters_expected).sum()
    total_subjects = len(subject_counts)
    incomplete_subjects = total_subjects - complete_subjects
    drop_pct = (incomplete_subjects / total_subjects * 100) if total_subjects > 0 else 0

    if incomplete_subjects > 0:
        logger.warning(
            "ICC: %d/%d subjects (%.1f%%) have missing perturbations and will be "
            "dropped by listwise deletion. ICC may be biased upward.",
            incomplete_subjects, total_subjects, drop_pct,
        )
        if drop_pct > 10:
            logger.warning(
                "ICC: >10%% subjects dropped — consider using ICC2 (two-way random) "
                "or mixed-effects models for unbalanced designs."
            )

    # Use only complete cases to make the listwise deletion explicit
    # (rather than relying on Pingouin's silent nan_policy="omit")
    if incomplete_subjects > 0:
        complete_subject_ids = subject_counts[subject_counts == n_raters_expected].index
        df_balanced = df[df["subject"].isin(complete_subject_ids)].copy()
        if df_balanced["subject"].nunique() < 2:
            logger.warning("ICC: fewer than 2 complete subjects remain after dropping incomplete cases")
            return {
                "icc": np.nan, "icc_ci95_low": np.nan, "icc_ci95_high": np.nan,
                "n_subjects_dropped": int(incomplete_subjects),
                "n_subjects_complete": int(complete_subjects),
            }
    else:
        df_balanced = df

    # Pingouin 0.6 renamed the historical ICC1/2/3 labels while retaining
    # the same Shrout-Fleiss/McGraw-Wong estimands.
    icc_type = _ICC_TYPE_ALIASES.get(icc_config.icc_type, icc_config.icc_type)
    if icc_type not in _ICC_TYPE_ALIASES.values():
        raise ValueError(
            f"Requested ICC type {icc_config.icc_type!r} not found in Pingouin results"
        )
    undefined = {
        "icc": np.nan, "icc_ci95_low": np.nan, "icc_ci95_high": np.nan,
        "n_subjects_dropped": int(incomplete_subjects),
        "n_subjects_complete": int(complete_subjects),
    }
    wide = df_balanced.pivot_table(index="subject", columns="rater", values="value", observed=True)
    if wide.isna().any().any():
        raise ValueError("Either missing values are present in data or data are unbalanced.")
    ratings = wide.to_numpy(dtype=float)
    n, k = ratings.shape
    if n < 2 or k < 2:
        logger.warning("ICC undefined: at least two subjects and two raters are required")
        return undefined
    if not np.isfinite(ratings).all():
        logger.warning("ICC undefined: ratings must be finite")
        return undefined

    if np.all(ratings == ratings[:, :1]):
        if np.all(ratings[:, 0] == ratings[0, 0]):
            logger.warning("ICC undefined: all ratings are constant")
            return undefined
        icc = 1.0
        low = high = 1.0 if icc_config.ci else np.nan
    else:
        ms_subject, ms_rater, ms_error, decimal_offsets = _icc_mean_squares(
            ratings, consistency=icc_type.startswith("ICC(C,"),
        )
        # The formulas are scale-invariant. Normalize before products or
        # ratios of mean squares.
        scale = max(ms_subject, ms_rater, ms_error)
        if not np.isfinite(scale) or scale == 0:
            logger.warning("ICC undefined: mean squares are nonfinite or all zero")
            return undefined
        icc, low, high = _icc_from_mean_squares(
            icc_type, n, k, ms_subject / scale, ms_rater / scale, ms_error / scale, icc_config.ci,
        )
        if not np.isfinite(icc) or icc > 1.0:
            logger.warning("%s undefined: mean squares yield no finite ICC at or below 1", icc_type)
            return undefined
        if icc_config.ci and not (np.isfinite([low, high]).all() and low <= icc <= high <= 1.0):
            logger.warning("%s undefined: the mean squares yield no finite interval containing the ICC",
                           icc_type)
            return undefined

        # Retain Pingouin's last-bit values on ordinary inputs when the stable
        # calculation confirms the requested results to 1e-12.
        if not decimal_offsets and 1e-100 <= np.max(np.abs(ratings)) <= 1e100:
            pg_icc, pg_low, pg_high = _unrounded_pingouin_icc(pg, df_balanced, icc_type)
            if not icc_config.ci and pg_icc <= 1.0 and abs(pg_icc - icc) <= 1e-12:
                icc = pg_icc
            elif icc_config.ci and (
                np.isfinite([pg_low, pg_icc, pg_high]).all()
                and pg_low <= pg_icc <= pg_high <= 1.0
                and np.allclose([pg_icc, pg_low, pg_high], [icc, low, high], rtol=0, atol=1e-12)
            ):
                icc, low, high = pg_icc, pg_low, pg_high

    return {**undefined, "icc": icc, "icc_ci95_low": low, "icc_ci95_high": high}


def compute_cov(values: np.ndarray) -> float:
    """Compute CoV after the caller establishes relative-scale suitability.

    The numeric guard cannot establish measurement-scale semantics. It rejects
    nonfinite, zero, or negative perturbation values, which cannot support the
    implemented relative-dispersion calculation, instead of converting them
    into a deceptively finite absolute-mean CoV.
    """
    if len(values) < 2:
        return np.nan

    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        return np.nan

    mean_val = np.mean(values)
    if abs(mean_val) < 1e-10:
        return np.nan

    std_val = np.std(values, ddof=1)
    return float((std_val / abs(mean_val)) * 100.0)


def compute_qcd(values: np.ndarray) -> float:
    """Compute QCD after the caller establishes relative-scale suitability."""
    if len(values) < 4:
        return np.nan

    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        return np.nan

    q1, q3 = np.percentile(values, [25, 75])

    if abs(q1 + q3) < 1e-10:
        return np.nan

    return float((q3 - q1) / (q3 + q1))


def summarize_feature_stability(
    df_long: pd.DataFrame,
    config: RobustnessConfig,
    group_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute per-feature robustness metrics (ICC, CoV, QCD) and classify robustness.

    This exploratory package summary reports fixed-grid perturbation stability.
    Study analysis O7 uses a separate specification and implementation.

    Args:
        df_long: Tidy DataFrame with columns [patient_id, course_id, structure, segmentation_source,
                 perturbation_id, feature_name, value]
        config: Robustness configuration

    Returns:
        DataFrame with one row per (structure, segmentation_source, feature_name) containing metrics and robustness label

    Not-evaluable rule. ICC, CoV and QCD here assume every subject contributes
    a value under every perturbation. When any subject in a group has a
    ``feature_not_evaluable`` or ``geometrically_impossible`` row, no metric is
    computed for that group: subjects are not dropped, values are not imputed,
    and varying perturbation sets are never pooled. The group is reported with
    NaN metrics, ``robustness_label``/``cov_status``/``qcd_status`` = ``not_evaluable``,
    ``evaluability_reason`` naming the declared reason codes, and
    ``n_subjects_not_evaluable``. Undefined (NaN) ICC is likewise classified as
    ``not_evaluable`` (never ``"poor"``). Those two columns appear only when at
    least one group is affected, so unaffected summaries are unchanged.
    """
    if "robustness_status" in df_long and df_long.robustness_status.eq("technical_failure").any():
        raise RuntimeError("technical robustness failures require recovery before aggregation")
    if not df_long.index.is_unique:
        df_long = df_long.reset_index(drop=True)
    impossible_rows = (
        df_long["robustness_status"].astype("string").fillna("measured").eq("geometrically_impossible")
        if "robustness_status" in df_long
        else pd.Series(False, index=df_long.index)
    )
    not_evaluable_rows = (
        df_long["robustness_status"].astype("string").fillna("measured").eq(
            ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS
        )
        if "robustness_status" in df_long
        else pd.Series(False, index=df_long.index)
    )
    rows = []

    if group_columns is None:
        group_columns = ["structure"]
        if "segmentation_source" in df_long.columns:
            group_columns.append("segmentation_source")
        if "extraction_arm" in df_long.columns:
            group_columns.append("extraction_arm")
        group_columns.append("feature_name")

    scope_columns = [col for col in group_columns if col != "feature_name"] or ["structure"]

    def _subject_series(frame_part: pd.DataFrame) -> List[Tuple[str, ...]]:
        parts = [frame_part["patient_id"].astype(str)]
        if "course_id" in frame_part.columns:
            parts.append(frame_part["course_id"].astype(str))
        if "structure" in frame_part.columns:
            parts.append(frame_part["structure"].astype(str))
        if "segmentation_source" in frame_part.columns:
            parts.append(frame_part["segmentation_source"].astype(str))
        return list(zip(*(part.tolist() for part in parts)))

    perturbation = getattr(config, "perturbation", None)
    expected_conditions = (
        expected_ntcv_perturbation_count(perturbation) if perturbation is not None else None
    )

    def _validate_rater_grid(icc_df, context):
        rater_sets = icc_df.groupby("subject")["rater"].agg(
            lambda values: frozenset(values.astype(str))
        )
        all_raters = frozenset().union(*rater_sets)
        incomplete_subjects = int((rater_sets != all_raters).sum())
        if incomplete_subjects:
            raise ValueError(
                f"incomplete perturbation grid for {incomplete_subjects} subject(s) "
                f"in robustness group {context}"
            )
        if expected_conditions is not None and len(all_raters) != expected_conditions:
            raise ValueError(
                f"incomplete perturbation grid in robustness group {context}: "
                f"expected {expected_conditions} NTCV conditions, found {len(all_raters)}"
            )
        return len(all_raters)

    impossible_scopes: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    possible_features = df_long.loc[~impossible_rows & df_long["feature_name"].notna()]
    if impossible_rows.any():
        relevant = impossible_rows | df_long["feature_name"].notna()
        for scope_vals, scope_df in df_long.loc[relevant].groupby(scope_columns, dropna=False):
            scope_key = scope_vals if isinstance(scope_vals, tuple) else (scope_vals,)
            scope_imp = impossible_rows.loc[scope_df.index]
            if not bool(scope_imp.any()):
                continue
            reasons = sorted(
                {
                    str(v)
                    for v in scope_df.loc[scope_imp, "reason_code"].dropna().astype(str)
                    if str(v).strip()
                }
            ) if "reason_code" in scope_df.columns else []
            if not reasons:
                reasons = ["geometrically_impossible"]
            subjects = _subject_series(scope_df)
            n_perturbations = _validate_rater_grid(
                pd.DataFrame({"subject": subjects, "rater": scope_df["perturbation_id"]}),
                scope_key,
            )
            all_subjs = set(subjects)
            imp_subjs = set(_subject_series(scope_df.loc[scope_imp]))
            impossible_scopes[scope_key] = {
                "reasons": reasons,
                "all_subjects": all_subjs,
                "imp_subjects": imp_subjs,
                "n_perturbations": n_perturbations,
                "n_courses": (
                    len(scope_df[["patient_id", "course_id"]].astype(str).drop_duplicates())
                    if "course_id" in scope_df.columns else np.nan
                ),
                "scope_row": {
                    col: val for col, val in zip(scope_columns, scope_key)
                },
            }

    def _geometric_disposition(info, feature, other_gaps=()):
        n_subjects = len(info["all_subjects"])
        n_not_evaluable = len(info["imp_subjects"].union(other_gaps))
        return {
            **info["scope_row"],
            "feature_name": feature,
            "n_subjects": n_subjects,
            "n_subjects_complete": n_subjects - n_not_evaluable,
            "n_subjects_dropped": 0,
            "n_courses": info["n_courses"],
            "n_perturbations": info["n_perturbations"],
            "icc": np.nan,
            "icc_ci95_low": np.nan,
            "icc_ci95_high": np.nan,
            "cov_pct": np.nan,
            "cov_pct_q1": np.nan,
            "cov_pct_q3": np.nan,
            "n_subjects_cov": 0,
            "cov_status": "not_evaluable",
            "qcd": np.nan,
            "qcd_q1": np.nan,
            "qcd_q3": np.nan,
            "n_subjects_qcd": 0,
            "qcd_status": "not_evaluable",
            "robustness_label": "not_evaluable",
            "pass_seg_perturb": False,
            "evaluability_reason": "geometrically_impossible:" + ",".join(info["reasons"]),
            "n_subjects_not_evaluable": n_not_evaluable,
        }

    covered_impossible_scopes: set[Tuple[Any, ...]] = set()
    for group_key, group in possible_features.groupby(group_columns):
        key_values = group_key if isinstance(group_key, tuple) else (group_key,)
        row_data = {col: val for col, val in zip(group_columns, key_values)}
        scope_key = tuple(group[col].iloc[0] for col in scope_columns)

        # Build unique subject identifier including course_id to avoid collapsing
        # different courses of the same patient into one subject for ICC computation.
        # Subject = patient_id + course_id + structure + segmentation_source
        # This ensures each course/timepoint is treated as a distinct subject instance.
        icc_df = group[["patient_id", "perturbation_id", "value"]].copy()
        icc_df.rename(columns={"perturbation_id": "rater"}, inplace=True)

        # Tuples preserve field boundaries (unlike underscore concatenation,
        # which can collide for legitimate identifiers containing underscores).
        icc_df["subject"] = _subject_series(group)

        if icc_df.duplicated(["subject", "rater"]).any():
            raise ValueError(
                f"duplicate subject/perturbation values in robustness group {row_data}"
            )

        group_not_evaluable = not_evaluable_rows.loc[group.index]
        if scope_key in impossible_scopes:
            covered_impossible_scopes.add(scope_key)
            rows.append(_geometric_disposition(
                impossible_scopes[scope_key], group["feature_name"].iloc[0],
                icc_df.loc[group_not_evaluable.to_numpy(), "subject"],
            ))
            continue

        n_raters = _validate_rater_grid(icc_df, row_data)

        if bool(group_not_evaluable.any()):
            if "reason_code" not in group.columns or group.loc[
                group_not_evaluable, "reason_code"
            ].isna().any():
                raise ValueError(
                    f"not-evaluable robustness rows carry no reason in group {row_data}"
                )
            reasons = sorted(
                set(group.loc[group_not_evaluable, "reason_code"].astype(str))
            )
            n_subjects = icc_df["subject"].nunique()
            n_not_evaluable = int(
                icc_df.loc[group_not_evaluable.to_numpy(), "subject"].nunique()
            )
            row_data.update({
                "feature_name": row_data.get("feature_name", group["feature_name"].iloc[0]),
                "n_subjects": n_subjects,
                "n_subjects_complete": n_subjects - n_not_evaluable,
                "n_subjects_dropped": 0,
                "n_courses": (
                    len(group[["patient_id", "course_id"]].astype(str).drop_duplicates())
                    if "course_id" in group.columns else np.nan
                ),
                "n_perturbations": icc_df["rater"].nunique(),
                "icc": np.nan,
                "icc_ci95_low": np.nan,
                "icc_ci95_high": np.nan,
                "cov_pct": np.nan,
                "cov_pct_q1": np.nan,
                "cov_pct_q3": np.nan,
                "n_subjects_cov": 0,
                "cov_status": "not_evaluable",
                "qcd": np.nan,
                "qcd_q1": np.nan,
                "qcd_q3": np.nan,
                "n_subjects_qcd": 0,
                "qcd_status": "not_evaluable",
                "robustness_label": "not_evaluable",
                "pass_seg_perturb": False,
                "evaluability_reason": (
                    "perturbation_feature_not_evaluable:" + ",".join(reasons)
                ),
                "n_subjects_not_evaluable": n_not_evaluable,
            })
            rows.append(row_data)
            continue

        # CoV and QCD quantify within-subject perturbation dispersion. Computing
        # them over pooled raw values would confound perturbation instability
        # with between-patient anatomy/biology. Report the cohort median and IQR
        # of the subject-level metrics.
        subject_metric_frame = icc_df[["subject", "value"]]
        subject_cov = subject_metric_frame.groupby("subject")["value"].apply(
            lambda values: compute_cov(values.to_numpy(dtype=float, na_value=np.nan))
        )
        subject_qcd = subject_metric_frame.groupby("subject")["value"].apply(
            lambda values: compute_qcd(values.to_numpy(dtype=float, na_value=np.nan))
        )
        finite_cov = subject_cov[np.isfinite(subject_cov.to_numpy(dtype=float))]
        finite_qcd = subject_qcd[np.isfinite(subject_qcd.to_numpy(dtype=float))]
        cov = (
            float(np.median(finite_cov))
            if config.metrics.cov_enabled and not finite_cov.empty
            else np.nan
        )
        qcd = (
            float(np.median(finite_qcd))
            if config.metrics.qcd_enabled and not finite_qcd.empty
            else np.nan
        )
        cov_q1, cov_q3 = (
            tuple(float(value) for value in np.percentile(finite_cov, [25, 75]))
            if not finite_cov.empty
            else (np.nan, np.nan)
        )
        qcd_q1, qcd_q3 = (
            tuple(float(value) for value in np.percentile(finite_qcd, [25, 75]))
            if not finite_qcd.empty
            else (np.nan, np.nan)
        )

        n_subjects = icc_df["subject"].nunique()
        if n_subjects < 2 or n_raters < 2 or icc_df["value"].count() < 5:
            icc_info = {"icc": np.nan, "icc_ci95_low": np.nan, "icc_ci95_high": np.nan}
        else:
            icc_info = compute_icc_pingouin(icc_df, config.metrics.icc)

        icc = icc_info["icc"]
        icc_ci_low = icc_info.get("icc_ci95_low", np.nan)
        icc_ci_high = icc_info.get("icc_ci95_high", np.nan)

        icc_for_threshold = icc_ci_low if not np.isnan(icc_ci_low) else icc

        robust_icc = icc_for_threshold >= config.thresholds.icc_robust
        acceptable_icc = icc_for_threshold >= config.thresholds.icc_acceptable

        robust_cov = cov <= config.thresholds.cov_robust_pct if not np.isnan(cov) else False
        acceptable_cov = cov <= config.thresholds.cov_acceptable_pct if not np.isnan(cov) else False
        cov_complete = bool(
            config.metrics.cov_enabled and len(finite_cov) == n_subjects
        )

        if np.isnan(icc):
            robustness_label = "not_evaluable"
        elif not cov_complete:
            robustness_label = "not_evaluable"
        elif robust_icc and robust_cov:
            robustness_label = "robust"
        elif acceptable_icc and acceptable_cov:
            robustness_label = "acceptable"
        else:
            robustness_label = "poor"

        row_data.update({
            "feature_name": row_data.get("feature_name", group["feature_name"].iloc[0]),
            "n_subjects": n_subjects,
            "n_subjects_complete": n_subjects,
            "n_subjects_dropped": 0,
            # Course labels repeat across patients. Count the full identity,
            # consistent with the subject key used for the statistics above.
            "n_courses": (
                len(group[["patient_id", "course_id"]].astype(str).drop_duplicates())
                if "course_id" in group.columns else np.nan
            ),
            "n_perturbations": n_raters,
            "icc": icc,
            "icc_ci95_low": icc_ci_low,
            "icc_ci95_high": icc_ci_high,
            "cov_pct": cov,
            "cov_pct_q1": cov_q1,
            "cov_pct_q3": cov_q3,
            "n_subjects_cov": int(len(finite_cov)),
            "cov_status": (
                "complete"
                if len(finite_cov) == n_subjects
                else "not_evaluable"
                if finite_cov.empty
                else "partial"
            ),
            "qcd": qcd,
            "qcd_q1": qcd_q1,
            "qcd_q3": qcd_q3,
            "n_subjects_qcd": int(len(finite_qcd)),
            "qcd_status": (
                "complete"
                if len(finite_qcd) == n_subjects
                else "not_evaluable"
                if finite_qcd.empty
                else "partial"
            ),
            "robustness_label": robustness_label,
            "pass_seg_perturb": robustness_label in ["robust", "acceptable"],
        })

        rows.append(row_data)

    for scope_key, info in impossible_scopes.items():
        if scope_key not in covered_impossible_scopes:
            rows.append(_geometric_disposition(info, np.nan))

    return pd.DataFrame(rows)


def _validate_cohort_feature_sets(df_long: pd.DataFrame) -> None:
    """Require a common feature inventory for comparable subjects in each ROI/source.

    Per-course validation proves that a feature is present for every configured
    perturbation *within* that course. Cohort aggregation must additionally prove
    that the same feature inventory exists for every patient/course contributing
    a given structure and segmentation source; otherwise an entirely absent
    feature would disappear from that subject before feature-wise grouping and
    silently bias the cohort summary.
    """
    # A non-measurement row -- a geometrically impossible perturbation, a
    # non-volumetric ROI -- carries no feature name by construction. It is
    # evidence that a condition could not be measured, not a feature
    # assignment. Comparing it as one turns a null into the literal string
    # "None" under astype(str), invents a phantom feature in the union, and
    # fails the whole cohort because every other subject "lacks" it.
    if "feature_name" in df_long.columns:
        named = df_long["feature_name"].notna()
        if "robustness_status" in df_long.columns:
            # A not-evaluable row names a feature of the subject's inventory;
            # its absent value is reported by the summary, not here.
            named &= df_long["robustness_status"].astype("string").fillna("").isin(
                {"measured", ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS}
            )
        df_long = df_long[named]

    required = {"patient_id", "structure", "feature_name"}
    missing = sorted(required - set(df_long.columns))
    if missing:
        raise ValueError(
            "robustness input is missing required cohort columns: " + ", ".join(missing)
        )

    subject_columns = ["patient_id"]
    if "course_id" in df_long.columns:
        subject_columns.append("course_id")
    comparison_columns = ["structure"]
    if "segmentation_source" in df_long.columns:
        comparison_columns.append("segmentation_source")
    if "extraction_arm" in df_long.columns:
        comparison_columns.append("extraction_arm")

    for group_key, group in df_long.groupby(comparison_columns, dropna=False):
        feature_sets = group.groupby(subject_columns, dropna=False)["feature_name"].agg(
            lambda values: frozenset(values.astype(str))
        )
        if feature_sets.empty:
            continue
        union = frozenset().union(*feature_sets.tolist())
        inconsistent = feature_sets[feature_sets != union]
        if not inconsistent.empty:
            group_values = group_key if isinstance(group_key, tuple) else (group_key,)
            group_label = dict(zip(comparison_columns, group_values))
            missing_counts = [len(union - features) for features in inconsistent.tolist()]
            example_subject = inconsistent.index[0]
            example_missing = sorted(union - inconsistent.iloc[0])
            shown = ", ".join(example_missing[:5])
            if len(example_missing) > 5:
                shown += f", +{len(example_missing) - 5} more"
            raise ValueError(
                "inconsistent feature sets across subjects for "
                f"{group_label}: {len(inconsistent)} subject(s) missing "
                f"{sum(missing_counts)} feature assignment(s); "
                f"union has {len(union)} feature(s); e.g. subject {example_subject} "
                f"lacks: {shown}"
            )


# ============================================================================
# Rotation Perturbation (v1.2 — sensitivity analysis)
# ============================================================================

def rotate_image_and_mask(
    image: sitk.Image,
    mask: sitk.Image,
    angle_degrees: float,
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> Tuple[sitk.Image, sitk.Image]:
    """
    Apply rigid rotation to both image and mask around the volume center.

    This implements the **R** (Rotation) perturbation absent from the default
    RTpipeline NTCV chain. The original Zwanenburg 2019 framework (N/T/R/V/C)
    included rotation; RTpipeline's adapted framework omits it by default.
    This function enables rotation sensitivity analyses to quantify the impact
    of that omission.

    Args:
        image: CT/MR SimpleITK image
        mask: Binary SimpleITK mask (same geometry as image)
        angle_degrees: Rotation angle in degrees
        axis: Rotation axis as (x, y, z) unit vector.
              Default (0,0,1) = axial rotation (around superior-inferior axis).

    Returns:
        Tuple of (rotated_image, rotated_mask)
    """
    angle_rad = np.deg2rad(angle_degrees)

    # Compute center of rotation (volume center in physical coordinates)
    size = image.GetSize()
    center_index = [s / 2.0 for s in size]
    center_physical = image.TransformContinuousIndexToPhysicalPoint(center_index)

    # Create Euler3D transform (rotation around center)
    transform = sitk.Euler3DTransform()
    transform.SetCenter(center_physical)

    # Set rotation angles based on axis
    ax = np.array(axis, dtype=float)
    ax = ax / (np.linalg.norm(ax) + 1e-12)
    # Euler3D uses rotations around x, y, z axes
    transform.SetRotation(
        float(ax[0] * angle_rad),
        float(ax[1] * angle_rad),
        float(ax[2] * angle_rad),
    )

    # Resample image with linear interpolation
    rotated_image = sitk.Resample(
        image,
        image,  # reference
        transform,
        sitk.sitkLinear,
        float(sitk.GetArrayViewFromImage(image).min()),  # default pixel value
    )

    # Resample mask with nearest neighbor (preserve binary)
    rotated_mask = sitk.Resample(
        mask,
        mask,
        transform,
        sitk.sitkNearestNeighbor,
        0,
    )

    return rotated_image, rotated_mask


def generate_rotation_sensitivity_perturbations(
    original_mask: sitk.Image,
    original_image: sitk.Image,
    rotation_angles: Optional[List[float]] = None,
    base_config: Optional[PerturbationConfig] = None,
    structure_name: str = "",
) -> Tuple[Dict[str, sitk.Image], Dict[str, sitk.Image]]:
    """
    Generate rotation-augmented perturbations for sensitivity analysis.

    Produces perturbation sets with and without rotation, enabling direct
    comparison of ICC values to quantify the impact of omitting rotation
    from the default NTCV chain.

    Default rotation angles: [+1, -1, +3, -3] degrees (axial plane).

    Args:
        original_mask: Original binary mask
        original_image: CT/MR image
        rotation_angles: List of rotation angles in degrees. Default: [1, -1, 3, -3]
        base_config: Optional base perturbation config (for combining with NTCV)
        structure_name: Structure name for logging

    Returns:
        Tuple of (perturbed_masks_dict, perturbed_images_dict)
    """
    if rotation_angles is None:
        rotation_angles = [1.0, -1.0, 3.0, -3.0]

    perturbed_masks = {"rot_original": original_mask}
    perturbed_images = {"rot_original": original_image}

    for angle in rotation_angles:
        try:
            rot_img, rot_mask = rotate_image_and_mask(
                original_image, original_mask, angle
            )
            pert_id = f"rot_{angle:+.1f}deg".replace(".", "p").replace("+", "plus").replace("-", "minus")
            perturbed_masks[pert_id] = rot_mask
            perturbed_images[pert_id] = rot_img
        except Exception as e:
            logger.warning(
                "Rotation perturbation failed for %s at %.1f°: %s",
                structure_name, angle, e,
            )

    logger.info(
        "Generated %d rotation perturbations for %s (angles: %s)",
        len(perturbed_masks) - 1, structure_name, rotation_angles,
    )

    return perturbed_masks, perturbed_images


# ============================================================================
# Redundancy Pruning (v1.2 — non-redundant robust feature panels)
# ============================================================================

def prune_redundant_features(
    stability_df: pd.DataFrame,
    feature_values_df: pd.DataFrame,
    correlation_threshold: float = 0.90,
    robustness_label_col: str = "robustness_label",
    icc_col: str = "icc",
    feature_col: str = "feature_name",
    structure_col: str = "structure",
) -> pd.DataFrame:
    """
    Prune redundant features using Spearman correlation clustering.

    For each structure, clusters robust features by Spearman |r| > threshold,
    then selects the representative with the highest mean ICC from each cluster.
    Reports both the full robust set and the non-redundant subset.

    This addresses the concern that wavelet/filter-expanded feature families
    can inflate robustness counts without adding independent information
    (METRICS, PMID: 38228979).

    Args:
        stability_df: Output from summarize_feature_stability() with ICC/robustness labels.
        feature_values_df: Wide-format DataFrame with features as columns, patients as rows.
            Must contain 'structure' and 'patient_id' columns plus feature value columns.
        correlation_threshold: Spearman |r| above which features are considered redundant.
            Default: 0.90 (a conservative project convention).
        robustness_label_col: Column name for robustness classification.
        icc_col: Column name for ICC values.
        feature_col: Column name for feature names.
        structure_col: Column name for structure names.

    Returns:
        stability_df with additional columns:
        - 'redundancy_cluster': cluster ID (integer) within each structure
        - 'is_cluster_representative': True if this feature is the cluster representative
        - 'cluster_size': number of features in the cluster
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    result_rows = []

    for structure, struct_stability in stability_df.groupby(structure_col):
        # Filter to robust/acceptable features only
        robust_mask = struct_stability[robustness_label_col].isin(["robust", "acceptable"])
        robust_features = struct_stability.loc[robust_mask, feature_col].tolist()

        if len(robust_features) < 2:
            # No clustering needed
            for _, row in struct_stability.iterrows():
                row_copy = row.to_dict()
                row_copy["redundancy_cluster"] = 0
                row_copy["is_cluster_representative"] = row[feature_col] in robust_features
                row_copy["cluster_size"] = 1
                result_rows.append(row_copy)
            continue

        # Get feature values for this structure
        struct_values = feature_values_df[
            feature_values_df[structure_col] == structure
        ] if structure_col in feature_values_df.columns else feature_values_df

        # Build correlation matrix for robust features
        available_features = [f for f in robust_features if f in struct_values.columns]
        if len(available_features) < 2:
            for _, row in struct_stability.iterrows():
                row_copy = row.to_dict()
                row_copy["redundancy_cluster"] = 0
                row_copy["is_cluster_representative"] = row[feature_col] in robust_features
                row_copy["cluster_size"] = 1
                result_rows.append(row_copy)
            continue

        corr_matrix = struct_values[available_features].corr(method="spearman").abs()

        # Convert to distance matrix and cluster
        distance_matrix = 1.0 - corr_matrix.values
        np.fill_diagonal(distance_matrix, 0)
        # Ensure symmetry and non-negativity
        distance_matrix = np.maximum(distance_matrix, 0)
        distance_matrix = (distance_matrix + distance_matrix.T) / 2

        try:
            condensed = squareform(distance_matrix)
            Z = linkage(condensed, method="complete")
            clusters = fcluster(Z, t=1.0 - correlation_threshold, criterion="distance")
        except Exception as e:
            logger.warning("Clustering failed for %s: %s", structure, e)
            clusters = np.arange(len(available_features))

        # Map features to clusters
        feature_to_cluster = dict(zip(available_features, clusters))

        # Select representatives (highest ICC per cluster)
        icc_lookup = dict(
            zip(
                struct_stability[feature_col],
                struct_stability[icc_col],
            )
        )

        cluster_representatives = {}
        cluster_sizes = {}
        for cluster_id in set(clusters):
            cluster_features = [f for f, c in feature_to_cluster.items() if c == cluster_id]
            cluster_sizes[cluster_id] = len(cluster_features)
            # Pick feature with highest ICC
            best_feature = max(cluster_features, key=lambda f: icc_lookup.get(f, -1))
            cluster_representatives[cluster_id] = best_feature

        # Build output
        for _, row in struct_stability.iterrows():
            row_copy = row.to_dict()
            fname = row[feature_col]
            if fname in feature_to_cluster:
                cid = feature_to_cluster[fname]
                row_copy["redundancy_cluster"] = int(cid)
                row_copy["is_cluster_representative"] = (cluster_representatives.get(cid) == fname)
                row_copy["cluster_size"] = cluster_sizes.get(cid, 1)
            else:
                # Non-robust feature
                row_copy["redundancy_cluster"] = -1
                row_copy["is_cluster_representative"] = False
                row_copy["cluster_size"] = 0
            result_rows.append(row_copy)

    return pd.DataFrame(result_rows)


# ============================================================================
# Determinants of Feature Instability (v1.2 — exploratory mixed-effects)
# ============================================================================

def model_instability_determinants(
    stability_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    icc_col: str = "icc",
    structure_col: str = "structure",
    feature_col: str = "feature_name",
) -> Dict[str, Any]:
    """
    Fit exploratory mixed-effects model to identify determinants of feature instability.

    Model: ICC ~ ROI_volume + surface_volume_ratio + manufacturer + slice_thickness + feature_family + (1|patient)

    This answers: "which ROIs are radiomics-ready on planning CT, and which are not?"
    Bounded to pre-specified predictors only (no data-driven variable selection).

    Args:
        stability_df: Output from summarize_feature_stability() with per-(structure, feature) ICC.
            Must contain 'icc', 'structure', 'feature_name' columns.
        metadata_df: Patient/acquisition metadata with columns:
            - 'patient_id': patient identifier
            - 'manufacturer' (optional): CT manufacturer
            - 'slice_thickness' (optional): slice thickness in mm
            - 'pixel_spacing' (optional): pixel spacing in mm
            - 'roi_volume_cc' (optional): ROI volume in cc
            - 'surface_volume_ratio' (optional): surface/volume ratio
        icc_col: Column name for ICC values.
        structure_col: Column name for structure names.
        feature_col: Column name for feature names.

    Returns:
        Dictionary with:
        - 'model_summary': string summary of the mixed-effects model
        - 'fixed_effects': DataFrame of fixed effect coefficients
        - 'significant_predictors': list of significant predictors (p < 0.05)
        - 'radiomics_ready_rois': list of ROIs with mean ICC > 0.75
        - 'high_risk_rois': list of ROIs with mean ICC < 0.50
        - 'feature_family_effects': DataFrame of per-family mean ICC
    """
    results: Dict[str, Any] = {}

    # --- Feature family extraction ---
    def _extract_family(feature_name: str) -> str:
        """Extract feature family from PyRadiomics feature name."""
        parts = feature_name.split("_")
        if len(parts) >= 2:
            # e.g., "original_glcm_Autocorrelation" → "glcm"
            # or "wavelet-LLH_firstorder_Mean" → "firstorder"
            for i, part in enumerate(parts):
                if part.lower() in (
                    "shape", "shape2d", "firstorder",
                    "glcm", "glrlm", "glszm", "gldm", "ngtdm",
                ):
                    return part.lower()
        return "unknown"

    df = stability_df.copy()
    df["feature_family"] = df[feature_col].apply(_extract_family)

    # --- Per-structure summary ---
    structure_icc = df.groupby(structure_col)[icc_col].agg(["mean", "median", "std", "count"])
    structure_icc.columns = ["mean_icc", "median_icc", "std_icc", "n_features"]
    results["structure_summary"] = structure_icc.reset_index()

    results["radiomics_ready_rois"] = structure_icc[
        structure_icc["mean_icc"] >= 0.75
    ].index.tolist()

    results["high_risk_rois"] = structure_icc[
        structure_icc["mean_icc"] < 0.50
    ].index.tolist()

    # --- Per-feature-family summary ---
    family_icc = df.groupby("feature_family")[icc_col].agg(["mean", "median", "std", "count"])
    family_icc.columns = ["mean_icc", "median_icc", "std_icc", "n_features"]
    results["feature_family_effects"] = family_icc.reset_index()

    # --- Mixed-effects model (if statsmodels available) ---
    try:
        import statsmodels.formula.api as smf

        # Merge with metadata if available
        if metadata_df is not None and not metadata_df.empty:
            # Try to merge on patient_id if both have it
            if "patient_id" in df.columns and "patient_id" in metadata_df.columns:
                df = df.merge(metadata_df, on="patient_id", how="left", suffixes=("", "_meta"))

        # Build formula from available predictors
        predictors = []
        for col in ["feature_family", structure_col]:
            if col in df.columns and df[col].nunique() > 1:
                predictors.append(f"C({col})")
        for col in ["manufacturer"]:
            if col in df.columns and df[col].nunique() > 1:
                predictors.append(f"C({col})")
        for col in ["slice_thickness", "pixel_spacing", "roi_volume_cc", "surface_volume_ratio"]:
            if col in df.columns and df[col].notna().sum() > 10:
                predictors.append(col)

        if predictors and "patient_id" in df.columns:
            formula = f"{icc_col} ~ " + " + ".join(predictors)
            # Drop NaN ICC values
            df_model = df.dropna(subset=[icc_col])

            if df_model["patient_id"].nunique() > 2:
                try:
                    model = smf.mixedlm(
                        formula, df_model, groups=df_model["patient_id"]
                    )
                    fit = model.fit(reml=True)
                    results["model_summary"] = str(fit.summary())
                    results["fixed_effects"] = fit.summary().tables[1] if hasattr(fit.summary(), "tables") else str(fit.params)
                    results["significant_predictors"] = [
                        name for name, pval in fit.pvalues.items()
                        if pval < 0.05 and name != "Intercept"
                    ]
                except Exception as e:
                    logger.warning("Mixed-effects model fitting failed: %s", e)
                    results["model_summary"] = f"Model fitting failed: {e}"
                    results["significant_predictors"] = []
            else:
                results["model_summary"] = "Insufficient patient groups for mixed-effects model"
                results["significant_predictors"] = []
        else:
            results["model_summary"] = "Insufficient predictors for mixed-effects model"
            results["significant_predictors"] = []

    except ImportError:
        logger.info("statsmodels not available; skipping mixed-effects model")
        results["model_summary"] = "statsmodels not installed"
        results["significant_predictors"] = []

    return results


# ============================================================================
# Main Workflow Functions
# ============================================================================

def _robustness_selection_requiredness(
    rtstruct_path: Path, selection: Any, *, inspect: Optional[Callable[[Path], Any]] = None,
    target_selection: str = "patterns", target_inventory: Optional[List[Dict[str, Any]]] = None,
    exclude_structures: Any = (), segmentation_source: str = "Manual", custom_provenance: Any = None,
) -> Optional[Dict[str, Any]]:
    """Expand the robustness selection to an exact-name requiredness map.

    ``apply_to_structures`` holds fnmatch patterns (``GTV*``), while mask
    loading decides per exact ROI name, so patterns are expanded here
    against the source inventory with selected names marked
    ANALYSIS_REQUIRED and everything else INVENTORY_ONLY. Returns None
    when the source cannot even be inspected: the caller then loads with
    no tolerance at all, so whole-source failures stay fatal (B3.2).
    ``inspect`` replaces ``inspect_rtstruct`` (e.g. with a per-run memo).
    """

    from .roi_requiredness import Requiredness, inspect_rtstruct

    _validate_target_selection(target_selection)
    patterns = [str(p) for p in (selection or [])]
    if not patterns and target_selection == "patterns":
        # No selection is not a license to tolerate everything: with no
        # required name, every failure would record instead of raise.
        return None
    try:
        names = [o.name for o in (inspect or inspect_rtstruct)(Path(rtstruct_path)).named_rois]
    except Exception as exc:
        logger.warning(
            "Robustness selection expansion failed for %s: %s; "
            "loading with no unselected tolerance",
            rtstruct_path,
            exc,
        )
        return None
    inventory = target_inventory if target_inventory is not None else (
        _robustness_target_inventory({"source_path": str(rtstruct_path), "segmentation_source": ""})
        if target_selection == "targets" else []
    )
    requiredness: Dict[str, Any] = {}
    matched_any = False
    for name in names:
        if (classify_robustness_roi(segmentation_source, name, custom_provenance=custom_provenance)["in_publication_base"]
                and robustness_selection_matches(name, patterns, target_selection=target_selection,
                                        exclude_structures=exclude_structures, segmentation_source=segmentation_source,
                                        custom_provenance=custom_provenance,
                                        interpreted_types=[kind for roi in inventory if roi["roi_name"] == name and roi["source_path"] == str(rtstruct_path)
                                                           for kind in roi["interpreted_types"]])):
            requiredness[str(name)] = Requiredness.ANALYSIS_REQUIRED
            matched_any = True
        else:
            requiredness[str(name)] = Requiredness.INVENTORY_ONLY
    if not matched_any:
        # This source holds nothing the selection asks for, so it contributes
        # no measured structure. That is not a reason to load it with zero
        # tolerance: doing so makes every flagged ROI fatal, and an organ well
        # outside the scan -- an adrenal gland, a clavicle -- whose auto-derived
        # contour is degenerate then voids a course it has no bearing on.
        # Return the all-INVENTORY_ONLY map so the source is read tolerantly and
        # yields nothing. A selection that matches nothing in ANY source is
        # still caught, with evidence, by the downstream unmatched-selection
        # disposition.
        logger.info(
            "Robustness selection %r matched no ROI in %s; this source "
            "contributes no selected structure and nothing in it is fatal",
            patterns,
            rtstruct_path,
        )
        return requiredness
    return requiredness


def robustness_roi_in_publication_base(
    source: str,
    roi_name: str,
    custom_provenance: Any = None,
) -> tuple[bool, str, str]:
    """Return publication eligibility, governed class and its reason.

    Inventory-only ROIs have no published baseline for robustness. Unmapped
    names retain the package's unresolved class and feature policy.
    """
    classification = classify_robustness_roi(source, roi_name, custom_provenance=custom_provenance)
    return (classification["in_publication_base"], classification["roi_class"],
            classification["publication_reason"])


class _ImageGeometry:
    """The geometry accessors ``_mask_from_array_like`` reads from a CT image."""

    def __init__(self, size, spacing, direction, origin):
        self._size, self._spacing = tuple(size), tuple(spacing)
        self._direction, self._origin = tuple(direction), tuple(origin)

    def GetSize(self):
        return self._size

    def GetSpacing(self):
        return self._spacing

    def GetDirection(self):
        return self._direction

    def GetOrigin(self):
        return self._origin


def _prepare_robustness_roi(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Generate one selected ROI's perturbation grid and write its task files.

    This is the per-ROI body of the parallel robustness path. It runs in the
    course process or in a preparation worker and returns only identifiers,
    geometric outcomes and task descriptors, never voxels. The caller has
    already written the (noisy) CT images; ``request["image_paths"]`` maps each
    noise level's position (or "original") to its file.

    Masks are generated and their task files written one geometry state at a
    time, so a worker holds the current translation's contour realizations
    and one volume state, not the whole grid. Identifiers, seeds, the order of
    every check and every raised message are those of the in-process loop
    this replaces: the grid is assembled and checked after generation, then
    ``len < 2``, then the first task-preparation failure in grid order.
    """
    from .radiomics import _mask_from_array_like
    from .radiomics_parallel import _prepare_radiomics_task

    threads = request.get("itk_threads")
    if threads:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(threads))
    roi_name, source = str(request["roi_name"]), str(request["source"])
    perturbation: PerturbationConfig = request["perturbation"]
    image_paths: Mapping[Any, str] = request["image_paths"]
    mask_img = _mask_from_array_like(_ImageGeometry(*request["ct_geometry"]), request["mask"])
    preparation_cache: Dict[str, Any] = {}
    prepared: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
    failures: Dict[str, BaseException] = {}

    def _prepare(pert_id: str, mask: sitk.Image, image_path: str) -> None:
        try:
            prepared[pert_id] = _prepare_radiomics_task(
                None,
                mask,
                request["config"],
                source,
                roi_name,
                Path(request["course_dir"]),
                Path(request["temp_dir"]),
                False,
                request["run_identifier"],
                request["source_identity"],
                _cache=preparation_cache,
                _image_path=Path(image_path),
            )
        except Exception as exc:
            failures.setdefault(pert_id, exc)

    use_ntcv = (
        perturbation.max_translation_mm > 0 or
        perturbation.n_random_contour_realizations > 0 or
        any(n > 0 for n in perturbation.noise_levels)
    )
    translation_realizations: Dict[str, Dict[str, Any]] = {}
    if use_ntcv:
        volume_changes, translation_steps, contour_realizations, noise_levels = _ntcv_factors(
            perturbation
        )
        noise_images = [
            (_ntcv_noise_suffix(noise_std), image_paths[index])
            for index, noise_std in enumerate(noise_levels)
        ]
        geometry_states: List[Tuple[str, Any]] = []
        for geometry_suffix, final_mask in _iter_ntcv_geometry_states(
            mask_img, perturbation, volume_changes, translation_steps,
            contour_realizations, roi_name,
            course_seed_key=request.get("course_seed_key"),
            _translation_realizations=translation_realizations,
        ):
            if isinstance(final_mask, GeometricNonmeasurement):
                geometry_states.append((geometry_suffix, final_mask))
                continue
            geometry_states.append((geometry_suffix, None))
            for noise_suffix, image_path in noise_images:
                _prepare(f"ntcv{noise_suffix}{geometry_suffix}", final_mask, image_path)
            # Release this state's voxels; its identity is in the task.
            preparation_cache.get("masks", {}).clear()
            del final_mask
        perturbed_masks, _ = _ntcv_assemble(noise_images, geometry_states, perturbation, roi_name)
    else:
        # Legacy mode: volume-only perturbations
        # C19 fix: honor intensity config — use large_volume_changes for aggressive
        if perturbation.intensity == "aggressive":
            volume_changes = perturbation.large_volume_changes
        else:
            volume_changes = perturbation.small_volume_changes
        perturbed_masks = generate_perturbed_masks(mask_img, volume_changes, roi_name)
        translation_realizations[""] = {
            "requested_translation_mm": [0.0, 0.0, 0.0],
            "realized_translation_mm": [0.0, 0.0, 0.0],
        }
        for pert_id, mask in perturbed_masks.items():
            if not isinstance(mask, GeometricNonmeasurement):
                _prepare(pert_id, mask, image_paths["original"])
        perturbed_masks = {
            pert_id: (mask if isinstance(mask, GeometricNonmeasurement) else None)
            for pert_id, mask in perturbed_masks.items()
        }
    if len(perturbed_masks) < 2:
        raise RuntimeError(
            f"insufficient perturbations for {roi_name} ({source}): "
            f"generated {len(perturbed_masks)}"
        )
    for pert_id, outcome in perturbed_masks.items():
        if pert_id in failures and not isinstance(outcome, GeometricNonmeasurement):
            exc = failures[pert_id]
            raise RuntimeError(
                f"failed to prepare robustness task for "
                f"{source}/{roi_name}/{pert_id}: {exc}"
            ) from exc
    return {
        "perturbation_ids": list(perturbed_masks),
        "translation_realizations": translation_realizations,
        "nonmeasurements": [
            (pert_id, outcome)
            for pert_id, outcome in perturbed_masks.items()
            if isinstance(outcome, GeometricNonmeasurement)
        ],
        "tasks": [
            (pert_id, *prepared[pert_id])
            for pert_id, outcome in perturbed_masks.items()
            if not isinstance(outcome, GeometricNonmeasurement)
        ],
    }


def _robustness_preparation_worker(connection) -> None:
    """Prepare ROIs received on ``connection`` until told to stop."""
    try:
        while True:
            item = connection.recv()
            if item is None:
                return
            index, request = item
            try:
                connection.send(("result", index, _prepare_robustness_roi(request)))
            except Exception as exc:
                try:
                    connection.send(("error", index, exc))
                except Exception:
                    connection.send(("error", index, RuntimeError(
                        f"{type(exc).__name__}: {exc}"
                    )))
    finally:
        connection.close()


def _prepare_robustness_rois(
    requests: List[Dict[str, Any]], workers: int, context: Any
) -> List[Dict[str, Any]]:
    """Run ``_prepare_robustness_roi`` for each request; results in request order.

    With one worker (or one request) the ROIs are prepared in this process.
    Otherwise at most ``workers`` processes each prepare one ROI at a time, so
    peak memory grows with the worker budget, not with the ROI count. Pipes
    carry requests and results (no shared semaphores are needed). The first
    failure in request order is raised, as a serial loop would raise it: once
    a request fails, no later request is started, and every earlier one is
    allowed to finish first.
    """
    from multiprocessing.connection import wait as wait_connections

    configure_multiprocessing_tempdir()
    workers = max(1, min(int(workers), len(requests)))
    if workers == 1:
        return [_prepare_robustness_roi(request) for request in requests]

    results: Dict[int, Any] = {}
    errors: Dict[int, BaseException] = {}
    slots: List[Dict[str, Any]] = []
    next_index = 0
    try:
        for _ in range(workers):
            parent, child = context.Pipe()
            process = context.Process(
                target=_robustness_preparation_worker, args=(child,), daemon=True
            )
            process.start()
            child.close()
            slots.append({"process": process, "connection": parent, "index": None})
        while True:
            stop_at = min(errors) if errors else len(requests)
            for slot in slots:
                if slot["index"] is None and next_index < stop_at:
                    slot["index"] = next_index
                    slot["connection"].send((next_index, requests[next_index]))
                    next_index += 1
            busy = [slot for slot in slots if slot["index"] is not None]
            if not busy:
                break
            ready = wait_connections([slot["connection"] for slot in busy])
            for slot in busy:
                if slot["connection"] not in ready:
                    continue
                index = slot["index"]
                try:
                    kind, received, value = slot["connection"].recv()
                except (EOFError, OSError) as exc:
                    slot["process"].join(timeout=5)
                    raise RuntimeError(
                        f"robustness preparation worker for ROI request {index} died "
                        f"(exit code {slot['process'].exitcode}): {exc}"
                    ) from exc
                if received != index:
                    raise RuntimeError("robustness preparation result identity mismatch")
                (results if kind == "result" else errors)[index] = value
                slot["index"] = None
    finally:
        for slot in slots:
            try:
                slot["connection"].send(None)
            except Exception:
                pass
        for slot in slots:
            slot["process"].join(timeout=5)
            if slot["process"].is_alive():
                slot["process"].terminate()
                slot["process"].join(timeout=5)
            slot["connection"].close()
    if errors:
        raise errors[min(errors)]
    return [results[index] for index in range(len(requests))]


def _nifti_mask_in_reference_order(mask_image, reference):
    """Return image-grid (y, x, z) values after physical NIfTI alignment."""
    from .radiomics import _resample_to_reference

    aligned = _resample_to_reference(mask_image, reference)
    return np.moveaxis(sitk.GetArrayFromImage(aligned), 0, -1).astype(bool)


def robustness_for_course(
    config: PipelineConfig,
    rob_config: RobustnessConfig,
    course_dir: Path,
    output_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    Run radiomics robustness analysis for a single course.

    Collects masks from multiple sources:
    - Contracted manual RTSTRUCT
    - TotalSegmentator (RS_auto.dcm)
    - Custom structures (RS_custom.dcm)
    - Custom models (Segmentation_{model_name}/rtstruct.dcm)

    Args:
        config: Pipeline configuration
        rob_config: Robustness configuration
        course_dir: Course directory path

    Returns:
        Path to output parquet file or None
    """
    if not rob_config.enabled:
        logger.info("Radiomics robustness disabled; skipping")
        return None

    if "segmentation_perturbation" not in rob_config.modes:
        logger.info("Segmentation perturbation mode not enabled; skipping")
        return None

    logger.info("Running radiomics robustness analysis for %s", course_dir.name)

    if output_path is None:
        output_path = course_dir / "radiomics_robustness_ct.parquet"
    # Invalidate the previous run's published artifacts before anything the
    # current run can fail on, including course-contract validation. A stale
    # parquet must never survive a failed rerun, and a stale sidecar must never
    # be left claiming source dispositions for a course whose current contract
    # no longer validates.
    output_path.unlink(missing_ok=True)
    invalidate_robustness_source_dispositions(course_dir)
    robustness_failed_evidence_path(output_path).unlink(missing_ok=True)

    from .radiomics import _validate_ct_preprocessing_runtime

    _validate_ct_preprocessing_runtime(config)
    # Capture the deciding code before any source is read, so the binding
    # describes the code this run started under rather than whatever the files
    # happen to contain by the time it publishes.
    run_code_identity = _capture_robustness_code_identity()

    contract = load_course_contract(course_dir)
    course_dirs = build_course_dirs(course_dir)

    # Load CT image
    from .nonuniform_ct_conversion import planning_ct_equalization
    from .radiomics import _load_contracted_series_image, _load_equalized_ct, _load_series_image
    series_uid = str(
        contract.planning_ct.get("series_instance_uid") or ""
    ).strip()
    if not series_uid:
        raise RuntimeError(
            f"Planning CT contract has no SeriesInstanceUID for robustness in {course_dir}"
        )
    ct_source_binding = _compute_ct_source_binding(contract)
    ct_dir = contract.planning_ct_dir
    equalized_nifti, conversion = planning_ct_equalization(contract)
    ct_image = (
        _load_equalized_ct(equalized_nifti, ct_dir, series_uid) if equalized_nifti
        else _load_contracted_series_image(_load_series_image, ct_dir, series_uid or None)
        if ct_dir is not None
        else None
    )

    # NIfTI fallback when DICOM/CT is not available (e.g. remote staging)
    _use_nifti_masks = False
    if ct_image is None:
        ct_nifti = contract.planning_ct_nifti
        if ct_nifti is not None and ct_dir is None:
            try:
                ct_image = sitk.ReadImage(str(ct_nifti))
                _use_nifti_masks = True
                logger.info("Loaded contracted planning CT NIfTI: %s", ct_nifti.name)
            except Exception as e:
                logger.warning("Failed to load contracted CT NIfTI: %s", e)

    if ct_image is None:
        logger.warning("No CT image found for robustness analysis in %s", course_dir)
        return None

    if (ct_source_binding and ct_source_binding["kind"] == "dicom_series"
            and ct_image.HasMetaDataKey("rtpipeline_dicom_series_sha256")
            and ct_image.GetMetaData("rtpipeline_dicom_series_sha256")
            != ct_source_binding["files_sha256"]):
        raise RuntimeError("robustness CT read did not match the captured DICOM series bytes")
    baseline_ct_publication = _compute_baseline_ct_publication_binding(course_dir)
    extraction_parameters_binding = _compute_extraction_parameters_binding(config)
    identity_catalog, identity_catalog_issues = _load_main_ct_identity_catalog(
        course_dir,
        expected_series_uid=series_uid,
    )

    # Validate custom derivation before any contour inventory or mask loading,
    # including voxel fallback courses with selected Custom identities.
    rs_custom = course_dir / "RS_custom.dcm"
    custom_cfg = getattr(config, "custom_structures_config", None)
    from .radiomics_ct_contract import load_custom_structure_provenance
    custom_structure_provenance = load_custom_structure_provenance(Path(custom_cfg) if custom_cfg else None)
    custom_target_inventory = (
        _robustness_target_inventory({"source_path": str(rs_custom), "segmentation_source": "Custom", "custom_provenance": custom_structure_provenance})
        if rs_custom.is_file() and getattr(rob_config, "target_selection", "patterns") == "targets" else []
    )
    custom_selected = any(
        source == "Custom" and robustness_selection_matches(
            roi_name, rob_config.perturbation.apply_to_structures,
            segmentation_source="Custom", custom_provenance=custom_structure_provenance,
            target_selection=getattr(rob_config, "target_selection", "patterns"),
            exclude_structures=rob_config.perturbation.exclude_structures,
            interpreted_types=[kind for roi in custom_target_inventory if roi["roi_name"] == roi_name
                               for kind in roi["interpreted_types"]],
        )
        for source, roi_name in identity_catalog
    )

    source_enumeration = _evaluated_robustness_sources(
        course_dir, contract=contract,
        configuration=effective_robustness_configuration(rob_config, output_name=output_path.name),
        custom_structures_config=custom_cfg, require_custom=custom_selected, custom_error=RuntimeError,
        evaluated_voxels=_use_nifti_masks, planning_image=ct_image,
        independent_custom_names=[name for label, name in identity_catalog if label == "Custom"],
    )

    # ========================================================================
    # Collect masks from all segmentation sources
    # ========================================================================
    from .radiomics import _rtstruct_masks, _standard_rtstruct_sources
    from .custom_models import list_custom_model_outputs
    from .radiomics_ct_contract import new_run_identifier

    # One run identifier for the whole course robustness run: the published
    # table and the source-disposition sidecar are bound to the same value, so
    # a sidecar from a previous (or failed) run is rejected as stale.
    robustness_run_identifier = new_run_identifier()

    # Dictionary: {(roi_name, source): mask_array}; None for an ROI whose
    # array this run cannot use (see _retain_selectable).
    all_masks: Dict[Tuple[str, str], Optional[np.ndarray]] = {}
    unresolved_selected_identities: Dict[Tuple[str, str], Dict[str, str]] = {}
    # Preserve main's exclusion diagnostics for matching measured courses.
    # These copied/inventory-only entries never confer requiredness or failure.
    legacy_identity_exclusions: Dict[Tuple[str, str], Dict[str, str]] = {}
    # Terminal RTSTRUCT source dispositions recorded while collecting masks
    # (e.g. non-volumetric source ROIs), identity-bound and persisted to the
    # run-bound sidecar only once the run reaches a terminal, non-technical
    # outcome. Technical extraction failures raise before any publication.
    source_disposition_rows: List[Dict[str, Any]] = []
    # Tolerated loader failures (status "failed"): ROIs outside the selection
    # whose structural failure was recorded instead of raised (D22a). They
    # are NOT source dispositions — the disposition contract admits only
    # non-volumetric rows — so they travel in a separate digest-bound list
    # that readers validate leniently and aggregation never measures.
    tolerated_source_failures: List[Dict[str, Any]] = []
    rtstruct_source_bindings: List[Dict[str, Any]] = []
    target_inventory: List[Dict[str, Any]] = []
    voxel_source_bindings: List[Dict[str, Any]] = []
    voxel_mask_keys: set[Tuple[str, str]] = set()
    physical_rtstruct_mask_keys: set[Tuple[str, str]] = set()
    inventory_only_unresolved = set()

    def _bind_voxel_source(source: str, path: Path, *, roi_name: Optional[str] = None, inventory_only=False) -> None:
        binding = {"segmentation_source": source, "source_path": str(path), "sha256": _file_sha256(path)}
        if inventory_only:
            binding["inventory_only"] = True
        if roi_name is not None:
            binding["roi_name"] = roi_name
        voxel_source_bindings.append(binding)
        name = _voxel_roi_name(binding)
        if not any(roi["segmentation_source"] == source and roi["roi_name"] == name for roi in target_inventory):
            target_inventory.extend(_robustness_voxel_target_inventory([binding], planning_image=ct_image))

    def _bind_rtstruct_source(
        source: str, rtstruct_path: Path
    ) -> Optional[Dict[str, Any]]:
        """Capture source identity and content before its masks are read.

        A path that is not a readable file cannot certify anything; the mask
        reader remains responsible for failing closed on it, and an unbound
        source is not allowed to contribute published dispositions.
        """
        if not Path(rtstruct_path).is_file():
            return None
        for bound in rtstruct_source_bindings:
            if bound["source_path"] == str(rtstruct_path) and bound["segmentation_source"] == source:
                return bound
        binding = next(binding for binding in source_enumeration["source_bindings"]
                       if binding["segmentation_source"] == source and binding["source_path"] == str(rtstruct_path))
        rtstruct_source_bindings.append(binding)
        target_inventory.extend(_robustness_target_inventory(binding))
        return binding

    def _record_source_dispositions(
        binding: Optional[Dict[str, Any]], sink: List[Dict[str, Any]]
    ) -> None:
        """Bind reader-recorded source dispositions to the source that produced them."""
        if sink and binding is None:
            raise RuntimeError(
                f"robustness read source dispositions from an unbound RTSTRUCT in "
                f"{course_dir}; refusing to publish uncertified dispositions"
            )
        for outcome in sink:
            if (binding["segmentation_source"] == "Custom"
                    and outcome.get("roi_name") not in binding.get("roi_names", [])):
                continue
            outcome["segmentation_source"] = binding["segmentation_source"]
            # The reader records the source it read; the robustness pass binds
            # the exact bytes it read them from. A disagreement means the two
            # did not observe the same source, which nothing may paper over.
            for column in ("source_path", "rtstruct_sop_instance_uid"):
                recorded = outcome.get(column)
                if recorded is not None and str(recorded) != binding[column]:
                    raise RuntimeError(
                        f"robustness source disposition for "
                        f"{outcome.get('roi_name')!r} reports {column}="
                        f"{recorded!r}, but the bound source is "
                        f"{binding[column]!r}"
                    )
                outcome[column] = binding[column]
            if str(outcome.get("status")) == "failed":
                # A tolerated loader failure (D22a): recorded evidence, not
                # a disposition. It must not enter the disposition rows,
                # whose contract admits only non-volumetric measurements-out
                # rows and would reject it at publication.
                for field_name in ("roi_name", "structural_code"):
                    if not _present(outcome.get(field_name)):
                        raise RuntimeError(
                            "robustness tolerated failure is missing required "
                            f"identity {field_name!r}"
                        )
                # NB-E: the loader reason is unbounded exception text (it
                # embeds the absolute source path, already published in
                # source_path, so nothing is lost by bounding it).
                reason = outcome.get("reason")
                if isinstance(reason, str) and len(reason) > 500:
                    outcome = dict(outcome)
                    outcome["reason"] = reason[:500] + "…[truncated]"
                tolerated_source_failures.append(outcome)
            else:
                source_disposition_rows.append(outcome)

    def _read_bound_rtstruct_masks(binding, *args, **kwargs):
        """Persist declaration-level identity errors before refusing the course.

        Refusals belong to the failed sidecar's source_errors, never the
        tolerated-failure list or the terminal non-measurement rows. Their
        ROI numbers preserve declarations even when their names are equal.
        """
        from .radiomics import RadiomicsCourseExtractionError

        try:
            if conversion is not None:
                kwargs["equalized_reference"] = (ct_image, conversion)
            return _rtstruct_masks(*args, **kwargs)
        except RadiomicsCourseExtractionError as exc:
            # Declarations refused alone did not stop the read; a failure
            # after them is not an identity refusal of the course.
            refusals = [row for row in kwargs["failure_outcomes"]
                        if row.get("structural_code") == "RTSTRUCT_AMBIGUOUS_ROI_NAME"
                        and row.get("refusal_scope") != "declaration"]
            if refusals:
                if binding is None:
                    raise RuntimeError("Cannot persist unbound RTSTRUCT identity refusals") from exc
                errors = [{**row, **{field: binding[field] for field in ROBUSTNESS_SOURCE_BINDING_FIELDS},
                           "error_type": type(exc).__name__} for row in refusals]
                _write_robustness_source_dispositions(
                    course_dir, run_identifier=robustness_run_identifier,
                    rows=source_disposition_rows, source_bindings=rtstruct_source_bindings,
                    effective_configuration=effective_robustness_configuration(
                        rob_config, output_name=output_path.name),
                    code_identity=run_code_identity, output_path=output_path,
                    measured_output=None, nonmeasured_outcome=ROBUSTNESS_FAILED_OUTCOME,
                    voxel_source_bindings=voxel_source_bindings,
                    source_errors=[*source_enumeration["source_errors"], *errors],
                )
            raise

    def _matches_robustness_pattern(roi_name: str, source: str) -> bool:
        return robustness_selection_matches(
            roi_name, rob_config.perturbation.apply_to_structures,
            target_selection=getattr(rob_config, "target_selection", "patterns"),
            exclude_structures=rob_config.perturbation.exclude_structures,
            segmentation_source=source, custom_provenance=custom_structure_provenance,
            interpreted_types=[kind for roi in target_inventory
                               if roi["roi_name"] == roi_name and roi["segmentation_source"] == source
                               for kind in roi["interpreted_types"]],
        )

    # Each RTSTRUCT used to be inspected two or three times per run (selection
    # expansion, generated-source policy, mask reader). The inventory is a
    # pure function of the bound bytes, which publication re-verifies, so it
    # is computed once and shared. A failed inspection is not cached: every
    # caller then fails exactly as it did on its own.
    rtstruct_inventories: Dict[Path, Any] = {}

    def _inspect_rtstruct_once(rtstruct_path: Path) -> Any:
        from .roi_requiredness import inspect_rtstruct

        key = Path(rtstruct_path)
        if key not in rtstruct_inventories:
            rtstruct_inventories[key] = inspect_rtstruct(key)
        return rtstruct_inventories[key]

    def _source_roi_classification(roi_name: str, source: str) -> Dict[str, Any]:
        evidence = [roi for roi in target_inventory
                    if roi["roi_name"] == roi_name and roi["segmentation_source"] == source]
        return classify_robustness_roi(
            source, roi_name, has_contours=any(roi["has_contours"] for roi in evidence),
            volumetric=any(roi["volumetric"] for roi in evidence),
            interpreted_types=[kind for roi in evidence for kind in roi["interpreted_types"]],
            custom_provenance=custom_structure_provenance,
        )

    def _retain_selectable(source: str) -> Callable[[str], bool]:
        """Keep mask arrays only for ROIs this run can select.

        Selection needs a pattern match and a main-radiomics identity. Every
        other ROI is still read and checked, because its read failures and
        its presence are recorded, but its array is never used.
        """
        return lambda roi_name: (
            _matches_robustness_pattern(roi_name, source)
            and _source_roi_classification(roi_name, source)["in_publication_base"]
            and (source, roi_name) in identity_catalog
        )

    def _generated_source_selection_policy(rtstruct_path: Path) -> Dict[str, Any]:
        """Scope per-ROI fatality in RS_custom and model RTSTRUCTs to the selection.

        These sources were read with no selection map, so any structurally
        flagged ROI voided the course: an unselected custom structure such as
        a bowel contour with one unreadable contour item discarded every
        selected target beside it. With the map, ROIs outside the selection
        are recorded as tolerated failures, a selected ROI with an unreadable
        contour becomes a governed structural non-measurement, and technical
        mask failures of selected ROIs still raise. An uninspectable source
        yields no map and keeps the old zero-tolerance read.

        Declarations without contour data keep their previous treatment in
        these sources (a silent skip): they are marked INVENTORY_ONLY here, so
        a course that completed before completes with the same outputs.
        """
        requiredness = _robustness_selection_requiredness(
            rtstruct_path,
            rob_config.perturbation.apply_to_structures,
            inspect=_inspect_rtstruct_once,
            target_selection=getattr(rob_config, "target_selection", "patterns"),
            exclude_structures=rob_config.perturbation.exclude_structures,
            target_inventory=target_inventory,
            segmentation_source=next((b["segmentation_source"] for b in rtstruct_source_bindings if b["source_path"] == str(rtstruct_path)), "Manual"),
            custom_provenance=custom_structure_provenance,
        )
        if requiredness is None:
            return {}
        from .radiomics import _CONTOURLESS_STRUCTURAL_CODES
        from .roi_requiredness import Requiredness

        scoped_names = next((set(binding["roi_names"]) for binding in rtstruct_source_bindings
                             if binding["source_path"] == str(rtstruct_path) and "roi_names" in binding), None)
        for observation in _inspect_rtstruct_once(Path(rtstruct_path)).named_rois:
            if ((scoped_names is not None and observation.name not in scoped_names)
                    or observation.structural_code in _CONTOURLESS_STRUCTURAL_CODES):
                requiredness[str(observation.name)] = Requiredness.INVENTORY_ONLY
        return {
            "tolerate_unselected": True,
            "requiredness_by_roi": requiredness,
            "unmeasurable_required_is_disposition": True,
        }

    def _register_mask(
        roi_name: str,
        source: str,
        mask_array: Optional[np.ndarray],
        *,
        report_missing_identity: bool = True,
    ) -> bool:
        """Register only masks with a unique main-radiomics identity."""
        key = (source, roi_name)

        def record_legacy_exclusion():
            if (rob_config.target_selection == "patterns" and not rob_config.perturbation.exclude_structures
                    and _matches_robustness_pattern(roi_name, source)):
                legacy_identity_exclusions[key] = identity_catalog_issues.get(key, {
                    "reason_code": "identity_absent_from_main_radiomics",
                    "reason_detail": f"No authoritative CT radiomics identity for {source}/{roi_name}",
                })

        if source == "Custom" and not any(
            roi["segmentation_source"] == source and roi["roi_name"] == roi_name for roi in target_inventory
        ):
            record_legacy_exclusion()
            return False
        classification = _source_roi_classification(roi_name, source)
        if not classification["volumetric"] and key not in identity_catalog:
            record_legacy_exclusion()
            return False
        if key in identity_catalog:
            all_masks.setdefault((roi_name, source), mask_array)
            return True
        if report_missing_identity and _matches_robustness_pattern(roi_name, source):
            unresolved_selected_identities[key] = identity_catalog_issues.get(
                key,
                {
                    "reason_code": "identity_absent_from_main_radiomics",
                    "reason_detail": (
                        f"No authoritative CT radiomics identity for "
                        f"{source}/{roi_name}"
                    ),
                },
            )
        return False

    def _load_nifti_sources(*, inventory_only=False):
        enumeration = source_enumeration if inventory_only or _use_nifti_masks else _evaluated_robustness_sources(
            course_dir, contract=contract,
            configuration=effective_robustness_configuration(rob_config, output_name=output_path.name),
            custom_structures_config=custom_cfg, evaluated_voxels=True, planning_image=ct_image,
            independent_custom_names=[name for label, name in identity_catalog if label == "Custom"],
        )
        for voxel_binding in enumeration["voxel_source_bindings"]:
            source, path = voxel_binding["segmentation_source"], Path(voxel_binding["source_path"])
            if "Segmentation_Original" in path.parts:
                continue
            name = path.name.removesuffix(".nii.gz")
            if source == "AutoRTS_total":
                name = name.removeprefix("total--")
            classification = classify_robustness_roi(source, name, custom_provenance=custom_structure_provenance)
            try:
                mask_img = sitk.ReadImage(str(path))
                # Presence evidence stays on the stored grid. Inventory never
                # resamples an unselected model into the planning CT volume.
                mask_array = (sitk.GetArrayViewFromImage(mask_img) if inventory_only else
                              _nifti_mask_in_reference_order(mask_img, ct_image))
            except Exception as exc:
                if (not inventory_only or classification["detector_rules"]
                        or (classification["in_publication_base"] and _matches_robustness_pattern(name, source))):
                    raise RuntimeError(f"Unreadable robustness NIfTI source {path}: {exc}") from exc
                voxel_source_bindings.append({"segmentation_source": source, "source_path": str(path),
                                              "sha256": _file_sha256(path), "inventory_only": True})
                tolerated_source_failures.append({
                    "segmentation_source": source, "source_path": str(path), "roi_name": name,
                    "rtstruct_sop_instance_uid": "not_applicable_voxel_source", "status": "failed",
                    "structural_code": "NIFTI_READ_FAILED", "reason": str(exc)[:500],
                })
                continue
            _bind_voxel_source(source, path, inventory_only=inventory_only)
            if (not inventory_only and classification["in_publication_base"]
                    and not mask_array.any() and sitk.GetArrayViewFromImage(mask_img).any()):
                source_disposition_rows.append({
                    "segmentation_source": source, "source_path": str(path), "roi_name": name,
                    "roi_number": "not_applicable_voxel_source",
                    "rtstruct_sop_instance_uid": "not_applicable_voxel_source",
                    "status": "structural_nonmeasurement", "failure_kind": "unresolved_source_scope",
                    "structural_code": "NIFTI_EMPTY_ON_PLANNING_CT_GRID",
                    "reason": "Stored voxels do not occupy the planning CT grid",
                })
            if inventory_only:
                if (mask_array.any() and classification["in_publication_base"]
                        and _matches_robustness_pattern(name, source)):
                    key = (source, name)
                    inventory_only_unresolved.add(key)
                    unresolved_selected_identities[key] = identity_catalog_issues.get(key, {
                        "reason_code": ("main_radiomics_mask_unavailable" if key in identity_catalog
                                        else "identity_absent_from_main_radiomics"),
                        "reason_detail": f"No evaluated RTSTRUCT baseline for {source}/{name}",
                    })
                continue
            new_key = (name, source) not in all_masks
            if mask_array.any() and _register_mask(name, source, mask_array) and new_key:
                voxel_mask_keys.add((name, source))

    if _use_nifti_masks:
        for source, path, _ in _standard_rtstruct_sources(contract, course_dir):
            _bind_rtstruct_source(source, path)
        if rs_custom.exists():
            _bind_rtstruct_source("Custom", rs_custom)
        for model_name, model_dir in list_custom_model_outputs(course_dir):
            _bind_rtstruct_source(f"CustomModel:{model_name}", model_dir / "rtstruct.dcm")
        _load_nifti_sources()
        # Main CT radiomics needs DICOM geometry for RTSTRUCT publication. A
        # staged NIfTI course must not invent that baseline or crash because
        # a selected clinical contour has no published identity. A retained
        # identity can use its validated exact physical-space clinical export.
        for roi in list(target_inventory):
            if roi["source_path"].endswith(".dcm") and roi["volumetric"] and _matches_robustness_pattern(roi["roi_name"], roi["segmentation_source"]):
                name, source = roi["roi_name"], roi["segmentation_source"]
                if (name, source) in all_masks:
                    continue
                if (source, name) not in identity_catalog:
                    _register_mask(name, source, None)
                    continue
                candidates = [Path(b["source_path"]) for b in source_enumeration["voxel_source_bindings"]
                              if b["segmentation_source"] == source and b.get("roi_name") == name
                              and "Segmentation_Original" in Path(b["source_path"]).parts]
                if len(candidates) != 1:
                    unresolved_selected_identities[(source, name)] = {
                        "reason_code": "main_radiomics_mask_unavailable",
                        "reason_detail": f"No unique current physical-space mask for {source}/{name}",
                    }
                    continue
                path = candidates[0]
                mask_img = sitk.ReadImage(str(path))
                # The export was placed on the contracted CT grid by the same
                # physical-space adapter main uses. Refuse a different grid;
                # interpolation cannot establish the published baseline.
                if (mask_img.GetSize() != ct_image.GetSize() or any(
                    not np.allclose(getattr(mask_img, getter)(), getattr(ct_image, getter)(), rtol=0, atol=1e-5)
                    for getter in ("GetSpacing", "GetOrigin", "GetDirection")
                )):
                    raise RuntimeError(f"Published RTSTRUCT mask has a different physical grid: {path}")
                mask_array = np.moveaxis(sitk.GetArrayFromImage(mask_img), 0, -1).astype(bool)
                if not mask_array.any():
                    raise RuntimeError(f"Empty published RTSTRUCT mask: {path}")
                _bind_voxel_source(source, path, roi_name=name)
                _register_mask(name, source, mask_array)
                physical_rtstruct_mask_keys.add((name, source))
    else:
        # Use the same contracted standard-source resolver as main CT radiomics.
        # This includes Manual and a provenance-current AutoRTS source.
        assert ct_dir is not None
        for source, rtstruct_path, expected_rois in _standard_rtstruct_sources(
            contract, course_dir
        ):
            source_sink: List[Dict[str, Any]] = []
            source_binding = _bind_rtstruct_source(source, rtstruct_path)
            # D22a (corrected): structural failures in ROIs outside this
            # step's selection must not kill the course (per-organ, not
            # per-course: an unparseable adrenal mask carries no
            # information about the selected targets). The resolver yields
            # expected_rois=None, so the selection is expanded here from
            # the configured apply_to_structures patterns against the
            # source inventory. Selected ROIs stay fail-closed via
            # ANALYSIS_REQUIRED; the rest record into the source sink.
            # best_effort stays False, so whole-source failures
            # (uninspectable RTSTRUCT, unreadable builder) stay fatal.
            selection_requiredness = _robustness_selection_requiredness(
                rtstruct_path,
                rob_config.perturbation.apply_to_structures,
                inspect=_inspect_rtstruct_once,
                target_selection=getattr(rob_config, "target_selection", "patterns"),
                exclude_structures=rob_config.perturbation.exclude_structures,
                target_inventory=target_inventory, segmentation_source=source,
                custom_provenance=custom_structure_provenance,
            )
            source_masks = _read_bound_rtstruct_masks(
                source_binding,
                ct_dir,
                rtstruct_path,
                failure_outcomes=source_sink,
                tolerate_unselected=selection_requiredness is not None,
                requiredness_by_roi=selection_requiredness,
                # A selected structure the planner declared and never drew is
                # an absent ROI, not a failed perturbation target. Without this
                # an empty placeholder voids the course and takes every other
                # selected structure with it. A generated source stays fatal:
                # an empty ROI there means the generator produced nothing.
                contourless_required_is_absence=(
                    source != _AUTO_RTSTRUCT_SOURCE
                ),
                # A selected ROI whose contour data the source inventory finds
                # unreadable is a structural non-measurement of that ROI, not a
                # reason to discard every other selected structure.
                unmeasurable_required_is_disposition=True,
                structural_inventory=rtstruct_inventories.get(Path(rtstruct_path)),
                retain_mask=_retain_selectable(source),
                # Selected ROIs are read as main CT radiomics reads them, so a
                # selected ROI outside the planning CT series is that ROI's
                # disposition, not the whole source's failure.
                scoped_reader=True,
                # RF15: a selected ROI whose strictly unparseable contours the
                # bounded quantized-plane projection resolves is read as main
                # CT radiomics reads it; otherwise its disposition is unchanged.
                quantized_scope_rescue=True,
            )
            _record_source_dispositions(source_binding, source_sink)
            allowed_names = set(expected_rois) if expected_rois else None
            loaded = 0
            for roi_name, mask_array in source_masks.items():
                if allowed_names is not None and roi_name not in allowed_names:
                    continue
                if _register_mask(roi_name, source, mask_array):
                    loaded += 1
            logger.info(
                "Loaded %d identity-matched structures from %s",
                loaded,
                source,
            )

        # RS_custom contains copied Manual/Auto support ROIs. Only identities
        # published as Custom by the main path are independent Custom ROIs.
        rs_custom = course_dir / "RS_custom.dcm"
        if rs_custom.exists():
            custom_sink: List[Dict[str, Any]] = []
            custom_binding = _bind_rtstruct_source("Custom", rs_custom)
            custom_masks = _read_bound_rtstruct_masks(
                custom_binding,
                ct_dir,
                rs_custom,
                failure_outcomes=custom_sink,
                **_generated_source_selection_policy(rs_custom),
                # Only here may a name shared by unselected declarations (a
                # derived structure named like a copied clinician contour)
                # refuse those declarations alone; a shared selected name, and
                # any collision in a model RTSTRUCT, still voids the source.
                tolerate_unselected_ambiguity=True,
                structural_inventory=rtstruct_inventories.get(Path(rs_custom)),
                scoped_reader=True,
                retain_mask=_retain_selectable("Custom"),
            )
            _record_source_dispositions(custom_binding, custom_sink)
            loaded = 0
            for roi_name, mask_array in custom_masks.items():
                if _register_mask(
                    roi_name,
                    "Custom",
                    mask_array,
                    report_missing_identity=True,
                ):
                    loaded += 1
            logger.info(
                "Loaded %d identity-matched custom structures from %d RS_custom ROIs",
                loaded,
                len(custom_masks),
            )
        else:
            logger.debug("RS_custom.dcm not found")

    # Custom models (DICOM path, skipped in NIfTI mode and handled above).
    # Technical extraction failures propagate (fail-closed); non-volumetric
    # source ROIs are recorded as geometric dispositions in the sink.
    if not _use_nifti_masks:
        for model_name, model_dir in list_custom_model_outputs(course_dir):
            rs_model = model_dir / "rtstruct.dcm"
            if rs_model.exists():
                assert ct_dir is not None
                model_sink: List[Dict[str, Any]] = []
                source_label = f"CustomModel:{model_name}"
                model_binding = _bind_rtstruct_source(source_label, rs_model)
                model_masks = _read_bound_rtstruct_masks(
                    model_binding,
                    ct_dir,
                    rs_model,
                    failure_outcomes=model_sink,
                    **_generated_source_selection_policy(rs_model),
                    structural_inventory=rtstruct_inventories.get(Path(rs_model)),
                    scoped_reader=True,
                    retain_mask=_retain_selectable(source_label),
                )
                _record_source_dispositions(model_binding, model_sink)
                loaded = 0
                for roi_name, mask_array in model_masks.items():
                    if _register_mask(roi_name, source_label, mask_array):
                        loaded += 1
                logger.info(
                    "Loaded %d identity-matched structures from custom model '%s'",
                    loaded,
                    model_name,
                )

    # Match main: voxel masks are a fallback only when DICOM loading retained
    # no identity-matched masks. Models with no RTSTRUCT remain inventoried
    # from their own voxel files, without adding measurements to a DICOM pass.
    if not _use_nifti_masks:
        if not all_masks:
            _load_nifti_sources()
            if voxel_mask_keys:
                _use_nifti_masks = True
        else:
            _load_nifti_sources(inventory_only=True)

    logger.info(
        "Total identity-matched masks collected: %d from %d unique sources",
        len(all_masks),
        len(set(source for _, source in all_masks.keys())),
    )

    # ========================================================================
    # Filter structures and resolve identities before perturbation compute
    # ========================================================================
    selected_structures: List[Tuple[str, str]] = []
    identity_ledger_rows: List[Dict[str, Any]] = []

    def _record_identity_failure(
        source: str,
        roi_name: str,
        perturbation_id: str,
        reason_detail: str,
    ) -> None:
        identity_failed_perturbations[(roi_name, source, perturbation_id)] = reason_detail
        identity_ledger_rows.append(
            {
                "segmentation_source": source,
                "roi_original_name": roi_name,
                "identity_status": "excluded",
                "measurement_type": ROBUSTNESS_MEASUREMENT_TYPE,
                "perturbation_id": perturbation_id,
                "reason_code": "perturbation_identity_validation_failed",
                "reason_detail": reason_detail,
            }
        )
        logger.warning(
            "Excluding robustness perturbation %s/%s/%s for identity failure: %s",
            source,
            roi_name,
            perturbation_id,
            reason_detail,
        )

    inventory_only_excluded = 0
    for roi_name, source in all_masks:
        if not _matches_robustness_pattern(roi_name, source):
            continue
        # Robustness quantifies the stability of PUBLISHED measurements. An
        # ROI the main radiomics path retains for inventory only (e.g. a
        # Boolean planning-helper shell with no baseline measurement) has no
        # baseline to be robust against, and the isolated worker cannot
        # extract it — observed as 104 voided courses whose missing tasks
        # were all such shells. Exclude with a ledger row, not a failure.
        classification = _source_roi_classification(roi_name, source)
        keep = classification["in_publication_base"]
        selection_class, selection_reason = classification["roi_class"], classification["publication_reason"]
        if not keep:
            inventory_only_excluded += 1
            identity_ledger_rows.append(
                {
                    "segmentation_source": source,
                    "roi_original_name": roi_name,
                    "identity_status": "excluded",
                    "measurement_type": ROBUSTNESS_MEASUREMENT_TYPE,
                    "reason_code": "robustness_not_in_publication_base",
                    "reason_detail": selection_reason,
                    **identity_catalog[(source, roi_name)].as_dict(),
                }
            )
            logger.info(
                "Excluding robustness ROI %s/%s: inventory-only class %s, "
                "no baseline measurement to be robust against",
                source,
                roi_name,
                selection_class,
            )
            continue
        selected_structures.append((roi_name, source))
        identity = identity_catalog[(source, roi_name)]
        identity_ledger_rows.append(
            {
                "segmentation_source": source,
                "roi_original_name": roi_name,
                "identity_status": "resolved",
                "measurement_type": ROBUSTNESS_MEASUREMENT_TYPE,
                **identity.as_dict(),
            }
        )

    ledger_exclusions = dict(unresolved_selected_identities)
    if selected_structures:
        ledger_exclusions.update(legacy_identity_exclusions)
    for (source, roi_name), issue in sorted(ledger_exclusions.items()):
        identity_ledger_rows.append(
            {
                "segmentation_source": source,
                "roi_original_name": roi_name,
                "identity_status": "excluded",
                "measurement_type": ROBUSTNESS_MEASUREMENT_TYPE,
                **issue,
            }
        )
        logger.warning(
            "Excluding robustness ROI %s/%s before perturbation: %s (%s)",
            source,
            roi_name,
            issue["reason_code"],
            issue["reason_detail"],
        )

    if identity_ledger_rows:
        _write_robustness_identity_ledger(
            course_dir,
            selected_count=len(identity_ledger_rows),
            rows=identity_ledger_rows,
        )

    if unresolved_selected_identities and (_use_nifti_masks or inventory_only_unresolved):
        logger.warning("Voxel source scope has %d unresolved selected identities in %s",
                       len(unresolved_selected_identities), course_dir)
        return None

    # Reject malformed source dispositions before the expensive perturbation
    # extraction. Publication still revalidates rows and source bindings.
    _validate_source_disposition_rows(
        source_disposition_rows, bindings=[*rtstruct_source_bindings, *voxel_source_bindings], error=RuntimeError
    )

    def _publish_source_dispositions(
        measured_output: Optional[Path],
        *,
        nonmeasured_outcome: str = ROBUSTNESS_SOURCE_ONLY_OUTCOME,
        source_only_basis: Optional[Dict[str, Any]] = None,
        translation_realizations: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Publish this run's terminal source dispositions, or nothing at all.

        The sidecar is written only once the run has reached a terminal,
        non-technical outcome: either a published measurement table, or a
        source-only course that measured nothing and therefore has no table.
        A technical failure raises before reaching either call site, so a
        completed sidecar is never exposed for a failed run.
        """
        _write_robustness_source_dispositions(
            course_dir,
            run_identifier=robustness_run_identifier,
            rows=source_disposition_rows,
            source_bindings=rtstruct_source_bindings,
            effective_configuration=effective_robustness_configuration(
                rob_config, output_name=output_path.name
            ),
            code_identity=run_code_identity,
            output_path=output_path,
            measured_output=measured_output,
            nonmeasured_outcome=nonmeasured_outcome,
            source_only_basis=source_only_basis,
            tolerated_failures=tolerated_source_failures,
            voxel_source_bindings=voxel_source_bindings,
            translation_realizations=translation_realizations,
            ct_source_binding=ct_source_binding,
            baseline_ct_publication=baseline_ct_publication,
            extraction_parameters_binding=extraction_parameters_binding,
        )
        logger.info(
            "Recorded %d RTSTRUCT source disposition(s) and %d tolerated "
            "source failure(s) for robustness in %s (%s)",
            len(source_disposition_rows),
            len(tolerated_source_failures),
            course_dir,
            "measured"
            if measured_output is not None
            else str(nonmeasured_outcome),
        )

    if not selected_structures:
        if unresolved_selected_identities:
            logger.warning(
                "No robustness ROI has publishable identity for %s",
                course_dir,
            )
            # An unresolved identity is not a terminal source disposition: the
            # source picture is incomplete, so nothing is published for it.
            logger.warning(
                "Not publishing robustness source dispositions for %s: %d selected "
                "ROI identities are unresolved",
                course_dir,
                len(unresolved_selected_identities),
            )
        else:
            logger.info(
                "No structures matched robustness patterns; skipping %s",
                course_dir,
            )
            # Two different terminal outcomes hide behind "nothing was
            # selected". Only a source ROI that the selection actually matched
            # and that turned out to be non-volumetric is evidence about
            # anatomy; a requested name that no source carries (or no request
            # at all) is a fact about the request, and an unrelated
            # non-volumetric ROI elsewhere in the source does not upgrade it.
            selection_matched_dispositions = [
                row
                for row in source_disposition_rows
                if _matches_robustness_pattern(str(row.get("roi_name") or ""), str(row.get("segmentation_source") or ""))
            ]
            missed = [roi for roi in target_inventory if roi["detector_rules"]
                      and not _robustness_exclusion_matches(roi["roi_name"], rob_config.perturbation.exclude_structures)
                      and not _matches_robustness_pattern(roi["roi_name"], roi["segmentation_source"])]
            if missed:
                nonmeasured_outcome = ROBUSTNESS_SELECTION_GAP_OUTCOME
                reason = "volumetric targets were not selected"
            elif any(
                row.get("failure_kind") == "unresolved_source_scope"
                for row in selection_matched_dispositions
            ):
                nonmeasured_outcome = ROBUSTNESS_SOURCE_ONLY_OUTCOME
                reason = (
                    "every source ROI matching the robustness selection is "
                    "non-volumetric, has contour data its source inventory "
                    "cannot read as one volume, or has contours that do not "
                    "resolve against the planning CT series"
                )
            elif any(
                row.get("failure_kind") == "unmeasurable_source_contour"
                for row in selection_matched_dispositions
            ):
                nonmeasured_outcome = ROBUSTNESS_SOURCE_ONLY_OUTCOME
                reason = (
                    "every source ROI matching the robustness selection is "
                    "non-volumetric or has contour data its source inventory "
                    "cannot read as one volume"
                )
            elif selection_matched_dispositions:
                nonmeasured_outcome = ROBUSTNESS_SOURCE_ONLY_OUTCOME
                reason = (
                    "every source ROI matching the robustness selection is "
                    "non-volumetric"
                )
            elif inventory_only_excluded:
                nonmeasured_outcome = ROBUSTNESS_NO_TARGET_OUTCOME
                reason = (
                    "every source ROI matching the robustness selection is "
                    "retained for inventory only by main radiomics; no "
                    "published measurement exists to be robust against"
                )
            else:
                missed = [roi for roi in target_inventory if roi["detector_rules"]
                          and not _robustness_exclusion_matches(roi["roi_name"], rob_config.perturbation.exclude_structures)
                          and not _matches_robustness_pattern(roi["roi_name"], roi["segmentation_source"])]
                nonmeasured_outcome = ROBUSTNESS_SELECTION_GAP_OUTCOME if missed else ROBUSTNESS_NO_TARGET_OUTCOME
                reason = (
                    ("no source ROI remained selected after configured exclusions; "
                     if rob_config.perturbation.exclude_structures
                     else "no source ROI matched the requested robustness selection; ")
                    + ("detected targets were unselected (technically missing)" if missed
                       else "no unexcluded target structure was detected"
                       if rob_config.perturbation.exclude_structures
                       else "no target structure was detected")
                )
            _publish_source_dispositions(
                None,
                nonmeasured_outcome=nonmeasured_outcome,
                source_only_basis={
                    **({"missed_targets": missed}
                       if nonmeasured_outcome in ROBUSTNESS_NO_MATCH_OUTCOMES else {}),
                    "selected_structure_count": 0,
                    "unresolved_identity_count": 0,
                    "inventory_only_excluded_count": inventory_only_excluded,
                    "collected_mask_count": len(all_masks),
                    "source_disposition_count": len(source_disposition_rows),
                    "selection_matched_nonvolumetric_count": len(
                        selection_matched_dispositions
                    ),
                    "requested_selection": sorted(
                        str(pattern)
                        for pattern in rob_config.perturbation.apply_to_structures
                    ),
                    "reason": reason,
                },
            )
        return None

    if extraction_parameters_binding is None:
        raise RuntimeError("CT extraction parameters cannot be bound for robustness measurement")
    if baseline_ct_publication["radiomics_ct.parquet"] is not None:
        _verify_baseline_ct_parameter_hashes(
            course_dir / "radiomics_ct.parquet", selected_structures,
            Path(extraction_parameters_binding["path"]), custom_structure_provenance,
        )

    logger.info("Selected %d structure(s) for robustness analysis:", len(selected_structures))
    for roi_name, source in selected_structures:
        logger.info("  - %s (from %s)", roi_name, source)

    # ========================================================================
    # Extract features for each structure with perturbations
    # ========================================================================
    from .radiomics import _mask_from_array_like
    
    # Import parallel processing helpers
    try:
        from .radiomics_parallel import (
            _prepare_radiomics_task,
            _isolated_radiomics_extraction_with_retry,
            _calculate_optimal_workers,
            _apply_thread_limit,
            _resolve_thread_limit
        )
        has_parallel = True
    except ImportError:
        logger.warning("Parallel radiomics helpers not available; falling back to sequential processing")
        has_parallel = False

    disable_parallel = os.environ.get("RTPIPELINE_DISABLE_PARALLEL_RADIOMICS", "0").strip().lower()
    if disable_parallel not in {"", "0", "false", "no"}:
        logger.info("Parallel radiomics disabled via RTPIPELINE_DISABLE_PARALLEL_RADIOMICS=%s", disable_parallel)
        has_parallel = False
    all_features = []
    generated_nonmeasurement_keys = set()
    roi_translation_realizations: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    course_seed_key = (
        f"{course_dir.parent.name}/{course_dir.name}/{series_uid}"
        if bool(getattr(rob_config.perturbation, "course_specific_seeds", False))
        else None
    )
    from .radiomics_ct_contract import CT_EXTRACTION_ARMS
    def _identity_failure_technical_rows(
        source: str,
        roi_name: str,
        perturbation_id: str,
        reason_detail: str,
        *,
        mask_identity: Optional[str] = None,
        task_params: Optional[Mapping[str, Any]] = None,
        task_index: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        from .robustness_watchdog import technical_rows

        evidence: Dict[str, Any] = {"reason_detail": str(reason_detail)}
        if task_index is not None:
            evidence["task_index"] = int(task_index)
        return technical_rows(
            {
                "__technical_failure__": {
                    "reason_code": "perturbation_identity_validation_failed",
                    "evidence": evidence,
                },
                "roi_name": roi_name,
                "perturbation_id": perturbation_id,
            },
            identity_catalog[(source, roi_name)].as_dict(),
            robustness_run_identifier,
            mask_identity,
            dict(task_params) if task_params is not None else None,
        )

    def condition_context(roi_name, source):
        return {
            "configuration": effective_robustness_configuration(
                rob_config, output_name=output_path.name
            ),
            "seed": ([42, course_seed_key] if course_seed_key else 42),
            "sources": [binding for binding in
                [*rtstruct_source_bindings, *voxel_source_bindings]
                if binding.get("segmentation_source") == source
                and binding.get("roi_name", roi_name) == roi_name]}
    def generated_nonmeasurement(roi_name, source, pert_id, outcome):
        from .extraction_progress import (
            BoundItem,
            image_identity,
            radiomics_settings,
            restamp,
        )
        from .radiomics_ct_contract import current_code_revision

        identity = identity_catalog[(source, roi_name)].as_dict()
        item = BoundItem(
            course_dir / ".robustness-progress/nonmeasurements",
            [identity, pert_id, "paired_ct_arms", ([42, course_seed_key] if course_seed_key else 42)],
            {
                "robustness": effective_robustness_configuration(
                    rob_config, output_name=output_path.name
                ),
                "radiomics": radiomics_settings(config),
            },
            {
                "image": image_identity(ct_image),
                "source_mask": hashlib.sha256(all_masks[(roi_name, source)].tobytes()).hexdigest(),
            },
        )
        rows = item.load()
        if rows is None:
            rows = nonmeasurement_rows(outcome, identity, pert_id, robustness_run_identifier)
            item.commit(rows)
        else:
            rows = restamp(
                rows,
                {
                    "run_identifier": robustness_run_identifier,
                    "code_revision": current_code_revision(),
                },
            )
        return pd.DataFrame(rows)
    # robustness_run_identifier was generated before mask collection so the
    # source-disposition sidecar and the published table share one identity.
    expected_perturbations: Dict[Tuple[str, str], set[str]] = {}
    identity_failed_perturbations: Dict[Tuple[str, str, str], str] = {}
    # Producer declarations from parallel worker records, keyed by
    # (roi, source, perturbation, arm); see ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS.
    feature_declarations: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    # Prepare tasks for parallel execution
    tasks = []
    temp_dir = None
    
    if has_parallel:
        temp_dir = Path(tempfile.mkdtemp(prefix='rob_radiomics_'))
        # Apply thread limit to main process
        _apply_thread_limit(_resolve_thread_limit(getattr(config, 'radiomics_thread_limit', None)))
    
    noise_cache = {}
    image_digest_cache = {}
    try:
        if has_parallel:
            assert temp_dir is not None
            # Selected ROIs are prepared by _prepare_robustness_roi, in this
            # process or in a pool sized by the course worker budget. The CT
            # and its noisy copies are written once here; workers receive the
            # source mask and the image paths, never an image.
            prep_workers = _robustness_worker_budget(config)
            requests: List[Dict[str, Any]] = []
            image_paths: Dict[Any, str] = {}
            perturbation = rob_config.perturbation
            use_ntcv = (
                perturbation.max_translation_mm > 0 or
                perturbation.n_random_contour_realizations > 0 or
                any(n > 0 for n in perturbation.noise_levels)
            )
            if selected_structures:
                from .radiomics_parallel import _radiomics_task_image_path

                image_cache = {"images": image_digest_cache}
                if use_ntcv:
                    noise_levels = _ntcv_factors(perturbation)[3]
                    image_paths = {
                        index: str(_radiomics_task_image_path(image, temp_dir, image_cache))
                        for index, (_, image) in enumerate(
                            _ntcv_noise_images(
                                ct_image,
                                noise_levels,
                                noise_cache,
                                course_seed_key=course_seed_key,
                                course_specific_seeds=bool(perturbation.course_specific_seeds),
                            )
                        )
                    }
                else:
                    image_paths["original"] = str(
                        _radiomics_task_image_path(ct_image, temp_dir, image_cache)
                    )
                noise_cache.clear()
                # The images are on disk; release the CT copies they came from.
                image_digest_cache.clear()
                del image_cache
            ct_geometry = (
                ct_image.GetSize(), ct_image.GetSpacing(),
                ct_image.GetDirection(), ct_image.GetOrigin(),
            )
            for roi_name, source in selected_structures:
                mask_array = all_masks[(roi_name, source)]
                if mask_array is None:
                    raise RuntimeError(
                        f"robustness selected {source}/{roi_name} but did not keep its mask"
                    )
                requests.append({
                    "roi_name": roi_name,
                    "source": source,
                    "mask": mask_array,
                    "ct_geometry": ct_geometry,
                    "perturbation": perturbation,
                    "image_paths": image_paths,
                    "config": config,
                    "course_dir": str(course_dir),
                    "temp_dir": str(temp_dir),
                    "run_identifier": robustness_run_identifier,
                    "source_identity": identity_catalog[(source, roi_name)].as_dict(),
                    "itk_threads": sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(),
                    "course_seed_key": course_seed_key,
                })
            logger.info(
                "Preparing perturbations for %d robustness ROI(s) with %d worker(s)",
                len(requests), max(1, min(prep_workers, len(requests))),
            )
            prepared_rois = _prepare_robustness_rois(
                requests, prep_workers, get_context("spawn")
            )
            del requests
            for (roi_name, source), prepared in zip(selected_structures, prepared_rois):
                expected_perturbations[(roi_name, source)] = set(prepared["perturbation_ids"])
                roi_translation_realizations[(roi_name, source)] = dict(
                    prepared.get("translation_realizations", {})
                )
                for pert_id, outcome in prepared["nonmeasurements"]:
                    all_features.append(generated_nonmeasurement(roi_name, source, pert_id, outcome))
                    generated_nonmeasurement_keys.update(
                        (roi_name, source, pert_id, arm) for arm in CT_EXTRACTION_ARMS
                    )
                from .acquisition_scale import image_hu_verification_status
                ct_hu = image_hu_verification_status(ct_image)
                for pert_id, task_file, task_params in prepared["tasks"]:
                    # Add perturbation-specific metadata to extra_metadata
                    task_params['extra_metadata'] = {'perturbation_id': pert_id}
                    task_params["__progress_context__"] = condition_context(roi_name, source)
                    task_params["_ct_hu_verified"] = bool(ct_hu["hu_verified"])
                    task_params["_ct_hu_status"] = str(ct_hu["status"])
                    task_params["_ct_hu_detail"] = str(ct_hu["detail"])
                    tasks.append((task_file, task_params))
                logger.info(
                    "Prepared %d robustness task(s) and %d geometric non-measurement(s) "
                    "for %s (%s)",
                    len(prepared["tasks"]), len(prepared["nonmeasurements"]), roi_name, source,
                )
        else:
            for roi_name, source in selected_structures:
                mask_array = all_masks[(roi_name, source)]
                if mask_array is None:
                    raise RuntimeError(
                        f"robustness selected {source}/{roi_name} but did not keep its mask"
                    )
                mask_img = _mask_from_array_like(ct_image, mask_array)

                # Check if NTCV mode is enabled (any perturbation beyond volume is configured)
                use_ntcv = (
                    rob_config.perturbation.max_translation_mm > 0 or
                    rob_config.perturbation.n_random_contour_realizations > 0 or
                    any(n > 0 for n in rob_config.perturbation.noise_levels)
                )

                roi_realizations: Dict[str, Dict[str, Any]] = {}
                if use_ntcv:
                    # Generate NTCV perturbation chain
                    perturbed_masks, perturbed_images = generate_ntcv_perturbations(
                        mask_img,
                        ct_image,
                        rob_config.perturbation,
                        roi_name,
                        course_seed_key=course_seed_key,
                        _noise_cache=noise_cache,
                        _translation_realizations=roi_realizations,
                    )
                else:
                    # Legacy mode: volume-only perturbations
                    # C19 fix: honor intensity config — use large_volume_changes for aggressive
                    intensity = rob_config.perturbation.intensity
                    if intensity == "aggressive":
                        volume_changes = rob_config.perturbation.large_volume_changes
                    else:
                        volume_changes = rob_config.perturbation.small_volume_changes
                    perturbed_masks = generate_perturbed_masks(
                        mask_img,
                        volume_changes,
                        roi_name,
                    )
                    roi_realizations[""] = {
                        "requested_translation_mm": [0.0, 0.0, 0.0],
                        "realized_translation_mm": [0.0, 0.0, 0.0],
                    }
                    perturbed_images = None

                roi_translation_realizations[(roi_name, source)] = roi_realizations
                if len(perturbed_masks) < 2:
                    raise RuntimeError(
                        f"insufficient perturbations for {roi_name} ({source}): "
                        f"generated {len(perturbed_masks)}"
                    )
                expected_perturbations[(roi_name, source)] = set(perturbed_masks)
                for pert_id, outcome in list(perturbed_masks.items()):
                    if isinstance(outcome, GeometricNonmeasurement):
                        all_features.append(generated_nonmeasurement(roi_name, source, pert_id, outcome))
                        generated_nonmeasurement_keys.update(
                            (roi_name, source, pert_id, arm) for arm in CT_EXTRACTION_ARMS
                        )
                        del perturbed_masks[pert_id]
                if not perturbed_masks:
                    continue

                # Sequential extraction
                features_df = extract_features_for_masks(
                    ct_image,
                    perturbed_masks,
                    config,
                    modality="CT",
                    structure_name=roi_name,
                    patient_id=course_dir.parent.name,
                    course_id=course_dir.name,
                    perturbed_images=perturbed_images,
                    segmentation_source=source,
                    run_identifier=robustness_run_identifier,
                    source_identity=identity_catalog[(source, roi_name)],
                    progress_root=course_dir / ".robustness-progress",
                    progress_context=condition_context(roi_name, source),
                )
                seq_identity_failures: Dict[str, str] = {}
                for perturbation_id, reason_detail in features_df.attrs.get(
                    "identity_failures", {}
                ).items():
                    _record_identity_failure(
                        source, roi_name, str(perturbation_id), str(reason_detail)
                    )
                    seq_identity_failures[str(perturbation_id)] = str(reason_detail)
                if not features_df.empty and "perturbation_id" in features_df.columns:
                    source_identity = identity_catalog[(source, roi_name)]
                    for pert_id in sorted(perturbed_masks):
                        if str(pert_id) in seq_identity_failures:
                            continue
                        sub = features_df[features_df["perturbation_id"].astype(str) == str(pert_id)]
                        if sub.empty:
                            continue
                        if (
                            "robustness_status" in sub.columns
                            and sub["robustness_status"].eq("technical_failure").all()
                        ):
                            continue
                        try:
                            _validate_extracted_feature_frame(
                                sub,
                                {str(pert_id)},
                                f"{source}/{roi_name}/{pert_id}",
                                expected_source_identity=source_identity,
                            )
                        except RobustnessIdentityError as exc:
                            _record_identity_failure(source, roi_name, str(pert_id), str(exc))
                            seq_identity_failures[str(pert_id)] = str(exc)
                if seq_identity_failures:
                    if not features_df.empty and "perturbation_id" in features_df.columns:
                        features_df = features_df[
                            ~features_df["perturbation_id"].astype(str).isin(seq_identity_failures)
                        ].copy()
                    extra_tech_rows: List[Dict[str, Any]] = []
                    for pert_id, reason_detail in seq_identity_failures.items():
                        mask_id = (
                            _perturbed_mask_identity(perturbed_masks[pert_id])
                            if pert_id in perturbed_masks else None
                        )
                        extra_tech_rows.extend(_identity_failure_technical_rows(
                            source, roi_name, pert_id, reason_detail,
                            mask_identity=mask_id,
                        ))
                    if extra_tech_rows:
                        tech_df = pd.DataFrame(extra_tech_rows)
                        features_df = (
                            tech_df
                            if features_df.empty
                            else pd.concat([features_df, tech_df], ignore_index=True)
                        )
                if not features_df.empty:
                    features_df["segmentation_source"] = source
                    all_features.append(features_df)
                # Sequential extraction has finished. Release this ROI's voxel
                # buffers before generating the next grid.
                del perturbed_masks, perturbed_images

        # Execute parallel tasks
        if has_parallel and tasks:
            max_workers = max(1, min(_robustness_worker_budget(config), len(tasks)))
            logger.info("Processing %d robustness perturbations with %d workers", len(tasks), max_workers)

            ctx = get_context('spawn')

            # Timeout configuration for watchdog
            course_timeout = _robustness_course_timeout(len(tasks), max_workers)
            progress_timeout = int(os.environ.get("RTPIPELINE_ROBUSTNESS_PROGRESS_TIMEOUT", "300"))  # 5 min default

            from .robustness_watchdog import technical_rows
            from .extraction_progress import ResumableResults
            with ResumableResults(
                ctx, _isolated_radiomics_extraction_with_retry, tasks, max_workers,
                course_timeout=course_timeout, progress_timeout=progress_timeout,
            ) as results_iter:
                completed_count = 0
                total_count = len(tasks)
                successful_task_keys: set[Tuple[str, str, str, str]] = set(generated_nonmeasurement_keys)
                start_time = time.monotonic()
                timed_out = False
                returned_indices = set()
                # Results arrive in completion order, which depends on worker
                # count and timing. Frames, identity failures and producer
                # declarations are kept by task index and released in task
                # order below, so the table's column order and the identity
                # ledger do not depend on scheduling.
                result_frames: Dict[int, pd.DataFrame] = {}
                identity_failures: Dict[int, Tuple[str, str, str, str]] = {}
                declarations_by_task: Dict[int, Dict[Tuple[str, str, str, str], Dict[str, Any]]] = {}
                while completed_count < total_count:
                    try:
                        result = results_iter.next(timeout=10)
                    except MPTimeoutError:
                        continue
                    except StopIteration:
                        break
                    index = result.get("__task_index__")
                    if not isinstance(index, int) or index in returned_indices or not 0 <= index < total_count:
                        raise RuntimeError("duplicate or invalid robustness task result identity")
                    returned_indices.add(index)
                    task_params = tasks[index][1]
                    if any(str(result.get(key, "")) != str(task_params.get(key, ""))
                           for key in ("roi_name", "segmentation_source")) or (
                        result.get("perturbation_id") != task_params.get("extra_metadata", {}).get("perturbation_id")
                    ):
                        raise RuntimeError("robustness result does not match submitted condition")
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == total_count:
                        elapsed = time.monotonic() - start_time
                        eta = (total_count-completed_count)*elapsed/completed_count
                        logger.info("Robustness progress: %d/%d (%.1f%%), ETA: %.1fs",
                                    completed_count, total_count, 100*completed_count/total_count, eta)
                    if "__technical_failure__" in result:
                        roi_name, source, perturbation_id = (
                            result["roi_name"], result["segmentation_source"], result["perturbation_id"])
                        failed_rows = technical_rows(
                            result, identity_catalog[(source, roi_name)].as_dict(),
                            robustness_run_identifier, task_params["perturbed_mask_identity"], task_params,
                        )
                        result_frames[index] = pd.DataFrame(failed_rows)
                        successful_task_keys.update((roi_name, source, perturbation_id, arm) for arm in CT_EXTRACTION_ARMS)
                        continue

                    # Process result if we got one

                    if result:
                        rows = _feature_rows_from_worker_result(result)
                        if rows:
                            result_frame = pd.DataFrame(rows)
                            roi_name = str(result.get("roi_name", ""))
                            source = str(result.get("segmentation_source", ""))
                            perturbation_id = str(result.get("perturbation_id", ""))
                            if (roi_name, source, perturbation_id) in identity_failed_perturbations:
                                continue
                            source_identity = identity_catalog.get((source, roi_name))
                            try:
                                if source_identity is None:
                                    raise RobustnessIdentityError(
                                        "Robustness worker result has no authoritative "
                                        f"identity for {source}/{roi_name}"
                                    )
                                _validate_extracted_feature_frame(
                                    result_frame,
                                    {perturbation_id},
                                    f"{source}/{roi_name}/{perturbation_id}",
                                    expected_source_identity=source_identity,
                                )
                            except RobustnessIdentityError as exc:
                                # Recorded in task order after the loop; keep
                                # the condition in requested_condition_ids as
                                # a technical_failure so completion is never faked.
                                identity_failures[index] = (
                                    source, roi_name, perturbation_id, str(exc)
                                )
                                failed_rows = _identity_failure_technical_rows(
                                    source,
                                    roi_name,
                                    perturbation_id,
                                    str(exc),
                                    mask_identity=task_params["perturbed_mask_identity"],
                                    task_params=task_params,
                                    task_index=index,
                                )
                                result_frames[index] = pd.DataFrame(failed_rows)
                                successful_task_keys.update(
                                    (roi_name, source, perturbation_id, arm)
                                    for arm in CT_EXTRACTION_ARMS
                                )
                                continue
                            for extraction_arm in result_frame[
                                "extraction_arm"
                            ].astype(str).unique():
                                successful_task_keys.add(
                                    (
                                        roi_name,
                                        source,
                                        perturbation_id,
                                        extraction_arm,
                                    )
                                )
                            declarations_by_task[index] = {
                                (roi_name, source, perturbation_id, arm): declaration
                                for arm, declaration in _feature_declarations_from_records(
                                    result.get("__records__", [])
                                ).items()
                            }
                            result_frames[index] = result_frame
                            results_iter.commit(index, result)
                        else:
                            # The worker returned only disposition records
                            # (e.g. the resource guard refused the perturbed
                            # mask). Dropping them left the condition missing
                            # and failed the course with no recorded cause, so
                            # the condition is recorded as a technical failure
                            # carrying the worker's own dispositions.
                            roi_name = str(result.get("roi_name", ""))
                            source = str(result.get("segmentation_source", ""))
                            perturbation_id = str(result.get("perturbation_id", ""))
                            if (roi_name, source, perturbation_id) in identity_failed_perturbations:
                                continue
                            failure = _empty_worker_result_failure(result)
                            logger.error(
                                "Robustness worker returned no scalar features for %s/%s "
                                "(perturbation %s); recorded as technical failure %s",
                                source,
                                roi_name,
                                perturbation_id,
                                failure["reason_code"],
                            )
                            result_frames[index] = pd.DataFrame(technical_rows(
                                {"__technical_failure__": failure, "roi_name": roi_name,
                                 "perturbation_id": perturbation_id},
                                identity_catalog[(source, roi_name)].as_dict(),
                                robustness_run_identifier,
                                task_params["perturbed_mask_identity"],
                                task_params,
                            ))
                            successful_task_keys.update(
                                (roi_name, source, perturbation_id, arm)
                                for arm in CT_EXTRACTION_ARMS
                            )

                for index in sorted(result_frames):
                    all_features.append(result_frames[index])
                for index in sorted(identity_failures):
                    _record_identity_failure(*identity_failures[index])
                for index in sorted(declarations_by_task):
                    feature_declarations.update(declarations_by_task[index])
                del result_frames

                expected_task_keys = {
                    (roi_name, source, perturbation_id, arm)
                    for (roi_name, source), perturbation_ids in expected_perturbations.items()
                    for perturbation_id in perturbation_ids
                    for arm in CT_EXTRACTION_ARMS
                }
                missing_task_keys = sorted(expected_task_keys - successful_task_keys)
                unexpected_task_keys = sorted(successful_task_keys - expected_task_keys)
                if (
                    timed_out
                    or completed_count != total_count
                    or missing_task_keys
                    or unexpected_task_keys
                ):
                    raise RuntimeError(
                        "incomplete robustness extraction: "
                        f"completed={completed_count}/{total_count}, "
                        f"successful={len(successful_task_keys)}, "
                        f"missing={missing_task_keys}, unexpected={unexpected_task_keys}, "
                        f"timed_out={timed_out}"
                    )

    except Exception as e:
        logger.error("Robustness analysis failed: %s", e)
        import traceback
        logger.error(traceback.format_exc())
        raise
    finally:
        if temp_dir and temp_dir.exists():
            try:
                shutil.rmtree(temp_dir)
            except Exception as e:
                logger.debug("Failed to clean up temp dir %s: %s", temp_dir, e)

    if identity_failed_perturbations:
        _write_robustness_identity_ledger(
            course_dir,
            selected_count=len(identity_ledger_rows),
            rows=identity_ledger_rows,
        )

    if not all_features:
        logger.warning("No features extracted for robustness analysis in %s", course_dir)
        return None

    # Combine all features
    combined_df = pd.concat(all_features, ignore_index=True)
    if "robustness_status" not in combined_df:
        combined_df["robustness_status"] = "measured"
    else:
        combined_df["robustness_status"] = combined_df["robustness_status"].fillna("measured")
    if "roi_name" in combined_df.columns and "structure" not in combined_df.columns:
        combined_df.rename(columns={"roi_name": "structure"}, inplace=True)
    if "roi_name" in combined_df and "structure" in combined_df:
        combined_df["structure"] = combined_df["structure"].fillna(combined_df["roi_name"])
    if feature_declarations:
        explained_rows = []
        for (roi_name, source), expected_ids in expected_perturbations.items():
            if not expected_ids:
                continue
            group = combined_df[
                (combined_df["structure"].astype(str) == str(roi_name))
                & (combined_df["segmentation_source"].astype(str) == str(source))
            ]
            explained = _declare_not_evaluable_features(group, {
                (pid, arm): declaration
                for (d_roi, d_source, pid, arm), declaration in feature_declarations.items()
                if (d_roi, d_source) == (roi_name, source)
            })
            if explained is not group:
                explained_rows.append(explained.iloc[len(group):])
        if explained_rows:
            combined_df = pd.concat([combined_df, *explained_rows], ignore_index=True)
    for (roi_name, source), expected_ids in expected_perturbations.items():
        if not expected_ids:
            continue
        group = combined_df[
            (combined_df["structure"].astype(str) == str(roi_name))
            & (combined_df["segmentation_source"].astype(str) == str(source))
        ]
        _validate_extracted_feature_frame(
            group,
            expected_ids,
            f"{source}/{roi_name}",
            expected_source_identity=identity_catalog[(source, roi_name)],
        )

    for (roi_name, source), requested_ids in expected_perturbations.items():
        selected = ((combined_df["structure"] == roi_name)
                    & (combined_df["segmentation_source"] == source))
        impossible_ids = sorted(set(combined_df.loc[
            selected & combined_df["robustness_status"].eq("geometrically_impossible"),
            "perturbation_id",
        ]))
        combined_df.loc[selected, "requested_condition_ids"] = json.dumps(sorted(requested_ids))
        combined_df.loc[selected, "impossible_condition_ids"] = json.dumps(impossible_ids)
        combined_df.loc[selected, "possible_condition_count"] = len(requested_ids) - len(impossible_ids)

    req_translations: List[Optional[str]] = []
    real_translations: List[Optional[str]] = []
    for struct_val, source_val, pert_val in zip(
        combined_df.get("structure", pd.Series(dtype=str)),
        combined_df.get("segmentation_source", pd.Series(dtype=str)),
        combined_df.get("perturbation_id", pd.Series(dtype=str)),
    ):
        t_map = roi_translation_realizations.get((str(struct_val), str(source_val)), {})
        t_key = _ntcv_translation_key_for_pert_id(str(pert_val))
        entry = t_map.get(t_key)
        if entry is None:
            req_translations.append(None)
            real_translations.append(None)
        else:
            req_val = entry.get("requested_translation_mm")
            real_val = entry.get("realized_translation_mm")
            req_translations.append(json.dumps(req_val) if req_val is not None else None)
            real_translations.append(json.dumps(real_val) if real_val is not None else None)
    combined_df["requested_translation_mm"] = pd.Series(req_translations, index=combined_df.index, dtype="object")
    combined_df["realized_translation_mm"] = pd.Series(real_translations, index=combined_df.index, dtype="object")
    serialized_translation_realizations = [
        {
            "segmentation_source": source,
            "structure": roi_name,
            "translation_suffix": (t_suffix if t_suffix else "origin"),
            "requested_translation_mm": entry["requested_translation_mm"],
            "realized_translation_mm": entry["realized_translation_mm"],
        }
        for (roi_name, source), t_map in sorted(
            roi_translation_realizations.items(), key=lambda item: (item[0][1], item[0][0])
        )
        for t_suffix, entry in sorted(t_map.items(), key=lambda item: item[0])
    ]

    from .radiomics_ct_contract import _rasterizer_columns
    from .stage_completion import execution_environment_fingerprint

    for _col_name, _col_val in (
        *_rasterizer_columns("nifti/no-polygon-fill" if _use_nifti_masks else None).items(),
        ("environment_fingerprint", execution_environment_fingerprint()),
    ):
        combined_df[_col_name] = _col_val

    if not _use_nifti_masks:
        # A mixed course keeps the backend of each measured mask source.
        for roi_name, source in voxel_mask_keys:
            voxel_rows = (combined_df["roi_original_name"].eq(roi_name)
                          & combined_df["segmentation_source"].eq(source))
            for column, value in _rasterizer_columns("nifti/no-polygon-fill").items():
                combined_df.loc[voxel_rows, column] = value

    for roi_name, source in physical_rtstruct_mask_keys:
        rtstruct_rows = (combined_df["roi_original_name"].eq(roi_name)
                         & combined_df["segmentation_source"].eq(source))
        for column, value in _rasterizer_columns().items():
            combined_df.loc[rtstruct_rows, column] = value

    if rob_config.target_selection != "patterns" or rob_config.perturbation.exclude_structures:
        combined_df["target_selection"] = getattr(rob_config, "target_selection", "patterns")
        if rob_config.perturbation.exclude_structures:
            combined_df["exclude_structures"] = json.dumps(rob_config.perturbation.exclude_structures)
        if "configured_parameter_hash" in combined_df:
            combined_df["extraction_configured_parameter_hash"] = combined_df["configured_parameter_hash"]
            combined_df["configured_parameter_hash"] = _selection_bound_parameter_hashes(
                combined_df["extraction_configured_parameter_hash"], rob_config.target_selection,
                rob_config.perturbation.exclude_structures,
            )
        combined_df["robustness_configuration_sha256"] = _content_sha256(
            effective_robustness_configuration(rob_config, output_name=output_path.name)
        )
    combined_df = _order_robustness_rows(combined_df)

    # Bind the published rows to the run that produced them: a table carrying a
    # foreign run identifier cannot be certified by this run's dispositions.
    if "run_identifier" in combined_df.columns:
        published_runs = {
            str(value)
            for value in combined_df["run_identifier"].dropna().unique()
        }
        foreign_runs = sorted(published_runs - {str(robustness_run_identifier)})
        if foreign_runs:
            raise RuntimeError(
                f"robustness rows for {course_dir} carry run identifiers "
                f"{foreign_runs} that are not this run "
                f"({robustness_run_identifier})"
            )

    # Preserve validated measurements and the exact failed-condition inventory.
    # A technical failure remains a failed stage, so the CLI never creates a
    # success sentinel and aggregation cannot silently use an incomplete grid.
    technical_failure_count = int(combined_df["robustness_status"].eq("technical_failure").sum())

    # Verify provenance *before* publishing, not after: a table that nothing
    # can certify must never exist, not even briefly. The masks were read from
    # these RTSTRUCT bytes and decided by this code, so a source or a deciding
    # module that changed while the run worked invalidates the run itself.
    _verify_rtstruct_source_bindings(
        rtstruct_source_bindings,
        error=RuntimeError,
        context="refusing to publish robustness measurements",
    )
    _verify_measurement_inputs(
        course_dir, ct_source_binding, baseline_ct_publication,
        measured=True, error=RuntimeError, contract=load_course_contract(course_dir),
    )
    _verify_extraction_parameters_binding(
        extraction_parameters_binding,
        error=RuntimeError,
        context="refusing to publish robustness measurements",
    )
    _verify_robustness_code_identity(
        run_code_identity,
        context="refusing to publish robustness measurements",
    )

    from .radiomics_rasterizer import require_table_rasterizer
    require_table_rasterizer(combined_df)

    # Partial rows are evidence of a failed run, never an aggregation input.
    publication_path = (
        robustness_failed_evidence_path(output_path)
        if technical_failure_count else output_path
    )
    from .course_manifest import require_no_output_symlinks

    require_no_output_symlinks(publication_path)
    try:
        publication_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = publication_path.with_name(publication_path.name + ".tmp")
        require_no_output_symlinks(temporary_output)
        try:
            combined_df.to_parquet(temporary_output, index=False)
            from .durable_progress import final_result_writer
            final_result_writer(publication_path, temporary_output.read_bytes())
        finally:
            temporary_output.unlink(missing_ok=True)
    except Exception as e:
        raise RuntimeError(f"failed to save robustness results to {publication_path}: {e}") from e
    if technical_failure_count:
        raise RobustnessPartialExtractionError(
            f"incomplete robustness extraction: published partial results to {publication_path}; "
            f"technical_failure_arm_rows={technical_failure_count}; see exact conditions and evidence in parquet",
            run_identifier=robustness_run_identifier,
            evidence_path=publication_path,
        )

    try:
        _publish_source_dispositions(
            output_path,
            translation_realizations=serialized_translation_realizations,
        )
    except BaseException:
        # The nominal completed table was never certified, so it is withdrawn
        # rather than left looking like a measured result. The deliberately
        # partial technical_failure table is a different case: it raises above,
        # before this point, and its failed-condition evidence stays published.
        output_path.unlink(missing_ok=True)
        raise
    logger.info(
        "Saved robustness feature values to %s (%d rows, %d unique perturbations)",
        output_path,
        len(combined_df),
        combined_df["perturbation_id"].nunique(),
    )
    return output_path


# ============================================================================
# Typed course outcome: what one robustness course step actually established
# ============================================================================


class RobustnessNotRequestedError(RuntimeError):
    """Robustness (or its perturbation mode) is switched off for this course.

    A disabled stage is a configuration state, not a course outcome. It is its
    own error type so a caller must branch on it explicitly instead of reading
    a ``None`` as either success or failure, and so a disabled run can never
    reach the admission path and adopt a previous run's sidecar.
    """


# These outcomes close the step. Only a measured outcome contributes values;
# a target selection gap completes with explicit technically missing accounting.
ROBUSTNESS_STEP_COMPLETING_OUTCOMES = frozenset(
    {ROBUSTNESS_MEASURED_OUTCOME, ROBUSTNESS_SOURCE_ONLY_OUTCOME,
     *ROBUSTNESS_NO_MATCH_OUTCOMES}
)


@dataclass(frozen=True)
class RobustnessCourseOutcome:
    """One course's terminal, admitted robustness outcome.

    Produced only by :func:`run_robustness_course`, and only from evidence the
    current run published: the outcome, the run identifier, the exact output
    name, the disposition sidecar and its digest, and (for a measured course)
    the exact table bytes. ``None`` alone never produces one of these.
    """

    course_dir: Path
    patient_id: str
    course_id: str
    run_identifier: str
    measurement_outcome: str
    output_name: str
    dispositions_path: Path
    dispositions_sha256: str
    source_disposition_count: int
    effective_configuration_sha256: str
    measured_output: Optional[Path] = None
    measured_output_sha256: Optional[str] = None

    @property
    def measured(self) -> bool:
        return self.measurement_outcome == ROBUSTNESS_MEASURED_OUTCOME

    @property
    def completes_step(self) -> bool:
        """Whether this admitted outcome closes the course step."""
        return self.measurement_outcome in ROBUSTNESS_STEP_COMPLETING_OUTCOMES


def _require_course_output_path(course_dir: Path, output_path: Path) -> Path:
    """The output must be one named file inside the course being processed."""
    from .course_manifest import require_no_output_symlinks

    course_dir = Path(course_dir)
    output_path = Path(output_path)
    require_no_output_symlinks(course_dir)
    require_no_output_symlinks(output_path)
    require_no_output_symlinks(robustness_source_dispositions_path(course_dir))
    if output_path.name != str(output_path.name).strip() or not output_path.name:
        raise ValueError(f"robustness output name {output_path.name!r} is unusable")
    if output_path.parent.resolve(strict=False) != course_dir.resolve(strict=False):
        raise ValueError(
            f"robustness output {output_path} is not inside course {course_dir}"
        )
    return output_path


def _admit_source_only_course_outcome(
    course_dir: Path,
    *,
    rob_config: "RobustnessConfig",
    output_name: str,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Read this run's sidecar for a course that published no table.

    The run identifier comes from the sidecar because no table exists to
    declare one; every other binding (sources, code, configuration, digests,
    outcome, and the absence of a table) is re-checked by the loader, and the
    caller has already established that the sidecar is this run's own.
    """
    path = robustness_source_dispositions_path(course_dir)
    if not path.is_file():
        raise RuntimeError(
            f"robustness for {course_dir} produced no measurement table and no "
            "source-disposition evidence; an absent answer is a failure, not a "
            "completed course"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(
            f"robustness source dispositions {path} are not a record: "
            f"{type(payload).__name__}"
        )
    run_identifier = str(payload.get("robustness_run_identifier") or "").strip()
    if not run_identifier:
        raise ValueError(
            f"robustness source dispositions {path} record no run identity"
        )
    outcome = str(payload.get("measurement_outcome") or "")
    rows = load_robustness_source_dispositions(
        course_dir,
        run_identifier=run_identifier,
        rob_config=rob_config,
        output_name=output_name,
    )
    return run_identifier, outcome, rows


def run_robustness_course(
    config: PipelineConfig,
    rob_config: "RobustnessConfig",
    course_dir: Path,
    *,
    output_path: Path,
) -> RobustnessCourseOutcome:
    """Run one course's robustness pass and admit exactly what it published.

    This is the consumer adapter for :func:`robustness_for_course`, whose
    ``Optional[Path]`` return is deliberately unchanged. That return value
    cannot distinguish a course that legitimately measured nothing from one
    that found no CT or extracted nothing, so this function never reads it as
    an outcome on its own: it requires evidence this call produced, under the
    caller's current configuration and for the exact output name requested.

    Raises:
        RobustnessNotRequestedError: robustness or its mode is disabled.
        Exception: any technical failure of the run, unchanged and unswallowed.
    """
    course_dir = Path(course_dir)
    output_path = _require_course_output_path(course_dir, output_path)
    output_name = output_path.name

    if not rob_config.enabled:
        raise RobustnessNotRequestedError(
            "radiomics robustness is disabled in the effective configuration"
        )
    if ROBUSTNESS_MEASUREMENT_TYPE not in rob_config.modes:
        raise RobustnessNotRequestedError(
            f"robustness mode {ROBUSTNESS_MEASUREMENT_TYPE!r} is not enabled in "
            f"the effective configuration (modes={list(rob_config.modes)})"
        )

    # Drop any previous run's sidecar before this run starts. The producer does
    # the same, but doing it here as well is what lets the admission below say
    # that whatever it finds afterwards was written by *this* call, so an
    # unexpected ``None`` can never be certified by an older run's evidence.
    invalidate_robustness_source_dispositions(course_dir)

    produced = robustness_for_course(
        config, rob_config, course_dir, output_path=output_path
    )

    if produced is not None:
        produced = Path(produced)
        if produced.resolve(strict=False) != output_path.resolve(strict=False):
            raise RuntimeError(
                f"robustness published {produced}, not the requested output "
                f"{output_path}"
            )
        admitted = _admit_robustness_aggregation_input(output_path, rob_config)
        dispositions_path = robustness_source_dispositions_path(course_dir)
        return RobustnessCourseOutcome(
            course_dir=course_dir,
            patient_id=admitted.patient_id,
            course_id=admitted.course_id,
            run_identifier=admitted.run_identifier,
            measurement_outcome=ROBUSTNESS_MEASURED_OUTCOME,
            output_name=output_name,
            dispositions_path=dispositions_path,
            dispositions_sha256=_file_sha256(dispositions_path),
            source_disposition_count=len(admitted.source_dispositions),
            effective_configuration_sha256=_content_sha256(
                effective_robustness_configuration(
                    rob_config, output_name=output_name
                )
            ),
            measured_output=output_path,
            measured_output_sha256=admitted.table_sha256,
        )

    run_identifier, outcome, rows = _admit_source_only_course_outcome(
        course_dir, rob_config=rob_config, output_name=output_name
    )
    if outcome == ROBUSTNESS_MEASURED_OUTCOME:
        raise RuntimeError(
            f"robustness for {course_dir} published no table but its source "
            "dispositions claim a measured outcome"
        )
    if outcome not in ROBUSTNESS_STEP_COMPLETING_OUTCOMES:
        raise RuntimeError(
            f"robustness for {course_dir} recorded outcome {outcome!r}, which is "
            "not a terminal course outcome"
        )
    dispositions_path = robustness_source_dispositions_path(course_dir)
    return RobustnessCourseOutcome(
        course_dir=course_dir,
        patient_id=course_dir.parent.name,
        course_id=course_dir.name,
        run_identifier=run_identifier,
        measurement_outcome=outcome,
        output_name=output_name,
        dispositions_path=dispositions_path,
        dispositions_sha256=_file_sha256(dispositions_path),
        source_disposition_count=len(rows),
        effective_configuration_sha256=_content_sha256(
            effective_robustness_configuration(rob_config, output_name=output_name)
        ),
    )


@dataclass(frozen=True)
class _AdmittedRobustnessInput:
    """One per-course table that the current context is allowed to aggregate.

    ``frame`` was parsed from ``table_sha256``'s exact bytes, so everything the
    cohort summary says is bound to the bytes admission certified. Re-reading
    the file later would reopen the gap this closes.
    """

    path: Path
    course_dir: Path
    patient_id: str
    course_id: str
    run_identifier: str
    table_sha256: str
    frame: pd.DataFrame
    source_dispositions: List[Dict[str, Any]]


def _read_robustness_input_bytes(path: Path) -> Tuple[str, pd.DataFrame]:
    """Read one aggregation input exactly once and hash what was read."""
    from io import BytesIO

    if not path.exists():
        raise FileNotFoundError(f"robustness input parquet does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(
            f"robustness input parquet does not exist as a readable file: {path}"
        )
    data = path.read_bytes()
    try:
        frame = pd.read_parquet(BytesIO(data))
    except Exception as e:
        raise RuntimeError(f"failed to read robustness input {path}: {e}") from e
    return hashlib.sha256(data).hexdigest(), frame


def _admitted_table_identity(
    frame: pd.DataFrame, path: Path
) -> Tuple[str, str, str]:
    """The patient, course and run identity the table itself declares.

    A table with no readable run identity cannot be matched to the run-bound
    disposition sidecar at all, and a table carrying several runs is not one
    run's product; neither may be admitted on the strength of its filename.
    """

    def _readable(column: str) -> set[str]:
        if column not in frame.columns:
            raise RuntimeError(
                f"robustness input {path} has no {column} column; a table that "
                "does not declare its own identity cannot be admitted"
            )
        return {
            text
            for text in frame[column].dropna().astype(str).str.strip().unique()
            if text and text.lower() not in {"nan", "none", "<na>"}
        }

    runs = _readable("run_identifier")
    if not runs:
        raise RuntimeError(
            f"robustness input {path} carries no readable robustness run identity"
        )
    if len(runs) > 1:
        raise RuntimeError(
            f"robustness input {path} carries {len(runs)} robustness run "
            f"identities {sorted(runs)}; one course table is the product of "
            "exactly one run"
        )
    patients = _readable("patient_id")
    courses = _readable("course_id")
    if len(patients) != 1 or len(courses) != 1:
        raise RuntimeError(
            f"robustness input {path} carries {len(patients)} patient and "
            f"{len(courses)} course identities; one course table describes "
            "exactly one course"
        )
    return patients.pop(), courses.pop(), runs.pop()


def _verify_admitted_table_bytes(
    course_dir: Path, path: Path, table_sha256: str
) -> None:
    """Bind the bytes this aggregation parsed to the certified measured output.

    The disposition loader re-hashes whatever is on disk when it runs. This
    additionally requires the certified digest to equal the digest of the bytes
    that were actually read for the summary, so an input replaced between the
    two reads cannot be summarised as if it had been certified.
    """
    payload = json.loads(
        robustness_source_dispositions_path(course_dir).read_text(encoding="utf-8")
    )
    outcome = payload.get("measurement_outcome")
    if outcome != ROBUSTNESS_MEASURED_OUTCOME:
        raise ValueError(
            f"robustness source dispositions for {course_dir} record outcome "
            f"{outcome!r}, which certifies no measurement table"
        )
    measured_output = payload.get("measured_output")
    if not isinstance(measured_output, dict):
        raise ValueError(
            f"robustness source dispositions for {course_dir} bind no measured output"
        )
    if str(measured_output.get("path") or "") != path.name:
        raise ValueError(
            f"robustness source dispositions for {course_dir} certify "
            f"{measured_output.get('path')!r}, not the aggregated {path.name!r}"
        )
    recorded = str(measured_output.get("sha256") or "")
    if recorded != table_sha256:
        raise ValueError(
            f"robustness input {path} changed after publication (recorded sha256 "
            f"{recorded!r}, aggregated {table_sha256!r})"
        )


def _admit_robustness_aggregation_input(
    parquet_path: Path,
    rob_config: RobustnessConfig,
    *,
    custom_structures_config: Optional[Path] = None,
    active_ct_parameters_path: Optional[Path] = None,
) -> _AdmittedRobustnessInput:
    """Admit one per-course table into this aggregation's current context.

    Admission is the same run/source/code/configuration binding the course
    published under, re-checked against the code and configuration now on
    disk, plus the filename and byte identity of this specific input. A course
    whose sidecar is missing, unreadable, stale, foreign or bound to a
    different table is rejected; it is not silently summarised.

    Assurance and its limit. This certifies which bytes were aggregated and
    which recorded code and configuration decided them. It does not certify the
    code the interpreter executed, nor the DICOM to NIfTI derivation upstream
    of the table; those remain open provenance gaps outside this module.
    """
    path = Path(parquet_path)
    table_sha256, frame = _read_robustness_input_bytes(path)
    from .radiomics_rasterizer import require_table_rasterizer
    require_table_rasterizer(frame)

    # A table that declares its own technical failures is rejected on its own
    # evidence first, so the failed course is named rather than the sidecar it
    # was never allowed to publish.
    if (
        "robustness_status" in frame
        and frame["robustness_status"].eq("technical_failure").any()
    ):
        raise RuntimeError(
            "technical robustness failures require recovery before aggregation: "
            f"{path}"
        )

    patient_id, course_id, run_identifier = _admitted_table_identity(frame, path)
    course_dir = path.parent
    if (patient_id, course_id) != (course_dir.parent.name, course_dir.name):
        raise RuntimeError(
            f"robustness input {path} declares {patient_id}/{course_id} and "
            f"does not belong to course {course_dir.parent.name}/{course_dir.name}"
        )

    source_dispositions = load_robustness_source_dispositions(
        course_dir,
        run_identifier=run_identifier,
        rob_config=rob_config,
        output_name=path.name,
        custom_structures_config=custom_structures_config,
        active_ct_parameters_path=active_ct_parameters_path,
    )
    _verify_admitted_table_bytes(course_dir, path, table_sha256)
    mode = getattr(rob_config, "target_selection", "patterns")
    if "target_selection" in frame and not frame.target_selection.eq(mode).fillna(False).all():
        raise ValueError("robustness table target_selection differs from its configuration")
    exclusions = rob_config.perturbation.exclude_structures
    if "exclude_structures" in frame:
        if not frame.exclude_structures.eq(json.dumps(exclusions)).fillna(False).all():
            raise ValueError("robustness table exclude_structures differs from its configuration")
    elif exclusions:
        raise ValueError("robustness table records no exclude_structures provenance")
    if exclusions and frame.roi_original_name.map(lambda name: _robustness_exclusion_matches(name, exclusions)).any():
        raise ValueError("robustness table contains an ROI excluded by configuration")
    if "robustness_configuration_sha256" in frame and not frame.robustness_configuration_sha256.eq(
        _content_sha256(effective_robustness_configuration(rob_config, output_name=path.name))
    ).fillna(False).all():
        raise ValueError("robustness table configuration hash differs from its configuration")
    if "extraction_configured_parameter_hash" in frame:
        expected_hashes = _selection_bound_parameter_hashes(frame.extraction_configured_parameter_hash, mode, exclusions)
        if "configured_parameter_hash" not in frame or not frame.configured_parameter_hash.eq(expected_hashes).fillna(False).all():
            raise ValueError("robustness configured_parameter_hash does not bind target_selection/exclude_structures")
    if "roi_map_hash" in frame.columns or "roi_map_version" in frame.columns:
        from .radiomics_ct_contract import roi_class_map_identity

        current_map_version, current_map_hash = roi_class_map_identity()
        for field, expected, label in (
            ("roi_map_hash", current_map_hash, "hash"),
            ("roi_map_version", current_map_version, "version"),
        ):
            if field not in frame.columns:
                continue
            recorded = frame[field].dropna().astype(str).str.strip()
            # An empty optional row field makes no claim. The sidecar code
            # identity still binds the packaged ROI map for the entire run.
            if (recorded.ne("") & recorded.ne(str(expected))).any():
                raise ValueError(f"robustness table uses a stale ROI class map {label}")

    return _AdmittedRobustnessInput(
        path=path,
        course_dir=course_dir,
        patient_id=patient_id,
        course_id=course_id,
        run_identifier=run_identifier,
        table_sha256=table_sha256,
        frame=frame,
        source_dispositions=source_dispositions,
    )


def _admit_robustness_aggregation_inputs(
    input_parquets: List[Path], rob_config: RobustnessConfig, *, custom_structures_config: Optional[Path] = None,
) -> List[_AdmittedRobustnessInput]:
    """Admit every input, refusing to count one course twice."""
    admitted: List[_AdmittedRobustnessInput] = []
    seen_paths: Dict[str, Path] = {}
    seen_courses: Dict[Tuple[str, str], Path] = {}
    seen_tables: Dict[str, Path] = {}
    for parquet_path in input_parquets:
        entry = _admit_robustness_aggregation_input(parquet_path, rob_config, custom_structures_config=custom_structures_config)
        for registry, key, repeated in (
            (seen_paths, str(entry.path.resolve()), "input path"),
            (seen_courses, (entry.patient_id, entry.course_id), "course identity"),
            (seen_tables, entry.table_sha256, "table content"),
        ):
            previous = registry.get(key)
            if previous is not None:
                raise RuntimeError(
                    f"duplicate robustness aggregation input: {entry.path} repeats "
                    f"the {repeated} of {previous}; one course contributes to the "
                    "cohort exactly once"
                )
            registry[key] = entry.path
        admitted.append(entry)

    if not admitted:
        raise RuntimeError("no robustness results were supplied for aggregation")
    return admitted


def _publish_robustness_cohort_outputs(
    *,
    output_excel: Path,
    raw_parquet_path: Path,
    raw_frame: pd.DataFrame,
    sheets: List[Tuple[str, pd.DataFrame]],
    verify_evidence=None,
    commit_inputs=None,
) -> None:
    """Publish the workbook and the raw values as one cohort result.

    Both files are built beside their destinations and only then moved into
    place, so an aggregation that fails in this process leaves neither a
    nominal-looking workbook nor a nominal raw Parquet that no summary
    certifies. Any output that cannot be withdrawn is named in the log rather
    than passed over.

    Limit, stated rather than implied: two files cannot be moved into place by
    one atomic operation. A process killed between the two ``os.replace`` calls
    can leave a current raw Parquet beside an absent or previous workbook.
    Aggregation deletes both destinations before it starts, so the next run
    cannot inherit that state silently, but a crash in this window is real
    residue and not something this function can prevent.
    """
    temporary_raw = raw_parquet_path.with_name(raw_parquet_path.name + ".tmp")
    temporary_excel = output_excel.with_name(output_excel.name + ".tmp")
    from .course_manifest import require_no_output_symlinks
    for path in (output_excel, raw_parquet_path, temporary_raw, temporary_excel):
        require_no_output_symlinks(path)
    try:
        # Raw values go to parquet (no row limit, unlike Excel's 1,048,576).
        raw_frame.to_parquet(temporary_raw, index=False)

        with pd.ExcelWriter(temporary_excel, engine="openpyxl") as writer:
            for sheet_name, frame in sheets:
                frame.to_excel(writer, sheet_name=sheet_name, index=False)
            # Note: Raw values saved to parquet file (see caller's log)
            # Excel has 1,048,576 row limit; large datasets exceed this

        for path in (output_excel, raw_parquet_path, temporary_raw, temporary_excel):
            require_no_output_symlinks(path)
        os.replace(temporary_raw, raw_parquet_path)
        os.replace(temporary_excel, output_excel)
        from .aggregate_generation import commit
        commit({output_excel.name: output_excel, raw_parquet_path.name: raw_parquet_path},
               output_excel.with_suffix(".commit.json"), inputs=commit_inputs, verify=verify_evidence)
    except BaseException as e:
        residual = []
        for withdrawn in (
            temporary_raw,
            temporary_excel,
            raw_parquet_path,
            output_excel,
        ):
            try:
                withdrawn.unlink(missing_ok=True)
            except OSError as unlink_error:
                residual.append(f"{withdrawn} ({unlink_error})")
        logger.error("Failed to write aggregated results: %s", e)
        if residual:
            logger.error(
                "Residual cohort output(s) could not be withdrawn: %s",
                ", ".join(residual),
            )
        raise


def aggregate_robustness_results(
    input_parquets: List[Path],
    output_excel: Path,
    rob_config: RobustnessConfig,
    *, custom_structures_config: Optional[Path] = None,
) -> None:
    """
    Aggregate per-course robustness results into cohort-level summary.

    This exploratory package summary reports fixed-grid perturbation stability.
    Study analysis O7 uses a separate specification and implementation.

    Only tables admitted by :func:`_admit_robustness_aggregation_input` are
    summarised: each input must still be the run-bound, code-bound,
    configuration-bound and byte-bound measurement its course published. A
    course that cannot be admitted fails the cohort; it is never turned into a
    clinical exclusion and never shrinks the denominator silently.

    Args:
        input_parquets: List of per-course parquet files
        output_excel: Output Excel file path
        rob_config: Robustness configuration
    """
    logger.info("Aggregating robustness results from %d courses", len(input_parquets))
    output_excel = Path(output_excel)
    withdraw_robustness_cohort_outputs(output_excel)
    raw_parquet_path = output_excel.parent / (output_excel.stem + "_raw_values.parquet")

    admitted = _admit_robustness_aggregation_inputs(input_parquets, rob_config, custom_structures_config=custom_structures_config)
    logger.info(
        "Admitted %d certified robustness course table(s): %s",
        len(admitted),
        ", ".join(
            f"{entry.patient_id}/{entry.course_id}@{entry.run_identifier}"
            for entry in admitted
        ),
    )

    combined_raw = pd.concat(
        [entry.frame for entry in admitted], ignore_index=True
    )

    # Normalize column names
    if "roi_name" in combined_raw.columns and "structure" not in combined_raw.columns:
        combined_raw.rename(columns={"roi_name": "structure"}, inplace=True)

    if "robustness_status" in combined_raw and combined_raw.robustness_status.eq("technical_failure").any():
        raise RuntimeError("technical robustness failures require recovery before aggregation")
    _validate_cohort_feature_sets(combined_raw)
    per_structure_summary = summarize_feature_stability(combined_raw, rob_config)
    # Keep the historical sheet name for compatibility, but never pool raw
    # values across heterogeneous structures or segmentation sources. Each row
    # remains a structure/source/feature estimate.
    global_summary = per_structure_summary.copy()

    per_source_summary: Optional[pd.DataFrame] = None
    if "segmentation_source" in combined_raw.columns:
        per_source_columns = ["segmentation_source", "structure"]
        if "extraction_arm" in combined_raw.columns:
            per_source_columns.append("extraction_arm")
        per_source_columns.append("feature_name")
        per_source_summary = summarize_feature_stability(
            combined_raw,
            rob_config,
            group_columns=per_source_columns,
        )

    if global_summary.empty:
        robust_features = pd.DataFrame(columns=global_summary.columns)
        acceptable_features = pd.DataFrame(columns=global_summary.columns)
    else:
        robust_features = global_summary[global_summary["robustness_label"] == "robust"]
        acceptable_features = global_summary[global_summary["pass_seg_perturb"]]

    if per_source_summary is not None and not per_source_summary.empty:
        robust_per_source = per_source_summary[per_source_summary["robustness_label"] == "robust"]
    else:
        robust_per_source = None

    output_excel.parent.mkdir(parents=True, exist_ok=True)

    sheets: List[Tuple[str, pd.DataFrame]] = [("global_summary", global_summary)]
    if per_source_summary is not None:
        sheets.append(("per_source_summary", per_source_summary))
    sheets.append(("per_structure_source", per_structure_summary))
    sheets.append(("robust_features", robust_features))
    sheets.append(("acceptable_features", acceptable_features))
    if robust_per_source is not None:
        sheets.append(("robust_features_per_source", robust_per_source))
    _publish_robustness_cohort_outputs(
        output_excel=output_excel,
        raw_parquet_path=raw_parquet_path,
        raw_frame=combined_raw,
        sheets=sheets,
    )

    logger.info(
        "Saved raw robustness values to %s (%d rows)",
        raw_parquet_path,
        len(combined_raw),
    )
    logger.info(
        "Saved aggregated robustness results to %s (features=%d, structures=%d)",
        output_excel,
        len(global_summary),
        len(per_structure_summary),
    )
    if not global_summary.empty:
        logger.info(
            "Global summary: %d robust, %d acceptable",
            len(robust_features),
            len(acceptable_features),
        )
    if per_source_summary is not None:
        logger.info(
            "Per-source summary: %d combinations",
            len(per_source_summary),
        )


# ============================================================================
# Manifest-driven cohort consumption
#
# The measured-table entry point above answers "summarise these tables". This
# section answers the question an all-patient cohort actually asks: "account
# for every course organize validated". The manifest is the authority for that
# denominator, so every course it names must produce a revalidated receipt, and
# a course that measured nothing is carried as an explicit accounting record
# rather than disappearing from the cohort.
# ============================================================================

# The canonical raw robustness value schema. It is written even when a cohort
# measured nothing, so a consumer of the raw Parquet always meets the same
# columns and can tell "no measurements" from "a different artifact".
ROBUSTNESS_RAW_VALUE_COLUMNS: Tuple[str, ...] = (
    *ROBUSTNESS_SOURCE_IDENTITY_COLUMNS,
    "structure",
    "modality",
    *ROBUSTNESS_PERTURBATION_IDENTITY_COLUMNS,
    "extraction_arm",
    "run_identifier",
    "feature_name",
    "value",
    "robustness_status",
    "target_selection",
    "robustness_configuration_sha256",
    "configured_parameter_hash",
    "extraction_configured_parameter_hash",
)
_ROBUSTNESS_RAW_FLOAT_COLUMNS = frozenset({"value"})

# The columns :func:`summarize_feature_stability` produces for a non-empty
# cohort, used to keep an empty summary sheet readable instead of blank.
ROBUSTNESS_SUMMARY_COLUMNS: Tuple[str, ...] = (
    "structure",
    "segmentation_source",
    "extraction_arm",
    "feature_name",
    "n_subjects",
    "n_subjects_complete",
    "n_subjects_dropped",
    "n_courses",
    "n_perturbations",
    "icc",
    "icc_ci95_low",
    "icc_ci95_high",
    "cov_pct",
    "cov_pct_q1",
    "cov_pct_q3",
    "n_subjects_cov",
    "cov_status",
    "qcd",
    "qcd_q1",
    "qcd_q3",
    "n_subjects_qcd",
    "qcd_status",
    "robustness_label",
    "pass_seg_perturb",
)

ROBUSTNESS_COURSE_OUTCOME_COLUMNS: Tuple[str, ...] = (
    "patient_id",
    "course_id",
    "measurement_outcome",
    "nonmeasurement_reason",
    "target_selection",
    "accounting_status",
    "technically_missing",
    "robustness_run_identifier",
    "output_path",
    "table_present",
    "table_sha256",
    "table_row_count",
    "measured_value_row_count",
    "geometric_nonmeasurement_row_count",
    "other_status_row_count",
    "contributes_measurements",
    "source_disposition_count",
    "source_dispositions_sha256",
    "effective_configuration_sha256",
)


@dataclass(frozen=True)
class RobustnessCohortCourse:
    """One manifest course, admitted with everything its receipt binds.

    ``frame`` is present only for a measured course, and holds the exact bytes
    admission certified. A source-only course carries its dispositions and no
    frame: it measured nothing, and nothing here may invent perturbations,
    voxels or features for it.
    """

    patient_id: str
    course_id: str
    course_dir: Path
    run_identifier: str
    measurement_outcome: str
    output_name: str
    source_dispositions: List[Dict[str, Any]]
    dispositions_sha256: str
    effective_configuration_sha256: str
    measured_output: Optional[Path] = None
    measured_output_sha256: Optional[str] = None
    frame: Optional[pd.DataFrame] = None
    sidecar_snapshot: bytes = b""
    receipt_snapshot: bytes = b""
    table_snapshot: Optional[bytes] = None

    @property
    def measured(self) -> bool:
        return self.measurement_outcome == ROBUSTNESS_MEASURED_OUTCOME


def admit_robustness_cohort_course(
    course_dir: Path,
    *,
    patient_id: str,
    course_id: str,
    rob_config: RobustnessConfig,
    campaign_mode: bool = False,
    custom_structures_config: Optional[Path] = None,
    active_ct_parameters_path: Optional[Path] = None,
) -> RobustnessCohortCourse:
    """Admit one manifest course from its completion receipt.

    Every binding the course published is re-checked here against the current
    configuration and the artifacts on disk: the receipt's own identity and
    digests, the disposition sidecar under the current perturbation grid and
    thresholds, and — for a measured course — the table bytes, its declared
    run/patient/course identity and the sidecar's certification of exactly
    that file. A legacy ``ok`` sentinel is rejected, not migrated.
    """
    from .robustness_completion import (
        read_robustness_completion_sentinel,
        robustness_completion_sentinel_path,
        RobustnessCompletionError,
    )

    from .course_manifest import require_no_output_symlinks

    course_dir = Path(course_dir)
    require_no_output_symlinks(course_dir)
    require_no_output_symlinks(robustness_source_dispositions_path(course_dir))
    require_no_output_symlinks(robustness_completion_sentinel_path(course_dir))
    try:
        receipt_snapshot = robustness_completion_sentinel_path(course_dir).read_bytes()
    except FileNotFoundError as exc:
        raise RobustnessCompletionError(
            f"no robustness completion receipt at {robustness_completion_sentinel_path(course_dir)}"
        ) from exc
    if campaign_mode and receipt_snapshot.strip() == b"failed":
        return RobustnessCohortCourse(
            patient_id=str(patient_id), course_id=str(course_id), course_dir=course_dir,
            run_identifier="", measurement_outcome="upstream_failed", output_name="",
            source_dispositions=[], dispositions_sha256="", effective_configuration_sha256="",
            receipt_snapshot=receipt_snapshot,
        )
    receipt = read_robustness_completion_sentinel(
        robustness_completion_sentinel_path(course_dir), course_dir=course_dir
    )
    if (receipt.patient_id, receipt.course_id) != (str(patient_id), str(course_id)):
        raise RuntimeError(
            f"robustness completion receipt in {course_dir} certifies "
            f"{receipt.patient_id}/{receipt.course_id}, not the manifest course "
            f"{patient_id}/{course_id}"
        )
    expected_configuration = _content_sha256(
        effective_robustness_configuration(
            rob_config, output_name=receipt.output_name
        )
    )
    if receipt.effective_configuration_sha256 != expected_configuration:
        raise RuntimeError(
            f"robustness completion receipt in {course_dir} was recorded under "
            f"effective configuration {receipt.effective_configuration_sha256!r}, "
            f"not the current {expected_configuration!r}"
        )
    if rob_config is None:
        raise TypeError("cohort admission requires the current rob_config")
    canonical_path = robustness_source_dispositions_path(course_dir)
    if receipt.dispositions_path != canonical_path:
        raise ValueError("completion receipt must bind the canonical disposition sidecar")
    snapshot = canonical_path.read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != receipt.dispositions_sha256:
        raise ValueError("canonical disposition sidecar changed after receipt validation")
    payload = json.loads(snapshot)
    evaluated_sources = None
    if receipt.measurement_outcome not in {ROBUSTNESS_FAILED_OUTCOME, ROBUSTNESS_NOT_APPLICABLE_OUTCOME}:
        try:
            evaluated_sources = _evaluated_robustness_sources(
                course_dir, configuration=payload["effective_configuration"],
                custom_structures_config=custom_structures_config, payload=payload,
            )
        except Exception as exc:
            raise ValueError(f"robustness evaluated source evidence is stale: {exc}") from exc
    inspection = _read_robustness_source_dispositions(
        course_dir,
        run_identifier=receipt.run_identifier,
        rob_config=rob_config,
        output_name=receipt.output_name,
        snapshot=snapshot,
        custom_structures_config=custom_structures_config,
        evaluated_sources=evaluated_sources,
        active_ct_parameters_path=active_ct_parameters_path,
    )
    if inspection.measurement_outcome != receipt.measurement_outcome:
        raise ValueError("canonical disposition sidecar outcome differs from completion receipt")
    rows = inspection.rows
    if len(rows) != receipt.source_disposition_count:
        raise RuntimeError(
            f"robustness completion receipt in {course_dir} counts "
            f"{receipt.source_disposition_count} source disposition(s), but the "
            f"sidecar carries {len(rows)}"
        )

    if not receipt.measured:
        return RobustnessCohortCourse(
            patient_id=receipt.patient_id,
            course_id=receipt.course_id,
            course_dir=course_dir,
            run_identifier=receipt.run_identifier,
            measurement_outcome=receipt.measurement_outcome,
            output_name=receipt.output_name,
            source_dispositions=rows,
            dispositions_sha256=receipt.dispositions_sha256,
            effective_configuration_sha256=expected_configuration,
            sidecar_snapshot=snapshot,
            receipt_snapshot=receipt_snapshot,
        )

    table_path = course_dir / receipt.output_name
    require_no_output_symlinks(table_path)
    admitted = _admit_robustness_aggregation_input(
        table_path, rob_config, custom_structures_config=custom_structures_config,
        active_ct_parameters_path=active_ct_parameters_path,
    )
    if admitted.run_identifier != receipt.run_identifier:
        raise RuntimeError(
            f"robustness table {table_path} declares run "
            f"{admitted.run_identifier!r}, but its completion receipt certifies "
            f"{receipt.run_identifier!r}"
        )
    if admitted.table_sha256 != receipt.measured_output_sha256:
        raise RuntimeError(
            f"robustness table {table_path} does not carry the bytes its "
            f"completion receipt certified (receipt "
            f"{receipt.measured_output_sha256!r}, aggregated "
            f"{admitted.table_sha256!r})"
        )
    if (admitted.patient_id, admitted.course_id) != (
        receipt.patient_id,
        receipt.course_id,
    ):
        raise RuntimeError(
            f"robustness table {table_path} declares "
            f"{admitted.patient_id}/{admitted.course_id}, not the certified "
            f"{receipt.patient_id}/{receipt.course_id}"
        )
    table_snapshot = table_path.read_bytes()
    if hashlib.sha256(table_snapshot).hexdigest() != admitted.table_sha256:
        raise ValueError("measurement table changed during admission")
    if admitted.source_dispositions != rows:
        raise ValueError("disposition rows changed during admission")
    return RobustnessCohortCourse(
        patient_id=receipt.patient_id,
        course_id=receipt.course_id,
        course_dir=course_dir,
        run_identifier=receipt.run_identifier,
        measurement_outcome=receipt.measurement_outcome,
        output_name=receipt.output_name,
        source_dispositions=admitted.source_dispositions,
        dispositions_sha256=receipt.dispositions_sha256,
        effective_configuration_sha256=expected_configuration,
        measured_output=table_path,
        measured_output_sha256=admitted.table_sha256,
        frame=admitted.frame,
        sidecar_snapshot=snapshot,
        receipt_snapshot=receipt_snapshot,
        table_snapshot=table_snapshot,
    )


def _verify_cohort_snapshot(courses, cohort, rob_config, *, campaign_mode=False):
    """Revalidate source evidence and public views without replacing certified data."""
    from io import BytesIO
    from .course_manifest import parse_course_manifest, require_no_output_symlinks
    from .robustness_completion import robustness_completion_sentinel_path

    snapshot = cohort.get("manifest_snapshot")
    if not isinstance(snapshot, bytes):
        raise ValueError("cohort requires a current-schema manifest snapshot")
    manifest = Path(cohort["manifest_path"])
    require_no_output_symlinks(manifest)
    if manifest.read_bytes() != snapshot:
        raise ValueError("course manifest changed after admission")
    entries, current = parse_course_manifest(
        json.loads(snapshot), output_dir=Path(cohort["output_root"]),
        manifest_path=manifest, require_current_schema=True,
    )
    if current != dict(cohort):
        raise ValueError("cohort manifest metadata was mutated")
    actual = {(c.patient_id, c.course_id, c.course_dir.absolute()) for c in courses}
    expected = {(p, c, d.absolute()) for p, c, d in entries}
    if actual != expected or len(courses) != len(entries):
        raise ValueError("admitted courses differ from exact manifest membership")
    for course in courses:
        for path in (course.course_dir, robustness_source_dispositions_path(course.course_dir),
                     robustness_completion_sentinel_path(course.course_dir),
                     course.course_dir / course.output_name):
            require_no_output_symlinks(path)
        if robustness_completion_sentinel_path(course.course_dir).read_bytes() != course.receipt_snapshot:
            raise ValueError("completion receipt changed after admission")
        if course.measurement_outcome == "upstream_failed":
            if course.sidecar_snapshot not in (None, b""):
                raise ValueError("upstream-failed course acquired a sidecar snapshot")
        elif not course.sidecar_snapshot or robustness_source_dispositions_path(course.course_dir).read_bytes() != course.sidecar_snapshot:
            raise ValueError("canonical sidecar changed after admission")
        fresh = admit_robustness_cohort_course(
            course.course_dir, patient_id=course.patient_id, course_id=course.course_id,
            rob_config=rob_config, campaign_mode=campaign_mode,
        )
        for field in ("run_identifier", "measurement_outcome", "output_name",
                      "dispositions_sha256", "effective_configuration_sha256",
                      "measured_output", "measured_output_sha256", "table_snapshot"):
            if getattr(fresh, field) != getattr(course, field):
                raise ValueError(f"admitted course snapshot changed: {field}")
        if fresh.source_dispositions != course.source_dispositions:
            raise ValueError("admitted disposition view was mutated")
        if course.table_snapshot is None:
            if course.frame is not None:
                raise ValueError("source-only course acquired a measurement frame")
        elif course.frame is None or not course.frame.equals(pd.read_parquet(BytesIO(course.table_snapshot))):
            raise ValueError("admitted measurement frame was mutated")


def _empty_robustness_raw_frame() -> pd.DataFrame:
    """The raw value schema with no rows: an explicit zero, not a blank file."""
    return pd.DataFrame(
        {
            column: pd.Series(
                dtype="float64" if column in _ROBUSTNESS_RAW_FLOAT_COLUMNS else "object"
            )
            for column in ROBUSTNESS_RAW_VALUE_COLUMNS
        }
    )


def _robustness_course_outcome_rows(
    courses: List[RobustnessCohortCourse],
) -> pd.DataFrame:
    """One row per admitted manifest course: the cohort's fixed denominator.

    A table-bearing course and a measured value are counted separately, because
    a published table can also carry geometric non-measurement rows. Collapsing
    the two would let a course that measured nothing be reported as measured.
    """
    rows: List[Dict[str, Any]] = []
    for course in courses:
        table_rows = 0
        measured_rows = 0
        geometric_rows = 0
        other_rows = 0
        if course.frame is not None:
            frame = course.frame
            table_rows = int(len(frame))
            if "robustness_status" in frame.columns:
                status = frame["robustness_status"].astype("string").fillna("measured")
            else:
                status = pd.Series(
                    ["measured"] * table_rows, index=frame.index, dtype="string"
                )
            is_measured = status.eq(ROBUSTNESS_MEASURED_OUTCOME)
            if "value" in frame.columns:
                is_measured &= frame["value"].notna()
            measured_rows = int(is_measured.sum())
            geometric_rows = int(status.eq("geometrically_impossible").sum())
            other_rows = int(table_rows - measured_rows - geometric_rows)
        selection_gap = bool(json.loads(course.sidecar_snapshot or b"{}").get("selection_gap_targets"))
        rows.append(
            {
                "patient_id": course.patient_id,
                "course_id": course.course_id,
                "measurement_outcome": course.measurement_outcome,
                "target_selection": json.loads(course.sidecar_snapshot or b"{}").get("target_selection", "patterns"),
                "accounting_status": (
                    "technically_missing" if selection_gap or course.measurement_outcome in {ROBUSTNESS_SELECTION_GAP_OUTCOME, ROBUSTNESS_FAILED_OUTCOME, "upstream_failed"}
                    else "not_applicable" if course.measurement_outcome in {ROBUSTNESS_NO_TARGET_OUTCOME, ROBUSTNESS_NOT_APPLICABLE_OUTCOME}
                    else "measured" if measured_rows else "source_only"
                ),
                "technically_missing": selection_gap or course.measurement_outcome in {ROBUSTNESS_SELECTION_GAP_OUTCOME, ROBUSTNESS_FAILED_OUTCOME, "upstream_failed"},
                "nonmeasurement_reason": (
                    json.loads(course.sidecar_snapshot or b"{}")["source_only_basis"]["reason"]
                    if course.measurement_outcome in ROBUSTNESS_NO_MATCH_OUTCOMES
                    else ""
                ),
                "robustness_run_identifier": course.run_identifier,
                "output_path": course.output_name,
                "table_present": course.frame is not None,
                "table_sha256": course.measured_output_sha256,
                "table_row_count": table_rows,
                "measured_value_row_count": measured_rows,
                "geometric_nonmeasurement_row_count": geometric_rows,
                "other_status_row_count": other_rows,
                "contributes_measurements": bool(measured_rows),
                "source_disposition_count": len(course.source_dispositions),
                "source_dispositions_sha256": course.dispositions_sha256,
                "effective_configuration_sha256": course.effective_configuration_sha256,
            }
        )
    return pd.DataFrame(rows, columns=list(ROBUSTNESS_COURSE_OUTCOME_COLUMNS))


def _robustness_accounting_sheets(outcomes: pd.DataFrame, courses) -> list:
    legacy = all(
        course.measurement_outcome in {ROBUSTNESS_MEASURED_OUTCOME, ROBUSTNESS_SOURCE_ONLY_OUTCOME}
        and "target_selection" not in json.loads(course.sidecar_snapshot or b"{}")
        and not json.loads(course.sidecar_snapshot or b"{}").get("selection_gap_targets")
        for course in courses
    )
    if legacy:
        return [("course_outcomes", outcomes.drop(columns=[
            "nonmeasurement_reason", "target_selection", "accounting_status", "technically_missing",
        ]))]
    return [("course_counts", _robustness_course_counts(outcomes)), ("course_outcomes", outcomes)]


def _robustness_course_counts(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Keep technical gaps in the admitted denominator with zero measurements."""
    return pd.DataFrame([{
        "courses": len(outcomes),
        **{status: int(outcomes.accounting_status.eq(status).sum())
           for status in ("measured", "technically_missing", "not_applicable", "source_only")},
    }])


def _robustness_source_disposition_rows(
    courses: List[RobustnessCohortCourse],
) -> pd.DataFrame:
    """Every admitted course's source dispositions, including measured courses.

    A non-volumetric source ROI in a course that also measured something is the
    same kind of fact as one in a course that measured nothing. Publishing only
    the second would make a mixed course look like it had no such ROI.
    """
    rows: List[Dict[str, Any]] = []
    for course in courses:
        for disposition in course.source_dispositions:
            row = {
                "patient_id": course.patient_id,
                "course_id": course.course_id,
                "robustness_run_identifier": course.run_identifier,
                "course_measurement_outcome": course.measurement_outcome,
            }
            row.update({key: disposition.get(key) for key in disposition})
            rows.append(row)
    columns = [
        "patient_id",
        "course_id",
        "robustness_run_identifier",
        "course_measurement_outcome",
        *ROBUSTNESS_SOURCE_DISPOSITION_ROW_FIELDS,
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows)
    ordered = [column for column in columns if column in frame.columns]
    remaining = [column for column in frame.columns if column not in ordered]
    return frame[ordered + remaining]


def robustness_cohort_output_paths(output_excel: Path) -> Tuple[Path, Path]:
    """The workbook and the raw-value Parquet that form one cohort result."""
    output_excel = Path(output_excel)
    return output_excel, output_excel.parent / (
        output_excel.stem + "_raw_values.parquet"
    )


def withdraw_robustness_cohort_outputs(output_excel: Path) -> None:
    Path(output_excel).with_suffix(".commit.json").unlink(missing_ok=True)
    """Remove any nominal cohort outputs, whatever produced them.

    A cohort attempt that cannot be completed must not leave the previous
    attempt's workbook standing where a reader would take it for this one.
    """
    from .course_manifest import require_no_output_symlinks

    paths = robustness_cohort_output_paths(output_excel)
    for path in paths:
        require_no_output_symlinks(path)
    for path in paths:
        path.unlink(missing_ok=True)


def _require_no_unresolved_quarantine(
    cohort: Mapping[str, Any], output_excel: Path
) -> None:
    """An unresolved technical quarantine blocks the nominal cohort output.

    This mode reports every course organize validated. A course organize could
    not validate is a technical failure awaiting repair, not a smaller cohort,
    so the nominal workbook is withheld while any remain. The manifest keeps
    the quarantine evidence either way; nothing here rewrites or clears it.
    """
    quarantines = cohort.get("technical_quarantines") or []
    count = int(cohort.get("technical_quarantine_count") or 0)
    if not count and not quarantines:
        return
    named = ", ".join(
        f"{entry.get('patient')}/{entry.get('course')}: {entry.get('reason')}"
        for entry in quarantines
        if isinstance(entry, Mapping)
    )
    raise RuntimeError(
        f"refusing to publish {output_excel}: the course manifest still records "
        f"{count} unresolved technical quarantine(s) [{named}]; a technically "
        "quarantined course is unfinished work, not a cohort exclusion"
    )


def aggregate_robustness_cohort(
    courses: List[RobustnessCohortCourse], output_excel: Path, rob_config: RobustnessConfig, *,
    cohort: Mapping[str, Any], campaign_mode: bool = False,
    campaign_require_all_courses: bool = False, campaign_min_completion_fraction: float = 0.5,
    custom_structures_config: Path | None = None,
) -> None:
    """Publish exact cohort accounting with the same gates as the CLI."""
    from .radiomics_robustness_aggregate import aggregate_robustness_cohort as aggregate

    return aggregate(
        courses, output_excel, rob_config, cohort=cohort, campaign_mode=campaign_mode,
        campaign_require_all_courses=campaign_require_all_courses,
        campaign_min_completion_fraction=campaign_min_completion_fraction,
        custom_structures_config=custom_structures_config,
    )
