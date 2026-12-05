from __future__ import annotations

from .organize_scale import organize_process_resources, prepare_mask_exports
from .artifact_progress import publish_workbook, propagate_persistence_failure

import copy
import datetime
import hashlib
import json
import logging
import os
import tempfile
import re
import shutil
from collections import defaultdict
from itertools import combinations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, TypedDict, cast

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from pydicom.sequence import Sequence
from pydicom.tag import Tag
import SimpleITK as sitk
from pydicom.uid import generate_uid
from scipy.ndimage import map_coordinates

from .config import DEFAULT_MAX_TOTAL_DOSE_GY, PipelineConfig
from . import nifti_provenance
from .original_segmentation import ORIGINAL_SEGMENTATION_SCHEMA, ORIGINAL_PROVENANCE_SCHEMA
from .clinical_prescription import (
    CLINICAL_RESOLVED_SCOPE,
    adjudicate_clinical_prescription,
    clinical_evidence_matches_source,
    load_kopernik_treatment_records,
    record_clinical_evidence_regeneration,
)
from .plan_profiles import is_private_plan_profile, plan_profile_name
from .plan_disposition import (
    build_source_plan_dispositions, compare_plan_variant, summarize_dispositions,
    write_source_plan_dispositions, source_scope_fingerprint,
)
from .plan_approval import (
    approval_status, approval_audit, approved_plan_paths, eligible_dose_paths,
    approved_course_start,
)
from .prescription import (
    PRESCRIPTION_GROUP_FIELDS,
    aggregate_course_prescription_values,
    resolve_plan_prescriptions,
    resolved_plan_total_gy,
    source_plan_prescribed_dose_gy,
)
from .course_contract import (
    COURSE_CONTRACT_VERSION,
    DOSE_GRID_SEMANTICS,
    UNKNOWN_DELIVERY_DOSE_GRID_SEMANTICS,
    DOSE_RESPONSE_FIELD,
    DOSE_RESPONSE_ELIGIBILITY_BASIS,
    CourseContract,
    CourseContractError,
    _ct_provenance,
    _beam_dose_coverage,
    _beam_coverage_refusal,
    _is_treatment_summary_record,
    _record_delivery_session_evidence,
    _record_delivery_session_key,
    build_dvh_decision,
    build_treatment_technique_contract,
    classify_course_dose_completeness,
    load_course_contract,
    relative_contract_path,
    validate_course_contract,
)
from .organize_ledger import (
    STATUS_TECHNICAL_QUARANTINE,
    STATUS_VALIDATED,
    quarantine_course_directory,
    write_organize_ledger,
)
from .ct import CTInstance, index_ct_series, pick_primary_series, copy_ct_series, _clear_dir
from .dicom_copy import DicomCopyConfig, DicomCopyManager, get_copy_manager, reset_copy_manager
from .inventory import materialize_patient_series_from_inventory
from .layout import CourseDirs, build_course_dirs, course_dir_name
from .metadata import LinkedSet, group_by_course, link_rt_sets, parse_date
from .modality_classifier import classify_series
from .rt_details import (
    extract_rt_with_records,
    StructInfo,
    has_target_volumes,
    target_volume_names,
)
from .utils import (
    read_dicom_header,
    read_record_header,
    cached_source_identity,
    organize_read_cache,
    ensure_dir,
    run_tasks_with_adaptive_workers,
    read_dicom,
    get,
    _scoped_walk,
    parallel_map_files,
    DEFAULT_INDEX_WORKERS,
    FOLLOW_INPUT_SYMLINKS_ENV,
    follow_input_symlinks,
)
from .segmentation import (
    _collect_series_metadata,
    _derive_nifti_name,
    _ensure_ct_nifti,
    _strip_nifti_base,
    run_dcm2niix,
)

logger = logging.getLogger(__name__)


COURSE_FRACTION_TOTALS_SUMMED_BASIS = "selected_membership_sum"
COURSE_FRACTION_TOTALS_WITHHELD_BASIS = "withheld_independent_delivery_unreconciled"
COURSE_FRACTION_TOTALS_REPLACEMENT_WITHHELD_BASIS = (
    "withheld_replacement_denominator_unadjudicated"
)
COURSE_FRACTION_TOTALS_WITHHELD_BASES = frozenset(
    {
        COURSE_FRACTION_TOTALS_WITHHELD_BASIS,
        COURSE_FRACTION_TOTALS_REPLACEMENT_WITHHELD_BASIS,
    }
)

@dataclass
class CourseOutput:
    patient_id: str
    course_key: str
    course_id: str
    course_start: Optional[str]
    dirs: CourseDirs
    rp_path: Path
    rd_path: Path
    rs_path: Optional[Path]
    primary_nifti: Optional[Path]
    related_dicom: List[Path]
    total_prescription_gy: float | None
    resolved_prescription_total_gy: float | None = None
    plan_sop_uid: str | None = None
    dose_sop_uid: str | None = None
    source_plan_uids: list[str] = field(default_factory=list)
    source_dose_uids: list[str] = field(default_factory=list)
    delivered_dose_gy: float | None = None
    delivery_status: str = "no_records_at_all"
    delivery_method: str | None = None
    delivered_dose_provenance: str | None = None
    delivered_dose_value_methods: list[str] = field(default_factory=list)
    physical_delivered_dose_grid_available: bool = False
    delivered_record_count: int = 0
    delivered_fraction_count: int | None = 0
    planned_fraction_count: int | None = None
    course_fraction_totals_basis: str = COURSE_FRACTION_TOTALS_SUMMED_BASIS
    course_fraction_totals_reason: str | None = None
    delivery_plan_details: list[dict[str, object]] = field(default_factory=list)
    delivery_warnings: list[str] = field(default_factory=list)
    unresolved_record_plan_uids: list[str] = field(default_factory=list)
    planning_ct_conversion: dict[str, Any] = field(default_factory=dict)
    planning_ct_status: str = "unknown"
    planning_ct_referenced_series_uids: list[str] = field(default_factory=list)
    planning_ct_series_uid: str | None = None
    selected_plan_contract: list[dict[str, object]] = field(default_factory=list)
    selected_dose_contract: list[dict[str, object]] = field(default_factory=list)
    per_plan_delivery_contract: list[dict[str, object]] = field(default_factory=list)
    authoritative_rtstruct_uid: str | None = None
    dose_classification: dict[str, object] = field(default_factory=dict)
    dose_spatial_mapping_validated: bool = False
    dose_qc: dict[str, object] = field(default_factory=dict)
    course_contract: dict[str, object] = field(default_factory=dict)
    planning_ct_exclusion: dict[str, Any] | None = None


class OrganizeDiscoveryError(RuntimeError):
    """Raised when organize discovers no supported DICOM objects."""


_VALID_DELIVERY_STATUSES = frozenset(
    {
        "fully_delivered",
        "partially_delivered",
        "delivered_but_records_absent",
        "delivery_unresolved",
        "no_records_at_all",
    }
)


class _CourseDosePublication(TypedDict):
    prescribed_dose_gy: float | None
    resolved_prescribed_dose_total_gy: float | None
    delivered_dose_gy: float | None
    delivery_status: str
    delivery_method: str | None


class _ClinicalDeliveryPublication(TypedDict):
    delivered_dose_gy: float | None
    delivery_status: str
    delivery_method: str | None
    independently_established: bool


class _HydratedDoseState(TypedDict):
    prescribed_dose_gy: float | None
    resolved_prescribed_dose_total_gy: float | None
    delivered_dose_gy: float | None
    delivery_status: str
    delivery_method: str | None
    dose_classification: dict[str, object]


def _hydrated_preclinical_dose_state(
    contract: CourseContract,
) -> _HydratedDoseState:
    """Recover DICOM state rather than a previously published clinical overlay."""

    delivery = contract.delivery
    state: _HydratedDoseState = {
        "prescribed_dose_gy": contract.prescribed_dose_gy,
        "resolved_prescribed_dose_total_gy": (
            contract.resolved_prescribed_dose_total_gy
        ),
        "delivered_dose_gy": contract.delivered_dose_gy,
        "delivery_status": str(delivery.get("status") or ""),
        "delivery_method": (
            delivery.get("method") if isinstance(delivery.get("method"), str) else None
        ),
        "dose_classification": dict(
            contract.data.get("dose_classification") or {}
        ),
    }
    evidence = contract.data.get("clinical_prescription_evidence")
    if not (
        str(state["dose_classification"].get("prescribed_dose_scope") or "")
        == CLINICAL_RESOLVED_SCOPE
        and isinstance(evidence, dict)
        and evidence.get("outcome") == "RESOLVED_FROM_CLINICAL_RECORD"
    ):
        return state

    dicom = evidence.get("dicom")
    if not isinstance(dicom, dict):
        raise CourseContractError("clinical evidence has no DICOM snapshot")
    dicom_scope = str(dicom.get("prescribed_dose_scope") or "")
    if not dicom_scope:
        raise CourseContractError("clinical evidence has no DICOM dose scope")
    resolved = _finite_nonnegative(
        dicom.get("resolved_prescribed_dose_total_gy")
    )
    state["prescribed_dose_gy"] = resolved
    state["resolved_prescribed_dose_total_gy"] = resolved
    state["delivered_dose_gy"] = _finite_nonnegative(
        dicom.get("delivered_dose_gy")
    )
    state["delivery_status"] = str(
        dicom.get("delivery_status") or "delivery_unresolved"
    )
    snapshot_method = dicom.get("delivery_method")
    state["delivery_method"] = (
        snapshot_method if isinstance(snapshot_method, str) else None
    )
    state["dose_classification"]["prescribed_dose_scope"] = dicom_scope
    raw_classification = state["dose_classification"].get("dicom_classification")
    if raw_classification:
        state["dose_classification"]["classification"] = raw_classification
        state["dose_classification"]["reason"] = state[
            "dose_classification"
        ].get("dicom_reason")
        raw_warnings = state["dose_classification"].get("dicom_warnings")
        state["dose_classification"]["warnings"] = (
            list(raw_warnings) if isinstance(raw_warnings, list) else []
        )
    return state


def _clinical_delivery_publication(
    *,
    clinical_prescription_evidence: object,
    delivered_dose_gy: float | None,
    delivery_status: str,
    delivery_method: str | None,
) -> _ClinicalDeliveryPublication:
    """Publish DICOM delivery recovered by clinical phase-to-plan binding.

    Clinical evidence may resolve the prescription but cannot manufacture a
    delivered dose. The two-phase adjudication is independent delivery evidence
    because each self-checked clinical phase binds uniquely to delivered
    RTRECORD fractions and an RTPLAN dose per fraction.
    """

    unchanged: _ClinicalDeliveryPublication = {
        "delivered_dose_gy": delivered_dose_gy,
        "delivery_status": delivery_status,
        "delivery_method": delivery_method,
        "independently_established": False,
    }
    if not isinstance(clinical_prescription_evidence, dict) or (
        clinical_prescription_evidence.get("outcome")
        != "RESOLVED_FROM_CLINICAL_RECORD"
    ):
        return unchanged
    unresolved: _ClinicalDeliveryPublication = {
        "delivered_dose_gy": None,
        "delivery_status": "delivery_unresolved",
        "delivery_method": "course_delivery_scalar_unavailable",
        "independently_established": False,
    }
    phase = clinical_prescription_evidence.get("fractionation_classification")
    if not isinstance(phase, dict) or phase.get("classification") != (
        "TWO_FRACTIONATION_PHASES"
    ):
        return unresolved
    try:
        resolved_total = float(
            clinical_prescription_evidence["clinical_resolved_total_gy"]
        )
        phase_total = float(phase["clinical_total_gy"])
        dicom_delivered_total = float(phase["dicom_delivered_total_gy"])
    except (KeyError, TypeError, ValueError):
        return unresolved
    if not all(
        np.isfinite(value)
        for value in (resolved_total, phase_total, dicom_delivered_total)
    ) or not (
        np.isclose(resolved_total, phase_total, rtol=0.0, atol=0.001)
        and np.isclose(resolved_total, dicom_delivered_total, rtol=0.0, atol=0.001)
    ):
        return unresolved
    return {
        "delivered_dose_gy": dicom_delivered_total,
        "delivery_status": "fully_delivered",
        "delivery_method": "clinical_two_phase_fractionation_with_dicom_records",
        "independently_established": True,
    }


def _scope_aware_course_dose_publication(
    *,
    prescribed_dose_scope: str,
    course_prescribed_dose_gy: float | None,
    course_resolved_prescribed_dose_total_gy: float | None,
    plan_prescribed_dose_gy: float | None,
    plan_resolved_prescribed_dose_total_gy: float | None,
    delivered_dose_gy: float | None,
    delivery_status: str,
    delivery_method: str | None,
) -> _CourseDosePublication:
    """Return internally consistent course-level dose publication values.

    Plan-level prescription evidence may fill a missing course scalar only for
    a single-plan course. An unresolved multi-plan scope cannot borrow one
    plan's total. Its fraction and per-plan evidence remain publishable, but
    course-level prescription and delivered Gy totals do not.
    """

    scope = str(prescribed_dose_scope or "").strip()
    if scope.startswith("UNRESOLVED_"):
        unresolved_status = str(delivery_status)
        unresolved_method = delivery_method
        if delivered_dose_gy is not None or unresolved_status in {
            "fully_delivered",
            "partially_delivered",
        }:
            unresolved_status = "delivery_unresolved"
            unresolved_method = "unresolved_course_prescription_scope"
        return {
            "prescribed_dose_gy": None,
            "resolved_prescribed_dose_total_gy": None,
            "delivered_dose_gy": None,
            "delivery_status": unresolved_status,
            "delivery_method": unresolved_method,
        }

    allow_plan_fallback = scope in {"", "SINGLE_PLAN_TOTAL"}
    prescribed = course_prescribed_dose_gy
    if prescribed is None and allow_plan_fallback:
        prescribed = plan_prescribed_dose_gy
    resolved = course_resolved_prescribed_dose_total_gy
    if resolved is None and allow_plan_fallback:
        resolved = plan_resolved_prescribed_dose_total_gy
    published_delivered = delivered_dose_gy
    published_status = str(delivery_status)
    published_method = delivery_method
    if published_status in {"fully_delivered", "partially_delivered"} and (
        published_delivered is None or resolved is None
    ):
        published_delivered = None
        published_status = "delivery_unresolved"
        published_method = "course_delivery_scalar_unavailable"
    elif published_status in {
        "delivered_but_records_absent",
        "delivery_unresolved",
        "no_records_at_all",
    }:
        published_delivered = None
    return {
        "prescribed_dose_gy": prescribed,
        "resolved_prescribed_dose_total_gy": resolved,
        "delivered_dose_gy": published_delivered,
        "delivery_status": published_status,
        "delivery_method": published_method,
    }


def _course_dose_response_eligible(
    *,
    prescribed_dose_scope: str,
    resolved_prescribed_dose_total_gy: float | None,
    delivered_dose_gy: float | None,
    delivery_status: str,
) -> bool:
    """Require the declared dose-response scalar to be available and resolved."""

    return bool(
        not str(prescribed_dose_scope or "").startswith("UNRESOLVED_")
        and resolved_prescribed_dose_total_gy is not None
        and delivered_dose_gy is not None
        and delivery_status in {"fully_delivered", "partially_delivered"}
    )


def _has_nonmissing_adjudication(value: object) -> bool:
    """Return whether a serialized adjudication contains an actual decision."""
    if not isinstance(value, str):
        return False
    normalized = value.strip()
    return bool(normalized) and normalized.casefold() != "unknown"


def _plan_checkpoint_is_complete(data: dict[str, object], has_discovered_plan: bool) -> bool:
    """Validate plan-bearing checkpoint decisions before applying hydration defaults."""
    if not has_discovered_plan:
        return True
    delivery_status = data.get("delivery_status")
    if not isinstance(delivery_status, str) or delivery_status not in _VALID_DELIVERY_STATUSES:
        return False
    return _has_nonmissing_adjudication(data.get("planning_ct_status"))


def _sop_instance_uid(path: Path) -> str:
    """Return a file's SOPInstanceUID, or "" when it is absent or unreadable."""
    identity = cached_source_identity(path)
    if identity is not None:
        return identity.sop_instance_uid
    try:
        dataset = read_dicom_header(
            str(path),
            stop_before_pixels=True,
            force=True,
            specific_tags=[Tag(0x0008, 0x0018)],
        )
    except Exception:
        return ""
    return str(getattr(dataset, "SOPInstanceUID", "") or "")


def _safe_copy(
    src: Path,
    dst: Path,
    copy_manager: Optional[DicomCopyManager] = None,
) -> None:
    """Publish an independent canonical DICOM copy atomically.

    Canonical root artifacts such as RP.dcm and RD.dcm can be replaced by a
    synthesized dataset on a later run. They must therefore never remain hard
    linked to immutable source copies under DICOM/.
    """
    expected_uid = _sop_instance_uid(src)
    if copy_manager is not None:
        actual, _copied = copy_manager.copy_dicom(src, dst, skip_if_exists=True, materialize=True)
        actual_path = Path(actual)
        if actual_path.is_file() and (
            not expected_uid or _sop_instance_uid(actual_path) == expected_uid
        ):
            return
        else:
            source = src
    else:
        source = src
    ensure_dir(dst.parent)
    from .artifact_progress import staged_file
    from .durable_progress import file_sha256
    with staged_file(dst) as tmp_path:
        shutil.copy2(source, tmp_path)
        if file_sha256(tmp_path) != file_sha256(src):
            raise OSError(f"required DICOM artifact was not materialised with verified bytes at {dst}")
    if not dst.is_file() or _sop_instance_uid(dst) != expected_uid:
        dst.unlink(missing_ok=True)
        raise OSError(f"required DICOM artifact was not materialised at {dst}")


def _save_dataset_atomic(dataset: Dataset, destination: Path) -> None:
    """Publish generated DICOM bytes without mutating any existing hard link."""

    ensure_dir(destination.parent)
    handle, tmp_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=f".{destination.name}.", suffix=".tmp"
    )
    os.close(handle)
    tmp_path = Path(tmp_name)
    try:
        dataset.save_as(str(tmp_path))
        os.replace(tmp_path, destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _copy_into(
    src: Path,
    dst_dir: Path,
    prefix: Optional[str] = None,
    copy_manager: Optional[DicomCopyManager] = None,
) -> Path:
    """Copy src into dst_dir, preserving name and avoiding clashes."""
    if copy_manager is not None:
        dest, _ = copy_manager.copy_dicom_into(src, dst_dir, prefix, materialize=True)
        dest = Path(dest)
        if dest.parent.resolve() != dst_dir.resolve():
            ensure_dir(dst_dir)
            source = dest if dest.is_file() else src
            name = f"{prefix}_{src.name}" if prefix else src.name
            target = dst_dir / name
            from .durable_progress import file_sha256
            if target.is_file() and file_sha256(target) == file_sha256(source):
                return target
            stem, suffix = target.stem, target.suffix
            counter = 1
            while target.exists():
                target = dst_dir / f"{stem}_{counter}{suffix}"
                counter += 1
            from .artifact_progress import staged_file
            with staged_file(target) as temporary:
                shutil.copy2(source, temporary)
                if file_sha256(temporary) != file_sha256(source):
                    raise OSError(f"Fallback DICOM copy did not verify: {target}")
            return target
        return dest

    ensure_dir(dst_dir)
    name = src.name
    if prefix:
        name = f"{prefix}_{name}"
    dest = dst_dir / name
    if dest.exists():
        stem = dest.stem
        suffix = dest.suffix
        counter = 1
        while dest.exists():
            dest = dst_dir / f"{stem}_{counter}{suffix}"
            counter += 1
    from .artifact_progress import staged_file
    from .durable_progress import file_sha256
    with staged_file(dest) as temporary:
        shutil.copy2(src, temporary)
        if file_sha256(temporary) != file_sha256(src):
            raise OSError(f"Fallback DICOM copy did not verify: {dest}")
    return dest


def _normalize_dicom_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        text = " ".join(str(item).strip() for item in value if str(item).strip())
    else:
        text = str(value).strip()
    if not text:
        return ""
    lowered = text.lower()
    if lowered in {"none", "n/a", "na", "null"}:
        return ""
    if not any(ch.isalpha() for ch in text) and text.replace(".", "").isdigit() and float(text or 0) == 0.0:
        return ""
    return text


def infer_plan_rx_gy(ds_plan: Dataset) -> float | None:
    """Return the verbatim contracted source TargetPrescriptionDose.

    The value is not assumed to be total dose. Callers doing dose arithmetic
    must use ``resolved_plan_rx_total_gy`` instead.
    """

    if approval_status(ds_plan) != "APPROVED":
        return None
    return source_plan_prescribed_dose_gy(resolve_plan_prescriptions(ds_plan))


def resolved_plan_rx_total_gy(ds_plan: Dataset) -> float | None:
    """Return the BeamDose-confirmed total for one resolvable FractionGroup."""

    if approval_status(ds_plan) != "APPROVED":
        return None
    return resolved_plan_total_gy(resolve_plan_prescriptions(ds_plan))


def _infer_rx_from_plan_paths(plan_paths: List[Path], *, sum_all: bool = False) -> float | None:
    values: list[float | None] = []
    for plan_path in plan_paths:
        try:
            ds_plan = read_dicom_header(str(plan_path), stop_before_pixels=True)
        except Exception:
            values.append(None)
            continue
        value = resolved_plan_rx_total_gy(ds_plan)
        values.append(float(value) if value is not None and value > 0 else None)
    return aggregate_course_prescription_values(values, sum_all=sum_all)


def _infer_source_rx_from_plan_paths(
    plan_paths: List[Path], *, sum_all: bool = False
) -> float | None:
    values: list[float | None] = []
    for plan_path in plan_paths:
        try:
            ds_plan = read_dicom_header(str(plan_path), stop_before_pixels=True)
        except Exception:
            values.append(None)
            continue
        value = infer_plan_rx_gy(ds_plan)
        values.append(float(value) if value is not None and value > 0 else None)
    return aggregate_course_prescription_values(values, sum_all=sum_all)


def _summarize_reconstruction(ds: Dataset) -> str:
    fields = [
        (None, getattr(ds, 'ReconstructionAlgorithm', None)),
        (None, getattr(ds, 'ReconstructionMethod', None)),
        ('Iterative', getattr(ds, 'IterativeReconstructionMethod', None)),
        ('Technique', getattr(ds, 'AlgorithmType', None)),
        ('KernelGroup', getattr(ds, 'ConvolutionKernelGroup', None)),
        ('Kernel', getattr(ds, 'ConvolutionKernel', None)),
        ('Filter', getattr(ds, 'FilterType', None)),
    ]
    parts: list[str] = []
    seen: set[tuple[Optional[str], str]] = set()
    for label, raw in fields:
        text = _normalize_dicom_text(raw)
        if not text:
            continue
        key = (label, text.lower())
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{label}: {text}" if label else text)
    return " | ".join(parts)


def _hydrate_existing_course(
    patient_id: str,
    course_key: str,
    course_dir: Path,
    meta_hint: Optional[dict[str, object]] = None,
) -> Optional[CourseOutput]:
    course_dirs = build_course_dirs(course_dir)
    meta_dir = course_dirs.metadata
    meta_path = meta_dir / "case_metadata.json"
    data: dict[str, object] = {}
    if meta_path.exists():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    rs_candidate = course_dirs.dicom_rtstruct if hasattr(course_dirs, 'dicom_rtstruct') else None
    has_rs = (course_dir / "RS.dcm").exists() or (
        rs_candidate is not None and rs_candidate.exists() and any(rs_candidate.iterdir())
    )
    has_ct = course_dirs.dicom_ct.exists() and any(course_dirs.dicom_ct.iterdir())
    if not data and not has_rs and not has_ct:
        return None

    try:
        contract = load_course_contract(course_dir)
    except CourseContractError as exc:
        logger.info(
            "Not hydrating %s/%s: authoritative course contract is missing or stale: %s",
            patient_id,
            course_key,
            exc,
        )
        return None

    course_id = str(contract.data.get("course_id") or course_dir.name)
    course_start = data.get("course_start_date") or data.get("course_start") or (meta_hint.get("start_iso") if meta_hint else None)
    if isinstance(course_start, str) and not course_start:
        course_start = None

    absent = course_dir / "metadata" / ".contract-artifact-absent"
    rp_path = contract.plan_artifact_path or absent
    rd_path = contract.dose_grid_path or absent
    rs_path = contract.authoritative_rtstruct_path or absent

    primary_nifti: Optional[Path] = contract.planning_ct_nifti

    if has_ct and primary_nifti is None:
        logger.info(
            "Not hydrating %s/%s: CT is present but no NIfTI was produced; "
            "the course will be reprocessed.",
            patient_id,
            course_key,
        )
        return None

    related_files: List[Path] = []
    related_list = data.get("dicom_related_files") if data else None
    if isinstance(related_list, list):
        from .utils import validate_path as _validate_path
        for entry in related_list:
            if not isinstance(entry, str):
                continue
            cand = Path(entry)
            try:
                cand = _validate_path(cand, course_dir, allow_absolute=True)
                if cand.exists():
                    related_files.append(cand)
            except ValueError:
                logger.warning("Path traversal blocked for related file: %s", entry)
    if not isinstance(related_list, list) and course_dirs.dicom_related.exists():
        related_files = [p for p in course_dirs.dicom_related.rglob("*.dcm") if p.is_file()]

    hydrated_dose = _hydrated_preclinical_dose_state(contract)
    total_rx_val = hydrated_dose["prescribed_dose_gy"]
    resolved_total_rx_val = hydrated_dose[
        "resolved_prescribed_dose_total_gy"
    ]
    delivered_value = hydrated_dose["delivered_dose_gy"]
    delivery_contract = contract.delivery
    delivery_status = hydrated_dose["delivery_status"]
    delivery_method = hydrated_dose["delivery_method"]
    dose_classification = hydrated_dose["dose_classification"]
    delivery_plan_details = list(delivery_contract.get("per_plan") or [])
    selected_delivery = [
        item for item in delivery_plan_details if item.get("selected_for_dose_grid") is True
    ]
    delivered_record_count = sum(
        int(item.get("delivered_record_count") or 0) for item in selected_delivery
    )
    delivered_fraction_count = sum(
        int(item.get("delivered_fraction_count") or 0) for item in selected_delivery
    )
    planned_total = sum(
        int(item.get("planned_fraction_count") or 0) for item in selected_delivery
    )
    planned_fraction_count = planned_total or None
    course_fraction_totals = _course_fraction_totals(
        str(dose_classification.get("classification") or ""),
        delivered_fraction_count,
        planned_fraction_count,
    )
    unresolved_record_plan_uids = list(
        delivery_contract.get("unresolved_record_plan_uids") or []
    )
    delivery_warnings = list(delivery_contract.get("warnings") or [])
    planning_ct_status = str(contract.planning_ct.get("status") or "")
    planning_ct_referenced_series_uids = list(
        contract.planning_ct.get("referenced_series_uids") or []
    )
    planning_ct_series_uid = str(contract.planning_ct.get("series_instance_uid") or "") or None
    contract_selected_plans: list[dict[str, object]] = []
    for index, item in enumerate(contract.selected_plans):
        hydrated_item = dict(item)
        hydrated_item["path"] = str(
            contract.resolve_path(item.get("path"), f"selected_plans[{index}].path")
        )
        contract_selected_plans.append(hydrated_item)
    contract_selected_doses: list[dict[str, object]] = []
    for index, item in enumerate(contract.selected_doses):
        hydrated_item = dict(item)
        hydrated_item["path"] = str(
            contract.resolve_path(item.get("path"), f"selected_doses[{index}].path")
        )
        contract_selected_doses.append(hydrated_item)
    contract_per_plan: list[dict[str, object]] = []
    for index, item in enumerate(contract.delivery.get("per_plan") or []):
        hydrated_item = dict(item)
        hydrated_item["plan_path"] = str(
            contract.resolve_path(
                item.get("plan_path"), f"delivery.per_plan[{index}].plan_path"
            )
        )
        contract_per_plan.append(hydrated_item)

    plan_artifact = contract.data.get("plan_artifact") or {}
    dose_grid = contract.data.get("dose_grid") or {}
    plan_uid = str(plan_artifact.get("sop_instance_uid") or "") or None
    dose_uid = str(dose_grid.get("sop_instance_uid") or "") or None
    artifact_source_plan_uids = plan_artifact.get("source_plan_uids")
    source_plan_uids = (
        [str(uid) for uid in artifact_source_plan_uids if str(uid or "")]
        if isinstance(artifact_source_plan_uids, list)
        else [str(item.get("sop_instance_uid")) for item in contract.selected_plans
              if item.get("sop_instance_uid")]
    )
    grid_source_dose_uids = dose_grid.get("source_dose_uids")
    source_dose_uids = (
        [str(uid) for uid in grid_source_dose_uids if str(uid or "")]
        if isinstance(grid_source_dose_uids, list)
        else [str(item.get("sop_instance_uid")) for item in contract.selected_doses
              if item.get("sop_instance_uid")]
    )

    return CourseOutput(
        patient_id=patient_id,
        course_key=course_key,
        course_id=course_id,
        course_start=course_start if isinstance(course_start, str) else None,
        dirs=course_dirs,
        rp_path=rp_path,
        rd_path=rd_path,
        rs_path=rs_path if rs_path.exists() else None,
        primary_nifti=primary_nifti,
        related_dicom=related_files,
        total_prescription_gy=total_rx_val,
        resolved_prescription_total_gy=resolved_total_rx_val,
        plan_sop_uid=plan_uid,
        dose_sop_uid=dose_uid,
        source_plan_uids=source_plan_uids,
        source_dose_uids=source_dose_uids,
        delivered_dose_gy=delivered_value,
        delivery_status=delivery_status,
        delivery_method=delivery_method if isinstance(delivery_method, str) else None,
        delivered_dose_provenance=(
            str(delivery_contract.get("delivered_dose_provenance") or "") or None
        ),
        delivered_dose_value_methods=[
            str(value) for value in delivery_contract.get("delivered_dose_value_methods", [])
        ],
        physical_delivered_dose_grid_available=bool(
            delivery_contract.get("physical_delivered_dose_grid_available", False)
        ),
        delivered_record_count=delivered_record_count,
        delivered_fraction_count=course_fraction_totals["delivered_fraction_count"],
        planned_fraction_count=course_fraction_totals["planned_fraction_count"],
        course_fraction_totals_basis=str(course_fraction_totals["basis"]),
        course_fraction_totals_reason=course_fraction_totals["reason"],
        # The compact contract retains membership and fraction evidence; the
        # published per-plan projection also contains calculated-dose and
        # adjudication fields. Keep that full stored projection on resume.
        delivery_plan_details=[dict(item) for item in data.get("delivery_plan_details", contract_per_plan)],
        delivery_warnings=[str(item) for item in delivery_warnings],
        unresolved_record_plan_uids=unresolved_record_plan_uids,
        planning_ct_exclusion=contract.planning_ct.get("exclusion"),
        planning_ct_status=planning_ct_status,
        planning_ct_referenced_series_uids=planning_ct_referenced_series_uids,
        planning_ct_series_uid=planning_ct_series_uid,
        selected_plan_contract=contract_selected_plans,
        selected_dose_contract=contract_selected_doses,
        per_plan_delivery_contract=contract_per_plan,
        authoritative_rtstruct_uid=(
            str((contract.data.get("authoritative_rtstruct") or {}).get("sop_instance_uid") or "")
            or None
        ),
        dose_classification=dose_classification,
        dose_spatial_mapping_validated=bool(
            (contract.data.get("dose_completeness") or {}).get(
                "spatial_mapping_validated", False
            )
        ),
        dose_qc=dict(contract.dose_qc),
        course_contract=dict(contract.data),
    )


def _previous_clinical_prescription_evidence(
    *,
    patient_id: str,
    course_id: str,
    course_dir: Path,
    current_contract: object,
) -> dict[str, object] | None:
    """Load prior same-course evidence before a full organize replacement."""

    candidates: list[object] = [current_contract]
    metadata_path = Path(course_dir) / "metadata" / "case_metadata.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = None
        if isinstance(metadata, dict):
            candidates.append(metadata.get("course_contract"))
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        if (
            str(candidate.get("patient_id") or "") != str(patient_id)
            or str(candidate.get("course_id") or "") != str(course_id)
        ):
            continue
        evidence = candidate.get("clinical_prescription_evidence")
        if isinstance(evidence, dict):
            return copy.deepcopy(evidence)
    return None


def _sanitize_name(text: str, fallback: str = "item") -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text.strip())
    cleaned = cleaned.strip("_")
    if not cleaned:
        cleaned = fallback
    return cleaned[:80]


def _looks_like_patient_series_layout(dicom_root: Path) -> bool:
    """Detect TCIA-style PatientID/SeriesInstanceUID/*.dcm input trees.

    NOTE: intentionally NOT cohort-scoped. It must inspect the IMMEDIATE children
    of dicom_root so that a nested multi-center layout (CENTER/PATIENT/SERIES) is
    correctly rejected (the CENTER dirs do not look like a patient/series tree). A
    scoped variant that resolved to nested patient dirs would falsely detect a
    flat TCIA tree and skip RT scanning. The full-tree iterdir here is cheap and
    short-circuits on the first non-conforming patient dir.
    """
    try:
        patient_dirs = [path for path in dicom_root.iterdir() if path.is_dir()]
    except OSError:
        return False
    if not patient_dirs:
        return False
    for patient_dir in patient_dirs:
        try:
            entries = list(patient_dir.iterdir())
        except OSError:
            return False
        series_dirs = [path for path in entries if path.is_dir()]
        if not series_dirs or any(path.is_file() for path in entries):
            return False
        for series_dir in series_dirs:
            try:
                names = os.listdir(series_dir)
            except OSError:
                return False
            if not any(name.lower().endswith(".dcm") for name in names):
                return False
    return True


class PlanSummationUnsupportedError(RuntimeError):
    """A plan summation was requested for sources whose profile forbids it."""


class CourseTargetQCError(RuntimeError):
    """Raised when a plan-and-dose course has no target volume."""


class CTOnlyCohortError(RuntimeError):
    """Raised when CT-only input is supplied without explicit configuration."""


def validate_course_target_qc(
    patient_id: str,
    course_key: str,
    plan_paths: List[Path],
    dose_paths: List[Path],
    struct_path: Optional[Path],
) -> List[str]:
    """Require a target-name candidate for courses carrying plan and dose.

    This presence/geometry screen is not clinical target adjudication and cannot
    authorize CT features. Qualified candidates remain subject to the stricter
    versioned radiomics class map, including its explicit pending decisions.
    """
    if not plan_paths or not dose_paths:
        return []
    if struct_path is None:
        raise CourseTargetQCError(
            f"Course target QC failed for patient {patient_id}, course {course_key}: "
            "plan and dose are present but the authoritative structure set is unresolved"
        )
    try:
        ds = read_dicom_header(str(struct_path), stop_before_pixels=True, force=True)
    except Exception as exc:
        raise CourseTargetQCError(
            f"Course target QC failed for patient {patient_id}, course {course_key}: "
            f"could not read authoritative structure set {struct_path}: {exc}"
        ) from exc
    roi_names = [
        str(getattr(roi, "ROIName", "") or "")
        for roi in getattr(ds, "StructureSetROISequence", []) or []
    ]
    targets = target_volume_names(roi_names)
    if not targets:
        raise CourseTargetQCError(
            f"Course target QC failed for patient {patient_id}, course {course_key}: "
            f"{len(plan_paths)} plan(s) and {len(dose_paths)} dose(s) but zero target volumes "
            f"in RTSTRUCT {getattr(ds, 'SOPInstanceUID', '<missing>')}"
        )
    return targets


def _authoritative_structure_source(items: Iterable[LinkedSet]) -> Path | None:
    """Resolve duplicate RTSTRUCT paths by SOP UID and reject distinct sets."""
    paths_by_identity: Dict[str, set[Path]] = defaultdict(set)
    for item in items:
        struct = item.struct
        if struct is None:
            continue
        uid = str(struct.sop_instance_uid or "").strip()
        identity = f"SOP:{uid}" if uid else f"PATH:{struct.path.resolve()}"
        paths_by_identity[identity].add(struct.path)
    if not paths_by_identity:
        return None
    if len(paths_by_identity) != 1:
        identities = ", ".join(sorted(paths_by_identity))
        raise CourseTargetQCError(
            "course resolves to multiple distinct RTSTRUCT objects "
            f"({identities}); refusing reference-free CT fallback"
        )
    candidates = next(iter(paths_by_identity.values()))
    return min(candidates, key=lambda path: str(path))



def _planning_ct_summary(ct_dir_path: Path) -> dict:
    ct_summary = {}
    try:
        if ct_dir_path.exists():
            ct_files = sorted([p for p in ct_dir_path.iterdir() if p.is_file()])
            if ct_files:
                ds_ct = read_dicom_header(str(ct_files[0]), stop_before_pixels=True)
                ct_summary = {
                    'ct_manufacturer': str(getattr(ds_ct, 'Manufacturer', '')),
                    'ct_model': str(getattr(ds_ct, 'ManufacturerModelName', '')),
                    'ct_institution': str(getattr(ds_ct, 'InstitutionName', '')),
                    'ct_kvp': float(getattr(ds_ct, 'KVP', 0.0) or 0.0) if hasattr(ds_ct, 'KVP') else None,
                    'ct_convolution_kernel': str(getattr(ds_ct, 'ConvolutionKernel', '')),
                    'ct_reconstruction_algorithm': _summarize_reconstruction(ds_ct),
                    'ct_slice_thickness': float(getattr(ds_ct, 'SliceThickness', 0.0) or 0.0) if hasattr(ds_ct, 'SliceThickness') else None,
                    'ct_study_uid': str(getattr(ds_ct, 'StudyInstanceUID', '')),
                    'ct_slice_increment': None,
                    'ct_tube_current_mA': None,
                    'ct_pitch_factor': None,
                    'ct_rotation_time_s': None,
                    'ct_matrix_size': f"{getattr(ds_ct, 'Rows', '')}x{getattr(ds_ct, 'Columns', '')}",
                    'ct_field_of_view_mm': float(getattr(ds_ct, 'ReconstructionDiameter', 0.0) or 0.0) if hasattr(ds_ct, 'ReconstructionDiameter') else None,
                    'ct_pixel_spacing': None,
                    'ct_contrast_agent': str(getattr(ds_ct, 'ContrastBolusAgent', '')),
                    'ct_contrast_flow_rate': None,
                    'ct_contrast_total_volume': None,
                    'ct_contrast_phase': str(getattr(ds_ct, 'ContrastBolusRoute', '')),
                }
                try:
                    ps = getattr(ds_ct, 'PixelSpacing', [None, None])
                    ct_summary['ct_pixel_spacing'] = [float(ps[0]), float(ps[1])] if ps and len(ps) >= 2 else []
                except Exception:
                    pass
                try:
                    spacing_between = getattr(ds_ct, 'SpacingBetweenSlices', None)
                    if spacing_between is not None:
                        ct_summary['ct_slice_increment'] = float(spacing_between)
                    else:
                        positions = []
                        for ct_file in ct_files[:min(10, len(ct_files))]:
                            ds_tmp = read_dicom_header(str(ct_file), stop_before_pixels=True)
                            ipp = getattr(ds_tmp, 'ImagePositionPatient', None)
                            if ipp and len(ipp) == 3:
                                positions.append(float(ipp[2]))
                        if len(positions) >= 2:
                            positions = sorted(positions)
                            deltas = [abs(b - a) for a, b in zip(positions, positions[1:]) if abs(b - a) > 1e-6]
                            if deltas:
                                ct_summary['ct_slice_increment'] = float(np.median(deltas))
                except Exception:
                    pass
                try:
                    if hasattr(ds_ct, 'XRayTubeCurrent') and ds_ct.XRayTubeCurrent is not None:
                        ct_summary['ct_tube_current_mA'] = float(ds_ct.XRayTubeCurrent)
                    elif hasattr(ds_ct, 'TubeCurrent') and ds_ct.TubeCurrent is not None:
                        ct_summary['ct_tube_current_mA'] = float(ds_ct.TubeCurrent)
                except Exception:
                    pass
                try:
                    if hasattr(ds_ct, 'CTPitchFactor') and ds_ct.CTPitchFactor is not None:
                        ct_summary['ct_pitch_factor'] = float(ds_ct.CTPitchFactor)
                except Exception:
                    pass
                try:
                    if hasattr(ds_ct, 'GantryRotationTime') and ds_ct.GantryRotationTime is not None:
                        ct_summary['ct_rotation_time_s'] = float(ds_ct.GantryRotationTime)
                    elif hasattr(ds_ct, 'RotationTime') and ds_ct.RotationTime is not None:
                        ct_summary['ct_rotation_time_s'] = float(ds_ct.RotationTime)
                except Exception:
                    pass
                try:
                    if hasattr(ds_ct, 'ContrastBolusTotalDose') and ds_ct.ContrastBolusTotalDose is not None:
                        ct_summary['ct_contrast_total_volume'] = float(ds_ct.ContrastBolusTotalDose)
                except Exception:
                    pass
                try:
                    if hasattr(ds_ct, 'ContrastFlowRate') and ds_ct.ContrastFlowRate is not None:
                        ct_summary['ct_contrast_flow_rate'] = float(ds_ct.ContrastFlowRate)
                except Exception:
                    pass
    except Exception:
        pass

    return ct_summary


def _ensure_planning_ct_nifti(config, ct_dir, nifti_dir, **kwargs):
    """Publish only verified non-localizer instances in organize's CT copies."""
    from .planning_ct_localizers import (
        METHOD, PlanningCTLocalizerError, select_localizers, verify_volume,
    )
    from .segmentation import _collect_series_metadata, _resolve_planning_ct_stack_override
    evidence = kwargs.get("conversion_evidence")
    override = _resolve_planning_ct_stack_override(
        config,
        ct_dir,
        _collect_series_metadata(ct_dir) if getattr(config, "planning_ct_stack_overrides", None) else {},
        course_key=kwargs.get("course_key"),
        stack_override=kwargs.get("stack_override"),
    )
    if override is not None:
        call_kwargs = dict(kwargs)
        call_kwargs["stack_override"] = override
        call_kwargs["require_hygiene"] = True
        return _ensure_ct_nifti(
            config, ct_dir, nifti_dir, **call_kwargs
        )
    try:
        excluded, selection = select_localizers(ct_dir, kwargs.get("authoritative_rtstruct"))
        if selection is None:
            return _ensure_ct_nifti(config, ct_dir, nifti_dir, **kwargs)
        for path in excluded:
            path.unlink()  # Course copies/hardlinks only; never source DICOM.
        result = _ensure_ct_nifti(config, ct_dir, nifti_dir, **kwargs)
        if result is None:
            raise PlanningCTLocalizerError("ct_localizer_volume_conversion_failed")
        verify_volume(ct_dir, result)
        sidecar = result.with_name(f"{_strip_nifti_base(result)}.metadata.json")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        metadata["instance_selection"] = selection
        from .artifact_progress import write_json
        write_json(sidecar, metadata, indent=2)
        return result
    except PlanningCTLocalizerError as exc:
        if exc.reason_code != "ct_localizer_referenced_by_rtstruct":
            call_kwargs = dict(kwargs)
            call_kwargs["require_hygiene"] = True
            return _ensure_ct_nifti(
                config, ct_dir, nifti_dir, **call_kwargs
            )
        if evidence is not None:
            evidence.update(method=METHOD, status="refused", reason_code=exc.reason_code)
        logger.error("Planning CT publication refused: %s", exc.reason_code)
        return None


def _classify_organize_ct_series(
    series: List[CTInstance],
    *,
    is_planning_ct: bool,
    allow_ct_only: bool = False,
) -> tuple[bool, str, Optional[str]]:
    """Apply the shared series classifier before organize constructs a course."""
    if not series:
        return False, "exclude", "empty_ct_series"
    datasets: List[Dataset] = []
    for instance in series:
        try:
            datasets.append(
                read_dicom_header(str(instance.path), stop_before_pixels=True, force=True)
            )
        except Exception as exc:
            logger.warning("Could not read CT header for organize classification %s: %s", instance.path, exc)
    if not datasets:
        return False, "exclude", "unreadable_ct_series"
    if is_planning_ct:
        from .planning_ct_localizers import is_localizer
        retained = [ds for ds in datasets if not is_localizer(ds)]
        if len(retained) != len(datasets):
            # Publication performs the reference and volume checks. Classification
            # must not reject an entire planning series because of its scouts.
            if not retained:
                return True, "planning_ct", None
            datasets = retained
    first = datasets[0]
    image_types: List[str] = []
    thicknesses: List[float] = []
    for ds in datasets:
        raw_image_type = getattr(ds, "ImageType", []) or []
        values = raw_image_type if isinstance(raw_image_type, (list, tuple, MultiValue)) else [raw_image_type]
        for value in values:
            text = str(value)
            if text and text not in image_types:
                image_types.append(text)
        try:
            thicknesses.append(float(getattr(ds, "SliceThickness", 0.0) or 0.0))
        except (TypeError, ValueError):
            pass
    meta = {
        "modality": "CT",
        "series_description": str(getattr(first, "SeriesDescription", "") or ""),
        "manufacturer": str(getattr(first, "Manufacturer", "") or ""),
        "manufacturer_model": str(getattr(first, "ManufacturerModelName", "") or ""),
        "image_type": image_types,
        "n_instances": len(series),
        "rows": int(getattr(first, "Rows", 0) or 0),
        "columns": int(getattr(first, "Columns", 0) or 0),
        "slice_thickness": max(thicknesses) if thicknesses else None,
        "is_planning_ct": is_planning_ct,
        "rt_linked": is_planning_ct,
        "rtstruct_linked": is_planning_ct,
    }
    image_class, exclusion_reason = classify_series(meta)
    if image_class == "exclude":
        return False, image_class, exclusion_reason
    if not is_planning_ct and not allow_ct_only:
        return False, image_class, "non_planning_ct_without_rt_reference"
    return True, image_class, None



@dataclass
class DoseClassification:
    """Result of reference- and delivery-based dose classification."""
    classification: str
    selected_doses: List[Path]
    selected_plans: List[Path]
    excluded_doses: List[Path]
    should_sum: bool
    warnings: List[str]
    reason: str
    prescription_plans: List[Path] = field(default_factory=list)


def _extract_dose_metadata(dose_path: Path) -> dict:
    """Extract relevant metadata from a dose file for classification."""
    try:
        ds = read_dicom_header(str(dose_path), stop_before_pixels=True)

        ref_plan_uids = []
        if hasattr(ds, "ReferencedRTPlanSequence") and ds.ReferencedRTPlanSequence:
            for ref in ds.ReferencedRTPlanSequence:
                uid = getattr(ref, "ReferencedSOPInstanceUID", None)
                if uid:
                    ref_plan_uids.append(str(uid))

        origin = list(map(float, getattr(ds, "ImagePositionPatient", [0, 0, 0])))
        pixel_spacing = list(map(float, getattr(ds, "PixelSpacing", [1.0, 1.0])))
        rows = int(getattr(ds, "Rows", 1))
        cols = int(getattr(ds, "Columns", 1))
        frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
        offsets = getattr(ds, "GridFrameOffsetVector", None)

        if offsets is not None and len(offsets) >= 2:
            z_offsets = [float(o) for o in offsets]
            z_min = origin[2] + min(z_offsets)
            z_max = origin[2] + max(z_offsets)
        else:
            z_min = origin[2]
            z_max = origin[2] + frames - 1

        x_min = origin[0]
        y_min = origin[1]
        x_max = origin[0] + (cols - 1) * pixel_spacing[1]
        y_max = origin[1] + (rows - 1) * pixel_spacing[0]

        bbox = (x_min, y_min, z_min, x_max, y_max, z_max)

        summation_type = str(getattr(ds, "DoseSummationType", "PLAN")).upper()
        try:
            beam_coverage = _beam_dose_coverage(ds) if summation_type == "BEAM" else []
        except (AttributeError, ValueError, TypeError):
            beam_coverage = []
        return {
            "path": dose_path,
            "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
            "summation_type": summation_type,
            "beam_coverage": beam_coverage,
            "frame_of_reference": str(getattr(ds, "FrameOfReferenceUID", "")),
            "referenced_plan_uids": ref_plan_uids,
            "creation_date": str(getattr(ds, "InstanceCreationDate", "")),
            "creation_time": str(getattr(ds, "InstanceCreationTime", "")),
            "bbox": bbox,
        }
    except Exception as e:
        logger.warning(f"Failed to extract dose metadata from {dose_path}: {e}")
        return {
            "path": dose_path,
            "sop_uid": "",
            "summation_type": "PLAN",
            "frame_of_reference": "",
            "referenced_plan_uids": [],
            "creation_date": "",
            "creation_time": "",
            "bbox": None,
        }


def _plan_dose_references(ds: Dataset) -> list[dict[str, object]]:
    """Describe every DoseReference item without selecting a target.

    The reference type is retained verbatim. A reference typed ORGAN_AT_RISK or
    lacking TargetPrescriptionDose is never promoted to a target here; callers
    use this list only to bind RTRECORD reference numbers to plan semantics.
    """
    items: list[dict[str, object]] = []
    for index, item in enumerate(getattr(ds, "DoseReferenceSequence", None) or []):
        items.append(
            {
                "index": index,
                "reference_number": str(getattr(item, "DoseReferenceNumber", "") or "").strip() or None,
                "reference_uid": str(getattr(item, "DoseReferenceUID", "") or "").strip() or None,
                "reference_type": str(getattr(item, "DoseReferenceType", "") or "").strip().upper() or None,
                "structure_type": str(getattr(item, "DoseReferenceStructureType", "") or "").strip().upper() or None,
                "description": str(getattr(item, "DoseReferenceDescription", "") or "").strip() or None,
                "target_prescription_dose_gy": _finite_nonnegative(
                    getattr(item, "TargetPrescriptionDose", None)
                ),
                "delivery_maximum_dose_gy": _finite_nonnegative(
                    getattr(item, "DeliveryMaximumDose", None)
                ),
                "organ_at_risk_maximum_dose_gy": _finite_nonnegative(
                    getattr(item, "OrganAtRiskMaximumDose", None)
                ),
            }
        )
    return items


def _therapeutic_beam_dose_bindings(ds: Dataset) -> list[dict[str, object]]:
    """Return beam number, ReferencedDoseReferenceUID and BeamDose of every BeamDose-bearing therapeutic beam.

    An empty UID marks a therapeutic beam whose BeamDose carries no reference
    UID, so callers can tell 'all bound to one UID' from 'unbound'.
    """
    delivery_types: dict[str, str] = {}
    for beam in getattr(ds, "BeamSequence", None) or []:
        number = str(getattr(beam, "BeamNumber", "") or "").strip()
        delivery_types[number] = str(
            getattr(beam, "TreatmentDeliveryType", "") or ""
        ).strip().upper()
    bindings: list[dict[str, object]] = []
    for group in getattr(ds, "FractionGroupSequence", None) or []:
        for reference in getattr(group, "ReferencedBeamSequence", None) or []:
            number = str(getattr(reference, "ReferencedBeamNumber", "") or "").strip()
            delivery_type = delivery_types.get(number, "")
            if delivery_type not in {"TREATMENT", "CONTINUATION", ""}:
                continue
            beam_dose = _finite_nonnegative(getattr(reference, "BeamDose", None))
            if beam_dose is None:
                continue
            bindings.append(
                {
                    "beam_number": number,
                    "reference_uid": str(
                        getattr(reference, "ReferencedDoseReferenceUID", "") or ""
                    ).strip(),
                    "beam_dose_gy": beam_dose,
                }
            )
    return bindings


_THERAPEUTIC_DELIVERY_TYPES = frozenset({"TREATMENT", "CONTINUATION"})


def _delivery_item_number(value: object) -> str:
    """Normalize a beam or application setup number so plan and record items compare."""
    text = str(value if value is not None else "").strip()
    if not text:
        return ""
    try:
        parsed = float(text)
    except ValueError:
        return text
    if np.isfinite(parsed) and parsed == int(parsed):
        return str(int(parsed))
    return text


def _plan_expected_delivery_items(ds: Dataset) -> dict[str, object]:
    """List the therapeutic beams or application setups one fraction delivers.

    Only a plan with exactly one FractionGroup defines what a single session
    must deliver. With several groups a session may deliver any one of them, so
    the status stays unadjudicated instead of guessing a membership.
    """
    groups = list(getattr(ds, "FractionGroupSequence", None) or [])
    if len(groups) != 1:
        return {"status": "UNADJUDICATED_FRACTION_GROUP_COUNT", "items": []}
    delivery_types: dict[str, str] = {}
    for sequence_name in ("BeamSequence", "IonBeamSequence"):
        for beam in getattr(ds, sequence_name, None) or []:
            number = _delivery_item_number(getattr(beam, "BeamNumber", None))
            delivery_types[number] = str(
                getattr(beam, "TreatmentDeliveryType", "") or ""
            ).strip().upper()
    items: set[tuple[str, str]] = set()
    for reference in getattr(groups[0], "ReferencedBeamSequence", None) or []:
        number = _delivery_item_number(getattr(reference, "ReferencedBeamNumber", None))
        if not number:
            return {"status": "UNADJUDICATED_BEAM_NUMBER_MISSING", "items": []}
        if delivery_types.get(number, "") in _THERAPEUTIC_DELIVERY_TYPES | {""}:
            items.add(("beam", number))
    for reference in getattr(groups[0], "ReferencedBrachyApplicationSetupSequence", None) or []:
        number = _delivery_item_number(
            getattr(reference, "ReferencedBrachyApplicationSetupNumber", None)
        )
        if not number:
            return {"status": "UNADJUDICATED_SETUP_NUMBER_MISSING", "items": []}
        items.add(("application_setup", number))
    if not items:
        return {"status": "UNADJUDICATED_NO_THERAPEUTIC_ITEM", "items": []}
    return {"status": "DEFINED_SINGLE_FRACTION_GROUP", "items": sorted(items)}


def _extract_plan_metadata(plan_path: Path) -> dict:
    """Extract relevant metadata from a plan file for classification."""
    try:
        ds = read_dicom_header(str(plan_path), stop_before_pixels=True)

        prescriptions = []
        if hasattr(ds, "DoseReferenceSequence") and ds.DoseReferenceSequence:
            for dr in ds.DoseReferenceSequence:
                rx_dose = getattr(dr, "TargetPrescriptionDose", None)
                if rx_dose is not None:
                    prescriptions.append(
                        {
                            "dose_gy": float(rx_dose),
                            "reference_number": str(getattr(dr, "DoseReferenceNumber", "") or ""),
                            "reference_uid": str(getattr(dr, "DoseReferenceUID", "") or ""),
                            "reference_type": str(getattr(dr, "DoseReferenceType", "") or ""),
                        }
                    )
        prescription_groups = resolve_plan_prescriptions(ds)
        source_rx = source_plan_prescribed_dose_gy(prescription_groups)
        resolved_total_rx = resolved_plan_total_gy(prescription_groups)
        dose_references = _plan_dose_references(ds)
        beam_dose_bindings = _therapeutic_beam_dose_bindings(ds)
        beam_dose_reference_uids = [item["reference_uid"] for item in beam_dose_bindings]
        therapeutic_beam_numbers = [item["beam_number"] for item in beam_dose_bindings]
        therapeutic_beam_dose_sum = (
            float(sum(float(item["beam_dose_gy"]) for item in beam_dose_bindings))
            if beam_dose_bindings
            and len(getattr(ds, "FractionGroupSequence", None) or []) == 1
            else None
        )
        expected_delivery = _plan_expected_delivery_items(ds)

        plan_date = str(getattr(ds, "RTPlanDate", "") or getattr(ds, "InstanceCreationDate", ""))
        plan_time = str(getattr(ds, "RTPlanTime", "") or getattr(ds, "InstanceCreationTime", ""))

        return {
            "path": plan_path,
            "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
            "frame_of_reference": str(getattr(ds, "FrameOfReferenceUID", "")),
            "plan_date": plan_date,
            "plan_time": plan_time,
            "prescriptions": prescriptions,
            "source_rx_gy": source_rx,
            "resolved_total_rx_gy": resolved_total_rx,
            "prescription_groups": prescription_groups,
            "dose_references": dose_references,
            "beam_dose_reference_uids": beam_dose_reference_uids,
            "therapeutic_beam_numbers": therapeutic_beam_numbers,
            "therapeutic_beam_dose_sum_gy": therapeutic_beam_dose_sum,
            "expected_delivery_items": list(expected_delivery["items"]),
            "expected_delivery_items_status": expected_delivery["status"],
            "total_rx_gy": resolved_total_rx or 0.0,
        }
    except Exception as e:
        logger.warning(f"Failed to extract plan metadata from {plan_path}: {e}")
        return {
            "path": plan_path,
            "sop_uid": "",
            "frame_of_reference": "",
            "plan_date": "",
            "plan_time": "",
            "prescriptions": [],
            "source_rx_gy": None,
            "resolved_total_rx_gy": None,
            "prescription_groups": [],
            "dose_references": [],
            "beam_dose_reference_uids": [],
            "therapeutic_beam_numbers": [],
            "therapeutic_beam_dose_sum_gy": None,
            "expected_delivery_items": [],
            "expected_delivery_items_status": "UNADJUDICATED_PLAN_UNREADABLE",
            "total_rx_gy": 0.0,
        }


def _earliest_dated_plan_path(items_sorted: List[LinkedSet], plan_paths: List[Path]) -> Path:
    """Return the earliest-dated plan path for the ITT (first/earliest course plan)
    fallback degrade.

    ``items_sorted`` is sorted ascending by ``plan.plan_date or ""``, so plans MISSING
    a date sort FIRST (an empty string is less than any real date string) -- meaning
    ``plan_paths[0]`` is NOT reliably the chronologically earliest plan whenever any
    plan in the course lacks a date. This scans in that same sorted order and returns
    the first entry that actually HAS a plan_date, which is chronologically earliest
    among the dated plans. If no plan in the course has a date at all, there is no way
    to order them chronologically; this documents that limitation by falling back to
    ``plan_paths[0]`` (the prior behavior) in that edge case.
    """
    for it in items_sorted:
        if it.plan.path in plan_paths and it.plan.plan_date:
            return it.plan.path
    return plan_paths[0]


def _plan_paths_for_doses(plan_paths: List[Path], dose_paths: List[Path]) -> List[Path]:
    """Derive the plans actually referenced by ``dose_paths``.

    Mirrors ``dvh.py::_plan_paths_for_doses`` (the safe consumer used for DVH
    computation): used as a fail-closed fallback when a ``DoseClassification``
    legitimately selects no plans (e.g. a replan whose referenced plan UID
    could not be resolved), so callers don't silently substitute every plan
    in the course - which would defeat ITT replan exclusion.
    """
    plan_paths = approved_plan_paths(plan_paths)
    dose_paths = eligible_dose_paths(plan_paths, dose_paths)
    ref_uids: set[str] = set()
    for dose_path in dose_paths:
        ref_uids.update(_extract_dose_metadata(dose_path).get("referenced_plan_uids", []))
    if not ref_uids:
        return plan_paths[:1] if len(plan_paths) == 1 else []
    selected: List[Path] = []
    for plan_path in plan_paths:
        uid = _extract_plan_metadata(plan_path).get("sop_uid", "")
        if uid and uid in ref_uids:
            selected.append(plan_path)
    return selected


_SESSION_DOSE_SEQUENCE_NAMES = (
    "TreatmentSessionBeamSequence",
    "TreatmentSessionIonBeamSequence",
    "TreatmentSessionApplicationSetupSequence",
)


def _finite_nonnegative(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) and parsed >= 0 else None


def _dose_reference_number(item: Dataset) -> str | None:
    value = getattr(item, "ReferencedDoseReferenceNumber", None)
    text = str(value or "").strip()
    return text or None


def _record_session_dose_components(ds: Dataset) -> list[dict[str, object]]:
    """Read additive per-session dose components without walking summary data.

    The value is valid only in the context of the session beam or application
    setup that contains it. A recursive ``iterall`` search would mix beam,
    channel, and cumulative summary values and would also lose the beam identity
    needed to de-duplicate repeated record objects for one session.
    """
    components: list[dict[str, object]] = []
    for sequence_name in _SESSION_DOSE_SEQUENCE_NAMES:
        sequence = getattr(ds, sequence_name, None) or []
        for item_index, session_item in enumerate(sequence):
            if sequence_name == "TreatmentSessionApplicationSetupSequence":
                identity = getattr(session_item, "ReferencedBrachyApplicationSetupNumber", None)
                identity = identity or getattr(session_item, "ApplicationSetupName", None)
                kind = "application_setup"
            else:
                identity = getattr(session_item, "ReferencedBeamNumber", None)
                identity = identity or getattr(session_item, "BeamName", None)
                kind = "beam"
            identity_text = str(identity or f"index:{item_index}").strip()
            delivery_type = str(
                getattr(session_item, "TreatmentDeliveryType", "") or ""
            ).strip().upper()
            termination_status = str(
                getattr(session_item, "TreatmentTerminationStatus", "") or ""
            ).strip().upper()
            event_time = _session_item_event_time(ds, session_item)
            delivered_meterset = _session_item_delivered_meterset(session_item)
            dose_sequence = getattr(session_item, "ReferencedCalculatedDoseReferenceSequence", None) or []
            for reference_index, reference_item in enumerate(dose_sequence):
                dose = _finite_nonnegative(
                    getattr(reference_item, "CalculatedDoseReferenceDoseValue", None)
                )
                if dose is None:
                    continue
                components.append(
                    {
                        # One delivery event of one beam. A machine-interrupted
                        # TREATMENT event and its CONTINUATION event are distinct
                        # additive events; a re-exported duplicate record repeats
                        # the same event and collapses on this key.
                        "component_key": (
                            kind,
                            sequence_name,
                            identity_text,
                            delivery_type,
                            termination_status,
                            event_time,
                        ),
                        "reference_number": _dose_reference_number(reference_item),
                        "dose_gy": dose,
                        "reference_index": reference_index,
                        "delivery_type": delivery_type,
                        "termination_status": termination_status,
                        "event_time": event_time,
                        "delivered_meterset": delivered_meterset,
                    }
                )

    if not components:
        dose_sequence = getattr(ds, "ReferencedCalculatedDoseReferenceSequence", None) or []
        for reference_index, reference_item in enumerate(dose_sequence):
            dose = _finite_nonnegative(
                getattr(reference_item, "CalculatedDoseReferenceDoseValue", None)
            )
            if dose is None:
                continue
            components.append(
                {
                    "component_key": ("record", "ReferencedCalculatedDoseReferenceSequence", "record"),
                    "reference_number": _dose_reference_number(reference_item),
                    "dose_gy": dose,
                    "reference_index": reference_index,
                }
            )
    return components


def _session_item_event_time(ds: Dataset, session_item: Dataset) -> str:
    """Identify when a session beam event started, falling back to the record time."""
    control_points = getattr(session_item, "ControlPointDeliverySequence", None) or []
    if control_points:
        first = control_points[0]
        date = str(getattr(first, "TreatmentControlPointDate", "") or "").strip()
        time = str(getattr(first, "TreatmentControlPointTime", "") or "").strip()
        if date or time:
            return f"{date}T{time}"
    date = str(getattr(ds, "TreatmentDate", "") or "").strip()
    time = str(getattr(ds, "TreatmentTime", "") or "").strip()
    return f"{date}T{time}"


def _session_item_delivered_meterset(session_item: Dataset) -> float | None:
    """Read the delivered meterset of a session beam event when the record carries it."""
    control_points = getattr(session_item, "ControlPointDeliverySequence", None) or []
    if control_points:
        value = _finite_nonnegative(getattr(control_points[-1], "DeliveredMeterset", None))
        if value is not None:
            return value
    return _finite_nonnegative(getattr(session_item, "DeliveredPrimaryMeterset", None))


def _record_session_delivery_events(ds: Dataset) -> list[dict[str, object]]:
    """Read every therapeutic delivery event of one record, with or without dose.

    An event is one TREATMENT or CONTINUATION item of a session beam or
    application setup sequence. SETUP and portal-film items deliver no
    therapeutic dose and are not events. Each event keeps every nested
    ``CalculatedDoseReferenceDoseValue`` with its reference number; per PS3.3
    that value is calculated for the delivered meterset, not measured. A value
    that is present but not finite and non-negative stays visible as invalid.
    """
    events: list[dict[str, object]] = []
    for sequence_name in _SESSION_DOSE_SEQUENCE_NAMES:
        for item_index, session_item in enumerate(getattr(ds, sequence_name, None) or []):
            delivery_type = str(
                getattr(session_item, "TreatmentDeliveryType", "") or ""
            ).strip().upper()
            if delivery_type not in _THERAPEUTIC_DELIVERY_TYPES:
                continue
            if sequence_name == "TreatmentSessionApplicationSetupSequence":
                kind = "application_setup"
                number = _delivery_item_number(
                    getattr(session_item, "ReferencedBrachyApplicationSetupNumber", None)
                )
                name = str(getattr(session_item, "ApplicationSetupName", "") or "").strip()
            else:
                kind = "beam"
                number = _delivery_item_number(getattr(session_item, "ReferencedBeamNumber", None))
                name = str(getattr(session_item, "BeamName", "") or "").strip()
            identity = number or (f"name:{name}" if name else f"index:{item_index}")
            termination_status = str(
                getattr(session_item, "TreatmentTerminationStatus", "") or ""
            ).strip().upper()
            event_time = _session_item_event_time(ds, session_item)
            dose_references = []
            for reference_item in (
                getattr(session_item, "ReferencedCalculatedDoseReferenceSequence", None) or []
            ):
                raw_value = getattr(reference_item, "CalculatedDoseReferenceDoseValue", None)
                dose_references.append(
                    {
                        "reference_number": _dose_reference_number(reference_item),
                        "dose_gy": _finite_nonnegative(raw_value),
                        "value_present": raw_value not in (None, ""),
                    }
                )
            events.append(
                {
                    "event_key": (
                        kind,
                        sequence_name,
                        identity,
                        delivery_type,
                        termination_status,
                        event_time,
                    ),
                    "kind": kind,
                    "identity": identity,
                    "delivery_type": delivery_type,
                    "termination_status": termination_status,
                    "event_time": event_time,
                    "delivered_meterset": _session_item_delivered_meterset(session_item),
                    "dose_references": dose_references,
                }
            )
    return events


def _record_any_treatment_fraction_number(ds: Dataset) -> int | None:
    """Return the single CurrentFractionNumber of any treatment-bearing session item.

    Unlike validated-session evidence this accepts interrupted items, so a
    partial-delivery record joins the session key of the fraction it belongs to
    instead of degrading to a date-only key.
    """
    numbers: set[int] = set()
    for sequence_name in _SESSION_DOSE_SEQUENCE_NAMES:
        for item in getattr(ds, sequence_name, None) or []:
            delivery_type = str(
                getattr(item, "TreatmentDeliveryType", "") or ""
            ).strip().upper()
            if delivery_type not in {"TREATMENT", "CONTINUATION"}:
                continue
            text = str(getattr(item, "CurrentFractionNumber", "") or "").strip()
            try:
                parsed = int(text, 10)
            except ValueError:
                continue
            if parsed >= 0:
                numbers.add(parsed)
    return next(iter(numbers)) if len(numbers) == 1 else None


def _record_cumulative_dose_references(ds: Dataset) -> list[dict[str, object]]:
    """Read cumulative dose-to-reference values from summary records only."""
    values: list[dict[str, object]] = []
    for item in getattr(ds, "TreatmentSummaryCalculatedDoseReferenceSequence", None) or []:
        dose = _finite_nonnegative(getattr(item, "CumulativeDoseToDoseReference", None))
        if dose is not None:
            values.append(
                {
                    "reference_number": _dose_reference_number(item),
                    "dose_gy": dose,
                }
            )
    return values


def _record_dose_reference(ds: Dataset) -> tuple[float | None, str | None]:
    """Read additive per-session calculated dose values from one record.

    This compatibility helper intentionally exposes only the real DICOM
    ``CalculatedDoseReferenceDoseValue`` keyword. Course estimation performs
    plan-reference binding and session de-duplication before using these values.
    Only therapeutic delivery events count, and a record whose values refer to
    more than one dose reference returns no value: calculated doses at
    different reference points do not add.
    """
    values: list[float] = []
    reference_numbers: set[str] = set()
    for event in _record_session_delivery_events(ds):
        for reference in event["dose_references"]:
            if reference["dose_gy"] is None:
                continue
            values.append(float(reference["dose_gy"]))
            reference_numbers.add(str(reference["reference_number"] or ""))
    if not values or len(reference_numbers) != 1:
        return None, None
    return float(sum(values)), "calculated_dose_reference"


def _record_delivery_evidence(record_paths: Iterable[Path]) -> Dict[str, dict]:
    """Retain RTRECORD instances and count verified delivered treatment sessions."""
    evidence: Dict[str, dict] = defaultdict(
        lambda: {"dates": set(), "sessions": set(), "instances": set(), "records": []}
    )
    for path in dict.fromkeys(Path(p) for p in record_paths):
        try:
            ds = read_record_header(path)
        except Exception as exc:
            logger.warning("Could not read RT treatment record %s: %s", path, exc)
            continue
        record_uid = str(getattr(ds, "SOPInstanceUID", "") or path)
        treatment_date = str(getattr(ds, "TreatmentDate", "") or "")
        treatment_time = str(getattr(ds, "TreatmentTime", "") or "")
        session_validated, nested_fraction_number, session_reason = (
            _record_delivery_session_evidence(ds)
        )
        if not session_validated and nested_fraction_number is None:
            nested_fraction_number = _record_any_treatment_fraction_number(ds)
        session_key = _record_delivery_session_key(
            ds,
            record_uid,
            nested_fraction_number=nested_fraction_number,
        )
        fraction_value = int(session_key[2]) if session_key[0] == "fraction" else None
        components = _record_session_dose_components(ds)
        delivery_events = _record_session_delivery_events(ds)
        cumulative_references = _record_cumulative_dose_references(ds)
        is_summary_record = _is_treatment_summary_record(ds)
        dose_gy, dose_method = _record_dose_reference(ds)
        for ref in getattr(ds, "ReferencedRTPlanSequence", []) or []:
            plan_uid = str(getattr(ref, "ReferencedSOPInstanceUID", "") or "")
            if not plan_uid:
                continue
            plan_evidence = evidence[plan_uid]
            if record_uid in plan_evidence["instances"]:
                continue
            plan_evidence["instances"].add(record_uid)
            if not is_summary_record and session_validated:
                plan_evidence["sessions"].add(session_key)
            if treatment_date and session_validated:
                plan_evidence["dates"].add(treatment_date)
            plan_evidence["records"].append(
                {
                    "path": str(path),
                    "sop_instance_uid": record_uid,
                    "treatment_date": treatment_date,
                    "treatment_time": treatment_time,
                    "fraction_number": fraction_value,
                    "delivery_session_validated": bool(session_validated),
                    "delivery_session_reason": session_reason,
                    "dose_gy": dose_gy,
                    "dose_method": dose_method,
                    "session_key": session_key,
                    "is_summary_record": is_summary_record,
                    "session_components": components,
                    "delivery_events": delivery_events,
                    "cumulative_dose_references": cumulative_references,
                }
            )
    return dict(evidence)


def _delivery_reference_audit(
    record_paths: Iterable[Path],
    known_plan_uids: Iterable[str],
    *,
    log_warnings: bool = True,
) -> dict[str, object]:
    """Log and count RTRECORD references that cannot resolve to an exported plan."""
    known = {str(uid) for uid in known_plan_uids if str(uid)}
    unresolved: dict[str, set[str]] = defaultdict(set)
    unresolved_records: set[str] = set()
    for path in dict.fromkeys(Path(p) for p in record_paths):
        try:
            ds = read_record_header(path)
        except Exception:
            continue
        record_uid = str(getattr(ds, "SOPInstanceUID", "") or path)
        refs = {
            str(getattr(ref, "ReferencedSOPInstanceUID", "") or "")
            for ref in getattr(ds, "ReferencedRTPlanSequence", []) or []
        }
        for uid in sorted(uid for uid in refs if uid and uid not in known):
            unresolved[uid].add(str(path))
            unresolved_records.add(record_uid)
            if log_warnings:
                logger.warning(
                    "RTRECORD %s references RTPLAN UID %s absent from the export; "
                    "it will not be attributed to another plan",
                    path,
                    uid,
                )
    if unresolved and log_warnings:
        logger.warning(
            "Treatment-record reference audit: %d record(s), %d unresolved RTPLAN UID reference(s); "
            "no plan attribution was made",
            len(unresolved_records),
            len(unresolved),
        )
    elif log_warnings:
        logger.info("Treatment-record reference audit: 0 unresolved RTPLAN UID references")
    return {
        "unresolved_plan_uids": sorted(unresolved),
        "unresolved_record_count": len(unresolved_records),
        "unresolved_reference_count": sum(len(paths) for paths in unresolved.values()),
    }


def _delivered_dose_close(left: float, right: float) -> bool:
    return abs(left - right) <= max(0.1, 0.05 * max(abs(right), 1.0))


def _adjudicate_plan_record_delivery(
    records_for_plan: list[dict[str, object]],
    *,
    validated_sessions: set[object],
    expected_items: Iterable[Iterable[str]],
    expected_items_status: str,
    reference_numbers: set[str],
    per_fraction_reference_gy: float | None,
) -> dict[str, object]:
    """Adjudicate what the RTRECORD delivery events of one plan prove.

    One NORMAL item validates a session for fraction counting. A session is
    complete here only when every therapeutic beam or application setup of the
    plan's single FractionGroup has events in that session that start with a
    TREATMENT event, are not repeated after a NORMAL termination, and end
    NORMAL. A machine-interrupted event and its CONTINUATION are one delivery.
    A session that never validated but holds therapeutic events whose
    meterset is not proven zero is an abandoned partial delivery; no delivered
    estimate accounts for it, so it is reported and blocks the plan.

    Calculated dose values are summed per event over the bound reference
    numbers. Exact copies of one event from re-exported records count once, and
    copies that differ in any bound value contradict each other. Validated
    sessions whose events carry no bound value are absent evidence. A session
    where only some events carry one, or whose sum is outside tolerance of the
    plan's per-fraction reference dose, contradicts the plan.
    """

    expected = {tuple(str(part) for part in item) for item in expected_items}
    rows_by_session: dict[object, list[dict[str, object]]] = defaultdict(list)
    for row in records_for_plan:
        if not row.get("is_summary_record"):
            rows_by_session[row.get("session_key")].append(row)

    completeness_reasons: list[str] = []
    dose_reasons: list[str] = []
    abandoned_sessions = 0
    abandoned_unquantified = 0
    abandoned_dose = 0.0
    zero_delivery_sessions = 0
    session_doses: dict[object, float] = {}
    absent_sessions: list[object] = []

    for session_key in sorted(rows_by_session, key=repr):
        events: dict[tuple, dict[str, object]] = {}
        signatures: dict[tuple, set[tuple]] = defaultdict(set)
        record_level_value = False
        for row in rows_by_session[session_key]:
            for event in row.get("delivery_events") or []:
                event_key = tuple(event.get("event_key") or ())
                bound = tuple(
                    sorted(
                        (
                            str(reference.get("reference_number") or "").strip(),
                            reference.get("dose_gy") is None,
                            float(reference.get("dose_gy") or 0.0),
                            bool(reference.get("value_present")),
                        )
                        for reference in event.get("dose_references") or []
                        if str(reference.get("reference_number") or "").strip()
                        in reference_numbers
                    )
                )
                signatures[event_key].add(bound)
                events.setdefault(event_key, event)
            for component in row.get("session_components") or []:
                component_key = tuple(component.get("component_key") or ())
                if (
                    component_key[:1] == ("record",)
                    and str(component.get("reference_number") or "").strip()
                    in reference_numbers
                ):
                    record_level_value = True

        values: dict[tuple, float] = {}
        unbound_events = 0
        session_contradicted = False
        for event_key in sorted(events, key=repr):
            if len(signatures[event_key]) > 1:
                dose_reasons.append(
                    f"session {session_key!r}: copies of delivery event {event_key!r} "
                    "disagree in bound calculated dose"
                )
                session_contradicted = True
                continue
            bound = next(iter(signatures[event_key]))
            if any(missing and present for _number, missing, _value, present in bound):
                dose_reasons.append(
                    f"session {session_key!r}: delivery event {event_key!r} carries a "
                    "bound calculated dose that is not finite and non-negative"
                )
                session_contradicted = True
                continue
            numeric = {value for _number, missing, value, _present in bound if not missing}
            if not numeric:
                unbound_events += 1
                continue
            if len(numeric) > 1:
                dose_reasons.append(
                    f"session {session_key!r}: delivery event {event_key!r} carries "
                    "different values for its bound dose references"
                )
                session_contradicted = True
                continue
            values[event_key] = next(iter(numeric))

        if session_key not in validated_sessions:
            if not events:
                continue
            if all(
                event.get("delivered_meterset") == 0.0 for event in events.values()
            ) and all(value == 0.0 for value in values.values()):
                zero_delivery_sessions += 1
                continue
            abandoned_sessions += 1
            if values:
                abandoned_dose += float(sum(values.values()))
            else:
                abandoned_unquantified += 1
            continue

        if expected_items_status != "DEFINED_SINGLE_FRACTION_GROUP":
            completeness_reasons.append(
                f"session {session_key!r}: plan therapeutic membership is "
                f"unadjudicated ({expected_items_status})"
            )
        else:
            by_item: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
            for event in events.values():
                by_item[(str(event.get("kind")), str(event.get("identity")))].append(event)
            unexpected = sorted(set(by_item) - expected)
            if unexpected:
                completeness_reasons.append(
                    f"session {session_key!r}: therapeutic events for {unexpected} "
                    "are not in the plan FractionGroup"
                )
            for item in sorted(expected):
                label = f"{item[0]} {item[1]}"
                item_events = sorted(
                    by_item.get(item, []), key=lambda event: str(event.get("event_time") or "")
                )
                if not item_events:
                    completeness_reasons.append(
                        f"session {session_key!r}: no delivery event for {label}"
                    )
                    continue
                times = [str(event.get("event_time") or "") for event in item_events]
                if len(set(times)) != len(times):
                    completeness_reasons.append(
                        f"session {session_key!r}: delivery events for {label} share a "
                        "start time and cannot be ordered"
                    )
                    continue
                if item_events[0].get("delivery_type") != "TREATMENT":
                    completeness_reasons.append(
                        f"session {session_key!r}: {label} starts with a CONTINUATION "
                        "whose interrupted TREATMENT is not in this session"
                    )
                if any(event.get("delivery_type") == "TREATMENT" for event in item_events[1:]):
                    completeness_reasons.append(
                        f"session {session_key!r}: {label} restarts with a new TREATMENT event"
                    )
                if any(
                    event.get("termination_status") == "NORMAL" for event in item_events[:-1]
                ):
                    completeness_reasons.append(
                        f"session {session_key!r}: {label} is delivered again after a "
                        "NORMAL termination"
                    )
                final_status = str(item_events[-1].get("termination_status") or "")
                if final_status != "NORMAL":
                    completeness_reasons.append(
                        f"session {session_key!r}: last delivery event for {label} ended "
                        f"{final_status or 'without a termination status'}"
                    )

        if not reference_numbers or session_contradicted:
            continue
        if record_level_value and not values:
            dose_reasons.append(
                f"session {session_key!r}: calculated dose is recorded outside any "
                "delivery event and cannot be attributed to one"
            )
            continue
        if not values:
            absent_sessions.append(session_key)
            continue
        if unbound_events:
            dose_reasons.append(
                f"session {session_key!r}: {unbound_events} delivery event(s) carry no "
                "bound calculated dose while others do"
            )
            continue
        session_doses[session_key] = float(sum(values.values()))

    if not validated_sessions:
        completeness_status = "NO_VALIDATED_SESSIONS"
    elif completeness_reasons:
        completeness_status = "INCOMPLETE"
    else:
        completeness_status = "ALL_SESSIONS_COMPLETE"

    record_dose: float | None = None
    if not reference_numbers:
        record_status = "NOT_BOUND"
    elif dose_reasons:
        record_status = "CONTRADICTED"
    elif len(absent_sessions) == len(validated_sessions):
        record_status = "ABSENT"
    elif absent_sessions:
        record_status = "CONTRADICTED"
        dose_reasons.append(
            f"bound calculated dose is missing in {len(absent_sessions)} of "
            f"{len(validated_sessions)} validated sessions"
        )
    elif per_fraction_reference_gy is None:
        record_status = "CONTRADICTED"
        dose_reasons.append(
            "no plan per-fraction reference dose is available to check session doses against"
        )
    else:
        for session_key in sorted(session_doses, key=repr):
            value = session_doses[session_key]
            if not _delivered_dose_close(value, float(per_fraction_reference_gy)):
                dose_reasons.append(
                    f"session {session_key!r} calculated dose {value:.6g} Gy disagrees with "
                    f"the plan per-fraction reference dose {float(per_fraction_reference_gy):.6g} Gy"
                )
        if dose_reasons:
            record_status = "CONTRADICTED"
        else:
            record_status = "COMPLETE"
            record_dose = float(sum(session_doses.values()))

    return {
        "completeness_status": completeness_status,
        "completeness_reasons": completeness_reasons,
        "abandoned_partial_session_count": abandoned_sessions,
        "abandoned_partial_dose_gy": abandoned_dose,
        "abandoned_partial_unquantified_session_count": abandoned_unquantified,
        "zero_delivery_unvalidated_session_count": zero_delivery_sessions,
        "record_dose_status": record_status,
        "record_dose_reasons": dose_reasons,
        "record_dose_gy": record_dose,
        "session_count_with_record_dose": len(session_doses),
    }


def _record_reference_binding(
    meta: dict, target_numbers: set[str]
) -> dict[str, object]:
    """Bind RTRECORD reference numbers to plan DoseReference semantics.

    CONTRACTED_TARGET: the prescription resolver established a target reference.
    SINGLE_NON_TARGET_REFERENCE_BEAMDOSE_BOUND: the plan has exactly one
    DoseReference, it carries no TargetPrescriptionDose, and every therapeutic
    BeamDose is bound to its UID. Record values at that reference are a
    calculated reference-point dose for the delivered meterset; they are not a
    target prescription and are never promoted to one here. Its per-fraction
    BeamDose sum is returned so session values can be checked against it.
    UNBOUND: nothing ties record reference numbers to a plan reference.
    """
    references = list(meta.get("dose_references") or [])
    beam_uids = list(meta.get("beam_dose_reference_uids") or [])
    by_number = {
        str(item.get("reference_number") or ""): item
        for item in references
        if item.get("reference_number")
    }
    if target_numbers:
        bound = [by_number[number] for number in sorted(target_numbers) if number in by_number]
        return {
            "binding": "CONTRACTED_TARGET",
            "numbers": set(target_numbers),
            "reference_uids": sorted({str(item.get("reference_uid") or "") for item in bound}),
            "reference_types": sorted({str(item.get("reference_type") or "") for item in bound}),
            "descriptions": sorted({str(item.get("description") or "") for item in bound}),
            "beam_dose_sum_gy": None,
        }
    if len(references) == 1:
        only = references[0]
        uid = str(only.get("reference_uid") or "")
        number = str(only.get("reference_number") or "")
        if (
            number
            and uid
            and beam_uids
            and all(value == uid for value in beam_uids)
            and only.get("target_prescription_dose_gy") is None
        ):
            return {
                "binding": "SINGLE_NON_TARGET_REFERENCE_BEAMDOSE_BOUND",
                "numbers": {number},
                "reference_uids": [uid],
                "reference_types": [str(only.get("reference_type") or "")],
                "descriptions": [str(only.get("description") or "")],
                "beam_dose_sum_gy": meta.get("therapeutic_beam_dose_sum_gy"),
            }
    return {
        "binding": "UNBOUND",
        "numbers": set(),
        "reference_uids": [],
        "reference_types": [],
        "descriptions": [],
        "beam_dose_sum_gy": None,
    }


_RECORD_LINKED_DOSE_METHODS = frozenset(
    {"calculated_dose_reference", "cumulative_dose_reference"}
)


def _calculate_delivery_summary(
    plan_paths: Iterable[Path],
    record_paths: Iterable[Path],
    *,
    selected_plan_paths: Iterable[Path] | None = None,
    selected_dose_paths: Iterable[Path] | None = None,
    reference_audit: dict[str, object] | None = None,
    classification: str | None = None,
) -> dict[str, object]:
    """Estimate delivered dose only from adjudicated delivery evidence.

    A plan contributes a dose only when its validated sessions are complete, no
    abandoned partial delivery is left out, and neither record values nor the
    fraction-weighted prescription contradict the plan. The course scalar also
    requires a prescription cross-check for every contributing plan, one
    DoseReferenceUID identity whenever RTRECORD dose values are summed across
    plans, no sum over distinct or unbound references treated on shared or
    undated sessions, and a membership whose fraction denominator is additive.
    ``classification`` is the organizer's dose classification; memberships it
    marks as unreconciled independent delivery or as a delivered remainder
    chain never yield a course scalar here. Per-plan evidence is always kept.
    """

    all_plans = list(dict.fromkeys(Path(p) for p in plan_paths))
    selected = list(
        dict.fromkeys(
            Path(p)
            for p in (
                selected_plan_paths if selected_plan_paths is not None else all_plans
            )
        )
    )
    selected = approved_plan_paths(selected)
    records = list(dict.fromkeys(Path(p) for p in record_paths))
    all_meta = {
        Path(meta["path"]): meta for meta in (_plan_evidence(path) for path in all_plans)
    }
    plan_meta = {path: all_meta.get(path) or _plan_evidence(path) for path in selected}
    evidence = _record_delivery_evidence(records)
    selected_uids = {str(meta.get("sop_uid") or "") for meta in plan_meta.values()}
    all_plan_uids = {
        str(meta.get("sop_uid") or "")
        for meta in all_meta.values()
        if meta.get("sop_uid")
    }
    unresolved = reference_audit or _delivery_reference_audit(records, all_plan_uids)
    plan_details: list[dict[str, object]] = []
    total_delivered = 0.0
    total_planned_fx = 0
    delivered_records = 0
    delivered_fractions = 0
    estimable = True
    all_fully_delivered = True
    contributions: list[dict[str, object]] = []
    plan_hold_methods: set[str] = set()
    any_matching_records = False
    methods: set[str] = set()
    delivery_warnings: list[str] = []

    for path in selected:
        meta = plan_meta[path]
        uid = str(meta.get("sop_uid") or "")
        plan_evidence = evidence.get(
            uid,
            {"instances": set(), "sessions": set(), "dates": set(), "records": []},
        )
        records_for_plan = list(plan_evidence.get("records", []))
        record_count = len(plan_evidence.get("instances", set()))
        fraction_count = len(plan_evidence.get("sessions", set()))
        cumulative_record_dose = any(
            row.get("cumulative_dose_references") for row in records_for_plan
        )
        matching = fraction_count > 0 or cumulative_record_dose
        any_matching_records = any_matching_records or matching
        delivered_records += record_count
        delivered_fractions += fraction_count

        groups = list(meta.get("prescription_groups") or [])
        group = groups[0] if len(groups) == 1 else None
        planned_fx = int(group.get("planned_fractions") or 0) if group else 0
        source_rx_value = meta.get("source_rx_gy")
        source_rx = float(source_rx_value) if source_rx_value is not None else None
        resolved_total_value = meta.get("resolved_total_rx_gy")
        resolved_total = (
            float(resolved_total_value) if resolved_total_value is not None else None
        )
        resolved_per_fraction_value = (
            group.get("resolved_prescribed_dose_per_fraction_gy") if group else None
        )
        resolved_per_fraction = (
            float(resolved_per_fraction_value)
            if resolved_per_fraction_value is not None
            else None
        )
        resolution_status = str(
            group.get("prescription_resolution_status") if group else "UNRESOLVED_GROUP_SCOPE"
        )
        scope_resolved = bool(
            group
            and resolved_total is not None
            and resolved_per_fraction is not None
            and planned_fx > 0
            and resolution_status
            in {
                "TOTAL_CONFIRMED",
                "PER_FRACTION_CONFIRMED",
                "INDETERMINATE_SINGLE_FRACTION",
            }
        )
        if planned_fx > 0:
            total_planned_fx += planned_fx
        target_numbers = {
            str(group.get("source_dose_reference_number") or "").strip()
            for group in groups
            if str(group.get("source_dose_reference_number") or "").strip()
        }
        fallback_dose = (
            resolved_total * min(fraction_count / planned_fx, 1.0)
            if scope_resolved
            and resolved_total is not None
            and fraction_count
            and planned_fx > 0
            else None
        )
        plan_warnings: list[str] = []
        dose: float | None = None
        method = "unknown"
        binding = _record_reference_binding(meta, target_numbers)
        validated_sessions = set(plan_evidence.get("sessions", set()))
        beam_dose_sum_value = group.get("beam_dose_sum_per_fraction_gy") if group else None
        beam_dose_sum = (
            float(beam_dose_sum_value) if beam_dose_sum_value is not None else None
        )
        target_uid_bound = bool(
            group and group.get("beam_dose_target_binding") == "DOSE_REFERENCE_UID_BOUND"
        )
        adjudication = _adjudicate_plan_record_delivery(
            records_for_plan,
            validated_sessions=validated_sessions,
            expected_items=meta.get("expected_delivery_items") or [],
            expected_items_status=str(
                meta.get("expected_delivery_items_status") or "UNADJUDICATED_PLAN_METADATA"
            ),
            reference_numbers=set(binding["numbers"]),
            per_fraction_reference_gy=(
                resolved_per_fraction
                if scope_resolved
                else beam_dose_sum
                if beam_dose_sum is not None
                else binding["beam_dose_sum_gy"]
            ),
        )
        record_status = str(adjudication["record_dose_status"])
        record_reference_dose: float | None = None
        record_reference_status = record_status.lower()
        prescription_cross_check = "resolved_prescription" if scope_resolved else "unavailable_unresolved_scope"

        completeness_holds = list(adjudication["completeness_reasons"])
        abandoned_count = int(adjudication["abandoned_partial_session_count"])
        if abandoned_count:
            abandoned_dose = float(adjudication["abandoned_partial_dose_gy"])
            completeness_holds.append(
                f"{abandoned_count} unvalidated session(s) hold therapeutic delivery events "
                "without a NORMAL termination"
                + (
                    f" carrying {abandoned_dose:.6g} Gy of bound calculated dose"
                    if abandoned_dose > 0
                    else ""
                )
                + "; no delivered estimate accounts for that delivery"
            )

        if not scope_resolved:
            reason = (
                f"RTPLAN {uid} prescription scope is unresolved "
                f"({resolution_status or 'UNRESOLVED'})"
            )
            plan_warnings.append(reason)
            delivery_warnings.append(reason)

        if completeness_holds:
            estimable = False
            method = "delivery_completeness_unresolved"
            record_reference_status = "held_delivery_incomplete"
            plan_warnings.extend(f"RTPLAN {uid}: {item}" for item in completeness_holds)
            delivery_warnings.append(
                f"RTPLAN {uid}: delivery completeness is unresolved "
                f"({len(completeness_holds)} finding(s)); no delivered dose is estimated for this plan"
            )
        elif not scope_resolved:
            if (
                record_status == "COMPLETE"
                and binding["binding"] == "CONTRACTED_TARGET"
                and target_uid_bound
            ):
                # The record values are calculated doses at the plan's own target
                # reference, to which every therapeutic BeamDose is UID-bound and
                # against whose BeamDose sum every session was checked. Without a
                # resolved prescription the value stays plan evidence; the course
                # guards below keep it out of any course scalar.
                dose = float(adjudication["record_dose_gy"])
                method = "calculated_dose_reference"
                methods.add(method)
                record_reference_dose = dose
                record_reference_status = "target_bound_record_dose_without_prescription_cross_check"
                note = (
                    f"RTPLAN {uid}: delivered dose {dose:.6g} Gy taken from target-bound "
                    "RTRECORD calculated dose reference values over "
                    f"{fraction_count} complete validated sessions; prescription scope unresolved, "
                    "so no fraction-weighted cross-check was possible"
                )
                plan_warnings.append(note)
                delivery_warnings.append(note)
            elif (
                record_status == "COMPLETE"
                and binding["binding"] == "SINGLE_NON_TARGET_REFERENCE_BEAMDOSE_BOUND"
            ):
                estimable = False
                method = "record_reference_dose_non_target_hold"
                record_reference_dose = float(adjudication["record_dose_gy"])
                record_reference_status = "non_target_reference_dose_held"
                note = (
                    f"RTPLAN {uid}: the only DoseReference "
                    f"{sorted(binding['numbers'])[0]} ({'/'.join(binding['reference_types'])}, "
                    f"{'/'.join(binding['descriptions'])!r}) has no TargetPrescriptionDose; "
                    f"RTRECORD calculated dose at that reference sums to {record_reference_dose:.6g} Gy "
                    f"over {fraction_count} complete validated sessions and is retained as an observation. "
                    "A target binding decision is required before it can be a course dose."
                )
                plan_warnings.append(note)
                delivery_warnings.append(note)
            else:
                estimable = False
                method = "unresolved_prescription_scope"
                record_reference_status = f"held_{record_status.lower()}"
                plan_warnings.extend(
                    f"RTPLAN {uid}: {item}" for item in adjudication["record_dose_reasons"]
                )
                if (
                    record_status == "COMPLETE"
                    and binding["binding"] == "CONTRACTED_TARGET"
                    and not target_uid_bound
                ):
                    plan_warnings.append(
                        f"RTPLAN {uid}: therapeutic BeamDose is not bound by UID to the "
                        "target reference, so record values at that reference are not used"
                    )
        else:
            cumulative_candidates: list[tuple[tuple[object, ...], float]] = []
            if target_numbers:
                for row in records_for_plan:
                    for reference in row.get("cumulative_dose_references", []) or []:
                        reference_number = str(
                            reference.get("reference_number") or ""
                        ).strip()
                        value = _finite_nonnegative(reference.get("dose_gy"))
                        if reference_number in target_numbers and value is not None:
                            cumulative_candidates.append(
                                (
                                    (
                                        str(row.get("treatment_date") or ""),
                                        str(row.get("treatment_time") or ""),
                                        int(row.get("fraction_number") or -1),
                                        str(row.get("sop_instance_uid") or ""),
                                    ),
                                    value,
                                )
                            )
            if cumulative_candidates:
                _order, cumulative_dose = max(
                    cumulative_candidates, key=lambda item: item[0]
                )
                dose = cumulative_dose
                method = "cumulative_dose_reference"
                methods.add(method)
                if fallback_dose is not None and not _delivered_dose_close(
                    cumulative_dose, fallback_dose
                ):
                    reason = (
                        f"cumulative dose {cumulative_dose:.6g} Gy disagrees with "
                        f"fraction-weighted estimate {fallback_dose:.6g} Gy"
                    )
                    plan_warnings.append(reason)
                    delivery_warnings.append(f"RTPLAN {uid}: {reason}")
                    logger.warning(
                        "RTPLAN %s: %s; retaining stronger record-linked dose",
                        uid,
                        reason,
                    )

            record_contradicted = False
            if dose is None and records_for_plan:
                if record_status == "COMPLETE":
                    dose = float(adjudication["record_dose_gy"])
                    method = "calculated_dose_reference"
                    methods.add(method)
                    record_reference_dose = dose
                    record_reference_status = "target_bound_record_dose_with_prescription_cross_check"
                elif record_status == "CONTRADICTED":
                    record_contradicted = True
                    method = "record_dose_contradiction_hold"
                    record_reference_status = "held_contradicted"
                    plan_warnings.extend(
                        f"RTPLAN {uid}: {item}" for item in adjudication["record_dose_reasons"]
                    )
                    delivery_warnings.append(
                        f"RTPLAN {uid}: RTRECORD calculated dose contradicts the plan; "
                        "no fraction-weighted substitute is used"
                    )
                    logger.warning(
                        "RTPLAN %s: record dose contradicts the plan (%s); holding delivered dose",
                        uid,
                        "; ".join(str(item) for item in adjudication["record_dose_reasons"]),
                    )

            if dose is None and fallback_dose is not None and not record_contradicted:
                dose = float(fallback_dose)
                method = "record_fraction_weighted_prescription"
                methods.add(method)
            elif dose is None:
                estimable = False

        if dose is None and method in {
            "delivery_completeness_unresolved",
            "record_dose_contradiction_hold",
        }:
            plan_hold_methods.add(method)

        fully = planned_fx > 0 and fraction_count >= planned_fx
        all_fully_delivered = all_fully_delivered and fully
        if matching and dose is not None:
            total_delivered += dose
        elif matching:
            estimable = False
        elif selected:
            estimable = False

        if (
            dose is not None
            and resolved_total is not None
            and dose > resolved_total + max(0.1, 0.05 * resolved_total)
        ):
            warning = (
                f"RTPLAN {uid} delivered dose {dose:.6g} Gy exceeds resolved "
                f"prescribed total {resolved_total:.6g} Gy"
            )
            plan_warnings.append(warning)
            delivery_warnings.append(warning)
            logger.warning("Dose delivery warning: %s", warning)

        if not matching:
            plan_status = "no_records"
        elif dose is None:
            plan_status = "delivery_unresolved"
        elif fully:
            plan_status = "fully_delivered"
        else:
            plan_status = "partially_delivered"
        flattened_resolution = {
            field: group.get(field) if group else None
            for field in PRESCRIPTION_GROUP_FIELDS
        }
        plan_details.append(
            {
                "plan_path": str(path),
                "plan_sop_uid": uid,
                "prescribed_dose_gy": source_rx,
                "resolved_prescribed_dose_total_gy": resolved_total,
                "planned_fraction_count": planned_fx or None,
                "target_dose_reference_numbers": sorted(target_numbers),
                "prescription_groups": groups,
                **flattened_resolution,
                "delivered_record_count": record_count,
                "delivered_fraction_count": fraction_count,
                "delivered_dose_gy": dose,
                "fraction_weighted_dose_gy": fallback_dose,
                "method": method,
                "status": plan_status,
                "warning_messages": plan_warnings,
                "record_paths": [str(row["path"]) for row in records_for_plan],
                "record_reference_binding": binding["binding"],
                "record_reference_numbers": sorted(binding["numbers"]),
                "record_reference_uids": list(binding["reference_uids"]),
                "record_reference_types": list(binding["reference_types"]),
                "record_reference_descriptions": list(binding["descriptions"]),
                "record_reference_dose_gy": record_reference_dose,
                "record_reference_dose_status": record_reference_status,
                "record_dose_adjudication_status": record_status,
                "record_dose_adjudication_reasons": list(adjudication["record_dose_reasons"]),
                "prescription_scope_cross_check": prescription_cross_check,
                "delivery_completeness_status": adjudication["completeness_status"],
                "delivery_completeness_reasons": list(adjudication["completeness_reasons"]),
                "expected_delivery_items": [
                    f"{kind}:{number}" for kind, number in (meta.get("expected_delivery_items") or [])
                ],
                "expected_delivery_items_status": meta.get("expected_delivery_items_status"),
                "abandoned_partial_session_count": abandoned_count,
                "abandoned_partial_session_dose_gy": float(adjudication["abandoned_partial_dose_gy"]),
                "abandoned_partial_unquantified_session_count": int(
                    adjudication["abandoned_partial_unquantified_session_count"]
                ),
                "zero_delivery_unvalidated_session_count": int(
                    adjudication["zero_delivery_unvalidated_session_count"]
                ),
            }
        )
        if dose is not None and matching:
            contributions.append(
                {
                    "plan_sop_uid": uid,
                    "method": method,
                    "reference_uids": frozenset(
                        str(value) for value in binding["reference_uids"] if str(value)
                    ),
                    "treatment_dates": frozenset(
                        str(value) for value in plan_evidence.get("dates", set()) if str(value).strip()
                    ),
                    "prescription_cross_checked": bool(scope_resolved),
                }
            )

    if not selected:
        all_fully_delivered = False
        estimable = False

    course_holds: list[dict[str, str]] = []
    unchecked = sorted(
        str(item["plan_sop_uid"])
        for item in contributions
        if not item["prescription_cross_checked"]
    )
    if unchecked:
        course_holds.append(
            {
                "reason_code": "COURSE_DOSE_PRESCRIPTION_CROSS_CHECK_UNAVAILABLE",
                "reason": (
                    f"RTPLAN {', '.join(unchecked)} contributes RTRECORD dose without a "
                    "resolved prescription scope, so the course total has no prescription cross-check"
                ),
            }
        )
    reference_identity = "SINGLE_CONTRIBUTING_PLAN"
    if len(contributions) > 1:
        identities = {item["reference_uids"] for item in contributions}
        if len(identities) == 1 and frozenset() not in identities:
            reference_identity = "IDENTICAL_DOSE_REFERENCE_UIDS"
        else:
            reference_identity = "DISTINCT_OR_UNBOUND_DOSE_REFERENCE_UIDS"
            record_linked = sorted(
                str(item["plan_sop_uid"])
                for item in contributions
                if item["method"] in _RECORD_LINKED_DOSE_METHODS
            )
            if record_linked:
                course_holds.append(
                    {
                        "reason_code": "COURSE_DOSE_REFERENCE_UID_MISMATCH",
                        "reason": (
                            "RTRECORD calculated dose from RTPLAN "
                            f"{', '.join(record_linked)} would be summed with plans whose bound "
                            "DoseReferenceUIDs differ or are absent; doses at different "
                            "reference points do not add"
                        ),
                    }
                )
            shared_sessions = any(
                not left["treatment_dates"]
                or not right["treatment_dates"]
                or bool(left["treatment_dates"] & right["treatment_dates"])
                for left, right in combinations(contributions, 2)
                if left["reference_uids"] != right["reference_uids"]
                or not left["reference_uids"]
                or not right["reference_uids"]
            )
            if classification == DECLARED_CONCURRENT_COMPONENTS:
                pass  # the declaration hold below states the withheld course dose once
            elif shared_sessions:
                course_holds.append(
                    {
                        "reason_code": "COURSE_DOSE_CONCURRENT_DISTINCT_REFERENCES",
                        "reason": (
                            "plans with distinct or absent DoseReferenceUIDs were treated on "
                            "shared or undated session dates; their doses may belong to "
                            "concurrent targets and are not summed"
                        ),
                    }
                )
            elif not record_linked:
                note = (
                    "course delivered dose sums fraction-weighted prescriptions of plans with "
                    "distinct DoseReferenceUIDs treated on separate dates; it is a nominal "
                    "sequential total, not a dose at one reference point"
                )
                delivery_warnings.append(note)
    if classification == DECLARED_CONCURRENT_COMPONENTS:
        reference_identity = "DISTINCT_OR_UNBOUND_DOSE_REFERENCE_UIDS"
        course_holds.append(
            {
                "reason_code": "COURSE_DOSE_CONCURRENT_DISTINCT_REFERENCES",
                "reason": (
                    "declared concurrent components authorize a physical grid sum only; "
                    "doses at distinct reference points and component fractions do not add"
                ),
            }
        )
    elif classification == INDEPENDENT_DELIVERY_UNRECONCILED:
        course_holds.append(
            {
                "reason_code": "COURSE_INDEPENDENT_DELIVERY_UNRECONCILED",
                "reason": (
                    "independently delivered plans share membership without reconciled "
                    "course semantics; possibly concurrent target doses are never summed"
                    if record_paths else
                    "equal-signature plans retained as membership without revision evidence; "
                    "possibly concurrent target doses are never summed"
                ),
            }
        )
    elif classification == DELIVERED_REMAINDER_CHAIN and len(selected) > 1:
        course_holds.append(
            {
                "reason_code": "COURSE_REPLACEMENT_DENOMINATOR_UNADJUDICATED",
                "reason": (
                    "the membership is a delivered remainder or replacement chain whose "
                    "per-plan planned fractions are not additive, so course completion and "
                    "its fraction denominator are unadjudicated"
                ),
            }
        )
    plans_estimable = estimable
    for hold in course_holds:
        message = f"course delivered dose withheld ({hold['reason_code']}): {hold['reason']}"
        delivery_warnings.append(message)
        logger.warning("Dose delivery hold: %s", message)
    if course_holds:
        estimable = False

    if not records:
        status = "no_records_at_all"
    elif not any_matching_records:
        status = "delivered_but_records_absent"
    elif not estimable:
        status = "delivery_unresolved"
    elif all_fully_delivered:
        status = "fully_delivered"
    else:
        status = "partially_delivered"
    dose_value = float(total_delivered) if any_matching_records and estimable else None
    if status == "delivery_unresolved":
        if "delivery_completeness_unresolved" in plan_hold_methods:
            method = "delivery_completeness_unresolved"
        elif "record_dose_contradiction_hold" in plan_hold_methods:
            method = "record_dose_contradiction_hold"
        elif plans_estimable and course_holds:
            method = "course_dose_adjudication_hold"
        else:
            method = "unresolved_prescription_scope"
    elif not methods and any_matching_records:
        method = "unknown"
    elif len(methods) == 1:
        method = next(iter(methods))
    elif methods:
        method = "mixed_rtrecord_and_fraction_weighted"
    else:
        method = None
    method_set = sorted(str(value) for value in methods if str(value).strip())
    if method_set and set(method_set).issubset(
        {"cumulative_dose_reference", "calculated_dose_reference"}
    ):
        dose_provenance = "RTRECORD_dose_reference"
    elif method_set:
        dose_provenance = "RTRECORD_fraction_weighted_planned_prescription"
    else:
        dose_provenance = "no_record_linked_dose_value"
    return {
        "delivered_dose_gy": dose_value,
        "delivery_status": status,
        "delivery_method": method,
        "delivered_dose_provenance": dose_provenance,
        "delivered_dose_value_methods": method_set,
        "physical_delivered_dose_grid_available": False,
        "delivered_record_count": delivered_records,
        "delivered_fraction_count": delivered_fractions,
        "planned_fraction_count": total_planned_fx or None,
        "delivery_plan_details": plan_details,
        "delivery_warnings": delivery_warnings,
        "delivery_course_holds": course_holds,
        "course_dose_reference_identity": reference_identity,
        "unresolved_record_plan_uids": unresolved["unresolved_plan_uids"],
        "unresolved_record_count": unresolved["unresolved_record_count"],
        "unresolved_reference_count": unresolved["unresolved_reference_count"],
        "selected_plan_uids": sorted(uid for uid in selected_uids if uid),
        "selected_dose_paths": [str(p) for p in (selected_dose_paths or [])],
    }


def _per_plan_delivery_contract(
    plan_paths: Iterable[Path],
    record_paths: Iterable[Path],
    selected_plan_paths: Iterable[Path],
    copied_plan_paths: dict[Path, Path],
    copied_record_paths: dict[Path, Path],
) -> list[dict[str, object]]:
    """Serialize RTRECORD evidence for every candidate plan in one course.

    Selected membership and zero-record plans remain visible together. This is
    intentionally separate from the course delivered-dose calculation, which
    operates only on selected plans.
    """
    plans = list(dict.fromkeys(Path(path) for path in plan_paths))
    selected = set(Path(path) for path in selected_plan_paths)
    evidence = _record_delivery_evidence(record_paths)
    details: list[dict[str, object]] = []
    for path in plans:
        meta = _plan_evidence(path)
        uid = str(meta.get("sop_uid") or "")
        plan_evidence = evidence.get(
            uid,
            {"instances": set(), "sessions": set(), "dates": set(), "records": []},
        )
        records = list(plan_evidence.get("records", []))
        record_count = len(plan_evidence.get("instances", set()))
        fraction_count = len(plan_evidence.get("sessions", set()))
        copied = copied_plan_paths.get(path)
        groups = list(meta.get("prescription_groups") or [])
        group = groups[0] if len(groups) == 1 else None
        planned_fractions = int(group.get("planned_fractions") or 0) if group else 0
        resolved_total = meta.get("resolved_total_rx_gy")
        flattened_resolution = {
            field: group.get(field) if group else None
            for field in PRESCRIPTION_GROUP_FIELDS
        }
        details.append(
            {
                "plan_path": str(copied or ""),
                "plan_sop_uid": uid,
                "prescribed_dose_gy": meta.get("source_rx_gy"),
                "resolved_prescribed_dose_total_gy": resolved_total,
                "planned_fraction_count": planned_fractions or None,
                "prescription_groups": groups,
                **flattened_resolution,
                "delivered_record_count": int(record_count),
                "delivered_fraction_count": int(fraction_count),
                "treatment_dates": sorted(str(value) for value in plan_evidence.get("dates", set())),
                "record_paths": [
                    str(copied_record_paths.get(Path(str(row.get("path") or "")), ""))
                    for row in records
                ],
                "zero_delivery_records": record_count == 0,
                "selected_for_dose_grid": path in selected,
                "status": (
                    "no_records"
                    if record_count == 0
                    else (
                        "delivery_unresolved"
                        if resolved_total is None
                        else (
                            "fully_delivered"
                            if planned_fractions > 0
                            and fraction_count >= planned_fractions
                            else "partially_delivered"
                        )
                    )
                ),
            }
        )
    return details


def _dose_plausibility(
    prescribed_dose_gy: float | None,
    delivered_dose_gy: float | None,
    threshold_gy: float,
) -> dict[str, object]:
    """Return a binding course dose-QC verdict at the configured threshold."""
    prescribed_warning = bool(
        prescribed_dose_gy is not None and prescribed_dose_gy > threshold_gy
    )
    delivered_warning = bool(
        delivered_dose_gy is not None and delivered_dose_gy > threshold_gy
    )
    reasons: list[str] = []
    if prescribed_warning and prescribed_dose_gy is not None:
        reasons.append(
            f"prescribed dose {prescribed_dose_gy:.6g} Gy exceeds configured maximum {float(threshold_gy):.6g} Gy"
        )
    if delivered_warning and delivered_dose_gy is not None:
        reasons.append(
            f"delivered dose {delivered_dose_gy:.6g} Gy exceeds configured maximum {float(threshold_gy):.6g} Gy"
        )
    passed = not (prescribed_warning or delivered_warning)
    return {
        "dose_plausibility_threshold_gy": float(threshold_gy),
        "prescribed_dose_plausibility_warning": prescribed_warning,
        "delivered_dose_plausibility_warning": delivered_warning,
        "dose_plausibility_warning": prescribed_warning or delivered_warning,
        "dose_qc_status": "pass" if passed else "fail",
        "dose_qc_pass": passed,
        "dose_qc_reasons": reasons,
    }


def _plan_evidence(path: Path) -> dict:
    """Read plan identity, prescription, fractions, and deterministic chronology."""
    meta = _extract_plan_metadata(path)
    try:
        ds = read_dicom_header(str(path), stop_before_pixels=True, force=True)
    except Exception:
        meta["fractions_planned"] = 0
        return meta
    fractions = 0
    for group in getattr(ds, "FractionGroupSequence", []) or []:
        value = getattr(group, "NumberOfFractionsPlanned", None)
        try:
            fractions += int(value or 0)
        except (TypeError, ValueError):
            continue
    meta["fractions_planned"] = fractions
    groups = list(meta.get("prescription_groups") or [])
    meta["target_dose_reference_numbers"] = sorted(
        {
            str(group.get("source_dose_reference_number") or "").strip()
            for group in groups
            if str(group.get("source_dose_reference_number") or "").strip()
        }
    )
    return meta


def _prescriptions_match(left: dict, right: dict) -> bool:
    """Group equal prescriptions; revision identity requires separate proof."""
    left_rx = float(left.get("total_rx_gy") or 0.0)
    right_rx = float(right.get("total_rx_gy") or 0.0)
    left_fx = int(left.get("fractions_planned") or 0)
    right_fx = int(right.get("fractions_planned") or 0)
    if left_rx <= 0 or right_rx <= 0 or left_fx <= 0 or right_fx <= 0:
        return False
    tolerance = max(0.25, 0.005 * max(left_rx, right_rx))
    return left_fx == right_fx and abs(left_rx - right_rx) <= tolerance


def _same_fraction_dose(left: dict, right: dict) -> bool:
    left_fx = int(left.get("fractions_planned") or 0)
    right_fx = int(right.get("fractions_planned") or 0)
    if left_fx <= 0 or right_fx <= 0:
        return False
    def beam_dpf(item: dict) -> float:
        value = item.get("beam_dose_sum_per_fraction_gy")
        if value is None:
            groups = item.get("prescription_groups") or []
            if len(groups) == 1:
                value = groups[0].get("beam_dose_sum_per_fraction_gy")
        return float(value or 0.0)

    left_dpf = beam_dpf(left)
    right_dpf = beam_dpf(right)
    if left_dpf <= 0:
        left_dpf = float(left.get("total_rx_gy") or 0.0) / left_fx
    if right_dpf <= 0:
        right_dpf = float(right.get("total_rx_gy") or 0.0) / right_fx
    return left_dpf > 0 and abs(left_dpf - right_dpf) <= max(0.05, 0.02 * max(left_dpf, right_dpf))


def _delivered_remainder_chain(
    plans: List[dict], delivery: Dict[str, dict]
) -> tuple[dict, List[dict], List[dict], int] | None:
    """Find a likely delivered remainder or adaptation chain.

    Full planned RTDOSE objects from these plans are not directly additive.
    Treatment dates and RTRECORD fraction sessions identify the delivered part
    of each source grid. The classifier retains all contributing plans so the
    course grid can be resampled and weighted by delivered divided by planned
    fractions. The ``< 0.60`` ratio only separates observed early replacement
    chains from independent overlapping phases and is evaluated over the anchor
    and its same-fraction-dose replacement candidates when independent phases
    are present. Beam-dose equality partitions replacement plans from
    independent phases but never collapses delivered plan membership.
    """

    def evidence(plan: dict) -> tuple[set[str], int, int]:
        row = delivery.get(str(plan.get("sop_uid") or ""), {})
        dates = set(row.get("dates", set()))
        delivered = len(row.get("sessions", set()))
        planned = int(plan.get("fractions_planned") or 0)
        return dates, delivered, planned

    supported = [plan for plan in plans if evidence(plan)[1] > 0]
    if len(supported) < 2:
        return None
    planned_total = sum(evidence(plan)[2] for plan in supported)
    delivered_total = sum(evidence(plan)[1] for plan in supported)
    if planned_total <= 0 or delivered_total <= 0:
        return None
    anchor = max(
        supported,
        key=lambda plan: (
            evidence(plan)[2],
            min(evidence(plan)[0]) if evidence(plan)[0] else "",
            str(plan.get("sop_uid") or ""),
        ),
    )
    anchor_dates, anchor_delivered, anchor_planned = evidence(anchor)
    if anchor_planned <= 0 or anchor_delivered >= anchor_planned:
        return None
    later = [plan for plan in supported if plan is not anchor]
    if not later:
        return None
    if delivered_total / planned_total < 0.60:
        replacement_plans: List[dict] = []
        independent_phases: List[dict] = []
        represented_fractions = anchor_delivered
        # Preserve the release partition for chains already below the threshold.
        for plan in sorted(later, key=lambda item: str(item.get("sop_uid") or "")):
            planned = evidence(plan)[2]
            if (
                _same_fraction_dose(plan, anchor)
                and represented_fractions + planned <= anchor_planned
            ):
                replacement_plans.append(plan)
                represented_fractions += planned
            else:
                independent_phases.append(plan)
        if replacement_plans:
            return anchor, later, [anchor] + independent_phases, represented_fractions
        if represented_fractions + sum(
            evidence(plan)[2] for plan in independent_phases
        ) <= anchor_planned:
            return anchor, later, [], represented_fractions
        return None
    if any(
        other is not plan
        and dates
        and other_dates
        and (
            dates < other_dates
            or (min(dates) < max(other_dates) and min(other_dates) < max(dates))
        )
        for plan in supported
        for dates in (evidence(plan)[0],)
        for other in supported
        for other_dates in (evidence(other)[0],)
    ):
        return None
    replacement_plans = []
    independent_phases = []
    represented_fractions = anchor_delivered
    for plan in sorted(
        later,
        key=lambda item: (
            min(evidence(item)[0]) if evidence(item)[0] else "",
            -evidence(item)[2],
            str(item.get("sop_uid") or ""),
        ),
    ):
        plan_dates, _, planned = evidence(plan)
        if (
            _same_fraction_dose(plan, anchor)
            and represented_fractions + planned <= anchor_planned
            and not (anchor_dates and plan_dates and min(plan_dates) < max(anchor_dates))
        ):
            replacement_plans.append(plan)
            represented_fractions += planned
        else:
            independent_phases.append(plan)
    if not replacement_plans or not independent_phases:
        return None
    chain_plans = [anchor] + replacement_plans
    chain_planned = sum(evidence(plan)[2] for plan in chain_plans)
    chain_delivered = sum(evidence(plan)[1] for plan in chain_plans)
    if chain_planned <= 0 or chain_delivered <= 0 or chain_delivered / chain_planned >= 0.60:
        return None
    return anchor, later, [anchor] + independent_phases, represented_fractions


def _replacement_partition(plans: List[dict]) -> tuple[int, tuple[int, ...]] | None:
    """Find one course-total plan that equals a set of partial replacement plans."""
    if len(plans) < 3:
        return None
    for total_index, total in enumerate(plans):
        total_rx = float(total.get("total_rx_gy") or 0.0)
        total_fx = int(total.get("fractions_planned") or 0)
        if total_rx <= 0:
            continue
        other_indices = [index for index in range(len(plans)) if index != total_index]
        for size in range(2, min(4, len(other_indices)) + 1):
            for parts in combinations(other_indices, size):
                part_rx = sum(float(plans[index].get("total_rx_gy") or 0.0) for index in parts)
                part_fx = sum(int(plans[index].get("fractions_planned") or 0) for index in parts)
                tolerance = max(0.25, 0.005 * total_rx)
                fractions_match = total_fx <= 0 or part_fx <= 0 or part_fx == total_fx
                if abs(part_rx - total_rx) <= tolerance and fractions_match:
                    return total_index, parts
    return None


INDEPENDENT_DELIVERY_UNRECONCILED = "independent_delivered_plans_unreconciled"
INDEPENDENT_DELIVERY_UNRESOLVED_SCOPE = "UNRESOLVED_INDEPENDENT_DELIVERY"
DELIVERED_REMAINDER_CHAIN = "delivered_remainder_plan_doses_accumulated"
DECLARED_CONCURRENT_COMPONENTS = "declared_concurrent_components"


def _course_fraction_totals(
    classification: str | None,
    delivered_fraction_count: int | None,
    planned_fraction_count: int | None,
) -> dict[str, object]:
    """Decide whether course fraction totals may be published.

    Summing sessions over selected membership is only a course total when the
    membership is one course. Independently delivered plans retained under
    ``independent_delivered_plans_unreconciled`` may be concurrent targets, a
    replacement chain or phases; adding their fractions would state a patient
    fraction total that no evidence supports, and a union of treatment dates is
    not an authoritative fraction count either. A delivered remainder chain
    holds an interrupted plan and the plans that finished it, so their planned
    fractions overlap and their sum is no course denominator. Per-plan counts
    stay exact.
    """
    if str(classification or "") == DELIVERED_REMAINDER_CHAIN:
        return {
            "delivered_fraction_count": None,
            "planned_fraction_count": None,
            "basis": COURSE_FRACTION_TOTALS_REPLACEMENT_WITHHELD_BASIS,
            "reason": (
                "Course fraction totals are withheld: the membership is a delivered "
                "remainder or replacement chain, whose per-plan planned fractions "
                "overlap, and no adjudicated course fraction denominator exists; see "
                "delivery_plan_details for exact per-plan counts"
            ),
        }
    if str(classification or "") == DECLARED_CONCURRENT_COMPONENTS:
        return {
            "delivered_fraction_count": None,
            "planned_fraction_count": None,
            "basis": COURSE_FRACTION_TOTALS_WITHHELD_BASIS,
            "reason": (
                "Course fraction totals are withheld: declared concurrent component "
                "fractions are not additive; see delivery_plan_details for per-plan counts"
            ),
        }
    if str(classification or "") == INDEPENDENT_DELIVERY_UNRECONCILED:
        return {
            "delivered_fraction_count": None,
            "planned_fraction_count": None,
            "basis": COURSE_FRACTION_TOTALS_WITHHELD_BASIS,
            "reason": (
                "Course fraction totals are withheld: independently delivered "
                "plans share membership without reconciled course semantics, so "
                "their per-plan fraction counts are not additive and no "
                "authoritative course fraction count exists; see "
                "delivery_plan_details for exact per-plan counts"
            ),
        }
    return {
        "delivered_fraction_count": delivered_fraction_count,
        "planned_fraction_count": planned_fraction_count,
        "basis": COURSE_FRACTION_TOTALS_SUMMED_BASIS,
        "reason": None,
    }


def _strict_plan_equivalence(candidate: dict, representative: dict) -> tuple[bool, str]:
    """Source-bound proof that ``candidate`` is physically the ``representative``.

    Record coverage alone never proves two plans equivalent: one RTRECORD may
    name two plans whose targets differ. Discarding an alternate-UID plan in
    favour of a representative therefore requires the strict beam-variant
    proof from ``plan_disposition.compare_plan_variant`` (complete TARGET dose
    references with equal UIDs and prescriptions, equal fraction groups, a
    named machine, positive meterset and beam dose per beam and byte-equal
    control-point trajectories including isocentres) plus an identical frame
    of reference and identical referenced structure sets. A same-UID entry
    counts only when its bytes are identical. Prescription, fraction count,
    date, frame of reference, structure set or shared records alone are not
    accepted, and unreadable or incomplete sources are not proof.
    """
    candidate_path = Path(candidate.get("path"))
    representative_path = Path(representative.get("path"))
    candidate_uid = str(candidate.get("sop_uid") or "")
    representative_uid = str(representative.get("sop_uid") or "")
    try:
        if candidate_uid and candidate_uid == representative_uid:
            same_bytes = (
                hashlib.sha256(candidate_path.read_bytes()).hexdigest()
                == hashlib.sha256(representative_path.read_bytes()).hexdigest()
            )
            if same_bytes:
                return True, "byte-identical duplicate of one SOPInstanceUID"
            return False, "same SOPInstanceUID with different source bytes"
        candidate_ds = read_dicom_header(str(candidate_path), stop_before_pixels=True, force=True)
        representative_ds = read_dicom_header(
            str(representative_path), stop_before_pixels=True, force=True
        )
    except Exception as exc:
        return False, f"plan source unreadable ({type(exc).__name__})"

    def frame(ds) -> str:
        return str(getattr(ds, "FrameOfReferenceUID", "") or "").strip()

    def structure_sets(ds) -> set[str]:
        return {
            str(getattr(ref, "ReferencedSOPInstanceUID", "") or "").strip()
            for ref in getattr(ds, "ReferencedStructureSetSequence", []) or []
        } - {""}

    if not frame(candidate_ds) or frame(candidate_ds) != frame(representative_ds):
        return False, "frame of reference missing or different"
    if not structure_sets(candidate_ds) or structure_sets(candidate_ds) != structure_sets(
        representative_ds
    ):
        return False, "referenced structure set missing or different"
    try:
        comparison = compare_plan_variant(candidate_ds, representative_ds)
    except Exception as exc:
        return False, f"strict comparison failed ({type(exc).__name__})"
    if comparison is None:
        return False, (
            "target dose references, fraction groups, machine, meterset, beam dose "
            "or control points are incomplete or different"
        )
    if not comparison.get("strict_beam_equivalence"):
        return False, "beam geometry or control points differ"
    return True, "strict identical-beam variant with identical target references"



def _revision_geometry_and_day(plan: dict) -> tuple[set[tuple[float, ...]], str]:
    """Read complete first-control-point isocentres and the revision calendar day.

    Only RTPlanDate, or ReviewDate when RTPlanDate is absent, can establish
    chronology. Creation timestamps and times of day are not revision proof.
    """
    try:
        ds = read_dicom_header(str(plan["path"]), stop_before_pixels=True)
        raw_day = str(getattr(ds, "RTPlanDate", "") or getattr(ds, "ReviewDate", ""))
        try:
            day = datetime.datetime.strptime(raw_day, "%Y%m%d").date().isoformat()
        except ValueError:
            day = ""
        beams = [beam for beam in getattr(ds, "BeamSequence", []) or []
                 if str(getattr(beam, "TreatmentDeliveryType", "")).upper() != "SETUP"]
        positions = set()
        for beam in beams:
            points = getattr(beam, "ControlPointSequence", []) or []
            values = [float(value) for value in points[0].IsocenterPosition]
            if len(values) != 3 or not all(np.isfinite(values)):
                return set(), day
            positions.add(tuple(values))
        return positions, day
    except Exception:
        return set(), ""


def _positive_revision_evidence(candidate: dict, representative: dict) -> bool:
    """Require source-bound strict proof or complete equal TARGET identities.

    Shared TARGET identities with distinct first-control-point isocentres
    require a strictly later representative calendar day. Agreeing isocentres
    need no chronological separation. Missing geometry cannot prove agreement.
    """
    if _strict_plan_equivalence(candidate, representative)[0]:
        return True

    def targets(plan: dict) -> set[str]:
        references = [item for item in plan.get("dose_references", [])
                      if str(item.get("reference_type") or "").upper() == "TARGET"]
        uids = {str(item.get("reference_uid") or "").strip() for item in references}
        return uids if references and "" not in uids else set()

    candidate_targets, representative_targets = targets(candidate), targets(representative)
    if not candidate_targets or candidate_targets != representative_targets:
        return False
    candidate_positions, candidate_day = _revision_geometry_and_day(candidate)
    representative_positions, representative_day = _revision_geometry_and_day(representative)
    if not candidate_positions or not representative_positions:
        return False
    return candidate_positions == representative_positions or bool(
        candidate_day and representative_day and representative_day > candidate_day
    )


def _independent_delivery_clusters(
    plans: List[dict], delivery: Dict[str, dict], notes: Optional[List[str]] = None
) -> List[List[dict]]:
    """Cluster plans with validated RTRECORD sessions by nested record evidence.

    A record that references two plans does not by itself prove that the plans
    are clinically equivalent. Revision de-duplication may collapse plans only
    when it discards no delivery evidence and no distinct plan: plan B joins
    plan A's cluster only when every record instance naming B also names A
    (B's instances are a subset of A's), or the reverse, and the plan whose
    instances cover the whole cluster represents it. Every other member is
    then kept in the cluster only with source-bound strict physical proof
    against that representative (``_strict_plan_equivalence``); a member with
    missing, incomplete or failed proof becomes its own cluster so it stays
    membership under the unreconciled hold. Plans that share some records but
    each also carry exclusive instances are not proven equivalent and are
    returned as separate clusters, as are disjoint instance sets. The result
    does not depend on plan or record order. Plans without validated sessions
    are not clustered. ``notes`` receives one line per plan withheld from a
    collapse.
    """

    def evidence(plan: dict) -> dict:
        return delivery.get(str(plan.get("sop_uid") or ""), {})

    def rank(index: int) -> tuple:
        plan = delivered[index]
        return (
            len(instances_of[index]),
            str(plan.get("plan_date") or ""),
            str(plan.get("plan_time") or ""),
            str(plan.get("sop_uid") or ""),
        )

    delivered = [plan for plan in plans if evidence(plan).get("sessions", set())]
    instances_of = {
        index: set(evidence(plan).get("instances", set()))
        for index, plan in enumerate(delivered)
    }
    parent = list(range(len(delivered)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(delivered)):
        for right in range(left + 1, len(delivered)):
            left_set, right_set = instances_of[left], instances_of[right]
            if left_set <= right_set or right_set <= left_set:
                parent[find(left)] = find(right)

    grouped: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(delivered)):
        grouped[find(index)].append(index)

    clusters: List[List[dict]] = []
    for member_indices in grouped.values():
        union = set().union(*(instances_of[index] for index in member_indices))
        covering = [index for index in member_indices if instances_of[index] == union]
        if not covering:
            clusters.extend([delivered[index]] for index in member_indices)
            continue
        representative_index = max(covering, key=rank)
        proven = [representative_index]
        for index in member_indices:
            if index == representative_index:
                continue
            equivalent, reason = _strict_plan_equivalence(
                delivered[index], delivered[representative_index]
            )
            if equivalent:
                proven.append(index)
            else:
                clusters.append([delivered[index]])
                if notes is not None:
                    notes.append(
                        f"plan {delivered[index].get('sop_uid')} shares delivery records "
                        f"with plan {delivered[representative_index].get('sop_uid')} but "
                        f"is not proven physically equivalent ({reason})"
                    )
        clusters.append([delivered[index] for index in sorted(proven)])
    return clusters


def _classify_doses(
    plan_paths: List[Path],
    dose_paths: List[Path],
    max_total_dose_gy: float = DEFAULT_MAX_TOTAL_DOSE_GY,
    treatment_record_paths: Optional[Iterable[Path]] = None,
    *,
    structure_set_paths: Optional[Iterable[Path]] = None,
    course_dose_paths: Optional[Iterable[Path]] = None,
    course_plan_paths: Optional[Iterable[Path]] = None,
) -> DoseClassification:
    """Apply approval eligibility before any revision, prescription or dose ranking.

    ``course_dose_paths`` (declarations only) lists every dose file of the course before eligibility filtering, for the
    coverage check of a concurrent-components declaration; it defaults to ``dose_paths``.
    """
    plan_paths = list(dict.fromkeys(Path(p) for p in plan_paths))
    treatment_record_paths = list(treatment_record_paths or [])
    dose_paths = list(dict.fromkeys(Path(p) for p in dose_paths))
    audit = approval_audit(plan_paths)
    eligible_plans = approved_plan_paths(plan_paths)
    eligible_doses = eligible_dose_paths(eligible_plans, dose_paths)
    if plan_paths and not eligible_plans:
        declaration_warnings: List[str] = []
        _declared_concurrent_doses(
            plan_paths, dose_paths, structure_set_paths, declaration_warnings,
            course_dose_paths, treatment_record_paths, course_plan_paths or plan_paths,
        )
        return DoseClassification(
            classification=audit["disposition"], selected_plans=[], selected_doses=[],
            excluded_doses=dose_paths, should_sum=False,
            warnings=["No approved RTPLAN. Archived plans are context, not treatment authority."] + declaration_warnings,
            reason=audit["disposition"],
        )
    result = _classify_approved_doses(
        eligible_plans, eligible_doses, max_total_dose_gy, treatment_record_paths,
        **({"structure_set_paths": structure_set_paths, "course_plan_paths": course_plan_paths or plan_paths,
            "course_dose_paths": list(dict.fromkeys(list(dose_paths) + [Path(p) for p in (course_dose_paths or [])]))}
           if os.environ.get("RTPIPELINE_CONCURRENT_COMPONENTS", "").strip() else {}),
    )
    excluded = [p for p in dose_paths if p not in eligible_doses]
    if dose_paths and not eligible_doses and len(eligible_plans) == len(plan_paths):
        result.classification = "unresolved_reference_excluded"
        result.selected_plans = []
    if excluded or len(eligible_plans) != len(plan_paths):
        result.excluded_doses = list(dict.fromkeys(result.excluded_doses + excluded))
        result.warnings.append("Only APPROVED RTPLAN sources and their exact linked dose grids are eligible.")
    return result


def _concurrent_components_binding(paths):
    """Bind a declaration only to courses whose plan membership it names."""
    value = os.environ.get("RTPIPELINE_CONCURRENT_COMPONENTS", "").strip()
    if not value:
        return None
    path = Path(value)
    try:
        raw = path.read_bytes()
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not isinstance(payload.get("declarations"), list):
            raise ValueError("invalid declaration file")
        course_uids = {_sop_instance_uid(Path(source)) for source in paths}
        for entry in payload["declarations"]:
            named = entry.get("plan_sop_instance_uids") if isinstance(entry, dict) else None
            if isinstance(named, str):
                named = [named]
            if isinstance(named, list) and course_uids.intersection(
                    uid.strip() for uid in named if isinstance(uid, str)):
                return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
        return None
    except (OSError, ValueError, TypeError):
        # An unreadable declaration still changes the recorded warning. It
        # cannot certify either a declared course or an unchanged publication.
        return {"path": str(path.resolve()), "unreadable": True}


def _declared_concurrent_doses(
    plan_paths: List[Path],
    dose_paths: List[Path],
    structure_set_paths: Optional[Iterable[Path]],
    warnings: List[str],
    course_dose_paths: Optional[Iterable[Path]] = None,
    treatment_record_paths: Optional[Iterable[Path]] = None,
    course_plan_paths: Optional[Iterable[Path]] = None,
) -> DoseClassification | None:
    """Apply one explicit course declaration, or leave legacy selection intact.

    Structure paths come from the course's linked sets, never a directory scan.
    An entry is matched to the course by plan UID before it is validated, so an
    entry naming no plan of this course, valid or not, has no effect here.
    Multiple declarations touching one course are ambiguous and are rejected.
    ``course_dose_paths`` lists every dose file of the course (eligible or not);
    coverage is judged on all of them.
    """
    declaration_path = os.environ.get("RTPIPELINE_CONCURRENT_COMPONENTS", "").strip()
    if not declaration_path:
        return None
    try:
        raw = Path(declaration_path).read_bytes()
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("declarations"), list):
            raise ValueError("expected an object containing a declarations list")
        declarations = payload["declarations"]

        plans: Dict[str, Path] = {}
        unreadable_plans = 0
        for path in plan_paths:
            try:
                plans[str(read_dicom_header(path, stop_before_pixels=True).SOPInstanceUID)] = path
            except Exception:  # an unreadable plan outside any declaration leaves the course as it was
                unreadable_plans += 1

        def named_uids(item: object) -> set:
            uids = item.get("plan_sop_instance_uids") if isinstance(item, dict) else None
            if isinstance(uids, str):
                uids = [uids]
            if not isinstance(uids, list):
                return set()
            return {uid.strip() for uid in uids if isinstance(uid, str)}

        course_uids = set(plans)
        unapproved_uids = set()
        for path in course_plan_paths or plan_paths:
            try:
                ds = read_dicom_header(path, stop_before_pixels=True)
                uid = str(ds.SOPInstanceUID)
                course_uids.add(uid)
                if approval_status(ds) != "APPROVED":
                    unapproved_uids.add(uid)
            except Exception:
                continue
        relevant = [item for item in declarations if named_uids(item) & course_uids]
        if not relevant:
            return None
        if len(relevant) != 1:
            raise ValueError("multiple declarations touch this course")
        declaration = relevant[0]
        uids = declaration.get("plan_sop_instance_uids")
        if (not isinstance(uids, list) or len(uids) < 2
                or any(not isinstance(uid, str) or not uid.strip() or uid != uid.strip()
                       for uid in uids) or len(set(uids)) != len(uids)):
            raise ValueError("each declaration needs at least two unique plan UIDs")
        if not isinstance(declaration.get("basis"), str) or not declaration["basis"].strip():
            raise ValueError("declaration basis is missing")
        day = declaration.get("declared_on")
        try:
            if not isinstance(day, str) or datetime.date.fromisoformat(day).isoformat() != day:
                raise ValueError
        except ValueError as exc:
            raise ValueError("declared_on must be YYYY-MM-DD") from exc
        if not isinstance(declaration.get("issued_by"), str) or not declaration["issued_by"].strip():
            raise ValueError("declaration issuer (issued_by) is missing")
        if unreadable_plans:
            raise ValueError("a course RTPLAN header cannot be read, so course coverage cannot be checked")
        if set(uids) & unapproved_uids:
            raise ValueError("a declared plan is not APPROVED")
        if not set(uids) <= set(plans):
            raise ValueError("a declared plan is not among the course's approved plans")
        if set(plans) != set(uids):
            raise ValueError("the declaration does not cover every approved plan of the course")
        selected_plans = [plans[uid] for uid in uids]
        datasets = [read_dicom_header(path, stop_before_pixels=True) for path in selected_plans]
        if any(approval_status(ds) != "APPROVED" for ds in datasets):
            raise ValueError("a declared plan is not APPROVED")
        delivery = _record_delivery_evidence(treatment_record_paths or [])
        for path, uid in zip(selected_plans, uids):
            sessions = delivery.get(uid, {}).get("sessions", set())
            planned = int(_plan_evidence(path).get("fractions_planned") or 0)
            if delivery.get(uid, {}).get("instances") and planned > 0 and len(sessions) < planned:
                raise ValueError("RTRECORD shows incomplete delivery of a declared plan")
        if any(str(getattr(ds, "RTPlanGeometry", "")) != "PATIENT" for ds in datasets):
            raise ValueError("a declared plan does not have PATIENT geometry")
        # PLAN-dose membership comes from each dose header's own summation type and plan references, read directly;
        # a course dose file that cannot be read that far refuses the declaration (its plan might be left out).
        dose_refs = []
        for path in dict.fromkeys([Path(p) for p in dose_paths] + [Path(p) for p in (course_dose_paths or [])]):
            try:
                ds = read_dicom_header(path, stop_before_pixels=True)
                refs = [str(getattr(item, "ReferencedSOPInstanceUID", "") or "").strip()
                        for item in getattr(ds, "ReferencedRTPlanSequence", []) or []]
                summation = str(getattr(ds, "DoseSummationType", "") or "").strip().upper()
            except Exception as exc:
                raise ValueError(f"a course RTDOSE cannot be read for its plan references ({type(exc).__name__})")
            dose_refs.append((path, summation, refs))
        # A declaration covers every approved plan of the course that has a PLAN dose (a missing summation type counts
        # as PLAN here); one naming only some of them would silently drop the others' doses, so it is refused.
        dosed = {uid for uid in plans for _, summation, refs in dose_refs
                 if uid in refs and summation in ("PLAN", "")}
        if dosed - set(uids):  # a declared plan without its dose is refused below ("exactly one ... PLAN RTDOSE")
            raise ValueError("the declaration does not cover every approved plan of the course that has a PLAN dose")
        # A TPS course-level dose (MULTI_PLAN, PLAN_SUM) of a declared plan is evidence the 74c25b9 selection prefers;
        # it decides. BEAM and other summation types of declared plans are excluded as 74c25b9 excludes them, with its
        # warnings.
        others = [(path, summation) for path, summation, refs in dose_refs
                  if set(refs) & set(uids) and summation not in ("PLAN", "")]
        course_level = sorted({summation for _, summation in others if summation in ("MULTI_PLAN", "PLAN_SUM")})
        if course_level:
            raise ValueError(f"a course-level RTDOSE ({', '.join(course_level)}) references a declared plan")
        applied_warnings = []
        beams = [path for path, summation in others if summation == "BEAM"]
        if beams:
            applied_warnings.append(f"Excluded {len(beams)} BEAM dose(s) because matching PLAN dose(s) exist")
        unsupported = sorted({summation for _, summation in others if summation != "BEAM"})
        if unsupported:
            applied_warnings.append("Excluded unsupported RTDOSE summation types: " + ", ".join(unsupported))
        eligible = {Path(p) for p in dose_paths}
        selected_doses = []
        frames = {str(getattr(ds, "FrameOfReferenceUID", "")) for ds in datasets}
        for uid in uids:
            linked = [(path, summation, refs) for path, summation, refs in dose_refs
                      if uid in refs and summation in ("PLAN", "")]
            if len(linked) != 1 or linked[0][2] != [uid]:
                raise ValueError("each declared plan needs exactly one singly referenced PLAN RTDOSE")
            path, summation, _ = linked[0]
            if summation != "PLAN":
                raise ValueError("each declared dose must explicitly specify PLAN summation")
            if path not in eligible:
                raise ValueError("a declared PLAN RTDOSE is not an eligible dose of the course")
            meta = _extract_dose_metadata(path)
            try:  # the checks _sum_doses_with_resample applies (geometry, pixel shape, scaling), so it can be summed
                full = pydicom.dcmread(str(path), stop_before_pixels=False)
                grid = _validated_dose_grid_geometry(full, path)
                expected = (int(cast(int, grid["frames"])), int(cast(int, grid["rows"])), int(cast(int, grid["cols"])))
                scaling = float(getattr(full, "DoseGridScaling", 1.0))
                if full.pixel_array.shape != expected or not np.isfinite(scaling) or scaling <= 0:
                    raise ValueError("pixel payload")
                del full
            except Exception:
                raise ValueError("a declared PLAN RTDOSE has an incomplete or invalid grid geometry or pixel data") from None
            if not meta["sop_uid"]:
                raise ValueError("a declared PLAN RTDOSE has no SOP Instance UID")
            selected_doses.append(next(p for p in dose_paths if Path(p) == path))
            frames.add(meta["frame_of_reference"])
        if len(frames) != 1 or "" in frames:
            raise ValueError("declared plans and doses do not share one FrameOfReferenceUID")
        frame = next(iter(frames))

        structs = defaultdict(list)
        for path in dict.fromkeys(structure_set_paths or []):
            try:  # an unreadable set the plans do not reference is irrelevant; a referenced one is then "missing"
                ds = read_dicom_header(path, stop_before_pixels=True)
            except Exception:
                continue
            structs[str(getattr(ds, "SOPInstanceUID", ""))].append((path, ds))
        ct_series = set()
        struct_uids = set()
        targets = []
        for ds in datasets:
            refs = list(getattr(ds, "ReferencedStructureSetSequence", []) or [])
            if len(refs) != 1:
                raise ValueError("planning CT unresolved: expected one referenced RTSTRUCT per plan")
            struct_uid = str(getattr(refs[0], "ReferencedSOPInstanceUID", ""))
            candidates = structs.get(struct_uid, [])
            if len(candidates) > 1 and len({hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                            for p, _ in candidates}) == 1:
                candidates = candidates[:1]  # one object linked under several paths
            if len(candidates) != 1:
                raise ValueError("planning CT unresolved: referenced RTSTRUCT missing or ambiguous")
            path, struct = candidates[0]
            # The structure set may cite further frames (e.g. registered images); the declared frame must be one of
            # them, and exactly one CT series must be cited under it.
            frame_items = [item for item in getattr(struct, "ReferencedFrameOfReferenceSequence", []) or []
                           if str(getattr(item, "FrameOfReferenceUID", "")) == frame]
            if not frame_items:
                raise ValueError("RTSTRUCT does not reference the declared FrameOfReferenceUID")
            series = {str(getattr(item, "SeriesInstanceUID", "") or "").strip()
                      for ref_for in frame_items
                      for study in getattr(ref_for, "RTReferencedStudySequence", []) or []
                      for item in getattr(study, "RTReferencedSeriesSequence", []) or []} - {""}
            if len(series) != 1:
                raise ValueError("planning CT unresolved: expected one referenced CT series under the declared frame")
            ct_series.update(series)
            struct_uids.add(struct_uid)
            references = [item for item in getattr(ds, "DoseReferenceSequence", []) or []
                          if str(getattr(item, "DoseReferenceType", "")).upper() == "TARGET"]
            if not references:
                raise ValueError("declared plan has no TARGET dose reference")
            targets.append([
                (str(getattr(item, "DoseReferenceUID", "") or "").strip(),
                 # a reference to ROI number 0 is a reference, not a missing one
                 "" if getattr(item, "ReferencedROINumber", None) is None
                 else str(getattr(item, "ReferencedROINumber")).strip())
                for item in references
            ])
        if len(ct_series) != 1:
            raise ValueError("declared plans do not reference the same planning-CT series")
        if len(struct_uids) != 1:  # one structure set, as well as one frame and planning CT
            raise ValueError("declared plans reference different RTSTRUCTs")
        uid_sets = [{uid for uid, _ in group if uid} for group in targets]
        if any(left & right for left, right in combinations(uid_sets, 2)):
            raise ValueError("TARGET DoseReferenceUIDs are not pairwise distinct")
        if any(not uid for group in targets for uid, _ in group):
            if any(not roi for group in targets for _, roi in group):
                raise ValueError("TARGET UID absent: need ROI numbers in one shared RTSTRUCT")
            roi_sets = [{roi for _, roi in group} for group in targets]
            if any(left & right for left, right in combinations(roi_sets, 2)):
                raise ValueError("TARGET ROI numbers are not pairwise distinct")
        return DoseClassification(
            classification=DECLARED_CONCURRENT_COMPONENTS,
            selected_doses=selected_doses,
            selected_plans=selected_plans,
            excluded_doses=[path for path in dose_paths if path not in selected_doses],
            should_sum=True,
            warnings=warnings + applied_warnings,
            # hash-pinned provenance: the declaration file and the applied entry
            reason=(f"Explicit concurrent components declared on {declaration['declared_on']} by "
                    f"{declaration['issued_by'].strip()} (declaration file sha256 {hashlib.sha256(raw).hexdigest()}, "
                    f"entry sha256 {hashlib.sha256(json.dumps(declaration, sort_keys=True).encode('utf-8')).hexdigest()}): "
                    f"{declaration['basis']}; physical grid sum only"),
        )
    except Exception as exc:  # any failure leaves the 74c25b9 selection in place, visibly
        message = f"Concurrent-components declaration not applied: {exc}"
        warnings.append(message)
        logger.warning(message)
        return None


def _classify_approved_doses(
    plan_paths: List[Path],
    dose_paths: List[Path],
    max_total_dose_gy: float = DEFAULT_MAX_TOTAL_DOSE_GY,
    treatment_record_paths: Optional[Iterable[Path]] = None,
    *,
    structure_set_paths: Optional[Iterable[Path]] = None,
    course_dose_paths: Optional[Iterable[Path]] = None,
    course_plan_paths: Optional[Iterable[Path]] = None,
) -> DoseClassification:
    """Select dose evidence without using free-text plan labels.

    Explicit dose-to-plan references establish membership. Equal prescription
    and fraction signatures alone never prove revisions. Without RTRECORDs,
    collapse requires matching complete TARGET DoseReferenceUID sets or strict
    plan equivalence. With records, existing delivery authority chooses sources
    and shared record membership still requires strict equivalence.
    Equal-signature plans that each carry disjoint RTRECORD sessions, and
    supported plans whose treatment dates are strictly contained in another
    supported plan's dates, are retained as membership without a course dose
    grid under ``independent_delivered_plans_unreconciled``. A complete plan
    whose prescription equals partial plans is a replacement course total and
    is not added to those parts. Distinct phases are summed only after those
    de-duplication steps. RT treatment records choose among revisions and can
    distinguish a completed sequential phase from an incompletely delivered
    course-total plan.
    """
    warnings: List[str] = []
    plan_paths = list(dict.fromkeys(Path(path) for path in plan_paths))
    dose_paths = list(dict.fromkeys(Path(path) for path in dose_paths))
    record_paths = list(dict.fromkeys(Path(path) for path in (treatment_record_paths or [])))
    declared = _declared_concurrent_doses(
        plan_paths, dose_paths, structure_set_paths, warnings, course_dose_paths,
        record_paths, course_plan_paths,
    )
    if declared is not None:
        return declared
    if not dose_paths:
        return DoseClassification(
            classification="no_doses",
            selected_doses=[],
            selected_plans=plan_paths,
            excluded_doses=[],
            should_sum=False,
            warnings=warnings + ["No dose files found"],
            reason="No dose files available",
        )

    dose_meta = [_extract_dose_metadata(path) for path in dose_paths]
    plan_meta = [_plan_evidence(path) for path in plan_paths]
    plan_by_uid = {meta["sop_uid"]: meta for meta in plan_meta if meta.get("sop_uid")}
    delivery = _record_delivery_evidence(record_paths)

    def refuse_dose_selection(classification: str, reason: str) -> DoseClassification:
        return DoseClassification(
            classification=classification, selected_doses=[], selected_plans=plan_paths,
            excluded_doses=[meta["path"] for meta in dose_meta], should_sum=False,
            warnings=warnings, reason=reason,
        )

    def largest_coverage(candidates: list[dict]) -> list[dict]:
        largest = max(len(set(meta["referenced_plan_uids"])) for meta in candidates)
        return [meta for meta in candidates if len(set(meta["referenced_plan_uids"])) == largest]

    multi_plan_doses = [meta for meta in dose_meta if meta["summation_type"] == "MULTI_PLAN"]
    if multi_plan_doses:
        delivered_uids = {
            uid
            for uid, evidence in delivery.items()
            if evidence.get("sessions", set())
        }
        exact_candidates = []
        for candidate in multi_plan_doses:
            covered = set(candidate["referenced_plan_uids"])
            exact = bool(covered) and covered.issubset(set(plan_by_uid))
            if record_paths:
                exact = exact and delivered_uids == covered
            if exact:
                exact_candidates.append(candidate)
        if exact_candidates:
            tied = largest_coverage(exact_candidates)
            if len(tied) != 1:
                return refuse_dose_selection("ambiguous_dose_grid", "Multiple equally ranked MULTI_PLAN grids")
            best_multi = tied[0]
            covered = set(best_multi["referenced_plan_uids"])
            selected_plans = [
                meta["path"] for meta in plan_meta if meta.get("sop_uid") in covered
            ]
            if len(selected_plans) == len(covered):
                excluded = [
                    meta["path"]
                    for meta in dose_meta
                    if meta is not best_multi
                    and set(meta["referenced_plan_uids"])
                    and set(meta["referenced_plan_uids"]).issubset(covered)
                ]
                return DoseClassification(
                    classification="MULTI_PLAN_exact_coverage",
                    selected_doses=[best_multi["path"]],
                    selected_plans=selected_plans,
                    excluded_doses=excluded,
                    should_sum=False,
                    warnings=warnings,
                    reason=(
                        "RTDOSE MULTI_PLAN references every plan supported by the "
                        "course delivery evidence"
                    ),
                )
        warnings.append(
            "Excluded MULTI_PLAN RTDOSE because its ReferencedRTPlanSequence did not "
            "exactly cover the delivered course plan set"
        )
        dose_meta = [
            meta for meta in dose_meta if meta["summation_type"] != "MULTI_PLAN"
        ]

    plan_sum_doses = [meta for meta in dose_meta if meta["summation_type"] == "PLAN_SUM"]
    remainder_chain = None
    prescription_components: List[dict] = []
    component_plausibility = False
    if plan_sum_doses:
        tied = largest_coverage(plan_sum_doses)
        if len(tied) != 1:
            return refuse_dose_selection("ambiguous_dose_grid", "Multiple equally ranked PLAN_SUM grids")
        best_sum = tied[0]
        covered = set(best_sum["referenced_plan_uids"])
        selected_plans = [
            meta["path"] for meta in plan_meta if meta.get("sop_uid") in covered
        ]
        delivered_uids = {
            uid
            for uid in covered
            if delivery.get(uid, {}).get("instances", set())
        }
        if not record_paths or delivered_uids == covered:
            excluded = [
                meta["path"]
                for meta in dose_meta
                if meta is not best_sum
                and set(meta["referenced_plan_uids"])
                and set(meta["referenced_plan_uids"]).issubset(covered)
            ]
            return DoseClassification(
                classification="PLAN_SUM_used",
                selected_doses=[best_sum["path"]],
                selected_plans=selected_plans,
                excluded_doses=excluded,
                should_sum=False,
                warnings=warnings,
                reason=f"TPS-provided PLAN_SUM references {len(covered)} plan(s)",
            )
        warnings.append(
            "Excluded TPS PLAN_SUM because it contains at least one plan with zero delivery records"
        )
        dose_meta = [meta for meta in dose_meta if meta is not best_sum]
        if not delivered_uids or not dose_meta:
            return DoseClassification(
                classification="no_delivered_plan_dose",
                selected_doses=[],
                selected_plans=[],
                excluded_doses=[meta["path"] for meta in plan_sum_doses],
                should_sum=False,
                warnings=warnings,
                reason="No separable RTDOSE remains for a plan supported by RTRECORD",
            )

    plan_level = [meta for meta in dose_meta if meta["summation_type"] == "PLAN"]
    beam_doses = [meta for meta in dose_meta if meta["summation_type"] == "BEAM"]
    unsupported_doses = [
        meta for meta in dose_meta if meta["summation_type"] not in {"PLAN", "BEAM"}
    ]
    if unsupported_doses:
        warnings.append(
            "Excluded unsupported RTDOSE summation types: "
            + ", ".join(sorted({str(meta["summation_type"]) for meta in unsupported_doses}))
        )
    dose_meta = plan_level + beam_doses
    if plan_level and beam_doses:
        covered = {
            uid for meta in plan_level for uid in meta["referenced_plan_uids"] if uid
        }
        covered_beams = [
            meta
            for meta in beam_doses
            if set(meta["referenced_plan_uids"])
            and set(meta["referenced_plan_uids"]).issubset(covered)
        ]
        if covered_beams:
            warnings.append(
                f"Excluded {len(covered_beams)} BEAM dose(s) because matching PLAN dose(s) exist"
            )
        dose_meta = plan_level + [meta for meta in beam_doses if meta not in covered_beams]

    if dose_meta and all(meta["summation_type"] == "BEAM" for meta in dose_meta):
        referenced = {
            uid for meta in dose_meta for uid in meta["referenced_plan_uids"] if uid
        }
        selected_plans = [
            meta["path"] for meta in plan_meta if meta.get("sop_uid") in referenced
        ]
        delivered_references = {
            uid for uid in referenced if delivery.get(uid, {}).get("instances", set())
        }
        if record_paths and delivered_references != referenced:
            return DoseClassification(
                classification="no_delivered_plan_dose",
                selected_doses=[],
                selected_plans=[],
                excluded_doses=[meta["path"] for meta in dose_meta],
                should_sum=False,
                warnings=warnings + ["Excluded BEAM doses for a plan with zero delivery records"],
                reason="RTRECORD does not support delivery of the BEAM-dose plan",
            )
        if len(referenced) == 1 and selected_plans and len(dose_meta) > 1:
            beam_plan = read_dicom_header(selected_plans[0], stop_before_pixels=True)
            refusal = _beam_coverage_refusal([meta["beam_coverage"] for meta in dose_meta], beam_plan)
            if refusal:
                return refuse_dose_selection(refusal, "BEAM grids must partition the plan's fraction-group beams")
            return DoseClassification(
                classification="beam_doses_summed_to_plan",
                selected_doses=[meta["path"] for meta in dose_meta],
                selected_plans=selected_plans,
                excluded_doses=[],
                should_sum=True,
                warnings=warnings,
                reason=f"Summing {len(dose_meta)} BEAM dose(s) for one RTPLAN",
            )
        if len(referenced) == 1 and selected_plans:
            return DoseClassification(
                classification="single_beam_dose_rejected",
                selected_doses=[],
                selected_plans=[],
                excluded_doses=[meta["path"] for meta in dose_meta],
                should_sum=False,
                warnings=warnings + ["A single BEAM RTDOSE is not a plan-level treatment dose grid"],
                reason="Single BEAM RTDOSE cannot represent the complete plan dose",
            )

    candidates_by_plan: Dict[str, List[dict]] = defaultdict(list)
    unmatched_doses: List[dict] = []
    for dose in dose_meta:
        matched = False
        for uid in dose["referenced_plan_uids"]:
            if uid in plan_by_uid:
                candidates_by_plan[uid].append(dose)
                matched = True
        if not matched:
            unmatched_doses.append(dose)

    dose_for_plan: Dict[str, dict] = {}
    for uid, candidates in candidates_by_plan.items():
        def rank(meta: dict) -> tuple[bool, bool]:
            return meta["summation_type"] == "PLAN", set(meta["referenced_plan_uids"]) == {uid}

        best = max(rank(meta) for meta in candidates)
        tied = [meta for meta in candidates if rank(meta) == best]
        if len(tied) > 1:
            plan = read_dicom_header(plan_by_uid[uid]["path"], stop_before_pixels=True)
            intended = {
                str(getattr(item, "ReferencedSOPInstanceUID", ""))
                for item in getattr(plan, "ReferencedDoseSequence", []) or []
            }
            referenced_doses = [meta for meta in tied if meta["sop_uid"] and meta["sop_uid"] in intended]
            if len(referenced_doses) != 1:
                return refuse_dose_selection("ambiguous_dose_grid", "Multiple equally ranked grids for one plan")
            tied = referenced_doses
        dose_for_plan[uid] = tied[0]

    paired_plans = [meta for meta in plan_meta if meta.get("sop_uid") in dose_for_plan]
    if not paired_plans:
        warnings.append(
            "No RTDOSE reference resolved to a course RTPLAN; excluded every unresolved dose"
        )
        return DoseClassification(
            classification="unresolved_reference_excluded",
            selected_doses=[],
            selected_plans=[],
            excluded_doses=[meta["path"] for meta in dose_meta],
            should_sum=False,
            warnings=warnings,
            reason="Dose-to-plan references did not resolve; no attachment was guessed",
        )

    signature_groups: List[List[dict]] = []
    for plan in paired_plans:
        for group in signature_groups:
            if _prescriptions_match(plan, group[0]):
                group.append(plan)
                break
        else:
            signature_groups.append([plan])

    def representative(group: List[dict]) -> dict:
        def rank(plan: dict) -> tuple:
            evidence = delivery.get(str(plan.get("sop_uid") or ""), {})
            return (
                len(evidence.get("instances", set())),
                str(plan.get("plan_date") or "") if record_paths else _revision_geometry_and_day(plan)[1],
                str(plan.get("plan_time") or ""),
                str(plan.get("sop_uid") or ""),
            )
        return max(group, key=rank)

    def plan_sessions(plan: dict) -> set[str]:
        return set(delivery.get(str(plan.get("sop_uid") or ""), {}).get("sessions", set()))

    def unreconciled(retained: List[dict], basis: str) -> DoseClassification:
        """Retain independently delivered membership without a course dose grid.

        Shared prescription, structure set, frame of reference or treatment
        dates do not prove equivalent delivery, and geometrically distinct
        plans do not by themselves establish additional courses. Neither a
        representative grid nor a summed grid is emitted, and the course
        prescription scope stays unresolved until explicitly reconciled.
        """
        if not record_paths:
            phrase = "Equal-signature plans retained as membership without revision evidence"
            warnings.append(f"{phrase} ({len(retained)} plans); no course dose grid; {basis}")
        else:
            warnings.append(
                f"Retained {len(retained)} independently delivered plan(s) as course "
                f"membership without a course dose grid because {basis}; equal or "
                "overlapping delivery does not prove a replacement chain, so course "
                "prescription scope and dose accumulation require explicit reconciliation"
            )
        return DoseClassification(
            classification=INDEPENDENT_DELIVERY_UNRECONCILED,
            selected_doses=[],
            selected_plans=list(dict.fromkeys(plan["path"] for plan in retained)),
            excluded_doses=list(
                dict.fromkeys(dose_for_plan[str(plan["sop_uid"])]["path"] for plan in paired_plans)
            ),
            should_sum=False,
            warnings=warnings,
            reason=(
                "Independently delivered plans retained as membership without a "
                "representative or summed course dose; membership semantics require reconciliation"
                if record_paths else
                "Equal-signature plans retained as membership without revision evidence; "
                "no representative or summed course dose"
            ),
        )

    representatives: List[dict] = []
    independent_groups: List[List[dict]] = []
    unproven_equivalence: List[str] = []
    duplicate_count = 0
    for group in signature_groups:
        clusters = _independent_delivery_clusters(group, delivery, unproven_equivalence)
        if len(clusters) > 1:
            cluster_representatives = [representative(cluster) for cluster in clusters]
            independent_groups.append(cluster_representatives)
            representatives.extend(cluster_representatives)
            duplicate_count += len(group) - len(cluster_representatives)
        elif not record_paths and len(group) > 1 and any(
            not (_positive_revision_evidence(left, right)
                 or _positive_revision_evidence(right, left))
            for left, right in combinations(group, 2)
        ):
            # No record authority chooses a source and no revision proof permits
            # discarding it. Retain all members, including distinct targets and
            # split isocentres, under the existing governed no-grid hold.
            latest = representative(group)
            retained_group = [latest] + [plan for plan in group if plan is not latest]
            independent_groups.append(retained_group)
            representatives.extend(retained_group)
        else:
            latest = representative(group)
            if not record_paths and len(group) > 1:
                latest_positions, _ = _revision_geometry_and_day(latest)
                if any(_revision_geometry_and_day(plan)[0] != latest_positions
                       for plan in group if plan is not latest):
                    warnings.append(
                        "Revision inferred across distinct isocentres on a later calendar day "
                        "from matching complete TARGET DoseReferenceUIDs"
                    )
            representatives.append(latest)
            duplicate_count += len(group) - 1
    if duplicate_count:
        warnings.append(
            f"De-duplicated {duplicate_count} revision plan(s) with equivalent prescription and fraction signatures"
        )
    if independent_groups:
        for group in independent_groups:
            warnings.append(
                ("Equal prescription and fraction signatures with separate RTRECORD "
                 "delivery are not proven revisions: " if record_paths else
                 "Equal prescription and fraction signatures are not proven revisions: ")
                + ", ".join(str(plan.get("sop_uid") or "") for plan in group)
            )
        for note in unproven_equivalence:
            warnings.append("Shared delivery records are not physical equivalence: " + note)
        retained = [plan for plan in representatives if not record_paths or plan_sessions(plan)]
        for plan in representatives:
            if plan not in retained:
                warnings.append(
                    f"Excluded plan {plan.get('sop_uid')} because it has zero delivery records"
                )
        return unreconciled(
            retained,
            ("equal-signature plans each carry their own delivery records without "
             "source-bound proof of physical equivalence" if record_paths else
             "equal-signature plans lack complete TARGET identity with agreeing isocentres "
             "or later-calendar-day revision evidence, or strict plan equivalence"),
        )

    if record_paths and not any(
        delivery.get(str(plan.get("sop_uid") or ""), {}).get("instances", set())
        for plan in representatives
    ):
        warnings.append(
            "Excluded every plan because RTRECORD objects exist but none references a course plan"
        )
        return DoseClassification(
            classification="no_delivered_plan_dose",
            selected_doses=[],
            selected_plans=[],
            excluded_doses=[dose_for_plan[str(plan["sop_uid"])]["path"] for plan in paired_plans],
            should_sum=False,
            warnings=warnings,
            reason="No course RTPLAN has linked delivery evidence",
        )

    if len(representatives) == 1:
        selected = representatives[0]
        selected_dose = dose_for_plan[str(selected["sop_uid"])]
        classification = "plan_revisions_deduplicated" if duplicate_count else "single_dose"
        return DoseClassification(
            classification=classification,
            selected_doses=[selected_dose["path"]],
            selected_plans=[selected["path"]],
            excluded_doses=[
                dose_for_plan[str(plan["sop_uid"])]["path"]
                for plan in paired_plans
                if plan is not selected
            ],
            should_sum=False,
            warnings=warnings,
            reason=(
                "Equivalent prescription revisions contribute once"
                if duplicate_count
                else "Single referenced plan-level dose"
            ),
        )

    replacement = _replacement_partition(representatives)
    selected_representatives: List[dict]
    classification: str
    should_sum: bool
    if replacement is not None:
        total_index, part_indices = replacement
        total = representatives[total_index]
        parts = [representatives[index] for index in part_indices]
        total_support = len(delivery.get(str(total.get("sop_uid") or ""), {}).get("sessions", set()))
        part_support = sum(
            len(delivery.get(str(part.get("sop_uid") or ""), {}).get("sessions", set()))
            for part in parts
        )
        if total_support or part_support:
            if total_support >= part_support and total_support > 0:
                selected_representatives = [total]
            else:
                selected_representatives = [
                    plan
                    for plan in parts
                    if delivery.get(str(plan.get("sop_uid") or ""), {}).get("instances", set())
                ]
        else:
            selected_representatives = parts if part_support > total_support else [total]
        classification = "replacement_course_total"
        should_sum = len(selected_representatives) > 1
        warnings.append(
            "A course-total prescription equalled component prescriptions; RTRECORD-selected plans define dose-grid membership"
        )
    else:
        def plan_dates(plan: dict) -> set[str]:
            return set(
                delivery.get(str(plan.get("sop_uid") or ""), {}).get("dates", set())
            )

        def plan_records(plan: dict) -> set[str]:
            return set(delivery.get(str(plan.get("sop_uid") or ""), {}).get("sessions", set()))

        supported_candidates = [plan for plan in representatives if plan_records(plan)]
        remainder_chain = _delivered_remainder_chain(
            supported_candidates,
            delivery,
        )
        supported: List[dict] = []
        contained_delivery: List[str] = []
        if remainder_chain is None:
            for plan in supported_candidates:
                dates = plan_dates(plan)
                covering = next(
                    (
                        other
                        for other in supported_candidates
                        if other is not plan and dates and dates < plan_dates(other)
                    ),
                    None,
                )
                if covering is not None:
                    contained_delivery.append(
                        f"plan {plan.get('sop_uid')} treatment dates are a strict subset of plan {covering.get('sop_uid')}"
                    )
                supported.append(plan)

        largest = max(
            representatives,
            key=lambda plan: (
                int(plan.get("fractions_planned") or 0),
                float(plan.get("total_rx_gy") or 0.0),
                str(plan.get("sop_uid") or ""),
            ),
        )
        if remainder_chain is not None:
            anchor, later, prescription_components, represented_fractions = remainder_chain
            selected_representatives = list(supported_candidates)
            # Component-based warnings apply only to the added >=0.60 branch.
            # Existing low-ratio chains keep the release warning basis.
            planned_total = sum(int(plan.get("fractions_planned") or 0) for plan in supported_candidates)
            delivered_total = sum(len(plan_records(plan)) for plan in supported_candidates)
            component_plausibility = planned_total > 0 and delivered_total / planned_total >= 0.60
            classification = DELIVERED_REMAINDER_CHAIN
            should_sum = len(selected_representatives) > 1
            warnings.append(
                "Delivered remainder or adaptation plans retain separate RTDOSE "
                "membership for RTRECORD fraction-weighted course accumulation"
            )
        elif contained_delivery:
            for plan in representatives:
                if plan not in supported_candidates:
                    warnings.append(
                        f"Excluded plan {plan.get('sop_uid')} because it has zero delivery records"
                    )
            return unreconciled(
                supported_candidates,
                "concurrent delivery has contained treatment dates ("
                + "; ".join(contained_delivery)
                + ")",
            )
        elif supported:
            selected_representatives = list(supported)
            for plan in representatives:
                if plan in supported or plan in supported_candidates:
                    continue
                warnings.append(
                    f"Excluded plan {plan.get('sop_uid')} because it has zero delivery records"
                )
            classification = (
                "sequential_phases_summed"
                if len(selected_representatives) > 1
                else "delivered_plan_selected"
            )
            should_sum = len(selected_representatives) > 1
        elif record_paths:
            contained = any(
                plan is not largest
                and _same_fraction_dose(plan, largest)
                and int(plan.get("fractions_planned") or 0)
                < int(largest.get("fractions_planned") or 0)
                for plan in representatives
            )
            if contained:
                selected_representatives = [largest]
                classification = "replacement_course_total"
                should_sum = False
                warnings.append(
                    "No RTRECORD referenced this course; retained the encompassing planned prescription with delivery unknown"
                )
            else:
                selected_representatives = representatives
                classification = "sequential_phases_summed"
                should_sum = True
        else:
            selected_representatives = representatives
            classification = "sequential_phases_summed"
            should_sum = True

    selected_plans = [plan["path"] for plan in selected_representatives]
    selected_doses = (
        []
        if classification == "replacement_plan_chain"
        else [
            dose_for_plan[str(plan["sop_uid"])]["path"]
            for plan in selected_representatives
        ]
    )
    selected_dose_set = set(selected_doses)
    excluded_doses = [
        dose_for_plan[str(plan["sop_uid"])]["path"]
        for plan in paired_plans
        if dose_for_plan[str(plan["sop_uid"])]["path"] not in selected_dose_set
    ]
    prescription_basis = (
        prescription_components
        if component_plausibility and prescription_components
        else selected_representatives
    )
    selected_total_rx = sum(float(plan.get("total_rx_gy") or 0.0) for plan in prescription_basis)
    if should_sum and selected_total_rx > max_total_dose_gy:
        warnings.append(
            f"PLAUSIBILITY WARNING: selected prescription total {selected_total_rx:.1f} Gy exceeds {max_total_dose_gy:.1f} Gy"
        )
        logger.error(
            "Dose QC: selected prescription total %.1f Gy exceeds %.1f Gy after evidence-based de-duplication",
            selected_total_rx,
            max_total_dose_gy,
        )
    return DoseClassification(
        classification=classification,
        selected_doses=selected_doses,
        selected_plans=selected_plans,
        excluded_doses=excluded_doses,
        should_sum=should_sum,
        warnings=warnings,
        reason=(
            "Delivered remainder or adaptation plans retain one course-level "
            "dose after spatial accumulation with RTRECORD fraction weights"
            if classification == DELIVERED_REMAINDER_CHAIN
            else
            "Distinct prescription phases remain after revision and replacement-plan de-duplication"
            if should_sum
            else "One delivered course-total prescription selected"
        ),
        prescription_plans=(
            [plan["path"] for plan in prescription_components]
            if remainder_chain is not None
            else []
        ),
    )


_ORIGINAL_SEGMENTATION_PROVENANCE = "provenance.json"
_ORIGINAL_PROVENANCE_BOUND_KEYS = (
    "schema",
    "opencv_runtime",
    "source_rtstruct_sha256",
    "planning_ct_series_instance_uid",
    "source_ct_sop_hash",
    "source_nifti_geometry",
    "source_nifti_sha256",
    "source_nifti_generated_at",
    "source_nifti_conversion",
)


def _original_segmentation_provenance(
    rs_path: Path, primary_nifti: Path, sidecar_path: Optional[Path] = None
) -> Optional[dict]:
    """Return the content identity used to rasterize original ROI masks."""
    from .radiomics_rasterizer import opencv_runtime_provenance

    sidecar = sidecar_path or primary_nifti.parent / f"{_strip_nifti_base(primary_nifti)}.metadata.json"
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    series_uid = str(data.get("series_instance_uid") or "").strip()
    sop_hash = str(data.get("sop_hash") or "").strip()
    geometry = data.get("nifti_geometry")
    if (not series_uid or not sop_hash or not isinstance(geometry, dict) or not geometry
            or not data.get("nifti_sha256")):
        return None
    if not nifti_provenance.content_hash_matches(primary_nifti, data):
        return None
    try:
        rtstruct_sha256 = hashlib.sha256(rs_path.read_bytes()).hexdigest()
    except OSError:
        return None
    return {
        "schema": ORIGINAL_PROVENANCE_SCHEMA,
        "opencv_runtime": opencv_runtime_provenance(),
        "source_rtstruct_sha256": rtstruct_sha256,
        "planning_ct_series_instance_uid": series_uid,
        "source_ct_sop_hash": sop_hash,
        "source_nifti_geometry": geometry,
        "source_nifti_sha256": str(data.get("nifti_sha256") or ""),
        "source_nifti_generated_at": data.get("nifti_generated_at"),
        "source_nifti_conversion": data.get("nifti_conversion"),
    }


def _bind_original_builder_to_planning_ct(builder, ct_dir: Path, rs_path: Path, nifti: Path, sidecar_path: Optional[Path] = None):
    """Rasterize the validated conversion stack, retaining source DICOM bytes."""
    sidecar = sidecar_path or nifti.with_name(f"{_strip_nifti_base(nifti)}.metadata.json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    conversion = metadata.get("nifti_conversion")
    if not isinstance(conversion, dict):
        return builder
    from .ct_series_hygiene import (
        METHOD, select_ct_instances, conversion_evidence_matches_expected,
    )

    if conversion.get("method") != METHOD:
        return builder
    paths, expected = select_ct_instances(
        ct_dir, rs_path, stack_override=conversion.get("stack_override"),
    )
    if not conversion_evidence_matches_expected(conversion, expected):
        raise ValueError("stale planning CT conversion selection")
    kept = set(expected["kept_sop_instance_uids"])
    images = list(builder.series_data)
    selected = [image for image in images if str(image.SOPInstanceUID) in kept]
    if {str(image.SOPInstanceUID) for image in selected} != kept or len(selected) != len(paths):
        raise ValueError("planning CT export stack is incomplete")
    if len(selected) != len(images):
        # References can name an equivalent duplicate or the counterpart of a
        # governed reconstruction. Map only exact physical counterparts in a
        # private RTSTRUCT copy; never drop a referenced excluded plane.
        import copy

        def geometry(image):
            return (int(image.Rows), int(image.Columns),
                    tuple(image.ImagePositionPatient), tuple(image.ImageOrientationPatient),
                    tuple(image.PixelSpacing), str(image.FrameOfReferenceUID))

        by_geometry = {geometry(image): str(image.SOPInstanceUID) for image in selected}
        replacements = {}
        for image in images:
            uid = str(image.SOPInstanceUID)
            if uid not in kept and geometry(image) in by_geometry:
                replacements[uid] = by_geometry[geometry(image)]
        builder.ds = copy.deepcopy(builder.ds)
        for element in builder.ds.iterall():
            if element.keyword == "ReferencedSOPInstanceUID" and str(element.value) in replacements:
                element.value = replacements[str(element.value)]
        excluded = {str(image.SOPInstanceUID) for image in images} - kept
        if any(element.keyword == "ReferencedSOPInstanceUID" and str(element.value) in excluded
               for element in builder.ds.iterall()):
            raise ValueError("excluded CT reference has no exact physical counterpart")
    builder.series_data = selected
    return builder


def _original_masks_reusable(
    target_root: Path,
    seg_root: Path,
    manifest: object,
    provenance: Optional[dict],
) -> tuple[bool, str]:
    """Validate an existing original-ROI export before reusing it."""
    if provenance is None:
        return False, "planning CT sidecar provenance is unavailable"
    try:
        recorded = json.loads(
            (target_root / _ORIGINAL_SEGMENTATION_PROVENANCE).read_text(encoding="utf-8")
        )
    except Exception:
        return False, "the existing export records no content provenance"
    if not isinstance(recorded, dict):
        return False, "recorded provenance is not an object"
    for key in _ORIGINAL_PROVENANCE_BOUND_KEYS:
        if recorded.get(key) != provenance[key]:
            return False, f"recorded {key} does not match the current input"
    if not isinstance(manifest, dict):
        return False, "the existing manifest is not an object"
    from .nonuniform_ct_conversion import equalized_conversion
    from .rtstruct_geometry import EQUALIZED_SLICE_MAPPING

    equalized = equalized_conversion(provenance["source_nifti_conversion"]) is not None
    if manifest.get("geometry_status") == "MASK_GRID_NOT_EQUIVALENT":
        if equalized:
            return False, "retry grid rejection on the published equalized CT"
        from .original_segmentation import require_current_original_export
        try:
            require_current_original_export(target_root)
        except ValueError as exc:
            return False, str(exc)
        return True, "unchanged inputs retain the grid rejection record"
    from .original_segmentation import ORIGINAL_SEGMENTATION_SCHEMAS
    expected_geometry = EQUALIZED_SLICE_MAPPING if equalized else "exact_physical_mapping"
    if manifest.get("schema") not in ORIGINAL_SEGMENTATION_SCHEMAS or manifest.get("geometry_status") != expected_geometry:
        return False, "original export lacks verified physical geometry"
    structures = manifest.get("structures")
    if not isinstance(structures, list) or not structures:
        return False, "the existing manifest lists no structures"
    root = seg_root.resolve(strict=False)
    for item in structures:
        relative = item.get("mask") if isinstance(item, dict) else None
        if not isinstance(relative, str) or not relative:
            return False, "the existing manifest has an invalid mask path"
        mask_path = (seg_root / relative).resolve(strict=False)
        try:
            mask_path.relative_to(root)
        except ValueError:
            return False, "the existing manifest names a mask outside its export directory"
        try:
            if not mask_path.is_file() or mask_path.stat().st_size == 0:
                return False, f"manifest mask {relative} is missing or empty"
        except OSError as exc:
            return False, f"manifest mask {relative} is unreadable: {exc}"
    from .original_segmentation import require_current_original_export
    try:
        # One pass validates the shared sources once and the full declared inventory.
        require_current_original_export(target_root)
    except ValueError as exc:
        return False, str(exc)
    return True, f"{len(structures)} original ROI mask(s) match the recorded inputs"


def _export_original_segmentation_from_paths(
    *,
    rs_path: Optional[Path],
    primary_nifti: Optional[Path],
    dicom_ct_dir: Path,
    segmentation_original_dir: Path,
    log_root: Path,
    overwrite: bool,
    nifti_sidecar_path: Optional[Path] = None,
) -> Optional[dict]:
    seg_root = segmentation_original_dir
    from .original_segmentation import (quarantine_stale_original_exports, quarantine_original_export,
                                        original_roi_filenames, NUMBERED_ORIGINAL_SEGMENTATION_SCHEMA)
    quarantine_stale_original_exports(seg_root)
    if not rs_path or not rs_path.exists() or not primary_nifti or not primary_nifti.exists():
        return None
    base_name = _strip_nifti_base(primary_nifti)
    target_root = seg_root / base_name
    # Each producer owns this root (all-series uses a separate root per CT).
    # Even a byte-current old stem is superseded by the selected NIfTI stem.
    for sibling in sorted(seg_root.iterdir()) if seg_root.exists() else []:
        if sibling.is_dir() and sibling != target_root:
            quarantine_original_export(sibling, "superseded NIfTI export stem")
    ensure_dir(target_root)
    manifest_path = target_root / "metadata.json"
    provenance = _original_segmentation_provenance(rs_path, primary_nifti, nifti_sidecar_path)
    if manifest_path.exists() and not overwrite:
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
        reusable, reason = _original_masks_reusable(
            target_root, seg_root, existing, provenance
        )
        if reusable:
            logger.info(
                "original_segmentation event=reused root=%s reason=%s", log_root, reason
            )
            return existing
        logger.info(
            "original_segmentation event=re_export root=%s reason=%s", log_root, reason
        )
    # Keep superseded bytes out of all active consumer globs, including on failure.
    if any(target_root.iterdir()):
        quarantine_original_export(target_root, "superseded by producer export")
        ensure_dir(target_root)
    if provenance is None:
        logger.warning("original_segmentation event=provenance_unavailable root=%s", log_root)
        return None
    try:
        from rt_utils import RTStructBuilder
    except Exception as exc:
        logger.debug("rt-utils unavailable for segmentation export: %s", exc)
        return None

    try:
        ct_img = sitk.ReadImage(str(primary_nifti))
    except Exception as exc:
        logger.warning("Failed to load primary NIfTI for %s: %s", log_root, exc)
        return None

    try:
        builder = RTStructBuilder.create_from(
            dicom_series_path=str(dicom_ct_dir),
            rt_struct_path=str(rs_path),
        )
        builder = _bind_original_builder_to_planning_ct(
            builder, dicom_ct_dir, rs_path, primary_nifti, nifti_sidecar_path,
        )
    except Exception as exc:
        logger.warning("Failed to load RTSTRUCT for segmentation export (%s): %s", rs_path, exc)
        return None

    from .nonuniform_ct_conversion import equalized_conversion
    from .rtstruct_geometry import EQUALIZED_SLICE_MAPPING, rtstruct_mask_to_image, rtstruct_roi_entries

    conversion = provenance["source_nifti_conversion"]
    equalized = equalized_conversion(conversion) is not None
    if hasattr(getattr(builder, "ds", None), "StructureSetROISequence"):
        roi_entries = rtstruct_roi_entries(builder)
    else:
        roi_entries = [(None, name) for name in builder.get_roi_names()]
    filenames, colliding = original_roi_filenames(roi_entries)
    manifest = {
        "schema": NUMBERED_ORIGINAL_SEGMENTATION_SCHEMA if colliding else ORIGINAL_SEGMENTATION_SCHEMA,
        "geometry_status": "exact_physical_mapping",
        "opencv_runtime": provenance["opencv_runtime"],
        "model": "manual",
        "source_rtstruct": str(rs_path),
        "source_nifti": str(primary_nifti),
        "structures": [],
    }

    if nifti_sidecar_path is not None:
        manifest['source_nifti_sidecar'] = str(nifti_sidecar_path)

    omissions = []
    omission_path = log_root / "metadata" / "original_segmentation_omissions" / f"{base_name}.json"
    omission_path.unlink(missing_ok=True)

    def write_omissions():
        omission_path.parent.mkdir(parents=True, exist_ok=True)
        omission_path.write_text(json.dumps({
            "source_rtstruct_sha256": provenance["source_rtstruct_sha256"],
            "skipped_structures": omissions,
        }, indent=2), encoding="utf-8")

    def record_skip(roi_number, roi_name, reason_code):
        row = {
            "roi_number": roi_number, "roi_name": roi_name,
            "reason_code": reason_code,
        }
        omissions.append(row)
        if colliding:
            manifest.setdefault("skipped_structures", []).append(row)
        else:
            # Preserve released manifest bytes while retaining each omission.
            write_omissions()

    for index, (roi_number, roi_name) in enumerate(roi_entries):
        try:
            from .rtstruct_geometry import rtstruct_roi_mask
            mask = (rtstruct_roi_mask(builder, roi_name, roi_number=roi_number)
                    if roi_number is not None else rtstruct_roi_mask(builder, roi_name))
        except Exception:
            mask = None
        if mask is None:
            record_skip(roi_number, roi_name, "ROI_MASK_READ_FAILED")
            continue
        mask_bool = np.asarray(mask).astype(bool)
        if not np.any(mask_bool):
            record_skip(roi_number, roi_name, "ROI_MASK_EMPTY")
            continue
        try:
            if equalized:
                mapping = {}
                sitk_mask = rtstruct_mask_to_image(
                    mask_bool, builder.series_data, ct_img, conversion=conversion, geometry_mapping=mapping,
                )
                if not np.any(sitk.GetArrayViewFromImage(sitk_mask)):
                    record_skip(roi_number, roi_name, "ROI_MASK_EMPTY_AFTER_EQUALIZATION")
                    continue
                manifest.update(geometry_status=EQUALIZED_SLICE_MAPPING, geometry_mapping=mapping)
            else:
                sitk_mask = rtstruct_mask_to_image(mask_bool, builder.series_data, ct_img)
        except (ValueError, AttributeError) as exc:
            for exported in target_root.glob("*.nii*"):
                exported.unlink()
            manifest.pop("geometry_mapping", None)
            manifest.update(geometry_status="MASK_GRID_NOT_EQUIVALENT", structures=[], detail=str(exc))
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            (target_root / _ORIGINAL_SEGMENTATION_PROVENANCE).write_text(
                json.dumps(provenance, indent=2), encoding="utf-8")
            logger.warning("original_segmentation event=geometry_rejected: %s", exc)
            return None
        out_path = target_root / filenames[index]
        if out_path.exists():
            raise ValueError(f"RTSTRUCT_AMBIGUOUS_ROI_NAME: refusing to replace {out_path}")
        try:
            sitk.WriteImage(sitk_mask, str(out_path), useCompression=True)
        except Exception as exc:
            logger.debug("Failed to write manual segmentation mask %s: %s", out_path, exc)
            record_skip(roi_number, roi_name, "ROI_MASK_WRITE_FAILED")
            continue
        manifest["structures"].append(
            {
                "roi_name": roi_name,
                **({"roi_number": roi_number} if index in colliding else {}),
                "mask": str(out_path.relative_to(seg_root)),
                "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                "size_bytes": out_path.stat().st_size,
            }
        )

    if manifest["structures"]:
        manifest_written = True
        try:
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except Exception as exc:
            manifest_written = False
            logger.warning("Failed to write segmentation manifest for %s: %s", log_root, exc)
        provenance_path = target_root / _ORIGINAL_SEGMENTATION_PROVENANCE
        if manifest_written and provenance is not None:
            try:
                provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning(
                    "Failed to record original-segmentation provenance for %s: %s",
                    log_root,
                    exc,
                )
                provenance_path.unlink(missing_ok=True)
        else:
            provenance_path.unlink(missing_ok=True)
        return manifest
    if omissions and colliding:
        write_omissions()
    (target_root / _ORIGINAL_SEGMENTATION_PROVENANCE).unlink(missing_ok=True)
    return None


def _export_original_segmentation(
    course: CourseOutput,
    overwrite: bool,
) -> Optional[dict]:
    return _export_original_segmentation_from_paths(
        rs_path=course.rs_path,
        primary_nifti=course.primary_nifti,
        dicom_ct_dir=course.dirs.dicom_ct,
        segmentation_original_dir=course.dirs.segmentation_original,
        log_root=course.dirs.root,
        overwrite=overwrite,
    )


def _index_series_dataset(
    path: Path,
    ds: Dataset,
    series_index: Dict[tuple[str, str], List[Path]],
    registrations: Dict[str, List[Dict[str, object]]],
    series_meta: Dict[tuple[str, str], Dict[str, object]],
) -> None:
    """Add one already-read DICOM dataset to series and REG indexes."""
    modality = str(getattr(ds, "Modality", "") or "")
    patient_id = str(get(ds, (0x0010, 0x0020), "")) or ""
    series_uid = str(get(ds, (0x0020, 0x000E), "")) or ""
    if patient_id and series_uid:
        series_index.setdefault((patient_id, series_uid), []).append(path)
        meta = series_meta.setdefault((patient_id, series_uid), {})
        if "modality" not in meta and modality:
            meta["modality"] = modality
    if modality != "REG" or not patient_id:
        return
    reg_item: Dict[str, object] = {
        "path": path,
        "for_uids": set(),
        "referenced_series": set(),
        "series_by_for": {},
    }

    def _add_for(uid: str | None) -> None:
        if uid:
            cast(set, reg_item["for_uids"]).add(uid)

    def _add_series(series_uid_ref: str | None, for_uid: str | None = None) -> None:
        if not series_uid_ref:
            return
        cast(set, reg_item["referenced_series"]).add(series_uid_ref)
        if for_uid:
            series_by_for = cast(
                Dict[str, set[str]], reg_item.setdefault("series_by_for", {})
            )
            series_by_for.setdefault(for_uid, set()).add(series_uid_ref)

    try:
        for ref_for in getattr(ds, "ReferencedFrameOfReferenceSequence", []) or []:
            for_uid = str(getattr(ref_for, "FrameOfReferenceUID", "") or "")
            _add_for(for_uid)
            for study in getattr(ref_for, "RTReferencedStudySequence", []) or []:
                for series in getattr(study, "RTReferencedSeriesSequence", []) or []:
                    _add_series(
                        str(getattr(series, "SeriesInstanceUID", "") or ""),
                        for_uid,
                    )

        for reg_seq in getattr(ds, "RegistrationSequence", []) or []:
            reg_for_uid = str(getattr(reg_seq, "FrameOfReferenceUID", "") or "")
            _add_for(reg_for_uid)
            for ref_study in getattr(reg_seq, "ReferencedStudySequence", []) or []:
                for ref_series in getattr(ref_study, "ReferencedSeriesSequence", []) or []:
                    _add_series(
                        str(getattr(ref_series, "SeriesInstanceUID", "") or ""),
                        reg_for_uid,
                    )

        for ref_series in getattr(ds, "ReferencedSeriesSequence", []) or []:
            _add_series(str(getattr(ref_series, "SeriesInstanceUID", "") or ""))

        for other_study in (
            getattr(ds, "StudiesContainingOtherReferencedInstancesSequence", []) or []
        ):
            for ref_series in getattr(other_study, "ReferencedSeriesSequence", []) or []:
                _add_series(str(getattr(ref_series, "SeriesInstanceUID", "") or ""))
    except Exception as exc:
        logger.debug("Failed indexing registration %s: %s", path, exc)
        return

    registrations.setdefault(patient_id, []).append(reg_item)


def _index_series_and_registrations(
    dicom_root: Path,
    patient_ids: Optional[Iterable[str]] = None,
    max_workers: Optional[int] = None,
) -> tuple[Dict[tuple[str, str], List[Path]], Dict[str, List[Dict[str, object]]]]:
    """Walk ``dicom_root`` (cohort-scoped when ``patient_ids`` is given) once and
    build the series index, registration index, and per-series modality metadata
    used to attach related (non-course) series/REGs to a course.

    ``max_workers`` controls how many threads read DICOM headers concurrently
    (defaults to ``utils.DEFAULT_INDEX_WORKERS``; ``max_workers=1`` reproduces
    the exact single-threaded behaviour). Only the per-file reads are
    parallelized; the assembly loop below still runs single-threaded, in the
    SAME order the files were discovered in, so the result does not depend on
    thread completion order.
    """
    series_index: Dict[tuple[str, str], List[Path]] = {}
    registrations: Dict[str, List[Dict[str, object]]] = {}
    series_meta: Dict[tuple[str, str], Dict[str, object]] = {}

    paths: List[Path] = []
    for base, _, files in _scoped_walk(dicom_root, patient_ids):
        for name in files:
            if not name.lower().endswith('.dcm'):
                continue
            paths.append(Path(base) / name)

    paths.sort(key=str)
    workers = max_workers if max_workers is not None else DEFAULT_INDEX_WORKERS
    datasets = parallel_map_files(paths, read_dicom, workers)

    for p, ds in zip(paths, datasets):
        if ds is None:
            continue
        _index_series_dataset(p, ds, series_index, registrations, series_meta)
    return series_index, registrations, series_meta

def _create_summed_plan(plan_files: List[Path], total_dose_gy: float | None = None) -> tuple[pydicom.dataset.FileDataset, list[pydicom.dataset.FileDataset], list[str]]:
    """Build an evaluation-only plan sum dataset that references all source RTPLANs."""

    if not plan_files:
        raise ValueError("No plan files to sum")

    plan_datasets: list[pydicom.dataset.FileDataset] = [
        pydicom.dcmread(str(path), stop_before_pixels=False)
        for path in plan_files
    ]

    if any(approval_status(ds) != "APPROVED" for ds in plan_datasets):
        raise ValueError("Plan accumulation requires APPROVED source RTPLANs")
    base_plan = plan_datasets[0]
    plan_sum = copy.deepcopy(base_plan)

    for _ds in plan_datasets:
        _cls = str(getattr(_ds, "SOPClassUID", "") or "")
        if is_private_plan_profile(_cls):
            raise PlanSummationUnsupportedError(
                "cannot synthesise a plan sum from vendor-profile source plan "
                f"{getattr(_ds, 'SOPInstanceUID', '?')} ({plan_profile_name(_cls)}); "
                "retain the source plans separately"
            )

    now = datetime.datetime.now()
    plan_sum.SeriesInstanceUID = generate_uid()
    plan_sum.SOPInstanceUID = generate_uid()
    if getattr(plan_sum, "file_meta", None) is not None:
        plan_sum.file_meta.MediaStorageSOPInstanceUID = plan_sum.SOPInstanceUID
    plan_sum.InstanceCreationDate = now.strftime("%Y%m%d")
    plan_sum.InstanceCreationTime = now.strftime("%H%M%S")
    plan_sum.SeriesDescription = f"Plan Sum ({len(plan_files)} plans)"

    def _suffix(value: Optional[str], suffix: str, limit: Optional[int] = None) -> Optional[str]:
        if not value:
            return value
        new_val = f"{value}{suffix}"
        if limit is not None and len(new_val) > limit:
            return new_val[:limit]
        return new_val

    if hasattr(plan_sum, "RTPlanLabel"):
        plan_sum.RTPlanLabel = _suffix(str(getattr(plan_sum, "RTPlanLabel", "")), "_SUM", limit=16) or "PLAN_SUM"
    if hasattr(plan_sum, "RTPlanName"):
        plan_sum.RTPlanName = _suffix(str(getattr(plan_sum, "RTPlanName", "")), "_SUM", limit=64) or "PlanSum"
    if hasattr(plan_sum, "RTPlanDescription"):
        plan_sum.RTPlanDescription = f"Summation of {len(plan_files)} plans generated on {now.isoformat()}"

    if hasattr(plan_sum, "PlanIntent"):
        plan_sum.PlanIntent = "REVIEW"
    if hasattr(plan_sum, "PlanStatus"):
        plan_sum.PlanStatus = "UNPLANNED"
    if hasattr(plan_sum, "ApprovalStatus"):
        plan_sum.ApprovalStatus = "UNAPPROVED"

    beam_mappings: dict[str, dict[int, int]] = {}
    new_beams: list[Dataset] = []
    new_beam_number = 1
    for plan_index, ds_plan in enumerate(plan_datasets):
        plan_uid = str(getattr(ds_plan, "SOPInstanceUID", ""))
        if not plan_uid:
            plan_uid = generate_uid()
            ds_plan.SOPInstanceUID = plan_uid
        beam_mappings.setdefault(plan_uid, {})
        for beam in getattr(ds_plan, "BeamSequence", []) or []:
            beam_copy = copy.deepcopy(beam)
            try:
                original_number = int(getattr(beam_copy, "BeamNumber", new_beam_number))
            except Exception:
                original_number = new_beam_number
            beam_copy.BeamNumber = new_beam_number
            beam_mappings[plan_uid][original_number] = new_beam_number

            beam_name = str(getattr(beam_copy, "BeamName", "") or "")
            suffix = f"_P{plan_index + 1}"
            if beam_name:
                new_name = beam_name + suffix
            else:
                new_name = f"BEAM{new_beam_number:02d}{suffix}"
            if len(new_name) > 16:
                new_name = new_name[:16]
            beam_copy.BeamName = new_name

            new_beams.append(beam_copy)
            new_beam_number += 1
    if new_beams:
        plan_sum.BeamSequence = Sequence(new_beams)
        plan_sum.NumberOfBeams = len(new_beams)

    total_fractions = 0
    for ds_plan in plan_datasets:
        for fg in getattr(ds_plan, "FractionGroupSequence", []) or []:
            val = getattr(fg, "NumberOfFractionsPlanned", None)
            if val not in (None, ""):
                try:
                    total_fractions += int(val)
                except Exception:
                    continue
    if total_fractions <= 0:
        total_fractions = len(plan_datasets)

    fg_dataset = Dataset()
    fg_dataset.FractionGroupNumber = 1
    fg_dataset.NumberOfFractionsPlanned = int(total_fractions)
    fg_dataset.NumberOfBeams = len(new_beams)
    fg_dataset.ReferencedBeamSequence = Sequence()

    ref_beam_items: list[Dataset] = []
    for ds_plan in plan_datasets:
        plan_uid = str(ds_plan.SOPInstanceUID)
        mapping = beam_mappings.get(plan_uid, {})
        for beam in getattr(ds_plan, "BeamSequence", []) or []:
            ref_item = Dataset()
            original_number = int(getattr(beam, "BeamNumber", 0) or 0)
            new_number = mapping.get(original_number)
            if new_number is None:
                continue
            ref_item.ReferencedBeamNumber = new_number
            if hasattr(beam, "BeamMeterset") and beam.BeamMeterset not in (None, ""):
                try:
                    ref_item.BeamMeterset = float(beam.BeamMeterset)
                except Exception:
                    pass
            if hasattr(beam, "BeamDose") and beam.BeamDose not in (None, ""):
                try:
                    ref_item.BeamDose = float(beam.BeamDose)
                except Exception:
                    pass
            ref_beam_items.append(ref_item)
    fg_dataset.ReferencedBeamSequence = Sequence(ref_beam_items)

    plan_sum.FractionGroupSequence = Sequence([fg_dataset])
    plan_sum.NumberOfFractionsPlanned = int(total_fractions)

    if total_dose_gy is not None:
        try:
            if hasattr(plan_sum, "DoseReferenceSequence") and plan_sum.DoseReferenceSequence:
                for dose_ref in plan_sum.DoseReferenceSequence:
                    if hasattr(dose_ref, "TargetPrescriptionDose"):
                        dose_ref.TargetPrescriptionDose = float(total_dose_gy)
        except Exception as exc:
            logger.warning("Failed to update prescription dose in plan sum: %s", exc)

    ref_plan_items: list[Dataset] = []
    for ds_plan in plan_datasets:
        item = Dataset()
        item.ReferencedSOPClassUID = str(getattr(ds_plan, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.481.5"))
        item.ReferencedSOPInstanceUID = str(ds_plan.SOPInstanceUID)
        mapping = beam_mappings.get(str(ds_plan.SOPInstanceUID), {})
        beam_refs: list[Dataset] = []
        for original_number, new_number in sorted(mapping.items()):
            ref_beam = Dataset()
            ref_beam.ReferencedBeamNumber = int(new_number)
            beam_refs.append(ref_beam)
        if beam_refs:
            item.ReferencedBeamSequence = Sequence(beam_refs)
        ref_plan_items.append(item)
    if ref_plan_items:
        plan_sum.ReferencedRTPlanSequence = Sequence(ref_plan_items)

    source_uid_order: list[str] = []
    for ds in plan_datasets:
        uid = str(ds.SOPInstanceUID)
        if uid and uid not in source_uid_order:
            source_uid_order.append(uid)

    return plan_sum, plan_datasets, source_uid_order


def _validated_dose_grid_geometry(
    dataset: Dataset,
    path: Path,
) -> dict[str, object]:
    """Return a validated physical-coordinate model for one RTDOSE grid."""
    try:
        rows = int(getattr(dataset, "Rows"))
        cols = int(getattr(dataset, "Columns"))
        frames = int(getattr(dataset, "NumberOfFrames", 1) or 1)
        spacing = np.asarray(getattr(dataset, "PixelSpacing"), dtype=float)
        origin = np.asarray(getattr(dataset, "ImagePositionPatient"), dtype=float)
        iop = np.asarray(getattr(dataset, "ImageOrientationPatient"), dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{path} lacks a complete RTDOSE spatial geometry") from exc
    if rows <= 0 or cols <= 0 or frames <= 0 or spacing.size != 2 or origin.size != 3 or iop.size != 6:
        raise ValueError(f"{path} has invalid RTDOSE dimensions or geometry lengths")
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError(f"{path} has invalid RTDOSE PixelSpacing")
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(iop)):
        raise ValueError(f"{path} has nonfinite RTDOSE geometry")
    row_cos = iop[:3]
    col_cos = iop[3:]
    if not np.isclose(np.linalg.norm(row_cos), 1.0, atol=1e-3) or not np.isclose(
        np.linalg.norm(col_cos), 1.0, atol=1e-3
    ) or abs(float(np.dot(row_cos, col_cos))) > 1e-3:
        raise ValueError(f"{path} has nonorthonormal ImageOrientationPatient")
    slice_cos = np.cross(row_cos, col_cos)
    if not np.isclose(np.linalg.norm(slice_cos), 1.0, atol=1e-3):
        raise ValueError(f"{path} has degenerate dose-grid slice orientation")
    dose_units = str(getattr(dataset, "DoseUnits", "") or "").strip().upper()
    dose_type = str(getattr(dataset, "DoseType", "") or "").strip().upper()
    try:
        dose_scaling = float(getattr(dataset, "DoseGridScaling"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{path} lacks a valid DoseGridScaling") from exc
    if dose_units != "GY" or dose_type != "PHYSICAL":
        raise ValueError(
            f"{path} must contain physical dose in Gy, not {dose_type!r}/{dose_units!r}"
        )
    if not np.isfinite(dose_scaling) or dose_scaling <= 0:
        raise ValueError(f"{path} has invalid DoseGridScaling")
    raw_offsets = getattr(dataset, "GridFrameOffsetVector", None)
    if raw_offsets is None:
        if frames != 1:
            raise ValueError(f"{path} lacks GridFrameOffsetVector for a multiframe RTDOSE")
        offsets = np.asarray([0.0], dtype=float)
    else:
        offsets = np.atleast_1d(np.asarray(raw_offsets, dtype=float))
        if offsets.shape != (frames,) or not np.all(np.isfinite(offsets)):
            raise ValueError(f"{path} has invalid GridFrameOffsetVector")
    if offsets.size and not np.isclose(offsets[0], 0.0, atol=1e-3):
        axial_identity = np.allclose(
            iop,
            np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            atol=1e-6,
        )
        if axial_identity and np.isclose(offsets[0], origin[2], atol=1e-3):
            offsets = offsets - origin[2]
        else:
            raise ValueError(
                f"{path} uses an unsupported GridFrameOffsetVector coordinate option"
            )
    if offsets.size > 1 and np.any(np.diff(offsets) == 0):
        raise ValueError(f"{path} has duplicate RTDOSE frame offsets")
    if offsets.size > 1 and np.all(np.diff(offsets) < 0):
        offsets = offsets[::-1]
    elif offsets.size > 1 and np.any(np.diff(offsets) < 0):
        raise ValueError(f"{path} has nonmonotonic RTDOSE frame offsets")
    frame_of_reference = str(getattr(dataset, "FrameOfReferenceUID", "") or "").strip()
    if not frame_of_reference:
        raise ValueError(f"{path} lacks FrameOfReferenceUID for dose accumulation")
    return {
        "rows": rows,
        "cols": cols,
        "frames": frames,
        "spacing": spacing,
        "origin": origin,
        "row_cos": row_cos,
        "col_cos": col_cos,
        "slice_cos": slice_cos,
        "offsets": offsets,
        "frame_of_reference": frame_of_reference,
    }


def _sum_doses_with_resample(
    dose_files: List[Path],
    plan_sum: pydicom.dataset.FileDataset,
    plan_datasets: list[pydicom.dataset.FileDataset],
    dose_weights: Optional[List[float]] = None,
) -> tuple[pydicom.dataset.FileDataset, list[pydicom.dataset.FileDataset], list[str]]:
    if not dose_files:
        raise ValueError("No dose files to sum")

    if not plan_datasets or any(approval_status(ds) != "APPROVED" for ds in plan_datasets):
        raise ValueError("Dose accumulation requires APPROVED source RTPLANs")
    approved_uids = {str(getattr(ds, "SOPInstanceUID", "") or "") for ds in plan_datasets}
    source_metadata = [_extract_dose_metadata(path) for path in dose_files]
    for item in source_metadata:
        refs = set(item["referenced_plan_uids"])
        if not refs or not refs <= approved_uids:
            raise ValueError("Dose accumulation includes a non-approved or unresolved plan reference")
    if any(item["summation_type"] == "BEAM" for item in source_metadata):
        refusal = (_beam_coverage_refusal([item.get("beam_coverage", []) for item in source_metadata],
                                             plan_datasets[0])
                   if len(plan_datasets) == 1 else "unresolved_beam_dose_coverage")
        if refusal:
            raise ValueError(refusal)
    explicit_delivered_weights = dose_weights is not None
    if dose_weights is None:
        dose_weights = [1.0] * len(dose_files)
    if len(dose_weights) != len(dose_files):
        raise ValueError("dose_weights must have one value per RTDOSE source")
    if any(
        not np.isfinite(float(weight)) or float(weight) <= 0 or float(weight) > 1
        for weight in dose_weights
    ):
        raise ValueError("dose_weights must be finite values in (0, 1]")

    ref_idx = 0
    best_resolution = float("inf")
    dose_headers: list[Dataset | None] = []
    dose_geometries: list[dict[str, object] | None] = []
    for i, path in enumerate(dose_files):
        try:
            header = read_dicom_header(str(path), stop_before_pixels=True)
            geometry = _validated_dose_grid_geometry(header, path)
            dose_headers.append(header)
            dose_geometries.append(geometry)
            offsets = np.asarray(geometry["offsets"], dtype=float)
            slice_spacing = float(np.median(np.abs(np.diff(offsets)))) if len(offsets) > 1 else 1.0
            spacing = np.asarray(geometry["spacing"], dtype=float)
            voxel_volume = float(spacing[0] * spacing[1] * slice_spacing)
            if voxel_volume < best_resolution:
                best_resolution = voxel_volume
                ref_idx = i
        except Exception as exc:
            logger.error("Dose grid validation failed for %s: %s", path, exc)
            dose_headers.append(None)
            dose_geometries.append(None)
    if not dose_headers or dose_headers[ref_idx] is None or dose_geometries[ref_idx] is None:
        raise ValueError("Could not validate any RTDOSE grid")
    frame_uids = {
        str(geometry["frame_of_reference"])
        for geometry in dose_geometries
        if geometry is not None
    }
    if len(frame_uids) != 1:
        raise ValueError(
            "Dose accumulation requires one shared FrameOfReferenceUID across all sources"
        )

    logger.info(
        "Using %s as dose-sum orientation and resolution reference",
        dose_files[ref_idx].name,
    )
    ds_ref = pydicom.dcmread(str(dose_files[ref_idx]), stop_before_pixels=False)
    ref_geometry = dose_geometries[ref_idx]
    assert ref_geometry is not None
    ref_pixels = ds_ref.pixel_array
    if ref_pixels.ndim == 2:
        ref_pixels = ref_pixels[None, ...]
    expected_ref_shape = (
        int(ref_geometry["frames"]),
        int(ref_geometry["rows"]),
        int(ref_geometry["cols"]),
    )
    if ref_pixels.shape != expected_ref_shape:
        raise ValueError(
            f"{dose_files[ref_idx]} pixel shape does not match its RTDOSE geometry"
        )
    if not np.allclose(
        np.asarray(ref_geometry["offsets"], dtype=float),
        np.asarray(
            _validated_dose_grid_geometry(ds_ref, dose_files[ref_idx])["offsets"],
            dtype=float,
        ),
        atol=1e-9,
        rtol=0.0,
    ):
        raise ValueError(
            f"{dose_files[ref_idx]} changed between RTDOSE header and pixel read"
        )

    origin_ref = np.asarray(ref_geometry["origin"], dtype=float)
    spacing_ref = np.asarray(ref_geometry["spacing"], dtype=float)
    row_cosines_ref = np.asarray(ref_geometry["row_cos"], dtype=float)
    col_cosines_ref = np.asarray(ref_geometry["col_cos"], dtype=float)
    slice_cosines_ref = np.asarray(ref_geometry["slice_cos"], dtype=float)

    projected_corners: list[np.ndarray] = []
    slice_spacings: list[float] = []
    for geometry in dose_geometries:
        assert geometry is not None
        source_origin = np.asarray(geometry["origin"], dtype=float)
        source_spacing = np.asarray(geometry["spacing"], dtype=float)
        source_row_cos = np.asarray(geometry["row_cos"], dtype=float)
        source_col_cos = np.asarray(geometry["col_cos"], dtype=float)
        source_slice_cos = np.asarray(geometry["slice_cos"], dtype=float)
        source_offsets = np.asarray(geometry["offsets"], dtype=float)
        if len(source_offsets) > 1:
            slice_spacings.append(float(np.min(np.abs(np.diff(source_offsets)))))
        row_extent = (int(geometry["rows"]) - 1) * source_spacing[0]
        col_extent = (int(geometry["cols"]) - 1) * source_spacing[1]
        for row_mm in (0.0, row_extent):
            for col_mm in (0.0, col_extent):
                for slice_mm in (float(source_offsets[0]), float(source_offsets[-1])):
                    point = (
                        source_origin
                        + row_mm * source_col_cos
                        + col_mm * source_row_cos
                        + slice_mm * source_slice_cos
                    )
                    delta = point - origin_ref
                    projected_corners.append(
                        np.asarray(
                            [
                                float(np.dot(delta, col_cosines_ref)),
                                float(np.dot(delta, row_cosines_ref)),
                                float(np.dot(delta, slice_cosines_ref)),
                            ]
                        )
                    )
    bounds = np.asarray(projected_corners, dtype=float)
    if bounds.size == 0 or not np.all(np.isfinite(bounds)):
        raise ValueError("Could not construct a finite union RTDOSE extent")
    slice_spacing = min(slice_spacings) if slice_spacings else 1.0
    output_spacing = np.asarray(
        [spacing_ref[0], spacing_ref[1], slice_spacing],
        dtype=float,
    )
    lower = np.floor(np.min(bounds, axis=0) / output_spacing) * output_spacing
    upper = np.ceil(np.max(bounds, axis=0) / output_spacing) * output_spacing
    output_shape = np.rint((upper - lower) / output_spacing).astype(int) + 1
    if np.any(output_shape <= 0):
        raise ValueError("Dose accumulation produced an invalid union grid shape")
    rows_ref, cols_ref = int(output_shape[0]), int(output_shape[1])
    output_origin = (
        origin_ref
        + lower[0] * col_cosines_ref
        + lower[1] * row_cosines_ref
        + lower[2] * slice_cosines_ref
    )
    output_offset_values = list(
        np.arange(int(output_shape[2]), dtype=np.float64) * slice_spacing
    )
    for geometry in dose_geometries:
        assert geometry is not None
        source_origin = np.asarray(geometry["origin"], dtype=float)
        source_slice_cos = np.asarray(geometry["slice_cos"], dtype=float)
        for source_offset in np.asarray(geometry["offsets"], dtype=float):
            frame_origin = source_origin + source_offset * source_slice_cos
            projected_offset = float(
                np.dot(frame_origin - output_origin, slice_cosines_ref)
            )
            if -1e-6 <= projected_offset <= upper[2] - lower[2] + 1e-6:
                output_offset_values.append(projected_offset)
    offsets_ref = np.asarray(
        sorted({round(value, 9) for value in output_offset_values}),
        dtype=np.float64,
    )
    frames_ref = len(offsets_ref)
    accumulated = np.zeros((frames_ref, rows_ref, cols_ref), dtype=np.float32)

    row_idx_ref = np.arange(rows_ref, dtype=np.float64)[:, None]
    col_idx_ref = np.arange(cols_ref, dtype=np.float64)[None, :]
    xy_ref = (
        output_origin[None, None, :]
        + row_idx_ref[:, :, None]
        * spacing_ref[0]
        * col_cosines_ref[None, None, :]
        + col_idx_ref[:, :, None]
        * spacing_ref[1]
        * row_cosines_ref[None, None, :]
    )
    source_dose_uids: list[str] = []
    for i, path in enumerate(dose_files):
        logger.debug("Resampling and adding dose %s with weight %.6g", path.name, dose_weights[i])
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=False)
            uid = str(getattr(ds, "SOPInstanceUID", "") or "")
            if uid and uid not in source_dose_uids:
                source_dose_uids.append(uid)
            geometry = dose_geometries[i]
            assert geometry is not None
            arr = ds.pixel_array.astype("float32")
            if arr.ndim == 2:
                arr = arr[None, ...]
            expected_shape = (
                int(cast(int, geometry["frames"])),
                int(cast(int, geometry["rows"])),
                int(cast(int, geometry["cols"])),
            )
            if arr.shape != expected_shape:
                raise ValueError("pixel shape does not match validated RTDOSE geometry")
            raw_offsets = np.atleast_1d(getattr(ds, "GridFrameOffsetVector", [0.]))
            if len(raw_offsets) > 1 and float(raw_offsets[0]) > float(raw_offsets[-1]):
                arr = arr[::-1, :, :]
            arr *= float(getattr(ds, "DoseGridScaling", 1.0)) * float(dose_weights[i])
            from .dvh_rotation import DoseGridCoordinates
            source = DoseGridCoordinates(ds)
            for frame_index, offset in enumerate(offsets_ref):
                points = xy_ref + offset * slice_cosines_ref
                index, supported = source.index(points)
                coords = np.moveaxis(index[..., ::-1], -1, 0)
                resampled = map_coordinates(arr, coords, order=1, mode="nearest", prefilter=False)
                resampled[~supported] = 0.0
                accumulated[frame_index] += resampled
            del ds, arr
        except Exception as exc:
            logger.error("Failed to resample dose %s: %s", path, exc)
            raise RuntimeError(f"Dose summation failed for {path}: {exc}") from exc


    max_dose = float(np.nanmax(accumulated)) if accumulated.size else 0.0
    if max_dose > 1000:
        scaling_factor = 10.0
    elif max_dose > 100:
        scaling_factor = 100.0
    else:
        scaling_factor = 1000.0

    accumulated = np.nan_to_num(accumulated, nan=0.0)
    accumulated_int = np.rint(accumulated * scaling_factor).astype("uint32")

    new_ds = copy.deepcopy(ds_ref)
    now = datetime.datetime.now()
    new_ds.SOPInstanceUID = generate_uid()
    new_ds.SeriesInstanceUID = generate_uid()
    new_ds.InstanceCreationDate = now.strftime("%Y%m%d")
    new_ds.InstanceCreationTime = now.strftime("%H%M%S")
    new_ds.SeriesDescription = f"Dose Sum ({len(dose_files)} plans)"
    if len(dose_files) > 1:
        new_ds.DoseSummationType = "MULTI_PLAN" if len(plan_datasets) > 1 else "PLAN"
    else:
        new_ds.DoseSummationType = str(getattr(new_ds, "DoseSummationType", "PLAN"))

    new_ds.BitsAllocated = 32
    new_ds.BitsStored = 32
    new_ds.HighBit = 31
    new_ds.PixelRepresentation = 0
    new_ds.Rows = rows_ref
    new_ds.Columns = cols_ref
    new_ds.NumberOfFrames = frames_ref
    new_ds.ImagePositionPatient = [float(value) for value in output_origin]
    new_ds.GridFrameOffsetVector = [float(value) for value in offsets_ref]
    if hasattr(new_ds, "SliceThickness"):
        new_ds.SliceThickness = float(slice_spacing)
    new_ds.DoseGridScaling = 1.0 / scaling_factor
    for tag in [(0x0028, 0x0106), (0x0028, 0x0107)]:
        if tag in new_ds:
            del new_ds[tag]
    if hasattr(new_ds, "PerFrameFunctionalGroupsSequence"):
        del new_ds.PerFrameFunctionalGroupsSequence

    fores = {str(getattr(d, "FrameOfReferenceUID", "")) for d in dose_headers if d and getattr(d, "FrameOfReferenceUID", None)}
    fores.discard("")
    if fores:
        if len(fores) > 1:
            logger.warning("Dose sum encountered multiple FrameOfReferenceUIDs: %s", sorted(fores))
        new_ds.FrameOfReferenceUID = sorted(fores)[0]

    new_ds.PixelData = accumulated_int.tobytes()

    ref_plan_items: list[Dataset] = []
    source_plan_datasets = plan_datasets or [plan_sum]
    for ds_plan in source_plan_datasets:
        item = Dataset()
        item.ReferencedSOPClassUID = str(getattr(ds_plan, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.481.5"))
        item.ReferencedSOPInstanceUID = str(ds_plan.SOPInstanceUID)
        ref_plan_items.append(item)
    new_ds.ReferencedRTPlanSequence = Sequence(ref_plan_items)

    ref_instances: list[Dataset] = []
    
    for uid in source_dose_uids:
        ref_item = Dataset()
        ref_item.ReferencedSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"
        ref_item.ReferencedSOPInstanceUID = uid
        ref_instances.append(ref_item)
        
    if ref_instances:
        new_ds.ReferencedInstanceSequence = Sequence(ref_instances)

    comment = (
        "Validated spatial dose sum with delivered-fraction weights."
        if explicit_delivered_weights
        else "Planned RTDOSE sum; delivery weights unavailable."
    )
    if hasattr(new_ds, "DoseComment"):
        new_ds.DoseComment = comment
    else:
        setattr(new_ds, "DoseComment", comment)
    

    return new_ds, [], source_dose_uids


def _read_rt_record_identity(path: Path) -> tuple[str, Path] | None:
    """Return ``(PatientID, path)`` for an RTRECORD, otherwise ``None``."""
    try:
        ds = read_dicom_header(
            str(path),
            stop_before_pixels=True,
            specific_tags=["PatientID", "Modality"],
            force=True,
        )
    except Exception:
        return None
    if str(getattr(ds, "Modality", "") or "").strip().upper() != "RTRECORD":
        return None
    patient_id = str(getattr(ds, "PatientID", "") or "").strip()
    return (patient_id, path) if patient_id else None


def _index_rt_files(
    root: Path,
    patient_ids: Optional[Iterable[str]] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, List[Path]]:
    """Index RTRECORD objects by PatientID using the DICOM Modality tag.

    RTRECORD files are not required to carry an ``RT`` filename prefix or a
    ``.dcm`` suffix. Discovery therefore reads every file returned by the
    symlink-aware scoped walk and trusts Modality, matching ``extract_rt``.
    """
    index = defaultdict(list)
    logger.info("Indexing RT treatment records in %s...", root)
    paths: List[Path] = []
    for base, _, files in _scoped_walk(root, patient_ids):
        paths.extend(Path(base) / fn for fn in files)
    paths.sort(key=str)
    workers = max_workers if max_workers is not None else DEFAULT_INDEX_WORKERS
    count = 0
    for row in parallel_map_files(paths, _read_rt_record_identity, workers):
        if row is None:
            continue
        patient_id, path = row
        index[patient_id].append(path)
        count += 1
    logger.info(
        "Indexed %d RTRECORD objects for %d patients from %d input files with %d worker(s)",
        count,
        len(index),
        len(paths),
        max(1, workers),
    )
    return index


def _input_tree_diagnostics(root: Path) -> tuple[int, list[str]]:
    """Count visible files and un-followed symlinked directories for an error."""
    file_count = 0
    symlinked_dirs: list[str] = []
    try:
        for base, dirs, files in os.walk(root, followlinks=False):
            file_count += len(files)
            for name in dirs:
                path = Path(base) / name
                try:
                    if path.is_symlink():
                        symlinked_dirs.append(str(path))
                except OSError:
                    continue
    except OSError:
        return file_count, symlinked_dirs
    return file_count, symlinked_dirs


def _raise_if_empty_organize_discovery(
    config: PipelineConfig,
    ct_index: dict,
    plans: list,
    doses: list,
    structs: list,
) -> None:
    """Fail loudly instead of materializing a successful empty manifest."""
    if ct_index or plans or doses or structs:
        return
    file_count, symlinked_dirs = _input_tree_diagnostics(config.dicom_root)
    if file_count == 0 and not symlinked_dirs:
        return
    likely_cause = (
        " The root contains symlinked directories that were not followed. Set "
        f"{FOLLOW_INPUT_SYMLINKS_ENV}=1 for an operator-approved symlinked cohort."
        if symlinked_dirs and not follow_input_symlinks()
        else " Check that the input root is the intended DICOM tree and that its files are readable DICOM objects."
    )
    raise OrganizeDiscoveryError(
        f"Organize discovered zero supported DICOM objects under {config.dicom_root} "
        f"({file_count} visible file(s)).{likely_cause} Refusing to write an empty manifest."
    )


def referenced_ct_series_uids(rtstruct_path: "Path | str") -> set:
    """Return the CT SeriesInstanceUIDs referenced by an RTSTRUCT.

    Walks ReferencedFrameOfReferenceSequence -> RTReferencedStudySequence ->
    RTReferencedSeriesSequence (the structure-set -> planning-image link). Returns an
    empty set when the file is unreadable or carries no such references (e.g. CT-only
    cohorts with no structure set), in which case the caller falls back to a heuristic.
    """
    uids: set = set()
    try:
        ds = read_dicom_header(str(rtstruct_path), stop_before_pixels=True, force=True)
    except Exception as exc:
        logger.warning("Could not read RTSTRUCT %s for CT reference: %s", rtstruct_path, exc)
        return uids
    for ref_for in getattr(ds, "ReferencedFrameOfReferenceSequence", []) or []:
        for study in getattr(ref_for, "RTReferencedStudySequence", []) or []:
            for series in getattr(study, "RTReferencedSeriesSequence", []) or []:
                uid = str(getattr(series, "SeriesInstanceUID", "") or "").strip()
                if uid:
                    uids.add(uid)
    return uids


def select_course_ct_series(
    ct_index: dict,
    patient_id: str,
    struct_source_path: "Path | str | None",
    course_study: Optional[str],
    *,
    require_reference: bool = False,
) -> Tuple[Optional[list], str]:
    """Select the planning CT series for a course and report how it was chosen.

    Returns ``(series_instances_or_None, status)``. For auto-OAR DVH the planning CT must
    be the CT the structure set was drawn on, i.e. the series referenced by the course's
    PRIMARY RTSTRUCT -- NOT merely the largest series in the study (verified: referenced
    CTs are frequently smaller than the largest series). Resolution order:

      - references resolve to exactly one indexed CT series -> that series ("referenced")
      - references resolve to several indexed CT series -> resolve every contour
        geometrically and select only a unique complete ROI series scope; otherwise
        report unresolved_multiseries_scope without choosing an arbitrary grid
      - RTSTRUCT HAS references but none resolve to an indexed CT series -> FAIL CLOSED:
        (None, "unresolved_reference"); the caller skips per-course CT so we never silently
        segment the wrong/largest CT against mismatched structures/dose
      - no RTSTRUCT / no references at all -> legacy largest-in-course-study heuristic via
        pick_primary_series ("fallback_largest"), or (None, "none") if unavailable

    The struct source path must be the ORIGINAL RTSTRUCT, not the per-course RS.dcm copy:
    copy-manager SOP dedup may skip materialising the root RS.dcm.
    """
    patient_studies = ct_index.get(patient_id) or {}

    refs: set = set()
    if struct_source_path:
        refs = referenced_ct_series_uids(struct_source_path)
    elif require_reference:
        return None, "missing_reference"

    if refs:
        resolved: list = []
        for series_map in patient_studies.values():
            for uid in refs:
                series = series_map.get(uid)
                if series:
                    resolved.append((uid, series))
        if len(resolved) == 1:
            return resolved[0][1], "referenced"
        if len(resolved) > 1:
            from .rtstruct_geometry import resolve_roi_scopes
            dataset = read_dicom_header(struct_source_path, stop_before_pixels=True)
            if not getattr(dataset, "ROIContourSequence", None):
                return None, "unresolved_multiseries_scope"
            images = [read_dicom_header(item.path, stop_before_pixels=True)
                      for _, instances in resolved for item in instances]
            scopes = resolve_roi_scopes(dataset, images)
            complete = {uid for result in scopes.values() if result.code is None
                        for uid in result.source_series_uids}
            if len(complete) == 1:
                uid = next(iter(complete))
                return next(instances for candidate, instances in resolved if candidate == uid), "referenced_geometry_scope"
            return None, "unresolved_multiseries_scope"
        return None, "unresolved_reference"

    if struct_source_path and require_reference:
        return None, "missing_reference"

    if course_study and course_study in patient_studies:
        series = pick_primary_series(patient_studies[course_study])
        if series:
            return series, "fallback_largest"
    return None, "none"


def _clear_course_ct_outputs(course_dirs, *, confirmed_constant=False) -> None:
    """Remove per-course CT-derived outputs (CT DICOM, CT NIfTI, auto-OAR TotalSegmentator).

    Called when NO planning CT is selected for a course (fail-closed unresolved reference, or
    no CT available). Without this, a resume/re-run over existing outputs could keep a prior
    WRONG CT in ``DICOM/CT`` and segment it into a wrong per-course OAR DVH for a course that
    must be skipped -- and resume hydration / metadata generation would treat the stale CT,
    NIfTI, and masks as valid. ``copy_ct_series`` already purges ``DICOM/CT`` on the success
    path, so this only matters for the no-CT branch.
    """
    force = confirmed_constant or os.environ.get(
        "RTPIPELINE_ALLOW_DESTRUCTIVE_CT_CLEAR", ""
    ).strip().lower() in ("1", "true", "yes")
    for d in (
        getattr(course_dirs, "dicom_ct", None),
        None if confirmed_constant else getattr(course_dirs, "nifti", None),
        getattr(course_dirs, "segmentation_totalseg", None),
    ):
        if d is None:
            continue
        p = Path(d)
        try:
            if p.is_dir() and any(p.iterdir()) and not force:
                logger.warning(
                    "_clear_course_ct_outputs: refusing to purge POPULATED %s for a "
                    "no-CT course (fail-safe against source/config errors, not a real "
                    "skip). Set RTPIPELINE_ALLOW_DESTRUCTIVE_CT_CLEAR=1 to override.", p)
                continue
            _clear_dir(p)
        except Exception as exc:
            logger.warning("Failed to clear stale per-course CT output %s: %s", d, exc)
        if confirmed_constant and p.is_dir() and any(p.iterdir()):
            raise OSError(f"Could not clear planning CT outputs for the constant reference: {p}")


def _remove_planning_ct_niftis(course: CourseOutput) -> None:
    """Remove publications owned by the planning series from the shared NIfTI directory."""
    nifti_dir = course.dirs.nifti
    if nifti_dir.is_symlink():
        raise OSError(f"Could not clear planning CT outputs through a symlink: {nifti_dir}")
    stems = set()
    if course.primary_nifti is not None:
        stems.add(_strip_nifti_base(course.primary_nifti))
    for sidecar in nifti_dir.glob("*.metadata.json"):
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            continue
        if isinstance(metadata, dict) and metadata.get("series_instance_uid") == course.planning_ct_series_uid:
            stems.add(sidecar.name.removesuffix(".metadata.json"))
    for stem in sorted(stems):
        for suffix in (".nii", ".nii.gz", ".metadata.json"):
            (nifti_dir / (stem + suffix)).unlink(missing_ok=True)


def _exclude_constant_planning_ct(course: CourseOutput) -> None:
    """Check each acquired voxel on the selected stack before it can supply a mask."""
    from pydicom.pixels import apply_modality_lut, iter_pixels

    kept = set(course.planning_ct_conversion.get("kept_sop_instance_uids") or ())
    seen = set()
    value = None
    slice_count = 0
    try:
        for path in sorted(course.dirs.dicom_ct.iterdir()):
            if not path.is_file() or path.suffix == ".age":
                continue
            dataset = pydicom.dcmread(path)
            if str(dataset.SeriesInstanceUID) != course.planning_ct_series_uid:
                return
            uid = str(dataset.SOPInstanceUID)
            if kept and uid not in kept:
                continue
            if uid in seen:
                return
            seen.add(uid)
            shared = getattr(dataset, "SharedFunctionalGroupsSequence", ())
            shared_transform = getattr(shared[0], "PixelValueTransformationSequence", ()) if shared else ()
            per_frame = getattr(dataset, "PerFrameFunctionalGroupsSequence", ())
            for index, pixels in enumerate(iter_pixels(dataset)):
                transforms = getattr(per_frame[index], "PixelValueTransformationSequence", ()) if per_frame else ()
                transform = transforms or shared_transform
                modality = apply_modality_lut(pixels, transform[0] if transform else dataset)
                first = float(modality.flat[0])
                if not np.isfinite(first) or (value is not None and first != value) or not np.all(modality == first):
                    return
                value = first
                slice_count += 1
    except (OSError, AttributeError, IndexError, TypeError, ValueError, RuntimeError, pydicom.errors.InvalidDicomError) as exc:
        logger.debug("Could not establish constant planning CT pixels for %s: %s", course.dirs.root, exc)
        return
    if value is None or (kept and seen != kept):
        return

    from .original_segmentation import original_export_entries, quarantine_original_export

    reason = "PLANNING_IMAGE_WITHOUT_ANATOMY"
    _remove_planning_ct_niftis(course)
    _clear_course_ct_outputs(course.dirs, confirmed_constant=True)
    for entry in original_export_entries(course.dirs.segmentation_original):
        quarantine_original_export(entry, reason)
    course.planning_ct_exclusion = {
        "reason_code": reason, "constant_value": value, "slice_count": slice_count,
    }
    course.primary_nifti = None
    course.planning_ct_series_uid = None
    course.planning_ct_status = "none"
    logger.info("%s: planning CT for %s has %d slices with value %s", reason, course.dirs.root, slice_count, value)



def _organize_checkpoint_dir(config: PipelineConfig) -> Path:
    return config.output_root / "_COURSES" / "patients"


def _organized_artifacts(course_dir):
    from .output_inventory import is_operational_path
    paths = []
    for name in ("DICOM", "DICOM_related", "MR", "NIFTI", "Segmentation_Original"):
        paths.extend(p for p in (course_dir / name).rglob("*")
                     if p.is_file() and p.suffix != ".age" and "_cropped" not in p.name
                     and not is_operational_path(p.relative_to(course_dir))
                     # MR radiomics publishes course-level tables and a legacy checkpoint.
                     and not (name == "MR" and p.parent == course_dir / name
                              and p.name in {"radiomics_mr.xlsx", "radiomics_mr.parquet",
                                             "radiomics_mr_checkpoint.parquet"})
                     # The NIfTI of an MR series is not organize's alone: where organize's
                     # best-effort conversion left none, the segmentation stage writes it
                     # (segmentation.py, MR series of a course). Counted here, that later
                     # file made the course's organize publication look stale; the next
                     # launch withdrew the manifest, reran organize and quarantined the course.
                     and not (name == "MR" and "NIFTI" in p.relative_to(course_dir).parts[1:-1])
                     and "Segmentation_TotalSegmentator" not in p.relative_to(course_dir).parts
                     and not any(part.startswith(".") for part in p.relative_to(course_dir).parts))
    for name in ("RP.dcm", "RD.dcm", "RS.dcm", "metadata/case_metadata.json", "metadata/case_metadata.xlsx",
                 "fractions.xlsx", "metadata/fractions_raw.xlsx"):
        path = course_dir / name
        if path.is_file():
            paths.append(path)
    return paths


_ORGANIZE_PROGRESS_CODE = ("organize.py", "organize_scale.py", "ct.py", "segmentation.py", "course_contract.py",
    "dicom_copy.py", "metadata.py", "rt_details.py", "prescription.py", "clinical_prescription.py",
    "ct_series_hygiene.py", "nifti_provenance.py", "nonuniform_ct_conversion.py",
    "original_segmentation.py", "rtstruct_geometry.py")


def validate_organized_course_progress(course_dir, *, verify_environment=True):
    from .artifact_progress import ArtifactItem, code_files, inventory
    course_dir = Path(course_dir)
    record = json.loads((course_dir / ".organize-progress.json").read_text())
    output = course_dir.parent.parent
    environment = None if verify_environment else record["environment"]
    item = ArtifactItem(output / "_COURSES/.organize-progress/items",
        str(course_dir.relative_to(output)), record["settings"], inventory(map(Path, record["sources"])),
        base=course_dir, code=code_files(*_ORGANIZE_PROGRESS_CODE), environment=environment)
    value = item.load()
    if value is None or set(value["artifacts"]) != {p.relative_to(course_dir).as_posix() for p in _organized_artifacts(course_dir)}:
        raise ValueError("Organized course item is missing or stale")
    return value


def _publish_course_progress_marker(course_dir, item):
    from .durable_progress import final_result_writer
    path = course_dir / ".organize-progress.json"
    value = {"sources": item.source_paths, "settings": item.settings, "environment": item.environment}
    try:
        if json.loads(path.read_text()) == value:
            return
    except (OSError, ValueError):
        pass
    final_result_writer(path, value)


def _write_json_atomic(path: Path, payload: object) -> None:
    from .artifact_progress import write_json
    write_json(path, payload, indent=2, sort_keys=True)


def _validate_and_publish_case_metadata(
    course_dir: Path, case_metadata: dict[str, object]
) -> None:
    """Validate hidden candidate bytes before publishing the course contract."""

    metadata_dir = course_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    published = metadata_dir / "case_metadata.json"
    candidate = metadata_dir / f".case_metadata.{os.getpid()}.candidate.json"

    candidate.unlink(missing_ok=True)
    _write_json_atomic(candidate, case_metadata)
    try:
        contract_data = case_metadata.get("course_contract")
        if not isinstance(contract_data, dict):
            raise CourseContractError("candidate course metadata has no course_contract object")
        validate_course_contract(
            CourseContract(
                course_dir=course_dir.resolve(strict=False),
                metadata_path=candidate,
                data=contract_data,
            )
        )
        if published.is_file() and published.read_bytes() == candidate.read_bytes():
            candidate.unlink()
        else:
            os.replace(candidate, published)
        from .durable_progress import _fsync_dir
        _fsync_dir(metadata_dir)
        load_course_contract(course_dir)
    except BaseException:
        candidate.unlink(missing_ok=True)
        published.unlink(missing_ok=True)
        raise


def _record_expected_courses(config: PipelineConfig, patient_id: str, course_keys: List[str]) -> None:
    _write_json_atomic(
        _organize_checkpoint_dir(config) / f"{patient_id}.expected.json",
        {"patient": patient_id, "courses": sorted(set(course_keys))},
    )


def _course_done_path(config: PipelineConfig, patient_id: str, course_key: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(course_key))
    return _organize_checkpoint_dir(config) / patient_id / f"{safe}.done.json"


def _record_course_done(config: PipelineConfig, patient_id: str, course_key: str, course_dir: Path) -> None:
    _write_json_atomic(
        _course_done_path(config, patient_id, course_key),
        {"patient": patient_id, "course_key": str(course_key), "course_dir": str(course_dir)},
    )


def _remove_course_done(config: PipelineConfig, patient_id: str, course_key: str) -> None:
    _course_done_path(config, patient_id, course_key).unlink(missing_ok=True)


def _convert_one_related_series(
    nifti_dir: Path,
    series_subdir: Path,
    config: PipelineConfig,
    *,
    name_suffix: Optional[str] = None,
    default_modality: str = "CT",
) -> Optional[Path]:
    """Convert one DICOM_related series to NIfTI with a contract-complete sidecar.

    Every NIfTI sidecar must carry the NIfTI-derived provenance the course
    contract requires (nifti_geometry, nifti_sha256). An earlier inline
    version of this loop wrote sidecars without those keys, which
    quarantined multi-series courses at contract validation.

    Derived names collide across distinct series (same description and
    thickness within one study), so a name owned by a different series is
    never overwritten: the conversion disambiguates with a numeric suffix,
    mirroring _ensure_ct_nifti. Overwriting would corrupt the planning-CT
    artifact and fail the next contract gate with stale provenance instead.

    Reuse requires bytes matching the sidecar's publication digest. Returns
    the NIfTI path, or None when conversion produced nothing.
    """
    base_name = _derive_nifti_name(series_subdir)
    if name_suffix and not base_name.endswith(name_suffix):
        base_name = f"{base_name}_{name_suffix}"
    series_metadata = _collect_series_metadata(series_subdir)
    series_uid = series_metadata.get("series_instance_uid")
    from .artifact_progress import ArtifactItem, code_files, inventory, staged_file, write_json
    progress = ArtifactItem(nifti_dir / ".conversion-progress", ["related", str(series_subdir), name_suffix],
        {"command": getattr(config, "dcm2niix_cmd", "dcm2niix"),
         "activation": getattr(config, "conda_activate", None), "modality": default_modality},
        inventory(p for p in series_subdir.rglob("*") if p.is_file()), base=nifti_dir,
        code=code_files("organize.py", "segmentation.py", "nifti_provenance.py"))
    cached = progress.load_with_sidecar()
    if cached is not None:
        target = nifti_dir / cached["target"]
        write_json(target.with_name(target.name.removesuffix(".nii.gz") + ".metadata.json"), cached["sidecar"], indent=2)
        return target
    candidate = base_name
    suffix_counter = 1
    while True:
        target = nifti_dir / f"{candidate}.nii.gz"
        meta_path = nifti_dir / f"{candidate}.metadata.json"
        if meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
            if isinstance(existing, dict) and existing.get("series_instance_uid") == series_uid:
                break
        if not target.exists():
            break
        suffix_counter += 1
        candidate = f"{base_name}_{suffix_counter}"

    target_path = nifti_dir / f"{candidate}.nii.gz"
    tmp_out = nifti_dir / f".tmp_{series_subdir.name}"
    # NB-4: a leftover staging dir from a crashed run must not influence
    # converter output selection; clear it as _ensure_ct_nifti does.
    if tmp_out.exists():
        shutil.rmtree(tmp_out, ignore_errors=True)
    tmp_out.mkdir(parents=True, exist_ok=True)
    generated = run_dcm2niix(config, series_subdir, tmp_out)
    if generated is None:
        shutil.rmtree(tmp_out, ignore_errors=True)
        return None
    with staged_file(target_path) as temporary:
        shutil.copy2(generated, temporary)
        sitk.ReadImage(str(temporary))
    metadata = dict(series_metadata)
    nifti_provenance.annotate(
        metadata,
        target_path,
        series_subdir,
        regenerated=True,
        default_modality=default_modality,
    )
    meta_path = nifti_dir / f"{candidate}.metadata.json"
    write_json(meta_path, metadata, indent=2)
    progress.commit_artifacts([target_path, meta_path], target=target_path.name, sidecar=metadata)
    shutil.rmtree(tmp_out, ignore_errors=True)
    return target_path


def _completed_patients(config: PipelineConfig) -> Dict[str, List[dict]]:
    """Patients whose every discovered course already has a completion record."""
    root = _organize_checkpoint_dir(config)
    if not root.is_dir():
        return {}
    complete: Dict[str, List[dict]] = {}
    for expected_file in sorted(root.glob("*.expected.json")):
        try:
            expected = json.loads(expected_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        patient_id = str(expected.get("patient") or "")
        wanted = ["".join(ch if ch.isalnum() else "_" for ch in str(c))[:64]
                  for c in (expected.get("courses") or [])]
        if not patient_id or not wanted:
            continue
        done_dir = root / patient_id
        if not done_dir.is_dir():
            continue
        done: Dict[str, dict] = {}
        for done_file in done_dir.glob("*.done.json"):
            try:
                entry = json.loads(done_file.read_text(encoding="utf-8"))
                path = Path(entry["course_dir"])
                relative = path.resolve().relative_to(config.output_root.resolve())
                if len(relative.parts) != 2 or relative.parts[0] != patient_id:
                    continue
                validate_organized_course_progress(path)
            except Exception:
                continue
            key = "".join(ch if ch.isalnum() else "_" for ch in str(entry.get("course_key") or ""))[:64]
            if key:
                done[key] = entry
        if all(key in done for key in wanted):
            complete[patient_id] = [done[key] for key in wanted]
    return complete


def _reconcile_published_plan_dispositions(validated_outputs, source_dispositions):
    """Return reconciled rows without mutating inputs or artifact provenance."""
    source_dispositions = dict(source_dispositions)
    source_dispositions["plans"] = [dict(row) for row in source_dispositions["plans"]]
    published_plans = {}
    ambiguous = set()
    for co in validated_outputs:
        for item in co.selected_plan_contract or []:
            identity = (str(co.patient_id), str(item.get("sop_instance_uid") or ""))
            if not identity[1]:
                continue
            if identity in published_plans and published_plans[identity] != str(co.course_id):
                ambiguous.add(identity)
            else:
                published_plans[identity] = str(co.course_id)
    for row in source_dispositions["plans"]:
        if row["disposition_type"] != "course_member":
            continue
        identity = (row["patient"], row["plan_uid"])
        if identity in ambiguous:
            row.pop("course_id", None)
            row.update(disposition_type="technical_hold", reason_code="COURSE_PUBLICATION_AMBIGUOUS", clinical_exclusion=False)
        elif identity in published_plans:
            row["course_id"] = published_plans[identity]
        else:
            row.pop("course_id", None)
            row.update(disposition_type="technical_hold", reason_code="COURSE_NOT_PUBLISHED", clinical_exclusion=False)
    return source_dispositions


@organize_process_resources
@organize_read_cache
def organize_and_merge(
    config: PipelineConfig,
    *,
    metadata_snapshot: dict | None = None,
) -> List[CourseOutput]:
    """End-to-end RT organization and course merging according to config."""
    config.ensure_dirs()

    clinical_record_index = None
    clinical_source_path = getattr(
        config, "clinical_prescription_records_path", None
    )
    if clinical_source_path is not None:
        clinical_record_index = load_kopernik_treatment_records(
            Path(clinical_source_path)
        )
        logger.info(
            "Loaded %d auditable clinical treatment record(s) from %s",
            clinical_record_index.row_count,
            clinical_record_index.source_path,
        )

    copy_config = DicomCopyConfig(
        dedup_by_sop_uid=getattr(config, "dicom_copy_dedup_by_sop_uid", True),
        use_hardlinks=getattr(config, "dicom_copy_use_hardlinks", True),
        verify_checksum=getattr(config, "dicom_copy_verify_checksum", False),
        cache_headers=getattr(config, "dicom_copy_cache_headers", True),
        cache_dir=config.output_root / "_CACHE",
    )
    copy_manager = DicomCopyManager(copy_config, config.output_root)
    logger.info(
        "Copy manager initialized: dedup=%s, hardlinks=%s, verify=%s, cache=%s",
        copy_config.dedup_by_sop_uid,
        copy_config.use_hardlinks,
        copy_config.verify_checksum,
        copy_config.cache_headers,
    )

    scope_ids = list(getattr(config, "discover_patient_ids", []) or []) or None
    if scope_ids:
        logger.info("Organize discovery scoped to %d cohort patient(s)", len(scope_ids))


    index_workers = DEFAULT_INDEX_WORKERS
    logger.info("Organize source-header scan using %d thread worker(s)", index_workers)
    patient_series_layout = _looks_like_patient_series_layout(config.dicom_root)
    if patient_series_layout:
        logger.info(
            "Detected a patient/series directory shape; scanning RT and registration objects because "
            "directory shape alone does not establish a CT-only cohort"
        )
    series_index: Dict[tuple[str, str], List[Path]] = {}
    registrations_index: Dict[str, List[Dict[str, object]]] = {}
    series_meta: Dict[tuple[str, str], Dict[str, object]] = {}

    def _collect_series_dataset(path: Path, ds: Dataset) -> None:
        _index_series_dataset(
            path,
            ds,
            series_index,
            registrations_index,
            series_meta,
        )

    source_fingerprint = source_scope_fingerprint(config.dicom_root, scope_ids)
    discovery = extract_rt_with_records(
        config.dicom_root,
        scope_ids,
        max_workers=index_workers,
        metadata_snapshot=metadata_snapshot,
        include_ct_index=True,
        dataset_callback=_collect_series_dataset,
    )
    if len(discovery) == 5:
        plans, doses, structs, rt_file_index, ct_index = discovery
    else:
        plans, doses, structs, rt_file_index = discovery
        ct_index = index_ct_series(config.dicom_root, scope_ids, max_workers=index_workers)
        series_index, registrations_index, series_meta = _index_series_and_registrations(
            config.dicom_root,
            scope_ids,
            max_workers=index_workers,
        )
    record_paths = [path for paths in rt_file_index.values() for path in paths]
    delivery_reference_audit = _delivery_reference_audit(
        record_paths,
        [plan.sop_instance_uid for plan in plans],
    )
    plan_uids_by_patient: Dict[str, list[str]] = defaultdict(list)
    for indexed_plan in plans:
        plan_uids_by_patient[indexed_plan.patient_id].append(indexed_plan.sop_instance_uid)
    delivery_reference_audit_by_patient = {
        patient_id: _delivery_reference_audit(
            paths,
            plan_uids_by_patient.get(patient_id, []),
            log_warnings=False,
        )
        for patient_id, paths in rt_file_index.items()
    }
    logger.info(
        "Organize delivery-reference summary: %d RTRECORD(s), %d unresolved plan reference(s), %d unresolved plan UID(s)",
        len(record_paths),
        delivery_reference_audit["unresolved_reference_count"],
        len(delivery_reference_audit["unresolved_plan_uids"]),
    )
    linked_sets = link_rt_sets(plans, doses, structs)
    courses = group_by_course(linked_sets, config.merge_criteria, config.max_days_between_plans)
    if not courses:
        _raise_if_empty_organize_discovery(config, ct_index, plans, doses, structs)

    planned_struct_uids = {
        plan.referenced_struct_sop for plan in plans if plan.referenced_struct_sop
    }
    linked_struct_uids = {
        item.struct.sop_instance_uid for item in linked_sets if item.struct is not None
    }
    unsupported_target_structs = sorted(
        struct.sop_instance_uid
        for struct in structs
        if struct.sop_instance_uid in planned_struct_uids
        and has_target_volumes(struct.roi_names)
        and struct.sop_instance_uid not in linked_struct_uids
    )
    if unsupported_target_structs:
        logger.error(
            "Course inclusion QC: %d target-bearing plan-referenced RTSTRUCT(s) had no resolvable "
            "RTDOSE→RTPLAN link and cannot be fabricated as courses. Examples: %s",
            len(unsupported_target_structs),
            ", ".join(unsupported_target_structs[:10]),
        )

    target_valid_courses: Dict[Tuple[str, str], List[LinkedSet]] = {}
    decline_reasons: dict[tuple[str, str], str] = {}
    for course_identity, items in courses.items():
        patient_id, course_key = course_identity
        plan_paths = list(dict.fromkeys(item.plan.path for item in items))
        dose_paths = list(
            dict.fromkeys(item.dose.path for item in items if item.dose is not None)
        )
        try:
            struct_path = _authoritative_structure_source(items)
        except CourseTargetQCError as exc:
            logger.error("COURSE TARGET QC GATE: %s. Excluding this invalid course.", exc)
            for item in items:
                decline_reasons[(str(patient_id), item.plan.sop_instance_uid)] = "AUTHORITATIVE_RTSTRUCT_CONFLICT"
            continue
        exact_struct = next(
            (
                item.struct
                for item in items
                if item.struct is not None and item.struct.path == struct_path
            ),
            items[0].struct if items and items[0].struct is not None else None,
        )
        targets = target_volume_names(exact_struct.roi_names if exact_struct is not None else [])
        if not targets:
            for item in items:
                decline_reasons[(str(patient_id), item.plan.sop_instance_uid)] = (
                    "NO_RTSTRUCT_REFERENCE" if not item.plan.referenced_struct_sop
                    else "REFERENCED_RTSTRUCT_MISSING" if exact_struct is None
                    else "AUTHORITATIVE_RTSTRUCT_WITHOUT_TARGET"
                )
            if dose_paths:
                try:
                    validate_course_target_qc(
                        str(patient_id),
                        str(course_key),
                        plan_paths,
                        dose_paths,
                        struct_path,
                    )
                except CourseTargetQCError as exc:
                    logger.error("COURSE TARGET QC GATE: %s. Excluding this invalid course.", exc)
            else:
                logger.error(
                    "Course inclusion QC: excluding plan-only course %s/%s because its authoritative structure set has no target volumes",
                    patient_id,
                    course_key,
                )
            continue
        if not dose_paths:
            logger.warning(
                "Course inclusion QC: retaining target-bearing plan-only course %s/%s because no RTDOSE resolves to its plan(s)",
                patient_id,
                course_key,
            )
        logger.info(
            "Course target QC passed for %s/%s with %d target volume(s)",
            patient_id,
            course_key,
            len(targets),
        )
        target_valid_courses[course_identity] = items
    courses = target_valid_courses

    source_dispositions = build_source_plan_dispositions(
        plans, rt_file_index, courses, decline_reasons,
    )
    source_dispositions["discovery_scope_patient_ids"] = scope_ids
    source_dispositions["source_root"] = str(config.dicom_root.resolve())
    source_dispositions["source_scope_fingerprint"] = source_fingerprint
    source_dispositions["course_publication_status"] = "pending"
    write_source_plan_dispositions(config.output_root, source_dispositions)

    from .artifact_progress import ArtifactItem, code_files, inventory
    from .durable_progress import final_result_writer, file_sha256
    from .meta import _source_candidate_paths
    discovered_bytes = inventory(_source_candidate_paths(config.dicom_root, scope_ids), config.dicom_root)
    progress_directory = config.output_root / "_COURSES/.organize-progress"
    progress_directory.mkdir(parents=True, exist_ok=True)
    from .durable_progress import _fsync_dir
    _fsync_dir(progress_directory.parent)
    final_result_writer(progress_directory / "discovery.json",
                        {"sources": discovered_bytes})
    course_progress = {}

    def _unpack_course(value, course_dir):
        value = dict(value)
        value["dirs"] = build_course_dirs(course_dir)
        for key in ("rp_path", "rd_path", "rs_path", "primary_nifti"):
            if value[key] is not None:
                value[key] = Path(value[key])
        value["related_dicom"] = [Path(path) for path in value["related_dicom"]]
        return CourseOutput(**value)

    def _materialized(function, *args):
        from dataclasses import asdict
        from .extraction_progress import scientific
        result = function(*args)
        if result is not None:
            item = course_progress[result.dirs.root].phase
            if item.load() is None:
                if result.planning_ct_series_uid is not None and result.planning_ct_status != "ct_only":
                    _exclude_constant_planning_ct(result)
                full = course_progress[result.dirs.root]
                if inventory(map(Path, full.source_paths)) != full.source_manifest:
                    raise OrganizeDiscoveryError("Source bytes changed during course materialization")
                artifacts = [path for path in _organized_artifacts(result.dirs.root)
                    if path.relative_to(result.dirs.root).parts[0] in {"DICOM", "DICOM_related", "MR", "NIFTI"}
                    or path.name in {"RP.dcm", "RD.dcm", "RS.dcm"}]
                item.commit_artifacts(artifacts, course_output=scientific(asdict(result)))
        return result

    def _progress_for(patient_id, course_dir, paths, studies=(), refs=(), frames=(), include_unregistered_mr=False):
        paths = set(map(Path, paths))
        paths.update(rt_file_index.get(patient_id, []))
        for study, series_map in (ct_index.get(patient_id) or {}).items():
            for uid, instances in series_map.items():
                if uid in refs or (not refs and study in studies):
                    paths.update(instance.path for instance in instances)
        if include_unregistered_mr:
            for (pid, uid), candidates in series_index.items():
                if pid == patient_id and str(series_meta.get((pid, uid), {}).get("modality", "")).upper() == "MR":
                    paths.update(candidates)
        for reg in registrations_index.get(patient_id, []):
            if frames and reg.get("for_uids") and not set(frames).intersection(reg["for_uids"]):
                continue
            paths.add(Path(reg["path"]))
            for uid in reg.get("referenced_series", []):
                paths.update(series_index.get((patient_id, uid), []))
        if clinical_source_path:
            paths.add(Path(clinical_source_path))
        settings = {key: getattr(config, key, None) for key in (
            "merge_criteria", "max_days_between_plans", "max_total_dose_gy",
            "allow_ct_only_courses", "dcm2niix_cmd", "conda_activate", "planning_ct_stack_overrides")}
        settings["concurrent_components"] = _concurrent_components_binding(paths)
        source_bytes = inventory(paths)
        item = ArtifactItem(config.output_root / "_COURSES/.organize-progress/items",
            str(course_dir.relative_to(config.output_root)), settings, source_bytes, base=course_dir,
            code=code_files(*_ORGANIZE_PROGRESS_CODE))
        item.phase = ArtifactItem(config.output_root / "_COURSES/.organize-progress/items",
            [str(course_dir.relative_to(config.output_root)), "materialize"], settings, source_bytes,
            base=course_dir, code=code_files(*_ORGANIZE_PROGRESS_CODE))
        item.source_paths = sorted(map(str, paths))
        item.source_manifest = source_bytes
        item.settings = settings
        from .extraction_progress import runtime_environment
        item.environment = runtime_environment()
        course_progress[course_dir] = item
        return item

    outputs: List[CourseOutput] = []

    existing_names: Dict[str, set[str]] = defaultdict(set)

    def _course_start(items: List[LinkedSet]) -> Optional[datetime.datetime]:
        return approved_course_start(items)

    raw_entries: List[Tuple[str, str, List[LinkedSet], Optional[datetime.datetime]]] = []
    for (pid, raw_key), items in courses.items():
        raw_entries.append((str(pid), str(raw_key), items, _course_start(items)))

    raw_entries.sort(
        key=lambda entry: (
            entry[0],
            entry[3].strftime("%Y%m%d") if entry[3] else "ZZZZZZZZ",
            entry[1],
        )
    )

    _expected_by_patient: Dict[str, List[str]] = defaultdict(list)
    for _pid, _raw_key, _items, _start in raw_entries:
        _expected_by_patient[_pid].append(_raw_key)
    for _pid, _keys in _expected_by_patient.items():
        _record_expected_courses(config, _pid, _keys)

    course_tasks: List[Tuple[str, str, List[LinkedSet], Dict[str, Optional[str] | Optional[datetime.datetime]]]] = []
    for pid, raw_key, items, start_dt in raw_entries:
        start_token = start_dt.strftime("%Y-%m") if start_dt else None
        dir_name = course_dir_name(start_token, raw_key, existing_names[pid])
        meta: Dict[str, Optional[str] | Optional[datetime.datetime]] = {
            "dir_name": dir_name,
            "start_token": start_token,
            "start_iso": start_dt.strftime("%Y-%m-%d") if start_dt else None,
            "start_dt": start_dt,
        }
        course_tasks.append((pid, raw_key, items, meta))

    def _process_course(
        patient_id: str,
        course_key_raw: str,
        items: list[LinkedSet],
        meta: Dict[str, Optional[str] | Optional[datetime.datetime]],
    ) -> CourseOutput:
        course_key = "".join(ch if ch.isalnum() else "_" for ch in str(course_key_raw))[:64]
        items_sorted = sorted(items, key=lambda it: it.plan.plan_date or "")
        authoritative_struct_path = _authoritative_structure_source(items_sorted)
        course_for_uids = {it.frame_of_reference_uid for it in items_sorted if it.frame_of_reference_uid}

        patient_root = config.output_root / patient_id
        ensure_dir(patient_root)
        course_id = str(meta.get("dir_name") or course_key)
        course_dir = patient_root / course_id
        course_dirs = build_course_dirs(course_dir)
        course_dirs.ensure()

        progress = _progress_for(patient_id, course_dir,
            [obj.path for it in items for obj in (it.plan, it.dose, it.struct) if obj is not None],
            studies={it.ct_study_uid for it in items},
            refs=referenced_ct_series_uids(authoritative_struct_path) if authoritative_struct_path else (),
            frames=course_for_uids)
        if config.resume and progress.load() is not None:
            hydrated = _hydrate_existing_course(patient_id, course_key, course_dir, meta)
            if hydrated and (
                os.environ.get("RTPIPELINE_CONCURRENT_COMPONENTS", "").strip()
                or hydrated.dose_classification.get("classification") == DECLARED_CONCURRENT_COMPONENTS
            ):
                declaration_warnings: List[str] = []
                declared = _declared_concurrent_doses(
                    approved_plan_paths(dict.fromkeys(it.plan.path for it in items)),
                    list(dict.fromkeys(it.dose.path for it in items if it.dose)),
                    list(dict.fromkeys(it.struct.path for it in items if it.struct)),
                    declaration_warnings,
                    treatment_record_paths=rt_file_index.get(patient_id, []),
                    course_plan_paths=list(dict.fromkeys(it.plan.path for it in items)),
                )
                unchanged_declaration = (
                    declared is not None
                    and hydrated.dose_classification.get("classification") == DECLARED_CONCURRENT_COMPONENTS
                    and declared.reason == hydrated.dose_classification.get("reason")
                )
                if not unchanged_declaration and (
                    declared is not None or declaration_warnings
                    or hydrated.dose_classification.get("classification") == DECLARED_CONCURRENT_COMPONENTS
                ):
                    hydrated = None
            if hydrated:
                source_audit = approval_audit(dict.fromkeys(item.plan.path for item in items))
                archived_audit = approval_audit([
                    course_dir / str(item["plan_path"])
                    for item in hydrated.course_contract.get("delivery", {}).get("per_plan", [])
                ])
                def approval_records(audit):
                    return sorted(audit["plans"], key=lambda item: item["sop_instance_uid"])
                if approval_records(source_audit) == approval_records(archived_audit):
                    return hydrated
                logger.warning("Source approval authority changed. Rebuilding %s/%s", patient_id, course_id)

        cached_phase = progress.phase.load() if config.resume else None
        if cached_phase is not None:
            return _unpack_course(cached_phase["course_output"], course_dir)

        primary_nifti: Optional[Path] = None
        planning_ct_conversion: dict[str, Any] = {}
        related_outputs: List[Path] = []
        seen_related: set[Path] = set()
        course_ct_series_uids: set[str] = set()
        planning_ct_series_uid: str | None = None

        rp_dst = course_dir / "RP.dcm"
        rd_dst = course_dir / "RD.dcm"
        rs_dst = course_dir / "RS.dcm"

        plan_paths: List[Path] = []
        dose_paths: List[Path] = []
        struct_candidates: List[Path] = []

        for it in items_sorted:
            if it.plan.path not in plan_paths:
                plan_paths.append(it.plan.path)
            if it.dose is not None and it.dose.path not in dose_paths:
                dose_paths.append(it.dose.path)
            if it.struct and it.struct.path not in struct_candidates:
                struct_candidates.append(it.struct.path)

        copied_plan_paths: dict[Path, Path] = {}
        copied_dose_paths: dict[Path, Path] = {}
        copied_struct_paths: dict[Path, Path] = {}
        copied_record_paths: dict[Path, Path] = {}
        for src in plan_paths:
            copied_plan_paths[src] = _copy_into(
                src, course_dirs.dicom_rtplan, copy_manager=copy_manager
            )
        for src in dose_paths:
            copied_dose_paths[src] = _copy_into(
                src, course_dirs.dicom_rtdose, copy_manager=copy_manager
            )
        for src in struct_candidates:
            copied_struct_paths[src] = _copy_into(
                src, course_dirs.dicom_rtstruct, copy_manager=copy_manager
            )
        for src in rt_file_index.get(patient_id, []):
            copied_record_paths[src] = _copy_into(
                src, course_dirs.dicom_related / "RTRECORD", copy_manager=copy_manager
            )

        all_plan_paths = list(plan_paths)
        all_dose_paths = list(dose_paths)
        plan_approval_audit = approval_audit(all_plan_paths)
        plan_paths = approved_plan_paths(all_plan_paths)
        dose_paths = eligible_dose_paths(plan_paths, all_dose_paths)
        approval_blocked = bool(all_plan_paths and not plan_paths)
        if len(plan_paths) != len(all_plan_paths):
            for artifact in (rp_dst, rd_dst):
                if artifact.exists():
                    artifact.unlink()

        source_rx: float | None = None
        total_rx: float | None = None
        plan_sop_uid: Optional[str] = None
        dose_sop_uid: Optional[str] = None
        source_plan_uids: list[str] = []
        source_dose_uids: list[str] = []
        delivery_plan_paths: list[Path] = list(plan_paths)
        delivery_dose_paths: list[Path] = list(dose_paths)
        dose_classification_info: dict = {}
        dose_spatial_mapping_validated = False
        selected_plans: list[Path] = []
        selected_doses: list[Path] = []

        if approval_blocked:
            dose_classification_info = {
                "classification": plan_approval_audit["disposition"],
                "reason": "No approved RTPLAN. No authoritative plan, prescription or dose.",
                "selected_doses": [], "excluded_doses": [str(p) for p in all_dose_paths],
                "should_sum": False, "warnings": [],
            }
        elif plan_paths and dose_paths:
            treatment_record_paths = rt_file_index.get(patient_id, [])
            declaration_kwargs = (
                # coverage of a declaration is judged on every dose file of the course, before eligibility filtering
                {"structure_set_paths": struct_candidates, "course_dose_paths": all_dose_paths,
                 "course_plan_paths": all_plan_paths}
                if os.environ.get("RTPIPELINE_CONCURRENT_COMPONENTS", "").strip() else {}
            )
            if treatment_record_paths:
                dose_classification = _classify_doses(
                    plan_paths=plan_paths,
                    dose_paths=dose_paths,
                    max_total_dose_gy=float(config.max_total_dose_gy),
                    treatment_record_paths=treatment_record_paths,
                    **declaration_kwargs,
                )
            else:
                dose_classification = _classify_doses(
                    plan_paths=plan_paths,
                    dose_paths=dose_paths,
                    max_total_dose_gy=float(config.max_total_dose_gy),
                    **declaration_kwargs,
                )

            logger.info(
                "Dose classification for %s/%s: %s (%s)",
                patient_id, course_id, dose_classification.classification, dose_classification.reason
            )

            for warn in dose_classification.warnings:
                logger.warning("Dose classification warning: %s", warn)

            dose_classification_info = {
                "classification": dose_classification.classification,
                "reason": dose_classification.reason,
                "selected_doses": [str(p) for p in dose_classification.selected_doses],
                "excluded_doses": [str(p) for p in dose_classification.excluded_doses],
                "should_sum": dose_classification.should_sum,
                "warnings": dose_classification.warnings,
                "prescription_plan_uids": [
                    str(_plan_evidence(path).get("sop_uid") or "")
                    for path in dose_classification.prescription_plans
                ],
            }

            selected_doses = list(dose_classification.selected_doses)
            selected_plans = list(
                dose_classification.selected_plans
                or _plan_paths_for_doses(plan_paths, selected_doses)
            )
            if not selected_plans:
                logger.warning(
                    "Dose classification for %s/%s (%s) selected no delivered plan; "
                    "no treatment dose grid will be emitted from %d candidate plan(s)",
                    patient_id, course_id, dose_classification.classification, len(plan_paths),
                )
                selected_doses = []
            if selected_plans:
                sum_selected = bool(
                    dose_classification.should_sum and len(selected_doses) > 1
                )
                prescription_plans = list(
                    dose_classification.prescription_plans or selected_plans
                )
                prescription_sum = sum_selected
                source_rx = _infer_source_rx_from_plan_paths(
                    prescription_plans,
                    sum_all=prescription_sum,
                )
                total_rx = _infer_rx_from_plan_paths(
                    prescription_plans,
                    sum_all=prescription_sum,
                )
                if (
                    dose_classification.classification
                    in {INDEPENDENT_DELIVERY_UNRECONCILED, DECLARED_CONCURRENT_COMPONENTS}
                ):
                    source_rx = None
                    total_rx = None
                    prescription_scope = INDEPENDENT_DELIVERY_UNRESOLVED_SCOPE
                elif total_rx is None:
                    prescription_scope = "UNRESOLVED_COMPONENT"
                elif sum_selected:
                    prescription_scope = "COURSE_TOTAL_SUMMED"
                else:
                    prescription_scope = "SINGLE_PLAN_TOTAL"
                dose_classification_info["prescribed_dose_scope"] = prescription_scope
            delivery_plan_paths = list(selected_plans)
            delivery_dose_paths = list(selected_doses)

            dose_weights_for_accumulation: list[float] | None = None
            if selected_doses:
                per_plan_delivery_for_sum = _per_plan_delivery_contract(
                    plan_paths,
                    treatment_record_paths,
                    selected_plans,
                    copied_plan_paths,
                    copied_record_paths,
                )
                plan_weight_by_uid = {
                    str(item.get("plan_sop_uid") or "").strip(): float(
                        item.get("delivered_fraction_count") or 0
                    )
                    / float(item.get("planned_fraction_count") or 0)
                    for item in per_plan_delivery_for_sum
                    if str(item.get("plan_sop_uid") or "").strip()
                    and float(item.get("planned_fraction_count") or 0) > 0
                }
                candidate_weights: list[float] = []
                for dose_path in selected_doses:
                    dose_meta = _extract_dose_metadata(dose_path)
                    references = [
                        str(uid).strip()
                        for uid in dose_meta.get("referenced_plan_uids", [])
                        if str(uid).strip()
                    ]
                    if len(references) == 1 and references[0] in plan_weight_by_uid:
                        candidate_weights.append(plan_weight_by_uid[references[0]])
                    else:
                        candidate_weights = []
                        break
                if len(candidate_weights) == len(selected_doses) and all(
                    np.isfinite(weight) and 0 < weight <= 1
                    for weight in candidate_weights
                ):
                    dose_weights_for_accumulation = candidate_weights

            if dose_classification.classification == DECLARED_CONCURRENT_COMPONENTS:
                # The declaration authorizes the complete physical PLAN grids only.
                dose_weights_for_accumulation = None

            single_plan_requires_scaling = bool(
                len(selected_doses) == 1
                and len(selected_plans) == 1
                and dose_weights_for_accumulation
                and not np.isclose(dose_weights_for_accumulation[0], 1.0)
            )
            if (
                dose_classification.should_sum and len(selected_doses) > 1
            ) or single_plan_requires_scaling:
                logger.info(
                    "Accumulating %d dose source(s) with delivered-fraction weights",
                    len(selected_doses),
                )
                plan_sum_ds, plan_ds_list, source_plan_uids = _create_summed_plan(
                    selected_plans, total_rx
                )
                if dose_classification.classification == DECLARED_CONCURRENT_COMPONENTS:
                    # This evaluation artifact has no additive course prescription or denominator.
                    for group in getattr(plan_sum_ds, "FractionGroupSequence", []) or []:
                        group.NumberOfFractionsPlanned = None
                    if hasattr(plan_sum_ds, "NumberOfFractionsPlanned"):
                        del plan_sum_ds.NumberOfFractionsPlanned
                    for reference in getattr(plan_sum_ds, "DoseReferenceSequence", []) or []:
                        if hasattr(reference, "TargetPrescriptionDose"):
                            del reference.TargetPrescriptionDose
                if dose_weights_for_accumulation is None:
                    logger.warning(
                        "Summing planned RTDOSE sources without delivered-fraction "
                        "weights; the course contract will remain dose-response "
                        "ineligible"
                    )
                dose_sum_ds, dose_ds_list, source_dose_uids = _sum_doses_with_resample(
                    selected_doses,
                    plan_sum_ds,
                    plan_ds_list,
                    dose_weights=dose_weights_for_accumulation,
                )
                dose_spatial_mapping_validated = True
                if dose_classification.classification == "beam_doses_summed_to_plan":
                    dose_sum_ds.DoseSummationType = "PLAN"
                    dose_sum_ds.SeriesDescription = f"Plan Dose Sum ({len(selected_doses)} beams)"

                ref_dose_item = Dataset()
                ref_dose_item.ReferencedSOPClassUID = str(getattr(dose_sum_ds, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.481.2"))
                ref_dose_item.ReferencedSOPInstanceUID = str(dose_sum_ds.SOPInstanceUID)
                plan_sum_ds.ReferencedDoseSequence = Sequence([ref_dose_item])

                _save_dataset_atomic(plan_sum_ds, rp_dst)
                _save_dataset_atomic(dose_sum_ds, rd_dst)

                plan_sop_uid = str(plan_sum_ds.SOPInstanceUID)
                dose_sop_uid = str(dose_sum_ds.SOPInstanceUID)

            elif len(selected_doses) == 1:
                ds_dose_single = read_dicom_header(
                    str(selected_doses[0]),
                    stop_before_pixels=True,
                )
                _validated_dose_grid_geometry(ds_dose_single, selected_doses[0])
                dose_spatial_mapping_validated = True
                dose_sop_uid = str(
                    getattr(ds_dose_single, "SOPInstanceUID", "") or ""
                ) or None
                _safe_copy(selected_doses[0], rd_dst, copy_manager=copy_manager)
                if dose_sop_uid:
                    source_dose_uids.append(dose_sop_uid)

                if len(selected_plans) == 1:
                    _safe_copy(selected_plans[0], rp_dst, copy_manager=copy_manager)
                    try:
                        ds_plan_single = read_dicom_header(str(selected_plans[0]), stop_before_pixels=True)
                        plan_sop_uid = str(getattr(ds_plan_single, "SOPInstanceUID", "") or None)
                    except Exception:
                        plan_sop_uid = None
                    if plan_sop_uid:
                        source_plan_uids.append(plan_sop_uid)
                else:
                    plan_sum_ds, plan_ds_list, source_plan_uids = _create_summed_plan(
                        selected_plans, total_rx
                    )
                    _save_dataset_atomic(plan_sum_ds, rp_dst)
                    plan_sop_uid = str(plan_sum_ds.SOPInstanceUID)

            else:
                logger.warning(
                    "No additive delivered dose grid selected after classification for %s/%s",
                    patient_id,
                    course_id,
                )
                if rd_dst.exists():
                    rd_dst.unlink()
                intent_candidates = list(selected_plans or plan_paths)
                if intent_candidates:
                    if not selected_plans:
                        intent_plan = _earliest_dated_plan_path(items_sorted, plan_paths)
                        selected_plans = [intent_plan]
                        delivery_plan_paths = [intent_plan]
                    else:
                        intent_plan = max(
                            intent_candidates,
                            key=lambda path: (
                                int(_plan_evidence(path).get("fractions_planned") or 0),
                                float(_plan_evidence(path).get("total_rx_gy") or 0.0),
                                str(path),
                            ),
                        )
                    delivery_dose_paths = []
                    _safe_copy(intent_plan, rp_dst, copy_manager=copy_manager)
                    try:
                        ds_plan_single = read_dicom_header(str(intent_plan), stop_before_pixels=True)
                        plan_sop_uid = str(getattr(ds_plan_single, "SOPInstanceUID", "") or None)
                    except Exception:
                        plan_sop_uid = None
                    if plan_sop_uid:
                        source_plan_uids.append(plan_sop_uid)

        else:
            if plan_paths:
                selected_plans = [plan_paths[0]]
                delivery_plan_paths = [plan_paths[0]]
                delivery_dose_paths = []
                _safe_copy(plan_paths[0], rp_dst, copy_manager=copy_manager)
                try:
                    ds_plan_single = read_dicom_header(str(plan_paths[0]), stop_before_pixels=True)
                    plan_sop_uid = str(getattr(ds_plan_single, "SOPInstanceUID", "") or None)
                except Exception:
                    plan_sop_uid = None
                if plan_sop_uid:
                    source_plan_uids.append(plan_sop_uid)
            if dose_paths:
                first_dose_meta = _extract_dose_metadata(dose_paths[0])
                if (
                    selected_plans
                    and str(first_dose_meta.get("summation_type") or "").upper() in {"PLAN", "PLAN_SUM"}
                ):
                    selected_doses = [dose_paths[0]]
                    _safe_copy(dose_paths[0], rd_dst, copy_manager=copy_manager)
                elif rd_dst.exists():
                    rd_dst.unlink()
                try:
                    ds_dose_single = read_dicom_header(str(dose_paths[0]), stop_before_pixels=True)
                    dose_sop_uid = (
                        str(getattr(ds_dose_single, "SOPInstanceUID", "") or None)
                        if selected_doses
                        else None
                    )
                except Exception:
                    dose_sop_uid = None
                if dose_sop_uid:
                    source_dose_uids.append(dose_sop_uid)

        if not plan_paths or not dose_paths:
            declaration_warnings = []
            _declared_concurrent_doses(
                all_plan_paths, all_dose_paths, struct_candidates, declaration_warnings
            )
            if declaration_warnings:
                dose_classification_info.setdefault("warnings", []).extend(declaration_warnings)

        if len(plan_paths) != len(all_plan_paths):
            dose_classification_info["plan_approval"] = plan_approval_audit

        if rp_dst.exists():
            try:
                artifact_plan = read_dicom_header(str(rp_dst), stop_before_pixels=True)
                if source_rx is None:
                    source_rx = infer_plan_rx_gy(artifact_plan)
                if total_rx is None:
                    total_rx = resolved_plan_rx_total_gy(artifact_plan)
            except Exception:
                pass

        if selected_plans and not source_plan_uids:
            source_plan_uids = [
                str(getattr(read_dicom_header(str(path), stop_before_pixels=True), "SOPInstanceUID", ""))
                for path in selected_plans
            ]
            source_plan_uids = [uid for uid in source_plan_uids if uid]
        if selected_doses and not source_dose_uids:
            source_dose_uids = [
                str(getattr(read_dicom_header(str(path), stop_before_pixels=True), "SOPInstanceUID", ""))
                for path in selected_doses
            ]
            source_dose_uids = [uid for uid in source_dose_uids if uid]

        course_study = items_sorted[0].ct_study_uid if items_sorted else None
        struct_path: Optional[Path] = authoritative_struct_path
        if struct_path is None and struct_candidates:
            logger.error(
                "Authoritative RTSTRUCT could not be resolved for %s/%s; refusing reference-free CT fallback",
                patient_id,
                course_id,
            )
        if struct_path:
            _safe_copy(struct_path, rs_dst, copy_manager=copy_manager)
        authoritative_rtstruct_uid: str | None = None
        if rs_dst.exists():
            try:
                ds_struct = read_dicom_header(str(rs_dst), stop_before_pixels=True, force=True)
                authoritative_rtstruct_uid = str(
                    getattr(ds_struct, "SOPInstanceUID", "") or ""
                ) or None
            except Exception:
                authoritative_rtstruct_uid = None
        planning_ct_referenced_series_uids = sorted(
            referenced_ct_series_uids(struct_path) if struct_path else set()
        )

        series, ct_select_status = select_course_ct_series(
            ct_index,
            patient_id,
            struct_path,
            course_study,
            require_reference=True,
        )
        if series:
            eligible, image_class, exclusion_reason = _classify_organize_ct_series(
                list(series),
                is_planning_ct=True,
            )
            if not eligible:
                logger.error(
                    "Planning CT classifier excluded %s/%s series %s: class=%s reason=%s",
                    patient_id,
                    course_id,
                    getattr(series[0], "series_uid", "<missing>"),
                    image_class,
                    exclusion_reason,
                )
                series = None
                ct_select_status = f"classifier_excluded:{exclusion_reason or image_class}"
        if series:
            first_inst = series[0] if series else None
            if first_inst is not None and getattr(first_inst, 'series_uid', None):
                planning_ct_series_uid = str(first_inst.series_uid)
                course_ct_series_uids.add(planning_ct_series_uid)
            logger.info(
                "Per-course planning CT for %s (%s): %s -> series ...%s (%d slices)",
                patient_id, course_id, ct_select_status,
                str(getattr(first_inst, 'series_uid', '') or '')[-12:], len(series),
            )
            copy_ct_series(series, course_dirs.dicom_ct, copy_manager=copy_manager)
            try:
                primary_nifti = _ensure_planning_ct_nifti(
                    config,
                    course_dirs.dicom_ct,
                    course_dirs.nifti,
                    force=not bool(config.resume),
                    authoritative_rtstruct=struct_path,
                    conversion_evidence=planning_ct_conversion,
                    course_key=f"{patient_id}/{course_id}",
                )
            except Exception as exc:
                from .durable_progress import DurableProgressError
                if isinstance(exc, (DurableProgressError, OSError)):
                    raise
                logger.warning("CT NIfTI conversion failed for %s: %s", course_dir, exc)
        else:
            if ct_select_status == "unresolved_reference":
                logger.warning(
                    "Per-course CT fail-closed for %s (%s): primary RTSTRUCT references a CT series "
                    "absent from the indexed CT; skipping per-course CT/segmentation.",
                    patient_id, course_id,
                )
            _clear_course_ct_outputs(course_dirs)

        if registrations_index.get(patient_id):
            for reg in registrations_index.get(patient_id, []):
                reg_for = reg.get('for_uids', set())
                if reg_for and course_for_uids and not course_for_uids.intersection(reg_for):
                    continue
                reg_path = Path(reg.get('path'))
                if reg_path.exists() and reg_path not in seen_related:
                    related_outputs.append(_copy_into(reg_path, course_dirs.dicom_related / "REG", copy_manager=copy_manager))
                    seen_related.add(reg_path)
                for series_uid in sorted(reg.get('referenced_series', set())):
                    if series_uid in course_ct_series_uids:
                        continue
                    series_paths = series_index.get((patient_id, series_uid), [])
                    if not series_paths:
                        continue
                    modality = str(series_meta.get((patient_id, series_uid), {}).get("modality", "")).upper()
                    if modality == "MR":
                        dest_parent = course_dirs.dicom_mr
                        fallback = "mr"
                    else:
                        dest_parent = course_dirs.dicom_related
                        fallback = "series"
                    dest_dir = dest_parent / _sanitize_name(series_uid, fallback)
                    for src in series_paths:
                        if src not in seen_related and src.exists():
                            related_outputs.append(_copy_into(src, dest_dir, copy_manager=copy_manager))
                            seen_related.add(src)

        for series_subdir in sorted(p for p in course_dirs.dicom_related.iterdir() if p.is_dir() and p.name != "REG"):
            try:
                _convert_one_related_series(course_dirs.nifti, series_subdir, config)
            except Exception as exc:
                from .durable_progress import DurableProgressError
                if isinstance(exc, (DurableProgressError, OSError)):
                    raise
                logger.debug("Failed converting related series %s: %s", series_subdir, exc)

        delivery_summary = _calculate_delivery_summary(
            all_plan_paths,
            rt_file_index.get(patient_id, []),
            selected_plan_paths=delivery_plan_paths,
            selected_dose_paths=delivery_dose_paths,
            reference_audit=delivery_reference_audit_by_patient.get(patient_id),
            classification=str(dose_classification_info.get("classification") or "") or None,
        )
        per_plan_delivery = _per_plan_delivery_contract(
            all_plan_paths,
            rt_file_index.get(patient_id, []),
            selected_plans,
            copied_plan_paths,
            copied_record_paths,
        )
        delivery_by_uid = {
            str(item.get("plan_sop_uid") or ""): item
            for item in per_plan_delivery
        }
        selected_plan_contract: list[dict[str, object]] = []
        for selected_path in selected_plans:
            meta_plan = _plan_evidence(selected_path)
            uid = str(meta_plan.get("sop_uid") or "")
            delivery_item = delivery_by_uid.get(uid, {})
            prescription_groups = list(meta_plan.get("prescription_groups") or [])
            prescription_group = (
                prescription_groups[0] if len(prescription_groups) == 1 else None
            )
            flattened_resolution = {
                field: prescription_group.get(field) if prescription_group else None
                for field in PRESCRIPTION_GROUP_FIELDS
            }
            selected_plan_contract.append(
                {
                    "path": str(copied_plan_paths[selected_path]),
                    "sop_instance_uid": uid,
                    "prescribed_dose_gy": meta_plan.get("source_rx_gy"),
                    "resolved_prescribed_dose_total_gy": meta_plan.get(
                        "resolved_total_rx_gy"
                    ),
                    "planned_fraction_count": int(meta_plan.get("fractions_planned") or 0) or None,
                    "prescription_groups": prescription_groups,
                    **flattened_resolution,
                    "delivered_record_count": int(delivery_item.get("delivered_record_count") or 0),
                    "delivered_fraction_count": int(delivery_item.get("delivered_fraction_count") or 0),
                    "treatment_dates": list(delivery_item.get("treatment_dates") or []),
                }
            )
        selected_dose_contract: list[dict[str, object]] = []
        for selected_path in selected_doses:
            meta_dose = _extract_dose_metadata(selected_path)
            selected_dose_contract.append(
                {
                    "path": str(copied_dose_paths[selected_path]),
                    "sop_instance_uid": str(meta_dose.get("sop_uid") or ""),
                    "dose_summation_type": str(meta_dose.get("summation_type") or "").upper(),
                    "referenced_plan_uids": list(meta_dose.get("referenced_plan_uids") or []),
                }
            )
        course_fraction_totals = _course_fraction_totals(
            str(dose_classification_info.get("classification") or ""),
            int(delivery_summary["delivered_fraction_count"]),
            delivery_summary["planned_fraction_count"],
        )
        dose_threshold_gy = float(config.max_total_dose_gy)
        dose_plausibility = _dose_plausibility(
            float(total_rx) if total_rx is not None else None,
            delivery_summary["delivered_dose_gy"],
            dose_threshold_gy,
        )
        if dose_plausibility["dose_plausibility_warning"]:
            logger.warning(
                "PLAUSIBILITY WARNING: %s/%s prescribed or delivered dose exceeds %.1f Gy "
                "(prescribed=%s, delivered=%s)",
                patient_id,
                course_id,
                dose_threshold_gy,
                total_rx,
                delivery_summary["delivered_dose_gy"],
            )
        return CourseOutput(
            patient_id=patient_id,
            course_key=course_key,
            course_id=course_id,
            course_start=meta.get("start_token") if isinstance(meta.get("start_token"), (str, type(None))) else None,
            dirs=course_dirs,
            rp_path=rp_dst,
            rd_path=rd_dst,
            rs_path=rs_dst if rs_dst.exists() else None,
            primary_nifti=Path(primary_nifti) if primary_nifti else None,
            related_dicom=sorted(related_outputs, key=str),
            total_prescription_gy=source_rx,
            resolved_prescription_total_gy=total_rx,
            plan_sop_uid=plan_sop_uid,
            dose_sop_uid=dose_sop_uid,
            source_plan_uids=source_plan_uids,
            source_dose_uids=source_dose_uids,
            delivered_dose_gy=delivery_summary["delivered_dose_gy"],
            delivery_status=str(delivery_summary["delivery_status"]),
            delivery_method=delivery_summary["delivery_method"],
            delivered_dose_provenance=str(
                delivery_summary.get("delivered_dose_provenance") or ""
            )
            or None,
            delivered_dose_value_methods=[
                str(value)
                for value in delivery_summary.get("delivered_dose_value_methods", [])
            ],
            physical_delivered_dose_grid_available=bool(
                delivery_summary.get("physical_delivered_dose_grid_available", False)
            ),
            delivered_record_count=int(delivery_summary["delivered_record_count"]),
            delivered_fraction_count=course_fraction_totals["delivered_fraction_count"],
            planned_fraction_count=course_fraction_totals["planned_fraction_count"],
            course_fraction_totals_basis=str(course_fraction_totals["basis"]),
            course_fraction_totals_reason=course_fraction_totals["reason"],
            delivery_plan_details=delivery_summary["delivery_plan_details"],
            delivery_warnings=delivery_summary["delivery_warnings"],
            unresolved_record_plan_uids=delivery_summary["unresolved_record_plan_uids"],
            planning_ct_conversion=planning_ct_conversion,
            planning_ct_status=ct_select_status,
            planning_ct_referenced_series_uids=planning_ct_referenced_series_uids,
            planning_ct_series_uid=planning_ct_series_uid,
            selected_plan_contract=selected_plan_contract,
            selected_dose_contract=selected_dose_contract,
            per_plan_delivery_contract=per_plan_delivery,
            authoritative_rtstruct_uid=authoritative_rtstruct_uid,
            dose_classification=dose_classification_info,
            dose_spatial_mapping_validated=dose_spatial_mapping_validated,
            dose_qc={
                "status": dose_plausibility["dose_qc_status"],
                "pass": dose_plausibility["dose_qc_pass"],
                "threshold_gy": dose_plausibility["dose_plausibility_threshold_gy"],
                "reasons": dose_plausibility["dose_qc_reasons"],
            },
        )

    if course_tasks:
        results = run_tasks_with_adaptive_workers(
            "Organize",
            course_tasks,
            lambda task: _materialized(_process_course, task[0], task[1], task[2], task[3]),
            max_workers=config.effective_workers(),
            logger=logger,
            show_progress=True,
            task_timeout=config.task_timeout,
        )
        for co in results:
            if co:
                logger.info(
                    "Organized patient %s course %s at %s",
                    co.patient_id,
                    co.course_id,
                    co.dirs.root,
                )
                outputs.append(co)
    elif structs:
        rs_groups: Dict[tuple[str, str], list[StructInfo]] = {}
        for s in structs:
            key = (str(s.patient_id), s.study_uid or f"FOR:{s.frame_of_reference_uid or 'unknown'}")
            rs_groups.setdefault(key, []).append(s)

        rs_entries: List[Tuple[str, str, List[StructInfo], Dict[str, Optional[str] | Optional[datetime.datetime]]]] = []
        for (pid, raw_key), s_list in rs_groups.items():
            start_dt: Optional[datetime.datetime] = None
            try:
                ds = read_dicom_header(str(s_list[0].path), stop_before_pixels=True)
                raw_date = getattr(ds, "StructureSetDate", None) or getattr(ds, "StudyDate", None)
                if raw_date:
                    start_dt = parse_date(str(raw_date))
            except Exception:
                start_dt = None
            start_token = start_dt.strftime("%Y-%m") if start_dt else None
            dir_name = course_dir_name(start_token, raw_key, existing_names[str(pid)])
            meta: Dict[str, Optional[str] | Optional[datetime.datetime]] = {
                "dir_name": dir_name,
                "start_token": start_token,
                "start_iso": start_dt.strftime("%Y-%m-%d") if start_dt else None,
                "start_dt": start_dt,
            }
            rs_entries.append((str(pid), str(raw_key), s_list, meta))

        rs_entries.sort(
            key=lambda entry: (
                entry[0],
                entry[3].get("start_token") or "ZZZZ-99",
                entry[1],
            )
        )

        def _process_rs_group(
            patient_id: str,
            course_key_raw: str,
            s_list: list[StructInfo],
            meta: Dict[str, Optional[str] | Optional[datetime.datetime]],
        ) -> CourseOutput:
            course_key = "".join(ch if ch.isalnum() else "_" for ch in str(course_key_raw))[:64]
            patient_root = config.output_root / patient_id
            ensure_dir(patient_root)
            course_id = str(meta.get("dir_name") or course_key)
            course_dir = patient_root / course_id
            course_dirs = build_course_dirs(course_dir)
            course_dirs.ensure()

            progress = _progress_for(patient_id, course_dir, [s.path for s in s_list],
                studies={s.study_uid for s in s_list},
                refs=set().union(*(referenced_ct_series_uids(s.path) for s in s_list)),
                frames={s.frame_of_reference_uid for s in s_list if s.frame_of_reference_uid}, include_unregistered_mr=True)
            if config.resume and progress.load() is not None:
                hydrated = _hydrate_existing_course(patient_id, course_key, course_dir, meta)
                if hydrated:
                    return hydrated

            cached_phase = progress.phase.load() if config.resume else None
            if cached_phase is not None:
                return _unpack_course(cached_phase["course_output"], course_dir)

            primary_nifti: Optional[Path] = None
            planning_ct_conversion: dict[str, Any] = {}
            related_outputs: List[Path] = []
            seen_related: set[Path] = set()
            course_for_uids = {s.frame_of_reference_uid for s in s_list if s.frame_of_reference_uid}
            course_ct_series_uids: set[str] = set()
            planning_ct_series_uid: str | None = None

            rs_dst = course_dir / "RS.dcm"
            primary_struct = s_list[0].path
            _safe_copy(primary_struct, rs_dst, copy_manager=copy_manager)
            authoritative_rtstruct_uid: str | None = None
            try:
                ds_primary_struct = read_dicom_header(
                    str(rs_dst), stop_before_pixels=True, force=True
                )
                authoritative_rtstruct_uid = str(
                    getattr(ds_primary_struct, "SOPInstanceUID", "") or ""
                ) or None
            except Exception:
                authoritative_rtstruct_uid = None
            for s in s_list:
                _copy_into(s.path, course_dirs.dicom_rtstruct, copy_manager=copy_manager)

            course_study = s_list[0].study_uid
            series, ct_select_status = select_course_ct_series(
                ct_index,
                patient_id,
                primary_struct,
                course_study,
                require_reference=True,
            )
            if series:
                eligible, image_class, exclusion_reason = _classify_organize_ct_series(
                    list(series),
                    is_planning_ct=True,
                )
                if not eligible:
                    logger.error(
                        "Planning CT classifier excluded RS-only %s/%s series %s: class=%s reason=%s",
                        patient_id,
                        course_id,
                        getattr(series[0], "series_uid", "<missing>"),
                        image_class,
                        exclusion_reason,
                    )
                    series = None
                    ct_select_status = f"classifier_excluded:{exclusion_reason or image_class}"
            if series:
                first_inst = series[0] if series else None
                if first_inst is not None and getattr(first_inst, 'series_uid', None):
                    planning_ct_series_uid = str(first_inst.series_uid)
                    course_ct_series_uids.add(planning_ct_series_uid)
                logger.info(
                    "Per-course planning CT (RS) for %s (%s): %s -> series ...%s (%d slices)",
                    patient_id, course_dir, ct_select_status,
                    str(getattr(first_inst, 'series_uid', '') or '')[-12:], len(series),
                )
                copy_ct_series(series, course_dirs.dicom_ct, copy_manager=copy_manager)
                try:
                    primary_nifti = _ensure_planning_ct_nifti(
                        config,
                        course_dirs.dicom_ct,
                        course_dirs.nifti,
                        force=not bool(config.resume),
                        authoritative_rtstruct=primary_struct,
                        conversion_evidence=planning_ct_conversion,
                        course_key=f"{patient_id}/{course_id}",
                    )
                except Exception as exc:
                    from .durable_progress import DurableProgressError
                    if isinstance(exc, (DurableProgressError, OSError)):
                        raise
                    logger.warning("CT NIfTI conversion failed (RS-only) for %s: %s", course_dir, exc)
            else:
                if ct_select_status == "unresolved_reference":
                    logger.warning(
                        "Per-course CT fail-closed for %s (%s): primary RTSTRUCT references a CT series "
                        "absent from the indexed CT; skipping per-course CT/segmentation.",
                        patient_id, course_dir,
                    )
                _clear_course_ct_outputs(course_dirs)

            if registrations_index.get(patient_id):
                for reg in registrations_index.get(patient_id, []):
                    reg_for = reg.get('for_uids', set())
                    if reg_for and course_for_uids and not course_for_uids.intersection(reg_for):
                        continue
                    reg_path = Path(reg.get('path'))
                    if reg_path.exists() and reg_path not in seen_related:
                        related_outputs.append(_copy_into(reg_path, course_dirs.dicom_related / "REG", copy_manager=copy_manager))
                        seen_related.add(reg_path)
                    for series_uid in sorted(reg.get('referenced_series', set())):
                        if series_uid in course_ct_series_uids:
                            continue
                        series_paths = series_index.get((patient_id, series_uid), [])
                        if not series_paths:
                            continue
                        modality = str(series_meta.get((patient_id, series_uid), {}).get("modality", "")).upper()
                        if modality == "MR":
                            series_root = course_dirs.dicom_mr / _sanitize_name(series_uid, "mr")
                            dest_dir = series_root / "DICOM"
                        else:
                            dest_dir = course_dirs.dicom_related / _sanitize_name(series_uid, "series")
                        for src in series_paths:
                            if src not in seen_related and src.exists():
                                related_outputs.append(_copy_into(src, dest_dir, copy_manager=copy_manager))
                                seen_related.add(src)

            def _convert_related_series(parent: Path, *, modality_hint: Optional[str] = None) -> None:
                for series_root in sorted(p for p in parent.iterdir() if p.is_dir() and p.name != "REG"):
                    try:
                        if modality_hint == "MR":
                            dicom_dir = series_root / "DICOM"
                            if not dicom_dir.exists():
                                dicom_dir = series_root
                            if not any(dicom_dir.glob("*.dcm")):
                                continue
                            target_root = series_root / "NIFTI"
                            sanitized_sid = _sanitize_name(series_root.name, "mr")
                        else:
                            dicom_dir = series_root
                            if not any(dicom_dir.glob("*.dcm")):
                                continue
                            target_root = course_dirs.nifti
                            sanitized_sid = None
                        target_root.mkdir(parents=True, exist_ok=True)
                        # NB-1: same collision-safe, annotated conversion as
                        # the main related loop (skip-if-current,
                        # never-overwrite-foreign, contract-complete sidecar).
                        _convert_one_related_series(
                            target_root,
                            dicom_dir,
                            config,
                            name_suffix=sanitized_sid,
                            default_modality=modality_hint or "CT",
                        )
                    except Exception as exc:
                        from .durable_progress import DurableProgressError
                        if isinstance(exc, (DurableProgressError, OSError)):
                            raise
                        logger.debug("Failed converting related series %s: %s", series_root, exc)

            def _mr_present() -> bool:
                if not course_dirs.dicom_mr.exists():
                    return False
                for child in course_dirs.dicom_mr.iterdir():
                    if child.is_dir() and child.name != "REG":
                        return True
                return False

            _convert_related_series(course_dirs.dicom_related)
            if course_dirs.dicom_mr.exists():
                _convert_related_series(course_dirs.dicom_mr, modality_hint="MR")

            if not _mr_present():
                fallback_series = []
                for (pid, sid), paths in series_index.items():
                    if pid != patient_id:
                        continue
                    modality = str(series_meta.get((pid, sid), {}).get("modality", "")).upper()
                    if modality != "MR":
                        continue
                    if not paths:
                        continue
                    fallback_series.append((sid, paths))

                if fallback_series:
                    imported_files = 0
                    for idx, (series_uid, paths) in enumerate(fallback_series, start=1):
                        series_name = _sanitize_name(series_uid or f"mr_{idx}", "mr")
                        series_root = course_dirs.dicom_mr / series_name
                        dicom_dir = series_root / "DICOM"
                        for src in paths:
                            try:
                                _copy_into(src, dicom_dir, copy_manager=copy_manager)
                                imported_files += 1
                            except Exception as exc:
                                logger.debug("Failed to import MR file %s: %s", src, exc)
                    if imported_files:
                        logger.info(
                            "Imported %d MR files across %d series (fallback) for %s/%s",
                            imported_files,
                            len(fallback_series),
                            patient_id,
                            course_id,
                        )
                        _convert_related_series(course_dirs.dicom_mr, modality_hint="MR")
                else:
                    logger.debug("No MR series indexed for patient %s", patient_id)

            return CourseOutput(
                patient_id=patient_id,
                course_key=course_key,
                course_id=course_id,
                course_start=meta.get("start_token") if isinstance(meta.get("start_token"), (str, type(None))) else None,
                dirs=course_dirs,
                rp_path=course_dir / "RP.dcm",
                rd_path=course_dir / "RD.dcm",
                rs_path=rs_dst,
                primary_nifti=Path(primary_nifti) if primary_nifti else None,
                related_dicom=sorted(related_outputs, key=str),
                total_prescription_gy=None,
                planning_ct_conversion=planning_ct_conversion,
                planning_ct_status=ct_select_status,
                planning_ct_referenced_series_uids=sorted(
                    referenced_ct_series_uids(primary_struct)
                ),
                planning_ct_series_uid=planning_ct_series_uid,
                authoritative_rtstruct_uid=authoritative_rtstruct_uid,
            )

        results = run_tasks_with_adaptive_workers(
            "Organize (RS-only)",
            rs_entries,
            lambda task: _materialized(_process_rs_group, task[0], task[1], task[2], task[3]),
            max_workers=config.effective_workers(),
            logger=logger,
            show_progress=True,
            task_timeout=config.task_timeout,
        )
        for res in results:
            if res:
                outputs.append(res)
    elif ct_index:
        if not config.allow_ct_only_courses:
            ct_series_count = sum(
                len(series_map)
                for studies in ct_index.values()
                for series_map in studies.values()
            )
            ct_instance_count = sum(
                len(series)
                for studies in ct_index.values()
                for series_map in studies.values()
                for series in series_map.values()
            )
            raise CTOnlyCohortError(
                "Input contains CT objects but no linked RTPLAN or RTSTRUCT courses "
                f"({ct_series_count} series, {ct_instance_count} instances). "
                "Set organize.allow_ct_only_courses: true only for an intentional diagnostic CT-only cohort."
            )
        ct_entries: List[Tuple[str, str, List[CTInstance], Dict[str, Optional[str] | Optional[datetime.datetime]]]] = []
        for pid, studies in sorted(ct_index.items(), key=lambda item: str(item[0])):
            for study_uid, series_map in sorted(studies.items(), key=lambda item: str(item[0])):
                for series_uid, series in sorted(series_map.items(), key=lambda item: str(item[0])):
                    if not series:
                        continue
                    series_instances = cast(List[CTInstance], list(series))
                    eligible, image_class, exclusion_reason = _classify_organize_ct_series(
                        series_instances,
                        is_planning_ct=False,
                        allow_ct_only=True,
                    )
                    if not eligible:
                        logger.info(
                            "Skipping CT-only series %s/%s as a course: class=%s reason=%s",
                            pid,
                            series_uid,
                            image_class,
                            exclusion_reason,
                        )
                        continue
                    first_inst = series_instances[0]
                    start_dt: Optional[datetime.datetime] = None
                    series_number = getattr(first_inst, "series_number", None)
                    try:
                        ds = read_dicom_header(str(first_inst.path), stop_before_pixels=True)
                        raw_date = (
                            getattr(ds, "SeriesDate", None)
                            or getattr(ds, "StudyDate", None)
                            or getattr(ds, "AcquisitionDate", None)
                        )
                        if raw_date:
                            start_dt = parse_date(str(raw_date))
                        series_number = getattr(ds, "SeriesNumber", series_number)
                    except Exception:
                        start_dt = None
                    start_token = start_dt.strftime("%Y-%m") if start_dt else None
                    fallback = f"ct_{series_number or 'series'}_{str(series_uid)[-12:]}"
                    dir_name = course_dir_name(start_token, fallback, existing_names[str(pid)])
                    meta: Dict[str, Optional[str] | Optional[datetime.datetime]] = {
                        "dir_name": dir_name,
                        "start_token": start_token,
                        "start_iso": start_dt.strftime("%Y-%m-%d") if start_dt else None,
                        "start_dt": start_dt,
                    }
                    ct_entries.append((str(pid), str(series_uid), series_instances, meta))

        ct_entries.sort(
            key=lambda entry: (
                entry[0],
                entry[3].get("start_token") or "ZZZZ-99",
                entry[3].get("dir_name") or "",
                entry[1],
            )
        )

        def _process_ct_series(
            patient_id: str,
            series_uid: str,
            series: list,
            meta: Dict[str, Optional[str] | Optional[datetime.datetime]],
        ) -> CourseOutput:
            course_key = "".join(ch if ch.isalnum() else "_" for ch in str(series_uid))[:64]
            patient_root = config.output_root / patient_id
            ensure_dir(patient_root)
            course_id = str(meta.get("dir_name") or course_key)
            course_dir = patient_root / course_id
            course_dirs = build_course_dirs(course_dir)
            course_dirs.ensure()

            progress = _progress_for(patient_id, course_dir, [instance.path for instance in series])
            if config.resume and progress.load() is not None:
                hydrated = _hydrate_existing_course(patient_id, course_key, course_dir, meta)
                if hydrated:
                    return hydrated

            cached_phase = progress.phase.load() if config.resume else None
            if cached_phase is not None:
                return _unpack_course(cached_phase["course_output"], course_dir)

            primary_nifti: Optional[Path] = None
            planning_ct_conversion: dict[str, Any] = {}
            copy_ct_series(series, course_dirs.dicom_ct, copy_manager=copy_manager)
            try:
                primary_nifti = _ensure_planning_ct_nifti(
                    config,
                    course_dirs.dicom_ct,
                    course_dirs.nifti,
                    force=not bool(config.resume),
                    authoritative_rtstruct=None,
                    conversion_evidence=planning_ct_conversion,
                )
            except Exception as exc:
                from .durable_progress import DurableProgressError
                if isinstance(exc, (DurableProgressError, OSError)):
                    raise
                logger.warning("CT NIfTI conversion failed (CT-only) for %s: %s", course_dir, exc)

            return CourseOutput(
                patient_id=patient_id,
                course_key=course_key,
                course_id=course_id,
                course_start=meta.get("start_token") if isinstance(meta.get("start_token"), (str, type(None))) else None,
                dirs=course_dirs,
                rp_path=course_dir / "RP.dcm",
                rd_path=course_dir / "RD.dcm",
                rs_path=None,
                primary_nifti=Path(primary_nifti) if primary_nifti else None,
                related_dicom=[],
                total_prescription_gy=None,
                planning_ct_conversion=planning_ct_conversion,
                planning_ct_status="ct_only",
                planning_ct_series_uid=str(series_uid),
            )

        results = run_tasks_with_adaptive_workers(
            "Organize (CT-only)",
            ct_entries,
            lambda task: _materialized(_process_ct_series, task[0], task[1], task[2], task[3]),
            max_workers=config.effective_workers(),
            logger=logger,
            show_progress=True,
            task_timeout=config.task_timeout,
        )
        for res in results:
            if res:
                outputs.append(res)


    if getattr(config, "do_segment_all_series", False):
        if not getattr(config, "inventory_db_path", None):
            raise ValueError("do_segment_all_series=True requires config.inventory_db_path")
        patient_ids = list(getattr(config, "inventory_patient_ids", []) or [])
        if not patient_ids:
            patient_ids = sorted({co.patient_id for co in outputs if co.patient_id})
        if not patient_ids:
            logger.warning("All-series inventory mode requested, but no patient IDs were available")
        failed_patients: list[str] = []
        for patient_id in patient_ids:
            try:
                manifest_path = materialize_patient_series_from_inventory(config, patient_id)
                logger.info("Wrote all-series manifest for %s at %s", patient_id, manifest_path)
            except Exception as exc:
                logger.error(
                    "All-series inventory materialization FAILED for %s: %s (continuing)",
                    patient_id,
                    exc,
                )
                failed_patients.append(str(patient_id))
        if failed_patients:
            logger.error(
                "All-series materialization failed for %d/%d patient(s): %s",
                len(failed_patients),
                len(patient_ids),
                ", ".join(failed_patients[:50]) + (" ..." if len(failed_patients) > 50 else ""),
            )

    validated_outputs: list[CourseOutput] = []
    organize_entries: list[dict[str, object]] = []
    quarantine_failures: list[str] = []
    reusable = {co.dirs.root for co in outputs if config.resume and
                course_progress.get(co.dirs.root) is not None and course_progress[co.dirs.root].load() is not None}
    pending_outputs = [co for co in outputs if co.dirs.root not in reusable]
    pending_masks = iter(prepare_mask_exports(pending_outputs, overwrite=not config.resume))
    mask_results = [None if co.dirs.root in reusable else next(pending_masks) for co in outputs]
    for co, mask_result in zip(outputs, mask_results):
        patient_dir = co.dirs.root
        meta_dir = co.dirs.metadata
        if patient_dir in reusable:
            load_course_contract(patient_dir)
            _publish_course_progress_marker(patient_dir, course_progress[patient_dir])
            validated_outputs.append(co)
            conversion = (co.course_contract.get("planning_ct") or {}).get("nifti_provenance") or {}
            organize_entries.append({"patient": co.patient_id, "course": co.course_id,
                "course_key": co.course_key, "path": str(patient_dir), "status": STATUS_VALIDATED,
                **({"planning_ct_conversion": conversion["nifti_conversion"]} if "nifti_conversion" in conversion else {}),
                **({"planning_ct_exclusion": co.planning_ct_exclusion} if co.planning_ct_exclusion else {}),
                "reason": None, "quarantine_path": None})
            continue
        try:
            manual_manifest = mask_result.result()
            nifti_files = sorted(co.dirs.nifti.glob("*.nii*"))
            plan_uids: set[str] = set()
            if co.plan_sop_uid:
                plan_uids.add(str(co.plan_sop_uid))
            for uid in co.source_plan_uids or []:
                if uid:
                    plan_uids.add(str(uid))
            course_fraction_totals_withheld = (
                co.course_fraction_totals_basis in COURSE_FRACTION_TOTALS_WITHHELD_BASES
            )
            if course_fraction_totals_withheld:
                for item in co.selected_plan_contract:
                    uid = str(item.get("sop_instance_uid") or "")
                    if uid:
                        plan_uids.add(uid)
            items_sorted = []
            try:
                rp_path = patient_dir / "RP.dcm"
                if rp_path.exists():
                    ds_tmp = read_dicom_header(str(rp_path), stop_before_pixels=True)
                    sop_uid = str(getattr(ds_tmp, 'SOPInstanceUID', ''))
                    if sop_uid:
                        plan_uids.add(sop_uid)
            except Exception:
                pass
            plan_total_rx = 0.0
            plan_resolved_total_rx: float | None = None
            try:
                ds_plan = read_dicom_header(str(co.rp_path), stop_before_pixels=True)
            except Exception:
                ds_plan = None
            if ds_plan is not None:
                inferred = infer_plan_rx_gy(ds_plan)
                if inferred is not None:
                    plan_total_rx += inferred
                plan_resolved_total_rx = resolved_plan_rx_total_gy(ds_plan)
            logger.info(
                "[organize] %s/%s source prescription=%.3f resolved total=%s",
                co.patient_id,
                co.course_id,
                plan_total_rx,
                plan_resolved_total_rx,
            )
            planned_fractions = None
            machine_name = None
            beam_energies = []
            beams_count = 0
            try:
                rp0 = co.rp_path
                if rp0.exists():
                    ds0 = read_dicom_header(str(rp0), stop_before_pixels=True)
                    if hasattr(ds0, 'FractionGroupSequence') and ds0.FractionGroupSequence:
                        fg = ds0.FractionGroupSequence[0]
                        if hasattr(fg, 'NumberOfFractionsPlanned'):
                            planned_fractions = int(fg.NumberOfFractionsPlanned)
                    if hasattr(ds0, 'BeamSequence') and ds0.BeamSequence:
                        beams_count = len(ds0.BeamSequence)
                        for b in ds0.BeamSequence:
                            if hasattr(b, 'NominalBeamEnergy'):
                                try:
                                    beam_energies.append(float(b.NominalBeamEnergy))
                                except Exception:
                                    pass
                    if hasattr(ds0, 'TreatmentMachineName'):
                        machine_name = str(ds0.TreatmentMachineName)
            except Exception:
                pass
            start_date = None
            end_date = None
            fractions_count = 0
            fractions_details: list[dict[str, object]] = []
            try:
                candidate_rt_files = rt_file_index.get(str(co.patient_id), [])
                for p in candidate_rt_files:
                    try:
                        ds_rt = read_record_header(p, force=False)
                    except Exception:
                        continue
                    if getattr(ds_rt, 'PatientID', None) and str(ds_rt.PatientID).strip() != str(co.patient_id):
                        continue
                    ref_uids = []
                    try:
                        ref_uids = [
                            str(getattr(ref, "ReferencedSOPInstanceUID", "") or "")
                            for ref in getattr(ds_rt, "ReferencedRTPlanSequence", []) or []
                        ]
                        ref_uids = [uid for uid in ref_uids if uid]
                    except Exception:
                        ref_uids = []
                    unknown_ref_uids = sorted(uid for uid in ref_uids if uid not in plan_uids)
                    for unknown_uid in unknown_ref_uids:
                        logger.warning(
                            "RTRECORD %s references RTPLAN UID %s absent from course export; "
                            "the record is excluded from course fractions",
                            p,
                            unknown_uid,
                        )
                    matched_ref_uids = [uid for uid in ref_uids if uid in plan_uids]
                    if not matched_ref_uids:
                        logger.warning(
                            "RTRECORD %s has no RTPLAN reference resolvable to course %s; "
                            "the record is not attributed",
                            p,
                            co.course_id,
                        )
                        continue
                    ref_uid = matched_ref_uids[0]
                    rt_date = getattr(ds_rt, 'TreatmentDate', None) or getattr(ds_rt, 'SeriesDate', None)
                    rt_time = getattr(ds_rt, 'TreatmentTime', None)
                    frac_num = (
                        getattr(ds_rt, "CurrentFractionNumber", None)
                        or getattr(ds_rt, "ReferencedFractionNumber", None)
                    )
                    machine = getattr(ds_rt, 'TreatmentMachineName', None) or getattr(ds_rt, 'ReferencedTreatmentMachineName', None)
                    if rt_date:
                        fractions_count += 1
                        try:
                            d = datetime.datetime.strptime(str(rt_date), '%Y%m%d').date()
                        except Exception:
                            try:
                                d = datetime.datetime.strptime(str(rt_date), '%Y-%m-%d').date()
                            except Exception:
                                d = None
                        if d:
                            start_date = d if start_date is None or d < start_date else start_date
                            end_date = d if end_date is None or d > end_date else end_date
                    machine_name_rt = machine
                    try:
                        seq = getattr(ds_rt, 'TreatmentMachineSequence', None)
                        if seq:
                            tm = getattr(seq[0], 'TreatmentMachineName', None)
                            if tm:
                                machine_name_rt = str(tm)
                    except Exception:
                        pass

                    frac_entry: Dict[str, object] = {
                        "treatment_date": d.isoformat() if d else str(rt_date),
                        "treatment_time": str(rt_time or ""),
                        "plan_sop": ref_uid or "",
                        "fraction_number": int(frac_num) if frac_num is not None else None,
                        "treatment_machine": str(machine_name_rt or ""),
                        "source_path": str(p),
                        "sop_instance_uid": str(getattr(ds_rt, "SOPInstanceUID", "")),
                        "delivered_dose_gy": None,
                        "delivered_dose_method": None,
                        "beam_meterset": None,
                        "delivered_meterset": None,
                        "beam_delivery": [],
                    }
                    try:
                        dose_value, dose_method = _record_dose_reference(ds_rt)
                        if dose_value is not None:
                            frac_entry["delivered_dose_gy"] = dose_value
                            frac_entry["delivered_dose_method"] = dose_method
                    except Exception:
                        pass
                    delivered_total = 0.0
                    try:
                        tsb_seq = getattr(ds_rt, 'TreatmentSessionBeamSequence', None) or []
                        beam_deliveries = []
                        for beam in tsb_seq:
                            beam_num = getattr(beam, 'ReferencedBeamNumber', None)
                            delivered_mu = getattr(beam, 'DeliveredMeterset', None)
                            if delivered_mu not in (None, ""):
                                try:
                                    delivered_val = float(delivered_mu)
                                    delivered_total += delivered_val
                                except Exception:
                                    delivered_val = None
                            else:
                                delivered_val = None
                            cp_seq = getattr(beam, 'ControlPointDeliverySequence', None) or []
                            gantries = []
                            meterset_weights = []
                            for cp in cp_seq:
                                if hasattr(cp, 'GantryAngle'):
                                    try:
                                        gantries.append(float(cp.GantryAngle))
                                    except Exception:
                                        pass
                                if hasattr(cp, 'CumulativeMetersetWeight'):
                                    try:
                                        meterset_weights.append(float(cp.CumulativeMetersetWeight))
                                    except Exception:
                                        pass
                            beam_deliveries.append({
                                'beam_number': int(beam_num) if beam_num is not None else None,
                                'delivered_meterset': delivered_val,
                                'gantry_start': float(gantries[0]) if gantries else None,
                                'gantry_end': float(gantries[-1]) if gantries else None,
                                'control_points': len(cp_seq),
                                'meterset_weights': meterset_weights or None,
                            })
                        if beam_deliveries:
                            frac_entry['beam_delivery'] = beam_deliveries
                        if delivered_total > 0:
                            frac_entry['delivered_meterset'] = delivered_total
                            if not frac_entry.get('beam_meterset'):
                                frac_entry['beam_meterset'] = delivered_total
                    except Exception:
                        pass
                    fractions_details.append(frac_entry)
            except Exception:
                pass

            fractions_path = patient_dir / "fractions.xlsx"
            if fractions_details:
                try:
                    import pandas as _pd

                    df_frac_raw = _pd.DataFrame(fractions_details)
                    if not df_frac_raw.empty:
                        df_frac_raw["treatment_time"] = df_frac_raw["treatment_time"].fillna("")
                        plan_primary = str(co.plan_sop_uid) if co.plan_sop_uid else next(iter(plan_uids), "")
                        df_frac_raw["plan_key"] = df_frac_raw["plan_sop"].fillna("")
                        if plan_primary:
                            df_frac_raw.loc[df_frac_raw["plan_key"] == "", "plan_key"] = plan_primary
                        else:
                            df_frac_raw.loc[df_frac_raw["plan_key"] == "", "plan_key"] = "NO_PLAN"
                        df_frac_raw["treatment_date"] = df_frac_raw["treatment_date"].astype(str)
                        df_frac_raw.sort_values(
                            by=["plan_key", "treatment_date", "treatment_time", "sop_instance_uid"],
                            inplace=True,
                            ignore_index=True,
                        )

                        def _dense_rank_dates(values: _pd.Series) -> _pd.Series:
                            order: dict[str, int] = {}
                            seq: list[int] = []
                            next_idx = 1
                            for date_str in values.astype(str):
                                key = date_str
                                if key not in order:
                                    order[key] = next_idx
                                    next_idx += 1
                                seq.append(order[key])
                            return _pd.Series(seq, index=values.index)

                        inferred = df_frac_raw.groupby("plan_key")['treatment_date'].transform(_dense_rank_dates)
                        df_frac_raw["fraction_number_inferred"] = inferred

                        if df_frac_raw["fraction_number"].notna().any():
                            filled = df_frac_raw.groupby(["plan_key", "treatment_date"])['fraction_number'].transform(
                                lambda s: s.dropna().iloc[0] if not s.dropna().empty else None
                            )
                            df_frac_raw["fraction_number"] = filled.where(
                                filled.notna(),
                                df_frac_raw["fraction_number_inferred"],
                            )
                        else:
                            df_frac_raw["fraction_number"] = df_frac_raw["fraction_number_inferred"]

                        df_frac_raw["fraction_number"] = df_frac_raw["fraction_number"].astype("Int64")

                        aggregated_rows: list[dict[str, object]] = []
                        for (plan_key, frac_num), grp in df_frac_raw.groupby(["plan_key", "fraction_number"], dropna=False):
                            grp_sorted = grp.sort_values(by=["treatment_date", "treatment_time"], kind="stable")
                            first_row = grp_sorted.iloc[0]
                            treatment_date = str(first_row["treatment_date"])
                            start_time = str(grp_sorted["treatment_time"].min()) if not grp_sorted["treatment_time"].isna().all() else ""
                            end_time = str(grp_sorted["treatment_time"].max()) if not grp_sorted["treatment_time"].isna().all() else ""
                            machines = [
                                str(x).strip()
                                for x in grp_sorted["treatment_machine"].tolist()
                                if str(x).strip()
                            ]
                            machine_repr = ";".join(sorted(set(machines))) if machines else str(first_row["treatment_machine"])
                            source_paths_all = ";".join([
                                str(x)
                                for x in _pd.unique(grp_sorted["source_path"])
                                if str(x)
                            ])
                            sops_all = ";".join([
                                str(x)
                                for x in _pd.unique(grp_sorted["sop_instance_uid"])
                                if str(x)
                            ])
                            dose_sum = grp_sorted["delivered_dose_gy"].dropna()
                            meterset_sum = grp_sorted["beam_meterset"].dropna()
                            component_times = ";".join([
                                str(t)
                                for t in grp_sorted["treatment_time"].astype(str)
                                if str(t)
                            ])

                            aggregated_rows.append({
                                "treatment_date": treatment_date,
                                "treatment_time": start_time,
                                "treatment_time_end": end_time,
                                "plan_sop": first_row["plan_sop"] or ("" if plan_key in {"", "NO_PLAN"} else str(plan_key)),
                                "fraction_number": int(frac_num) if _pd.notna(frac_num) else None,
                                "treatment_machine": machine_repr,
                                "source_path": first_row["source_path"],
                                "source_paths_all": source_paths_all,
                                "sop_instance_uid": first_row["sop_instance_uid"],
                                "sop_instance_uids_all": sops_all,
                                "delivered_dose_gy": float(dose_sum.sum()) if not dose_sum.empty else None,
                                "beam_meterset": float(meterset_sum.sum()) if not meterset_sum.empty else None,
                                "records_merged": int(len(grp_sorted)),
                                "component_times": component_times,
                            })

                        df_frac = _pd.DataFrame(aggregated_rows)
                        df_frac.sort_values(by=["treatment_date", "fraction_number"], inplace=True, ignore_index=True)
                        publish_workbook(fractions_path, df_frac)

                        raw_export_path = patient_dir / "metadata" / "fractions_raw.xlsx"
                        try:
                            raw_export_path.parent.mkdir(parents=True, exist_ok=True)
                            publish_workbook(raw_export_path, df_frac_raw)
                        except Exception as exc:
                            propagate_persistence_failure(exc)
                            logger.debug("Failed to export raw fractions detail for %s", patient_dir)

                        frac_numbers = df_frac.get("fraction_number")
                        if frac_numbers is not None:
                            fractions_count = int(frac_numbers.dropna().nunique())
                        else:
                            fractions_count = len(df_frac)
                    else:
                        publish_workbook(fractions_path, df_frac_raw)
                        fractions_count = 0
                except Exception as exc:
                    propagate_persistence_failure(exc)
                    logger.warning(
                        "Failed to write fractions summary for %s: %s",
                        patient_dir,
                        exc,
                        exc_info=True,
                    )
            elif fractions_path.exists():
                try:
                    fractions_path.unlink()
                except Exception:
                    pass

            dose_grid = {}
            try:
                if co.rd_path.exists():
                    ds_rd = pydicom.dcmread(str(co.rd_path), stop_before_pixels=False)
                    dose_grid = {
                        'DoseSummationType': str(getattr(ds_rd, 'DoseSummationType', '')),
                        'Rows': int(getattr(ds_rd, 'Rows', 0) or 0),
                        'Columns': int(getattr(ds_rd, 'Columns', 0) or 0),
                        'NumberOfFrames': int(getattr(ds_rd, 'NumberOfFrames', 0) or 0),
                    }
                    try:
                        ps = getattr(ds_rd, 'PixelSpacing', [None, None])
                        dose_grid['PixelSpacing'] = [float(ps[0]), float(ps[1])] if ps and len(ps) >= 2 else []
                    except Exception:
                        pass
                    try:
                        ipv = getattr(ds_rd, 'ImagePositionPatient', None)
                        if ipv and len(ipv) == 3:
                            dose_grid['ImagePositionPatient'] = [float(x) for x in ipv]
                    except Exception:
                        pass
                    try:
                        offsets = getattr(ds_rd, 'GridFrameOffsetVector', None)
                        if offsets:
                            dose_grid['GridFrameOffsetVector'] = [float(x) for x in offsets]
                    except Exception:
                        pass
                    try:
                        if hasattr(ds_rd, 'DoseGridScaling') and ds_rd.DoseGridScaling is not None:
                            dose_grid['DoseGridScaling'] = float(ds_rd.DoseGridScaling)
                    except Exception:
                        pass
                    try:
                        import numpy as _np
                        px = getattr(ds_rd, 'PixelData', None)
                        if px is not None:
                            arr = ds_rd.pixel_array.astype(float) * float(getattr(ds_rd, 'DoseGridScaling', 1.0))
                            dose_grid['DoseStats'] = {
                                'minGy': float(_np.min(arr)),
                                'maxGy': float(_np.max(arr)),
                                'meanGy': float(_np.mean(arr)),
                            }
                    except Exception:
                        pass
            except Exception:
                pass

            ct_summary = _planning_ct_summary(co.dirs.dicom_ct)

            seg_dicom_path = ""
            try:
                seg_dicom_files = sorted(co.dirs.segmentation_totalseg.glob("*/*.dcm"))
                if seg_dicom_files:
                    seg_dicom_path = str(seg_dicom_files[0])
            except Exception:
                seg_dicom_path = ""

            seg_manifest_paths: List[str] = []
            try:
                for manifest_path in co.dirs.segmentation_totalseg.glob("*/manifest.json"):
                    if manifest_path.exists():
                        seg_manifest_paths.append(str(manifest_path))
            except Exception:
                pass

            candidate_prescribed_dose_gy = (
                co.total_prescription_gy
                if co.total_prescription_gy is not None
                else (plan_total_rx if plan_total_rx > 0 else None)
            )
            candidate_resolved_prescribed_dose_total_gy = (
                co.resolved_prescription_total_gy
                if co.resolved_prescription_total_gy is not None
                else plan_resolved_total_rx
            )
            selected_plan_contract: list[dict[str, object]] = []
            for item in co.selected_plan_contract:
                serialized = dict(item)
                serialized["path"] = relative_contract_path(
                    patient_dir, Path(str(item.get("path") or ""))
                )
                selected_plan_contract.append(serialized)
            selected_dose_contract: list[dict[str, object]] = []
            for item in co.selected_dose_contract:
                serialized = dict(item)
                serialized["path"] = relative_contract_path(
                    patient_dir, Path(str(item.get("path") or ""))
                )
                selected_dose_contract.append(serialized)
            per_plan_delivery_contract: list[dict[str, object]] = []
            for item in co.per_plan_delivery_contract:
                serialized = dict(item)
                plan_path = str(item.get("plan_path") or "")
                serialized["plan_path"] = (
                    relative_contract_path(patient_dir, Path(plan_path))
                    if plan_path
                    else ""
                )
                per_plan_delivery_contract.append(serialized)

            authoritative_rtstruct = None
            if co.rs_path and co.rs_path.exists() and co.authoritative_rtstruct_uid:
                authoritative_rtstruct = {
                    "sop_instance_uid": co.authoritative_rtstruct_uid,
                    "path": relative_contract_path(patient_dir, co.rs_path),
                }
            plan_artifact = None
            if co.rp_path.exists() and co.plan_sop_uid:
                plan_artifact = {
                    "sop_instance_uid": str(co.plan_sop_uid),
                    "path": relative_contract_path(patient_dir, co.rp_path),
                    "source_plan_uids": list(co.source_plan_uids),
                }
            selected_plan_uids = [
                str(item.get("sop_instance_uid") or "")
                for item in selected_plan_contract
            ]
            treatment_technique_contract = build_treatment_technique_contract(
                [Path(str(item["path"])) for item in co.selected_plan_contract],
                course_dir=patient_dir,
            )
            selected_dose_uids = [
                str(item.get("sop_instance_uid") or "")
                for item in selected_dose_contract
            ]
            selected_dose_types = [
                str(item.get("dose_summation_type") or "").upper()
                for item in selected_dose_contract
            ]
            dose_grid_contract = None
            if co.rd_path.exists() and co.dose_sop_uid and selected_plan_uids and selected_dose_uids:
                dose_grid_contract = {
                    "sop_instance_uid": str(co.dose_sop_uid),
                    "path": relative_contract_path(patient_dir, co.rd_path),
                    "dose_summation_type": str(dose_grid.get("DoseSummationType") or "").upper(),
                    "semantics": (
                        UNKNOWN_DELIVERY_DOSE_GRID_SEMANTICS
                        if co.delivery_status
                        in {
                            "delivered_but_records_absent",
                            "delivery_unresolved",
                            "no_records_at_all",
                        }
                        else DOSE_GRID_SEMANTICS
                    ),
                    "source_plan_uids": selected_plan_uids,
                    "source_dose_uids": selected_dose_uids,
                    "source_dose_summation_types": selected_dose_types,
                }
            prescribed_dose_scope = str(
                co.dose_classification.get("prescribed_dose_scope") or ""
            )
            if not prescribed_dose_scope:
                if candidate_resolved_prescribed_dose_total_gy is None:
                    prescribed_dose_scope = "UNRESOLVED_COMPONENT"
                elif co.dose_classification.get("should_sum") and len(selected_plan_contract) > 1:
                    prescribed_dose_scope = "COURSE_TOTAL_SUMMED"
                else:
                    prescribed_dose_scope = "SINGLE_PLAN_TOTAL"
            dicom_prescribed_dose_scope = prescribed_dose_scope
            dicom_published_dose = _scope_aware_course_dose_publication(
                prescribed_dose_scope=dicom_prescribed_dose_scope,
                course_prescribed_dose_gy=candidate_prescribed_dose_gy,
                course_resolved_prescribed_dose_total_gy=(
                    candidate_resolved_prescribed_dose_total_gy
                ),
                plan_prescribed_dose_gy=(plan_total_rx if plan_total_rx > 0 else None),
                plan_resolved_prescribed_dose_total_gy=plan_resolved_total_rx,
                delivered_dose_gy=co.delivered_dose_gy,
                delivery_status=co.delivery_status,
                delivery_method=co.delivery_method,
            )
            dose_classification_contract = dict(co.dose_classification)
            clinical_prescription_evidence = None
            previous_clinical_prescription_evidence = (
                _previous_clinical_prescription_evidence(
                    patient_id=co.patient_id,
                    course_id=co.course_id,
                    course_dir=co.dirs.root,
                    current_contract=co.course_contract,
                )
            )
            if clinical_record_index is not None and selected_plan_contract:
                plan_dates: set[str] = set()
                treatment_dates: set[str] = set()
                eligible_clinical_plans = []
                for item in co.per_plan_delivery_contract:
                    path = Path(str(item.get("plan_path") or ""))
                    if not approved_plan_paths([path]):
                        continue
                    eligible_clinical_plans.append(item)
                    treatment_dates.update(
                        str(value)
                        for value in item.get("treatment_dates", []) or []
                        if str(value).strip()
                    )
                    plan_path = str(item.get("plan_path") or "")
                    if not plan_path:
                        continue
                    try:
                        plan_dataset = read_dicom_header(
                            plan_path, stop_before_pixels=True, force=True
                        )
                    except Exception:
                        continue
                    plan_date = str(
                        getattr(plan_dataset, "RTPlanDate", "") or ""
                    ).strip()
                    if plan_date:
                        plan_dates.add(plan_date)
                clinical_prescription_evidence = adjudicate_clinical_prescription(
                    clinical_record_index,
                    patient_id=co.patient_id,
                    course_id=co.course_id,
                    course_start_date=(
                        start_date.isoformat()
                        if start_date is not None
                        else (co.course_start or "")
                    ),
                    course_end_date=(
                        end_date.isoformat() if end_date is not None else ""
                    ),
                    plan_dates=sorted(plan_dates),
                    treatment_dates=sorted(treatment_dates),
                    dicom_resolved_total_gy=(
                        dicom_published_dose[
                            "resolved_prescribed_dose_total_gy"
                        ]
                    ),
                    dicom_prescribed_dose_scope=dicom_prescribed_dose_scope,
                    dicom_classification=str(
                        co.dose_classification.get("classification") or ""
                    )
                    or None,
                    per_plan_delivery=eligible_clinical_plans,
                )
                clinical_prescription_evidence["dicom"]["delivery_status"] = (
                    co.delivery_status
                )
                clinical_prescription_evidence["dicom"]["delivery_method"] = (
                    co.delivery_method
                )
                clinical_prescription_evidence["dicom"]["delivered_dose_gy"] = (
                    co.delivered_dose_gy
                )
                if (
                    co.dose_classification.get("classification") == DECLARED_CONCURRENT_COMPONENTS
                    and clinical_prescription_evidence.get("outcome") == "RESOLVED_FROM_CLINICAL_RECORD"
                ):
                    # Declared concurrent components have no additive course total, so a register total does not
                    # resolve one; the matched record and its parsed site totals stay in the evidence.
                    clinical_prescription_evidence["outcome"] = "UNRESOLVED"
                    clinical_prescription_evidence["reason"] = (
                        "DECLARED_CONCURRENT_COMPONENTS_HAVE_NO_ADDITIVE_COURSE_TOTAL"
                    )
                    for key in ("clinical_resolved_total_gy", "effective_resolved_total_gy",
                                "effective_prescription_source"):
                        clinical_prescription_evidence.pop(key, None)
                clinical_prescription_evidence = record_clinical_evidence_regeneration(
                    clinical_prescription_evidence,
                    previous_clinical_prescription_evidence,
                )
                if (
                    clinical_prescription_evidence.get("outcome")
                    == "RESOLVED_FROM_CLINICAL_RECORD"
                    and co.dose_classification.get("classification") != DECLARED_CONCURRENT_COMPONENTS
                ):
                    clinical_total = float(
                        clinical_prescription_evidence[
                            "clinical_resolved_total_gy"
                        ]
                    )
                    candidate_prescribed_dose_gy = clinical_total
                    candidate_resolved_prescribed_dose_total_gy = clinical_total
                    prescribed_dose_scope = CLINICAL_RESOLVED_SCOPE
                    dose_classification_contract[
                        "dicom_prescribed_dose_scope"
                    ] = dicom_prescribed_dose_scope
                    dose_classification_contract[
                        "prescribed_dose_scope"
                    ] = prescribed_dose_scope
                    phase_classification = clinical_prescription_evidence.get(
                        "fractionation_classification"
                    )
                    clinical_delivery = _clinical_delivery_publication(
                        clinical_prescription_evidence=(
                            clinical_prescription_evidence
                        ),
                        delivered_dose_gy=co.delivered_dose_gy,
                        delivery_status=co.delivery_status,
                        delivery_method=co.delivery_method,
                    )
                    co.delivered_dose_gy = clinical_delivery["delivered_dose_gy"]
                    co.delivery_status = clinical_delivery["delivery_status"]
                    co.delivery_method = clinical_delivery["delivery_method"]
                    if clinical_delivery["independently_established"]:
                        if not isinstance(phase_classification, dict):
                            raise CourseContractError(
                                "clinical_prescription_evidence.fractionation_classification must be a JSON object when clinical delivery is independently established"
                            )
                        dose_classification_contract[
                            "dicom_reason"
                        ] = dose_classification_contract.get("reason")
                        dose_classification_contract[
                            "dicom_warnings"
                        ] = list(dose_classification_contract.get("warnings") or [])
                        dose_classification_contract[
                            "dicom_classification"
                        ] = dose_classification_contract.get("classification")
                        dose_classification_contract["classification"] = (
                            "TWO_FRACTIONATION_PHASES"
                        )
                        dose_classification_contract["reason"] = str(
                            phase_classification.get("basis") or ""
                        )
                        dose_classification_contract["prescription_plan_uids"] = [
                            str(item.get("plan_sop_uid") or "")
                            for item in phase_classification.get(
                                "phase_plan_bindings", []
                            )
                            if str(item.get("plan_sop_uid") or "")
                        ]
                        dose_classification_contract[
                            "prescription_classification"
                        ] = "two_fractionation_phases"
                        dose_classification_contract[
                            "clinical_fractionation_evidence"
                        ] = phase_classification
                        warning = (
                            "Clinical treatment record and delivered RTRECORD counts "
                            "confirm two completed fractionation phases; superseded "
                            "RTPLAN planned counts remain in per-plan evidence."
                        )
                        if warning not in co.delivery_warnings:
                            co.delivery_warnings.append(warning)
            elif clinical_record_index is not None:
                # No selected plan exists for this course (e.g. an undated
                # plan-less fragment), so the prescription question is
                # vacuous — but the absence must still be evidenced rather
                # than silent. Adjudicate with empty plan inputs: the
                # matcher documents a REFUSED outcome bound to the workbook
                # identity instead of leaving no evidence record at all.
                clinical_prescription_evidence = adjudicate_clinical_prescription(
                    clinical_record_index,
                    patient_id=co.patient_id,
                    course_id=co.course_id,
                    course_start_date=(
                        start_date.isoformat()
                        if start_date is not None
                        else (co.course_start or "")
                    ),
                    course_end_date=(
                        end_date.isoformat() if end_date is not None else ""
                    ),
                    plan_dates=[],
                    treatment_dates=[],
                    dicom_resolved_total_gy=None,
                    dicom_prescribed_dose_scope=dicom_prescribed_dose_scope,
                    dicom_classification=str(
                        co.dose_classification.get("classification") or ""
                    )
                    or None,
                    per_plan_delivery=[],
                )
                clinical_prescription_evidence["dicom"]["delivery_status"] = (
                    co.delivery_status
                )
                clinical_prescription_evidence["dicom"]["delivery_method"] = (
                    co.delivery_method
                )
                clinical_prescription_evidence["dicom"]["delivered_dose_gy"] = (
                    co.delivered_dose_gy
                )
                clinical_prescription_evidence = record_clinical_evidence_regeneration(
                    clinical_prescription_evidence,
                    previous_clinical_prescription_evidence,
                )
            published_dose = _scope_aware_course_dose_publication(
                prescribed_dose_scope=prescribed_dose_scope,
                course_prescribed_dose_gy=candidate_prescribed_dose_gy,
                course_resolved_prescribed_dose_total_gy=(
                    candidate_resolved_prescribed_dose_total_gy
                ),
                plan_prescribed_dose_gy=(plan_total_rx if plan_total_rx > 0 else None),
                plan_resolved_prescribed_dose_total_gy=plan_resolved_total_rx,
                delivered_dose_gy=co.delivered_dose_gy,
                delivery_status=co.delivery_status,
                delivery_method=co.delivery_method,
            )
            prescribed_dose_gy = published_dose["prescribed_dose_gy"]
            resolved_prescribed_dose_total_gy = published_dose[
                "resolved_prescribed_dose_total_gy"
            ]
            co.delivered_dose_gy = published_dose["delivered_dose_gy"]
            co.delivery_status = str(published_dose["delivery_status"])
            co.delivery_method = published_dose["delivery_method"]
            dose_response_eligible = _course_dose_response_eligible(
                prescribed_dose_scope=prescribed_dose_scope,
                resolved_prescribed_dose_total_gy=(
                    resolved_prescribed_dose_total_gy
                ),
                delivered_dose_gy=co.delivered_dose_gy,
                delivery_status=co.delivery_status,
            )
            dose_completeness = classify_course_dose_completeness(
                selected_plans=selected_plan_contract,
                selected_doses=selected_dose_contract,
                dose_classification=dose_classification_contract,
                dose_grid=dose_grid_contract,
                per_plan_delivery=per_plan_delivery_contract,
                delivery_status=str(co.delivery_status),
                spatial_mapping_validated=co.dose_spatial_mapping_validated,
            )
            dose_response_eligible = bool(
                dose_response_eligible
                and dose_completeness["status"] == "eligible"
            )
            dose_response_ineligibility_reason_code: str | None = None
            dose_response_ineligibility_reason: str | None = None
            if not dose_response_eligible:
                if dose_completeness["status"] != "eligible":
                    dose_response_ineligibility_reason_code = str(
                        dose_completeness.get("reason_code")
                        or "course_dose_not_defensible"
                    )
                    dose_response_ineligibility_reason = str(
                        dose_completeness.get("reason")
                        or "Course-level dose completeness was not established."
                    )
                elif (
                    prescribed_dose_scope.startswith("UNRESOLVED_")
                    or resolved_prescribed_dose_total_gy is None
                ):
                    dose_response_ineligibility_reason_code = (
                        "course_prescription_scope_unresolved"
                    )
                    dose_response_ineligibility_reason = (
                        "A verified complete course-dose grid is available, but the "
                        "course prescription scope is unresolved."
                    )
                elif (
                    co.delivered_dose_gy is None
                    or co.delivery_status
                    not in {"fully_delivered", "partially_delivered"}
                ):
                    dose_response_ineligibility_reason_code = (
                        "course_delivery_evidence_unresolved"
                    )
                    dose_response_ineligibility_reason = (
                        "A verified complete course-dose grid is available, but "
                        "RTRECORD evidence does not establish an estimable delivered "
                        "course dose."
                    )
                else:
                    dose_response_ineligibility_reason_code = (
                        "dose_response_other_requirements_unresolved"
                    )
                    dose_response_ineligibility_reason = (
                        "A verified complete course-dose grid is available, but another "
                        "dose-response eligibility requirement is unresolved."
                    )
                warning = (
                    "Dose-response eligibility withheld: "
                    + dose_response_ineligibility_reason
                )
                if warning not in co.delivery_warnings:
                    co.delivery_warnings.append(warning)
            if dose_grid_contract is not None:
                dose_grid_contract["dose_completeness_status"] = dose_completeness[
                    "status"
                ]
                dose_grid_contract["dose_completeness_category"] = dose_completeness[
                    "category"
                ]
                dose_grid_contract["dose_completeness_reason_code"] = dose_completeness[
                    "reason_code"
                ]
                dose_grid_contract["dose_completeness_reason"] = dose_completeness[
                    "reason"
                ]
                dose_grid_contract["delivered_fraction_weights"] = dose_completeness[
                    "delivered_fraction_weights"
                ]
            if dose_grid_contract is not None:
                dose_grid_contract["semantics"] = (
                    DOSE_GRID_SEMANTICS
                    if dose_completeness["status"] == "eligible"
                    else UNKNOWN_DELIVERY_DOSE_GRID_SEMANTICS
                )
            if prescribed_dose_scope.startswith("UNRESOLVED_"):
                warning = (
                    "Course prescription scope is unresolved; course-level "
                    "prescription and delivered Gy totals are withheld while "
                    "per-plan delivery and fraction counts are retained."
                )
                if warning not in co.delivery_warnings:
                    co.delivery_warnings.append(warning)
            dose_threshold_gy = float(config.max_total_dose_gy)
            dose_plausibility = _dose_plausibility(
                resolved_prescribed_dose_total_gy,
                co.delivered_dose_gy,
                dose_threshold_gy,
            )
            if dose_plausibility["dose_plausibility_warning"]:
                logger.warning(
                    "PLAUSIBILITY WARNING: %s/%s exceeds configured dose threshold %.1f Gy "
                    "(resolved_prescribed_total=%s, delivered=%s)",
                    co.patient_id,
                    co.course_id,
                    dose_threshold_gy,
                    resolved_prescribed_dose_total_gy,
                    co.delivered_dose_gy,
                )
            dose_qc_contract = {
                "status": dose_plausibility["dose_qc_status"],
                "pass": dose_plausibility["dose_qc_pass"],
                "threshold_gy": dose_plausibility["dose_plausibility_threshold_gy"],
                "reasons": dose_plausibility["dose_qc_reasons"],
            }
            logger.info(
                "[organize] %s/%s source prescription=%s resolved total=%s scope=%s",
                co.patient_id,
                co.course_id,
                prescribed_dose_gy,
                resolved_prescribed_dose_total_gy,
                prescribed_dose_scope,
            )
            nifti_provenance = None
            if co.primary_nifti and Path(co.primary_nifti).is_file():
                nifti_path = Path(co.primary_nifti)
                nifti_base = nifti_path.name[:-7] if nifti_path.name.endswith(".nii.gz") else nifti_path.stem
                nifti_sidecar = nifti_path.parent / f"{nifti_base}.metadata.json"
                if not nifti_sidecar.exists():
                    try:
                        ct_provenance = _ct_provenance(co.dirs.dicom_ct)
                        try:
                            nifti_geometry = {
                                "size": [int(value) for value in sitk.ReadImage(str(nifti_path)).GetSize()],
                                "spacing": [float(value) for value in sitk.ReadImage(str(nifti_path)).GetSpacing()],
                                "origin": [float(value) for value in sitk.ReadImage(str(nifti_path)).GetOrigin()],
                                "direction": [float(value) for value in sitk.ReadImage(str(nifti_path)).GetDirection()],
                            }
                        except Exception:
                            nifti_geometry = {}
                        fallback_meta = {
                            **ct_provenance,
                            "nifti_geometry": nifti_geometry,
                            "nifti_sha256": hashlib.sha256(nifti_path.read_bytes()).hexdigest(),
                        }
                        nifti_sidecar.write_text(json.dumps(fallback_meta, indent=2, sort_keys=True), encoding="utf-8")
                    except Exception as exc:
                        raise CourseContractError(
                            f"planning CT NIfTI provenance sidecar is missing or cannot be created: {nifti_sidecar}"
                        ) from exc
                try:
                    nifti_meta = json.loads(nifti_sidecar.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise CourseContractError(
                        f"planning CT NIfTI provenance sidecar is missing or unreadable: {nifti_sidecar}"
                    ) from exc
                if not isinstance(nifti_meta, dict):
                    raise CourseContractError(
                        f"planning CT NIfTI provenance sidecar is not an object: {nifti_sidecar}"
                    )
                required_nifti_keys = (
                    "series_instance_uid",
                    "sop_hash",
                    "geometry",
                    "nifti_geometry",
                    "nifti_sha256",
                )
                if any(key not in nifti_meta for key in required_nifti_keys):
                    raise CourseContractError(
                        f"planning CT NIfTI provenance sidecar is incomplete: {nifti_sidecar}"
                    )
                nifti_provenance = {
                    "sidecar_path": relative_contract_path(patient_dir, nifti_sidecar),
                    "series_instance_uid": nifti_meta["series_instance_uid"],
                    "sop_hash": nifti_meta["sop_hash"],
                    "geometry": nifti_meta["geometry"],
                    "nifti_geometry": nifti_meta["nifti_geometry"],
                    "nifti_sha256": hashlib.sha256(nifti_path.read_bytes()).hexdigest(),
                }
                if isinstance(nifti_meta.get("nifti_conversion"), dict):
                    nifti_provenance["nifti_conversion"] = nifti_meta["nifti_conversion"]
                if isinstance(nifti_meta.get("instance_selection"), dict):
                    nifti_provenance["instance_selection"] = nifti_meta["instance_selection"]
            course_contract = {
                "version": COURSE_CONTRACT_VERSION,
                "authority": "organize",
                "patient_id": str(co.patient_id),
                "course_id": co.course_id,
                "course_key": co.course_key,
                "selected_plans": selected_plan_contract,
                "selected_doses": selected_dose_contract,
                "treatment_technique": treatment_technique_contract,
                "dose_classification": dose_classification_contract,
                "dose_completeness": dose_completeness,
                "clinical_prescription_evidence": clinical_prescription_evidence,
                "authoritative_rtstruct": authoritative_rtstruct,
                "planning_ct": {
                    "status": co.planning_ct_status,
                    "series_instance_uid": str(co.planning_ct_series_uid or ""),
                    "referenced_series_uids": co.planning_ct_referenced_series_uids,
                    "nifti_provenance": nifti_provenance,
                    **({"exclusion": co.planning_ct_exclusion} if co.planning_ct_exclusion else {}),
                    **({"conversion_failure": co.planning_ct_conversion}
                       if co.planning_ct_conversion.get("status") == "refused" else {}),
                    "dicom_dir": (
                        relative_contract_path(patient_dir, co.dirs.dicom_ct)
                        if co.dirs.dicom_ct.is_dir() and any(co.dirs.dicom_ct.iterdir())
                        else ""
                    ),
                    "nifti_path": (
                        relative_contract_path(patient_dir, co.primary_nifti)
                        if co.primary_nifti and Path(co.primary_nifti).is_file()
                        else ""
                    ),
                },
                "plan_artifact": plan_artifact,
                "dose_grid": dose_grid_contract,
                "dvh": build_dvh_decision(
                    len(selected_plan_contract),
                    len(selected_dose_contract),
                    str(co.delivery_status),
                    dose_response_eligible=dose_response_eligible,
                    dose_completeness=dose_completeness,
                ),
                "delivery": {
                    "prescribed_dose_gy": prescribed_dose_gy,
                    "prescribed_dose_scope": prescribed_dose_scope,
                    "resolved_prescribed_dose_total_gy": resolved_prescribed_dose_total_gy,
                    "delivered_dose_gy": co.delivered_dose_gy,
                    "delivered_dose_provenance": co.delivered_dose_provenance,
                    "delivered_dose_value_methods": co.delivered_dose_value_methods,
                    "physical_delivered_dose_grid_available": co.physical_delivered_dose_grid_available,
                    "status": co.delivery_status,
                    "method": co.delivery_method,
                    "dose_response_field": DOSE_RESPONSE_FIELD,
                    "dose_response_eligible": dose_response_eligible,
                    "dose_response_eligibility_basis": (
                        DOSE_RESPONSE_ELIGIBILITY_BASIS
                    ),
                    "dose_response_ineligibility_reason_code": (
                        dose_response_ineligibility_reason_code
                    ),
                    "dose_response_ineligibility_reason": (
                        dose_response_ineligibility_reason
                    ),
                    "dose_response_dose_completeness": {
                        "status": dose_completeness["status"],
                        "category": dose_completeness["category"],
                        "reason_code": dose_completeness["reason_code"],
                    },
                    "prescription_source": (
                        "CLINICAL_RECORD"
                        if prescribed_dose_scope == CLINICAL_RESOLVED_SCOPE
                        else "DICOM"
                        if resolved_prescribed_dose_total_gy is not None
                        else None
                    ),
                    "per_plan": per_plan_delivery_contract,
                    "warnings": co.delivery_warnings,
                    "unresolved_record_plan_uids": co.unresolved_record_plan_uids,
                },
                "dose_qc": dose_qc_contract,
            }
            co.course_contract = course_contract
            case_meta = {
                "patient_id": str(co.patient_id),
                "course_key": co.course_key,
                "course_id": co.course_id,
                "rp_path": str(co.rp_path) if co.rp_path.exists() else "",
                "rd_path": str(co.rd_path) if co.rd_path.exists() else "",
                "rs_path": str(co.rs_path) if co.rs_path and co.rs_path.exists() else "",
                "plan_sop_uid": str(co.plan_sop_uid or ""),
                "dose_sop_uid": str(co.dose_sop_uid or ""),
                "source_plan_uids": co.source_plan_uids or [],
                "source_dose_uids": co.source_dose_uids or [],
                "rs_auto_path": str((patient_dir / "RS_auto.dcm")) if (patient_dir / "RS_auto.dcm").exists() else "",
                "seg_dicom_path": seg_dicom_path,
                "seg_dir": str(co.dirs.segmentation_totalseg) if co.dirs.segmentation_totalseg.exists() else "",
                "segmentation_original_dir": str(co.dirs.segmentation_original) if co.dirs.segmentation_original.exists() else "",
                "segmentation_totalseg_manifests": seg_manifest_paths,
                "ct_dir": str(co.dirs.dicom_ct) if co.dirs.dicom_ct.exists() else "",
                "primary_nifti": str(co.primary_nifti) if co.primary_nifti and Path(co.primary_nifti).exists() else "",
                "ct_study_uid": ct_summary.get('ct_study_uid', ''),
                "dicom_related_files": sorted(str(p) for p in co.related_dicom),
                "dicom_related_count": len(co.related_dicom),
                "nifti_files": [str(p) for p in nifti_files],
                "planned_fractions": planned_fractions,
                "beams_count": beams_count,
                "beam_energies": beam_energies,
                "treatment_machine": machine_name,
                "total_prescription_gy": prescribed_dose_gy,
                "prescribed_dose_scope": prescribed_dose_scope,
                "resolved_prescribed_dose_total_gy": resolved_prescribed_dose_total_gy,
                "dose_response_eligible": dose_response_eligible,
                "dose_response_ineligibility_reason_code": (
                    dose_response_ineligibility_reason_code
                ),
                "dose_response_ineligibility_reason": (
                    dose_response_ineligibility_reason
                ),
                "dose_completeness": dose_completeness,
                "delivered_dose_provenance": co.delivered_dose_provenance,
                "dose_response_eligibility_basis": DOSE_RESPONSE_ELIGIBILITY_BASIS,
                "prescription_source": (
                    "CLINICAL_RECORD"
                    if prescribed_dose_scope == CLINICAL_RESOLVED_SCOPE
                    else "DICOM"
                    if resolved_prescribed_dose_total_gy is not None
                    else None
                ),
                "clinical_prescription_outcome": (
                    clinical_prescription_evidence.get("outcome")
                    if clinical_prescription_evidence is not None
                    else None
                ),
                "clinical_prescription_reason": (
                    clinical_prescription_evidence.get("reason")
                    if clinical_prescription_evidence is not None
                    else None
                ),
                "clinical_prescription_evidence": clinical_prescription_evidence,
                "treatment_technique": treatment_technique_contract["classification"],
                "treatment_technique_contract": treatment_technique_contract,
                "delivered_dose_gy": co.delivered_dose_gy,
                "delivery_status": co.delivery_status,
                "delivery_method": co.delivery_method,
                "delivered_record_count": co.delivered_record_count,
                "delivered_fraction_count": co.delivered_fraction_count,
                "planned_fraction_count": co.planned_fraction_count,
                "course_fraction_totals_basis": co.course_fraction_totals_basis,
                "course_fraction_totals_reason": co.course_fraction_totals_reason,
                "delivery_plan_details": co.delivery_plan_details,
                "delivery_warnings": co.delivery_warnings,
                "unresolved_record_plan_uids": co.unresolved_record_plan_uids,
                "planning_ct_status": co.planning_ct_status,
                "planning_ct_referenced_series_uids": co.planning_ct_referenced_series_uids,
                **dose_plausibility,
                "course_start_date": (start_date.isoformat() if start_date else (co.course_start or "")),
                "course_end_date": end_date.isoformat() if end_date else "",
                "fractions_count": (
                    None if course_fraction_totals_withheld else fractions_count
                ),
                "fractions_file": str(fractions_path) if fractions_details else "",
                "dose_grid": dose_grid,
                "dose_grid_semantics": (
                    dose_grid_contract.get("semantics") if dose_grid_contract is not None else None
                ),
                "dose_response_dose_field": DOSE_RESPONSE_FIELD,
                "course_contract": course_contract,
            }
            case_meta.update(ct_summary)
            if manual_manifest:
                case_meta["segmentation_original_manifest"] = manual_manifest
            try:
                if co.rp_path.exists():
                    ds_rp = read_dicom_header(str(co.rp_path), stop_before_pixels=True)
                    prescriptions = []
                    try:
                        for dr in getattr(ds_rp, 'DoseReferenceSequence', []) or []:
                            entry = {
                                'DoseReferenceNumber': getattr(dr, 'DoseReferenceNumber', None),
                                'DoseReferenceDescription': str(getattr(dr, 'DoseReferenceDescription', '')),
                                'DoseReferenceStructureType': str(getattr(dr, 'DoseReferenceStructureType', '')),
                                'TargetPrescriptionDose': float(getattr(dr, 'TargetPrescriptionDose', 0.0) or 0.0) if hasattr(dr, 'TargetPrescriptionDose') else None,
                            }
                            prescriptions.append(entry)
                    except Exception:
                        pass
                    plan_date = str(getattr(ds_rp, 'RTPlanDate', ''))
                    plan_time = str(getattr(ds_rp, 'RTPlanTime', ''))
                    plan_intent = str(getattr(ds_rp, 'PlanIntent', '')) if hasattr(ds_rp, 'PlanIntent') else ''
                    approval_date = str(getattr(ds_rp, 'ApprovalStatusDate', '')) if hasattr(ds_rp, 'ApprovalStatusDate') else ''
                    approval_time = str(getattr(ds_rp, 'ApprovalStatusTime', '')) if hasattr(ds_rp, 'ApprovalStatusTime') else ''
                    review_date = str(getattr(ds_rp, 'ReviewDate', '')) if hasattr(ds_rp, 'ReviewDate') else ''
                    review_time = str(getattr(ds_rp, 'ReviewTime', '')) if hasattr(ds_rp, 'ReviewTime') else ''
                    reviewer_name = str(getattr(ds_rp, 'ReviewerName', '')) if hasattr(ds_rp, 'ReviewerName') else ''
                    patient_name = str(getattr(ds_rp, 'PatientName', ''))
                    patient_sex = str(getattr(ds_rp, 'PatientSex', '')) if hasattr(ds_rp, 'PatientSex') else ''
                    patient_birth_date = str(getattr(ds_rp, 'PatientBirthDate', '')) if hasattr(ds_rp, 'PatientBirthDate') else ''
                    patient_weight_kg = None
                    patient_height_m = None
                    try:
                        if hasattr(ds_rp, 'PatientWeight') and ds_rp.PatientWeight is not None:
                            patient_weight_kg = float(ds_rp.PatientWeight)
                    except Exception:
                        pass
                    try:
                        if hasattr(ds_rp, 'PatientSize') and ds_rp.PatientSize is not None:
                            patient_height_m = float(ds_rp.PatientSize)
                    except Exception:
                        pass
                    age_years = None
                    try:
                        birth_date_text = str(getattr(ds_rp, 'PatientBirthDate', '') or getattr(ds_rp, 'PatientBirthDate', ''))
                        if birth_date_text and plan_date and len(birth_date_text) == 8 and len(plan_date) == 8:
                            d_dob = datetime.datetime.strptime(birth_date_text, '%Y%m%d').date()
                            d_plan = datetime.datetime.strptime(plan_date, '%Y%m%d').date()
                            age_years = int((d_plan - d_dob).days // 365.25)
                    except Exception:
                        pass
                    patient_bmi = None
                    try:
                        if patient_weight_kg and patient_height_m and patient_height_m > 0:
                            patient_bmi = float(patient_weight_kg / (patient_height_m ** 2))
                    except Exception:
                        pass
                    gantry_angles = []
                    coll_angles = []
                    couch_angles = []
                    try:
                        for b in getattr(ds_rp, 'BeamSequence', []) or []:
                            cps = getattr(b, 'ControlPointSequence', []) or []
                            if cps:
                                for cp in cps:
                                    if hasattr(cp, 'GantryAngle'):
                                        try: gantry_angles.append(float(cp.GantryAngle))
                                        except (ValueError, TypeError) as e:
                                            logger.debug("Failed to parse GantryAngle: %s", e)
                                    if hasattr(cp, 'BeamLimitingDeviceAngle'):
                                        try: coll_angles.append(float(cp.BeamLimitingDeviceAngle))
                                        except (ValueError, TypeError) as e:
                                            logger.debug("Failed to parse BeamLimitingDeviceAngle: %s", e)
                                    if hasattr(cp, 'PatientSupportAngle'):
                                        try: couch_angles.append(float(cp.PatientSupportAngle))
                                        except (ValueError, TypeError) as e:
                                            logger.debug("Failed to parse PatientSupportAngle: %s", e)
                            else:
                                if hasattr(b, 'GantryAngle'):
                                    try: gantry_angles.append(float(b.GantryAngle))
                                    except (ValueError, TypeError) as e:
                                        logger.debug("Failed to parse GantryAngle: %s", e)
                                if hasattr(b, 'BeamLimitingDeviceAngle'):
                                    try: coll_angles.append(float(b.BeamLimitingDeviceAngle))
                                    except (ValueError, TypeError) as e:
                                        logger.debug("Failed to parse BeamLimitingDeviceAngle: %s", e)
                                if hasattr(b, 'PatientSupportAngle'):
                                    try: couch_angles.append(float(b.PatientSupportAngle))
                                    except (ValueError, TypeError) as e:
                                        logger.debug("Failed to parse PatientSupportAngle: %s", e)
                    except Exception:
                        pass
                    def _stats(arr):
                        import numpy as _np
                        if not arr:
                            return {'mean': None, 'std': None, 'min': None, 'max': None, 'unique': 0}
                        a = _np.array(arr, dtype=float)
                        return {
                            'mean': float(_np.nanmean(a)),
                            'std': float(_np.nanstd(a)),
                            'min': float(_np.nanmin(a)),
                            'max': float(_np.nanmax(a)),
                            'unique': int(len(_np.unique(_np.round(a, 1))))
                        }
                    geom = {
                        'gantry': _stats(gantry_angles),
                        'collimator': _stats(coll_angles),
                        'couch': _stats(couch_angles),
                    }
                    def _infer(ga, nbeams):
                        import numpy as _np
                        if not ga:
                            return ''
                        ua = len(set(int(round(x)) for x in ga))
                        if ua > max(1, nbeams*2) and (_np.ptp(ga) > 20 or _np.std(ga) > 15):
                            return 'VMAT/ARC'
                        return 'STATIC/IMRT'
                    geom['technique_inferred'] = _infer(gantry_angles, beams_count)

                    prescriptions_by_roi = []
                    roiname_by_num = {}
                    try:
                        if (patient_dir / "RS.dcm").exists():
                            ds_rs_map = read_dicom_header(str(patient_dir / "RS.dcm"), stop_before_pixels=True)
                            for roi in getattr(ds_rs_map, 'StructureSetROISequence', []) or []:
                                roiname_by_num[int(getattr(roi, 'ROINumber', -1))] = str(getattr(roi, 'ROIName', ''))
                    except Exception:
                        pass
                    for dr in getattr(ds_rp, 'DoseReferenceSequence', []) or []:
                        try:
                            roi_num = getattr(dr, 'ReferencedROINumber', None)
                            if roi_num is None:
                                continue
                            prescriptions_by_roi.append({
                                'ROI_Number': int(roi_num),
                                'ROI_Name': roiname_by_num.get(int(roi_num), ''),
                                'TargetPrescriptionDose': float(getattr(dr, 'TargetPrescriptionDose', 0.0) or 0.0) if hasattr(dr, 'TargetPrescriptionDose') else None,
                            })
                        except Exception:
                            continue
                    physicians_of_record = []
                    try:
                        por = getattr(ds_rp, 'PhysiciansOfRecord', None)
                        if por is not None:
                            if isinstance(por, (list, tuple)):
                                physicians_of_record = [str(x) for x in por]
                            else:
                                physicians_of_record = [str(por)]
                    except Exception:
                        pass
                    referring_physician = str(getattr(ds_rp, 'ReferringPhysicianName', '')) if hasattr(ds_rp, 'ReferringPhysicianName') else ''
                    performing_physician = str(getattr(ds_rp, 'PerformingPhysicianName', '')) if hasattr(ds_rp, 'PerformingPhysicianName') else ''
                    operators_name = []
                    try:
                        opn = getattr(ds_rp, 'OperatorsName', None)
                        if opn is not None:
                            if isinstance(opn, (list, tuple)):
                                operators_name = [str(x) for x in opn]
                            else:
                                operators_name = [str(opn)]
                    except Exception:
                        pass

                    meterset_by_beam = {}
                    total_meterset = None
                    try:
                        total = 0.0
                        for fg in getattr(ds_rp, 'FractionGroupSequence', []) or []:
                            for rb in getattr(fg, 'ReferencedBeamSequence', []) or []:
                                bnum = getattr(rb, 'ReferencedBeamNumber', None)
                                bm = getattr(rb, 'BeamMeterset', None)
                                if bm is not None:
                                    try:
                                        bm_val = float(bm)
                                        total += bm_val
                                        if bnum is not None:
                                            meterset_by_beam[int(bnum)] = bm_val
                                    except Exception:
                                        pass
                        total_meterset = total if total > 0 else None
                    except Exception:
                        pass

                    beam_info = []
                    try:
                        for b in getattr(ds_rp, 'BeamSequence', []) or []:
                            cps = getattr(b, 'ControlPointSequence', []) or []
                            num_cps = len(cps) if cps else 0
                            gantry_angles = []
                            if cps:
                                for cp in cps:
                                    if hasattr(cp, 'GantryAngle'):
                                        try: gantry_angles.append(float(cp.GantryAngle))
                                        except (ValueError, TypeError) as e:
                                            logger.debug("Failed to parse GantryAngle: %s", e)
                            else:
                                if hasattr(b, 'GantryAngle'):
                                    try: gantry_angles.append(float(b.GantryAngle))
                                    except (ValueError, TypeError) as e:
                                        logger.debug("Failed to parse GantryAngle: %s", e)
                            gantry_span = float(np.ptp(gantry_angles)) if gantry_angles else None
                            is_arc = bool(num_cps >= 30 and (gantry_span or 0) > 80)
                            bnum = int(getattr(b, 'BeamNumber', 0) or 0)
                            bname = str(getattr(b, 'BeamName', ''))
                            beam_info.append({
                                'BeamNumber': bnum,
                                'BeamName': bname,
                                'BeamType': str(getattr(b, 'BeamType', '')),
                                'RadiationType': str(getattr(b, 'RadiationType', '')),
                                'NominalBeamEnergy': float(getattr(b, 'NominalBeamEnergy', 0.0) or 0.0) if hasattr(b, 'NominalBeamEnergy') else None,
                                'NumberOfControlPoints': num_cps,
                                'GantrySpan': gantry_span,
                                'IsArc': is_arc,
                                'BeamMeterset': meterset_by_beam.get(bnum),
                            })
                    except Exception:
                        pass

                    try:
                        arcs = [bi for bi in beam_info if bi.get('IsArc')]
                        static = [bi for bi in beam_info if not bi.get('IsArc')]
                        technique_inferred = 'VMAT/ARC' if arcs else 'STATIC/IMRT'
                    except Exception:
                        technique_inferred = case_meta.get('beam_geometry', {}).get('technique_inferred', '')

                    case_meta.update({
                        "plan_name": getattr(ds_rp, "RTPlanLabel", "") or getattr(ds_rp, "RTPlanName", ""),
                        "plan_date": plan_date,
                        "plan_time": plan_time,
                        "plan_intent": plan_intent,
                        "approval": getattr(ds_rp, "ApprovalStatus", ""),
                        "approval_status_date": approval_date,
                        "approval_status_time": approval_time,
                        "review_date": review_date,
                        "review_time": review_time,
                        "reviewer_name": reviewer_name,
                        "patient_name": patient_name,
                        "patient_sex": patient_sex,
                        "patient_birth_date": patient_birth_date,
                        "patient_weight_kg": patient_weight_kg,
                        "patient_height_m": patient_height_m,
                        "patient_bmi": patient_bmi,
                        "prescriptions": prescriptions,
                        "prescriptions_by_roi": prescriptions_by_roi,
                        "patient_age_at_plan": age_years,
                        "beam_geometry": geom,
                        "beam_info": beam_info,
                        "total_meterset": total_meterset,
                        "meterset_by_beam": meterset_by_beam or None,
                        "physicians_of_record": physicians_of_record,
                        "referring_physician": referring_physician,
                        "performing_physician": performing_physician,
                        "operators_name": operators_name,
                        "technique_inferred": technique_inferred,
                    })
            except Exception:
                pass
            try:
                if (patient_dir / "RS.dcm").exists():
                    ds_rs = read_dicom_header(str(patient_dir / "RS.dcm"), stop_before_pixels=True)
                    rois = []
                    for roi in getattr(ds_rs, 'StructureSetROISequence', []) or []:
                        nm = getattr(roi, 'ROIName', None)
                        if nm:
                            rois.append(str(nm))
                    case_meta["structures"] = ", ".join(rois)
                    try:
                        name_l = [x.lower() for x in rois]
                        case_meta['roi_count'] = len(rois)
                        case_meta['ptv_count'] = sum(1 for x in name_l if 'ptv' in x)
                        case_meta['ctv_count'] = sum(1 for x in name_l if 'ctv' in x)
                        case_meta['oar_count'] = case_meta['roi_count'] - case_meta['ptv_count'] - case_meta['ctv_count']
                    except Exception:
                        pass
            except Exception:
                pass
            if dose_grid:
                case_meta['dose_units'] = None
                case_meta['dose_type'] = None
                try:
                    ds_rd2 = read_dicom_header(str(co.rd_path), stop_before_pixels=True)
                    case_meta['dose_units'] = str(getattr(ds_rd2, 'DoseUnits', ''))
                    case_meta['dose_type'] = str(getattr(ds_rd2, 'DoseType', ''))
                except Exception:
                    pass

            try:
                _validate_and_publish_case_metadata(patient_dir, case_meta)
            except Exception as exc:
                raise CourseContractError(
                    f"failed to publish authoritative course contract for {patient_dir}: {exc}"
                ) from exc
            try:
                import pandas as _pd

                publish_workbook(meta_dir / "case_metadata.xlsx", _pd.DataFrame([case_meta]))
            except Exception as exc:
                propagate_persistence_failure(exc)
                logger.debug("Failed to write case metadata XLSX for %s: %s", patient_dir, exc)
        except Exception as exc:
            propagate_persistence_failure(exc)
            reason = f"{type(exc).__name__}: {exc}"
            if co.planning_ct_conversion.get("method") == "planning_ct_image_type_localizer_exclusion":
                reason = str(co.planning_ct_conversion.get("reason_code") or "ct_localizer_publication_failed")
            _remove_course_done(config, co.patient_id, co.course_key)
            quarantine_path: Path | None = None
            try:
                quarantine_path = quarantine_course_directory(
                    config.output_root,
                    patient_dir,
                    patient=co.patient_id,
                    course=co.course_id,
                    reason=reason,
                    phase="producer_contract_validation",
                )
            except Exception as quarantine_exc:
                (patient_dir / ".organized").unlink(missing_ok=True)
                (meta_dir / "case_metadata.json").unlink(missing_ok=True)
                quarantine_failure = (
                    f"{co.patient_id}/{co.course_id}: {reason}; quarantine failed: "
                    f"{type(quarantine_exc).__name__}: {quarantine_exc}"
                )
                quarantine_failures.append(quarantine_failure)
                reason = quarantine_failure
            organize_entries.append(
                {
                    "patient": co.patient_id,
                    "course": co.course_id,
                    "course_key": co.course_key,
                    "path": str(patient_dir),
                    "status": STATUS_TECHNICAL_QUARANTINE,
                    **({"planning_ct_conversion": co.planning_ct_conversion}
                       if co.planning_ct_conversion else {}),
                    "reason": reason,
                    "quarantine_path": (
                        str(quarantine_path) if quarantine_path is not None else None
                    ),
                }
            )
            logger.error(
                "Technically quarantined organized course %s/%s: %s",
                co.patient_id,
                co.course_id,
                reason,
            )
            continue

        _record_course_done(config, co.patient_id, co.course_key, patient_dir)
        if inventory(map(Path, course_progress[patient_dir].source_paths)) != course_progress[patient_dir].source_manifest:
            raise OrganizeDiscoveryError("Source bytes changed during course contract publication")
        course_progress[patient_dir].commit_artifacts(_organized_artifacts(patient_dir))
        _publish_course_progress_marker(patient_dir, course_progress[patient_dir])
        validated_outputs.append(co)
        organize_entries.append(
            {
                "patient": co.patient_id,
                "course": co.course_id,
                "course_key": co.course_key,
                "path": str(patient_dir),
                "status": STATUS_VALIDATED,
                **({"planning_ct_conversion": nifti_provenance["nifti_conversion"]}
                   if nifti_provenance and "nifti_conversion" in nifti_provenance else {}),
                **({"planning_ct_exclusion": co.planning_ct_exclusion} if co.planning_ct_exclusion else {}),
                "reason": None,
                "quarantine_path": None,
            }
        )

    if inventory(_source_candidate_paths(config.dicom_root, scope_ids), config.dicom_root) != discovered_bytes:
        raise OrganizeDiscoveryError("Source discovery changed during organize")
    source_dispositions = _reconcile_published_plan_dispositions(
        validated_outputs, source_dispositions,
    )
    source_dispositions = summarize_dispositions(
        source_dispositions["plans"],
        record_errors=source_dispositions["record_read_errors"],
        unresolved_record_plans=source_dispositions["unresolved_record_plans"],
    )
    source_dispositions["discovery_scope_patient_ids"] = scope_ids
    source_dispositions["source_root"] = str(config.dicom_root.resolve())
    source_dispositions["source_scope_fingerprint"] = source_fingerprint
    source_dispositions["course_publication_status"] = "complete"
    write_source_plan_dispositions(config.output_root, source_dispositions)
    organize_ledger = write_organize_ledger(
        config.output_root, organize_entries, source_plan_dispositions=source_dispositions,
    )
    logger.info(
        "Organize contract ledger: attempted=%d validated=%d technical_quarantines=%d",
        organize_ledger["attempted_course_count"],
        organize_ledger["validated_course_count"],
        organize_ledger["technical_quarantine_count"],
    )

    copy_manager.save_caches()
    logger.info("DICOM copy statistics: %s", copy_manager.stats)

    if quarantine_failures:
        raise CourseContractError(
            "could not revoke one or more technically quarantined courses after "
            "processing the full cohort: " + " | ".join(quarantine_failures)
        )

    return validated_outputs
