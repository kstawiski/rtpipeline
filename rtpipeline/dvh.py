from __future__ import annotations

from .radiomics_rasterizer import opencv_runtime_provenance
from .dvh_generation import output_path, logical_path, staging, effective_settings, measured_rows

import copy
from dataclasses import dataclass
import hashlib
import json
import logging
from math import ceil, isfinite, prod
from operator import index
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk

logger = logging.getLogger(__name__)
DVH_METRIC_VERSION = "2026-09-05-grid-support-derived-mask-d003-v5"
from .dvh_support import (rtstruct_grid_coverage, mask_grid_coverage,
                          nifti_identity, publish_derived_mask, validate_derived_mask, sha256_file,
                          roi_nonvolume_coverage, unbinned_plane_summary, combine_dose_summaries,
                          contour_slab_widths, contour_geometry_volume,
                          weighted_plane_dvh)
NEAR_ZERO_TARGET_D95_GY = 0.1
# Target zero-dose classes counted by ``summarize_target_near_zero_rows``.
NEAR_ZERO_TARGET_ZERO_DOSE_STATUSES = (
    "zero_dose_outside_dose_grid",
    "zero_dose_partly_inside_dose_grid",
    "zero_dose_in_grid",
    "zero_dose_geometry_unresolved",
)
# Per-ROI dose-response status for a near-zero target that no selected plan
# binds, in a course whose plan-bound targets are all dosed on the grid.
EXCLUDED_TARGET_NOT_BOUND_STATUS = "excluded_target_not_bound_to_course_plan"
# Fallback plan-target binding (2026-09-25) used only when no dose reference of the
# selected plan(s) names or numbers any target ROI (e.g. a SITE reference described
# with a clinical label such as a nodal site name): a target-like ROI measured on the
# selected grid with D95 at or above this fraction of the course's resolved
# prescription is evidently treated by the course plan.
PRESCRIPTION_COVERAGE_BINDING_FRACTION = 0.9

# Modules whose content determines a DVH measurement. A cached DVH is only
# reusable if the code that produced it still matches: ``_is_dvh_up_to_date``
# validated schema, provenance, contract and QC but never the producing code,
# so a corrected classifier never reached an already-measured course. The stage
# reused the old numbers and the completion sentinel then stamped the current
# revision onto them, which asserts a provenance that never happened.
#
# Deliberately narrower than the dvh stage's ``code_sources``: those include the
# Snakefile and cli.py, so editing an unrelated rule would discard every cached
# measurement in the cohort.
DVH_MEASUREMENT_CODE_SOURCES = (
    "auto_rtstruct.py",
    "course_contract.py",
    "custom_structures.py",
    "custom_structures_rtstruct.py",
    "dvh.py",
    "dvh_nifti_masks.py",
    "dvh_rtstruct_crop.py",
    "dvh_support.py",
    "dvh_rotation.py",
    "planning_dose_selection.py",
    "composite_course_dose.py",
    "plan_approval.py",
    "organize.py",
    "prescription.py",
    "rt_details.py",
    "rtstruct_geometry.py",
    "nonuniform_ct_conversion.py",
    "rtstruct_identity.py",
    "utils.py",
)

_DVH_MEASUREMENT_CODE_SHA256: Optional[str] = None
_DVH_MEASUREMENT_CODE_RESOLVED = False


def _current_dvh_measurement_code_sha256() -> Optional[str]:
    """Digest of the modules that decide DVH numbers, or ``None`` if unreadable.

    Read current source bytes on every decision. An unreadable identity cannot
    authorize reuse.
    """
    global _DVH_MEASUREMENT_CODE_SHA256, _DVH_MEASUREMENT_CODE_RESOLVED
    from .stage_completion import content_sha256, file_sha256

    package_root = Path(__file__).resolve().parent
    sources: List[Dict[str, str]] = []
    digest: Optional[str] = None
    try:
        for relative in sorted(set(DVH_MEASUREMENT_CODE_SOURCES)):
            source = package_root / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            sources.append({"path": relative, "sha256": file_sha256(source)})
        digest = content_sha256(sources)
    except (OSError, ValueError) as exc:
        logger.warning("Cannot establish DVH measurement code identity: %s", exc)
        digest = None
    _DVH_MEASUREMENT_CODE_SHA256 = digest
    _DVH_MEASUREMENT_CODE_RESOLVED = True
    return digest


RELATIVE_DVH_METRIC_COLUMNS = (
    "Dmean%",
    "Dmax%",
    "Dmin%",
    "D95%",
    "D98%",
    "D2%",
    "D50%",
    "HI%",
    "Spread%",
    "V95%Rx (cm³)",
    "V95%Rx (%)",
    "V100%Rx (cm³)",
    "V100%Rx (%)",
)
TARGET_ROI_INTERPRETED_TYPES = frozenset(
    {"PTV", "CTV", "GTV", "ITV", "TARGET", "TREATED_VOLUME"}
)
_UNSPECIFIED_ROI_INTERPRETED_TYPES = frozenset({"", "UNKNOWN", "UNDEFINED"})


def _is_target_structure(
    name: object, interpreted_type: object | None = None
) -> bool:
    """Route target-like DVH checks using DICOM type, then broad name candidacy.

    This is dose/QC routing, not a governed CT radiomics tissue-class decision.
    A name candidate never overrides coverage, provenance, or prescription gates.
    """
    from .rt_details import is_target_volume_candidate

    roi_type = str(interpreted_type or "").strip().upper()
    if roi_type in TARGET_ROI_INTERPRETED_TYPES:
        return True
    if roi_type not in _UNSPECIFIED_ROI_INTERPRETED_TYPES:
        return False
    return is_target_volume_candidate(name)


def _is_target_structure_name(name: object) -> bool:
    """Backward-compatible name-only target classification."""
    return _is_target_structure(name)


def _roi_interpreted_type_map(rtstruct_ds: object) -> dict[int, str]:
    interpreted: dict[int, str] = {}
    for observation in getattr(rtstruct_ds, "RTROIObservationsSequence", None) or []:
        try:
            roi_number = int(getattr(observation, "ReferencedROINumber"))
        except (AttributeError, TypeError, ValueError):
            continue
        interpreted[roi_number] = str(
            getattr(observation, "RTROIInterpretedType", "") or ""
        ).strip().upper()
    return interpreted


def _dose_grid_contour_coordinates(
    rtstruct_ds: object, roi_number: int
) -> tuple[list[np.ndarray], int]:
    contours: list[np.ndarray] = []
    unresolved_contour_count = 0
    for roi_contour in getattr(rtstruct_ds, "ROIContourSequence", None) or []:
        try:
            if int(getattr(roi_contour, "ReferencedROINumber", -1)) != int(roi_number):
                continue
        except (TypeError, ValueError):
            continue
        for contour in getattr(roi_contour, "ContourSequence", None) or []:
            geometric_type = str(
                getattr(contour, "ContourGeometricType", "") or ""
            ).strip().upper()
            raw = getattr(contour, "ContourData", None)
            try:
                values = np.asarray(
                    [float(value) for value in (raw or [])], dtype=float
                )
            except (TypeError, ValueError):
                unresolved_contour_count += 1
                continue
            point_count = values.size // 3 if values.size % 3 == 0 else 0
            geometry_supported = (
                not geometric_type
                or geometric_type in {"CLOSED_PLANAR", "CLOSEDPLANAR_XOR"}
                and point_count >= 3
                or geometric_type == "POINT"
                and point_count == 1
            )
            if (
                values.size < 3
                or values.size % 3
                or not np.isfinite(values).all()
            ):
                unresolved_contour_count += 1
                continue
            points = values.reshape((-1, 3))
            if (geometric_type in {"CLOSED_PLANAR", "CLOSEDPLANAR_XOR"}
                    and len(np.unique(points, axis=0)) < 3):
                # A planar item with fewer than three distinct points bounds no
                # area. Converting a segmentation mask to contours emits one for
                # a stray boundary voxel, and it contributes nothing a rasteriser
                # or a coverage test could use. Counting it unresolved made the
                # whole ROI's dose-grid coverage undeterminable, which suppressed
                # its prescription-relative metrics. Skip it; judge coverage on
                # the items that do carry geometry.
                continue
            if not geometry_supported:
                unresolved_contour_count += 1
                continue
            contours.append(values.reshape((-1, 3)))
    return contours, unresolved_contour_count


def _clip_polygon_to_axis_bound(
    polygon: np.ndarray,
    *,
    axis: int,
    boundary: float,
    keep_above: bool,
    tolerance: float,
) -> np.ndarray:
    """Clip a planar 3D polygon to one axis-aligned half-space."""
    if len(polygon) == 0:
        return polygon

    def inside(point: np.ndarray) -> bool:
        if keep_above:
            return bool(point[axis] >= boundary - tolerance)
        return bool(point[axis] <= boundary + tolerance)

    clipped: list[np.ndarray] = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside != previous_inside:
            denominator = float(current[axis] - previous[axis])
            if denominator != 0.0:
                fraction = (boundary - float(previous[axis])) / denominator
                fraction = min(max(fraction, 0.0), 1.0)
                clipped.append(previous + fraction * (current - previous))
        if current_inside:
            clipped.append(current)
        previous = current
        previous_inside = current_inside
    if not clipped:
        return np.empty((0, 3), dtype=float)
    return np.asarray(clipped, dtype=float)


def _polygon_intersects_box(
    polygon: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
) -> bool:
    """Return whether a planar contour polygon intersects a 3D axis-aligned box."""
    if len(polygon) == 0:
        return False
    if len(polygon) == 1:
        return bool(
            np.all(polygon[0] >= lower - tolerance)
            and np.all(polygon[0] <= upper + tolerance)
        )
    clipped = np.asarray(polygon, dtype=float)
    for axis in range(3):
        clipped = _clip_polygon_to_axis_bound(
            clipped,
            axis=axis,
            boundary=float(lower[axis]),
            keep_above=True,
            tolerance=tolerance,
        )
        clipped = _clip_polygon_to_axis_bound(
            clipped,
            axis=axis,
            boundary=float(upper[axis]),
            keep_above=False,
            tolerance=tolerance,
        )
        if len(clipped) == 0:
            return False
    return True


def classify_zero_dose_roi_geometry(
    rtstruct_ds: object, roi_number: int, dose_ds: object, *, automatic_source=None
) -> dict[str, object]:
    """Classify near-zero ROI dose by contour coverage of the RTDOSE grid."""
    disposition = roi_nonvolume_coverage(rtstruct_ds, roi_number, automatic_source=automatic_source)
    if disposition and disposition['status'] in {'nonmeasurable_auto_sliver', 'degenerate_contours'}:
        return disposition
    try:
        rows = int(getattr(dose_ds, "Rows"))
        columns = int(getattr(dose_ds, "Columns"))
        frames = int(getattr(dose_ds, "NumberOfFrames"))
        spacing = np.asarray([float(value) for value in dose_ds.PixelSpacing], dtype=float)
        origin = np.asarray([float(value) for value in dose_ds.ImagePositionPatient], dtype=float)
        orientation = np.asarray(
            [float(value) for value in dose_ds.ImageOrientationPatient], dtype=float
        )
        offsets = np.asarray(
            [float(value) for value in getattr(dose_ds, "GridFrameOffsetVector")],
            dtype=float,
        )
        if (
            rows <= 0
            or columns <= 0
            or frames <= 0
            or spacing.size != 2
            or not np.isfinite(spacing).all()
            or bool(np.any(spacing <= 0))
        ):
            raise ValueError("dose grid dimensions or spacing are invalid")
        if (
            origin.size != 3
            or not np.isfinite(origin).all()
            or orientation.size != 6
            or not np.isfinite(orientation).all()
            or offsets.size != frames
            or not np.isfinite(offsets).all()
        ):
            raise ValueError("dose grid orientation or frame offsets are invalid")
        column_direction = orientation[:3]
        row_direction = orientation[3:]
        column_norm = np.linalg.norm(column_direction)
        row_norm = np.linalg.norm(row_direction)
        if column_norm == 0 or row_norm == 0:
            raise ValueError("dose grid orientation vectors are invalid")
        column_direction = column_direction / column_norm
        row_direction = row_direction / row_norm
        if abs(float(column_direction @ row_direction)) > 1e-4:
            raise ValueError("dose grid orientation vectors are not orthogonal")
        normal_direction = np.cross(column_direction, row_direction)
        normal_norm = np.linalg.norm(normal_direction)
        if normal_norm == 0:
            raise ValueError("dose grid orientation vectors are collinear")
        normal_direction = normal_direction / normal_norm
        # DICOM permits absolute patient-z frame offsets only for the canonical
        # axial orientation. Convert that option to offsets relative to the
        # ImagePositionPatient used by the coordinate transform below.
        canonical_axial = np.allclose(
            orientation,
            np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            atol=1e-6,
        )
        if canonical_axial and np.isclose(offsets[0], origin[2], atol=1e-3):
            offsets = offsets - origin[2]
    except (AttributeError, TypeError, ValueError):
        return {
            "status": "zero_dose_geometry_unresolved",
            "reason": "RTDOSE grid geometry is incomplete or malformed.",
        }

    contours, unresolved_contour_count = _dose_grid_contour_coordinates(
        rtstruct_ds, roi_number
    )
    if unresolved_contour_count:
        return {
            "status": "zero_dose_geometry_unresolved",
            "reason": (
                f"ROI has {unresolved_contour_count} malformed or unsupported contour "
                "item(s), so coverage of the complete contour set cannot be established."
            ),
        }
    if not contours:
        return {
            "status": "zero_dose_geometry_unresolved",
            "reason": "ROI has no valid contour coordinates for dose-grid comparison.",
        }

    column_bounds = (0.0, float(columns - 1) * float(spacing[1]))
    row_bounds = (0.0, float(rows - 1) * float(spacing[0]))
    frame_bounds = (float(np.min(offsets)), float(np.max(offsets)))
    grid_lower = np.asarray(
        [column_bounds[0], row_bounds[0], frame_bounds[0]], dtype=float
    )
    grid_upper = np.asarray(
        [column_bounds[1], row_bounds[1], frame_bounds[1]], dtype=float
    )
    tolerance_mm = 1e-3
    all_contours_inside = True
    any_contour_intersects = False

    for contour in contours:
        relative = contour - origin
        grid_contour = np.column_stack(
            (
                relative @ column_direction,
                relative @ row_direction,
                relative @ normal_direction,
            )
        )
        vertices_inside = (
            (grid_contour[:, 0] >= column_bounds[0] - tolerance_mm)
            & (grid_contour[:, 0] <= column_bounds[1] + tolerance_mm)
            & (grid_contour[:, 1] >= row_bounds[0] - tolerance_mm)
            & (grid_contour[:, 1] <= row_bounds[1] + tolerance_mm)
            & (grid_contour[:, 2] >= frame_bounds[0] - tolerance_mm)
            & (grid_contour[:, 2] <= frame_bounds[1] + tolerance_mm)
        )
        contour_inside = bool(np.all(vertices_inside))
        all_contours_inside &= contour_inside
        if contour_inside or _polygon_intersects_box(
            grid_contour, grid_lower, grid_upper, tolerance_mm
        ):
            any_contour_intersects = True

    if all_contours_inside:
        return {
            "status": "zero_dose_in_grid",
            "reason": "All valid ROI contour points lie inside the selected RTDOSE grid bounds.",
        }
    if any_contour_intersects:
        return {
            "status": "zero_dose_partly_inside_dose_grid",
            "reason": (
                "Valid ROI contour geometry intersects the selected RTDOSE grid but is not "
                "entirely contained by its bounds."
            ),
        }
    return {
        "status": "zero_dose_outside_dose_grid",
        "reason": (
            "The valid ROI contour polygons do not intersect the selected RTDOSE grid. "
            "The computed zero is not a whole-ROI dose measurement."
        ),
    }


def _near_zero_dose_geometry_qc(
    metrics: Mapping[str, object],
    *,
    target_like: bool,
    rtstruct_ds: object | None,
    roi_number: int | None,
    dose_ds: object | None,
) -> dict[str, Any]:
    """Apply Task 15 zero-dose geometry QC to exact and target D95 near-zeros."""
    trigger_metric: str | None = None
    trigger_value: float | None = None
    try:
        raw_dmax = metrics.get("DmaxGy")
        if raw_dmax is not None:
            dmax = float(raw_dmax)  # type: ignore[arg-type]
            if np.isfinite(dmax) and dmax == 0.0:
                trigger_metric = "DmaxGy"
                trigger_value = dmax
    except (TypeError, ValueError):
        pass
    if trigger_metric is None and target_like:
        try:
            raw_d95 = metrics.get("D95Gy")
            if raw_d95 is not None:
                d95 = float(raw_d95)  # type: ignore[arg-type]
                if np.isfinite(d95) and 0.0 <= d95 <= NEAR_ZERO_TARGET_D95_GY + 1e-12:
                    trigger_metric = "D95Gy"
                    trigger_value = d95
        except (TypeError, ValueError):
            pass
    if trigger_metric is None:
        return {
            "status": "not_zero",
            "reason": (
                f"DmaxGy is positive and target D95Gy is above {NEAR_ZERO_TARGET_D95_GY:g} Gy."
                if target_like
                else "DmaxGy is positive."
            ),
            "trigger_metric": None,
            "trigger_value_gy": None,
        }
    if rtstruct_ds is None or roi_number is None or dose_ds is None:
        return {
            "status": "zero_dose_geometry_unresolved",
            "reason": (
                f"{trigger_metric} is {trigger_value:g} Gy, but the ROI has no RTSTRUCT "
                "contour geometry for comparison with the selected RTDOSE grid."
            ),
            "trigger_metric": trigger_metric,
            "trigger_value_gy": trigger_value,
        }
    geometry = classify_zero_dose_roi_geometry(rtstruct_ds, roi_number, dose_ds)
    return {
        "status": geometry["status"],
        "reason": (
            f"{trigger_metric} is {trigger_value:g} Gy. {geometry['reason']}"
        ),
        "trigger_metric": trigger_metric,
        "trigger_value_gy": trigger_value,
    }


def _is_dose_derived_metric_column(column: object) -> bool:
    name = str(column)
    if name == "Volume (cm³)":
        return False
    if name in {
        "DmeanGy",
        "DmaxGy",
        "DminGy",
        "D95Gy",
        "D90Gy",
        "D2ccGy",
        "D98Gy",
        "D2Gy",
        "D50Gy",
        "D1ccGy",
        "D0.1ccGy",
        "D0.03ccGy",
        "HI",
        "SpreadGy",
        "IntegralDose_Gycm3",
        *RELATIVE_DVH_METRIC_COLUMNS,
    }:
        return True
    return bool(
        re.fullmatch(r"V(?:\d+(?:\.\d+)?Gy|(?:95|100)%Rx) \((?:cm³|%)\)", name)
    )


def _resample_mask_to_ct_if_equivalent(
    mask_image: sitk.Image, ct_image: sitk.Image
) -> sitk.Image | None:
    """Resample a mask only after the shared physical-grid equivalence gate passes."""
    from .auto_rtstruct import _geometry_compatible

    if not _geometry_compatible(mask_image, ct_image):
        return None
    return sitk.Resample(
        mask_image,
        ct_image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        mask_image.GetPixelID(),
    )


def apply_course_dose_quarantine(rows: list[dict], reason: str) -> None:
    """Suppress prescription-relative values when a course becomes ineligible.

    Absolute measurements remain available for reconciliation. Coverage and
    target-specific quarantine statuses retain their more specific reasons.
    """
    for row in rows:
        row["dose_response_quarantine_status"] = "pending_plan_target_reconciliation"
        row["dose_response_quarantine_reason"] = reason
        row["dose_response_eligible"] = False
        row["dose_metric_usable_for_dose_response"] = False
        for column in RELATIVE_DVH_METRIC_COLUMNS:
            row[column] = None
        status = str(row.get("relative_metric_status") or "")
        if not (status.startswith("unavailable_") or status in {
            "quarantined_near_zero_requires_reconciliation", "suppressed_non_ebrt",
            EXCLUDED_TARGET_NOT_BOUND_STATUS,
        }):
            row["relative_metric_status"] = "excluded_dose_response_ineligible"
            row["relative_metric_reason"] = reason
        if row.get("HI_status") == "computed":
            row["HI_status"] = "excluded_dose_response_ineligible"
            row["HI_reason"] = reason


def _normalize_plan_target_name(value: object) -> str:
    """Exact-match key: case-insensitive, trimmed, internal whitespace collapsed."""
    return " ".join(str(value or "").split()).casefold()


def _is_near_zero_target_row(row: Mapping[str, object]) -> bool:
    return bool(row.get("target_like")) and (
        str(row.get("zero_dose_status") or "") in NEAR_ZERO_TARGET_ZERO_DOSE_STATUSES
    )


def _row_roi_name(row: Mapping[str, object]) -> str:
    return str(row.get("ROI_OriginalName") or row.get("ROI_Name") or "")


def _finite_d95_gy(row: Mapping[str, object]) -> float | None:
    value = row.get("D95Gy")
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    return float(value) if np.isfinite(float(value)) else None


def _row_roi_number(row: Mapping[str, object]) -> int | None:
    try:
        value = row.get("ROI_Number")
        return int(value) if value is not None else None  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def read_plan_dose_references(plan_paths: Iterable[Path]) -> dict[str, object]:
    """Read DoseReferenceSequence items and structure-set references of selected plans."""
    plans: list[dict[str, object]] = []
    unreadable: list[str] = []
    for path in plan_paths:
        try:
            plan = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception as exc:
            unreadable.append(f"{path}: {exc}")
            continue
        references = []
        for index, item in enumerate(getattr(plan, "DoseReferenceSequence", None) or []):
            try:
                roi_number = (
                    int(item.ReferencedROINumber)
                    if "ReferencedROINumber" in item
                    and str(item.ReferencedROINumber).strip()
                    else None
                )
            except (TypeError, ValueError):
                roi_number = None
            description = str(getattr(item, "DoseReferenceDescription", "") or "")
            references.append(
                {
                    "index": index,
                    "dose_reference_number": (
                        str(getattr(item, "DoseReferenceNumber", "") or "") or None
                    ),
                    "dose_reference_type": (
                        str(getattr(item, "DoseReferenceType", "") or "").strip().upper()
                        or None
                    ),
                    "structure_type": (
                        str(getattr(item, "DoseReferenceStructureType", "") or "")
                        .strip()
                        .upper()
                        or None
                    ),
                    "description": description.strip() or None,
                    "referenced_roi_number": roi_number,
                }
            )
        plans.append(
            {
                "plan_sop_instance_uid": str(getattr(plan, "SOPInstanceUID", "") or ""),
                "plan_path": str(path),
                "referenced_rtstruct_sop_instance_uids": sorted(
                    {
                        str(getattr(ref, "ReferencedSOPInstanceUID", "") or "").strip()
                        for ref in getattr(plan, "ReferencedStructureSetSequence", None) or []
                    }
                    - {""}
                ),
                "dose_references": references,
            }
        )
    return {"plans": plans, "unreadable_plans": unreadable}


def reconcile_near_zero_plan_targets(
    rows: list[dict],
    plan_references: Mapping[str, object],
    contracted_rtstruct_sop_instance_uid: str | None,
    *,
    course_prescription_gy: float | None = None,
    course_delivery_resolved: bool | None = None,
) -> dict[str, object]:
    """Decide whether near-zero targets quarantine the course or only themselves.

    A row is plan-bound when a selected plan's dose reference names it by
    exact normalized DoseReferenceDescription, or references its ROI number in
    the contracted RTSTRUCT that the plan itself references. Rows from other
    structure sources that share a bound ROI's normalized name are also bound,
    so a derived copy of a bound target can never be excluded as unbound.

    The course is quarantined, as before this rule existed, when any plan-bound
    target is near zero, when no plan-bound target is identified, or when a
    plan-bound target lacks a whole-ROI measurement on the selected grid. Only
    otherwise do unbound near-zero targets receive a per-ROI exclusion.
    Rows are not modified here.
    """
    near_zero_rows = [row for row in rows if _is_near_zero_target_row(row)]
    plans = list(plan_references.get("plans") or [])  # type: ignore[union-attr]
    unreadable = list(plan_references.get("unreadable_plans") or [])  # type: ignore[union-attr]
    contracted_uid = str(contracted_rtstruct_sop_instance_uid or "").strip()

    roi_number_binding: list[dict[str, object]] = []
    description_keys: dict[str, list[dict[str, object]]] = {}
    number_keys: dict[int, list[dict[str, object]]] = {}
    for plan in plans:
        references = list(plan.get("dose_references") or [])
        referenced_rs = list(plan.get("referenced_rtstruct_sop_instance_uids") or [])
        numbered = [ref for ref in references if ref.get("referenced_roi_number") is not None]
        if not contracted_uid:
            number_status = "not_used_no_contracted_rtstruct_in_dvh"
        elif contracted_uid in referenced_rs:
            number_status = "used"
        elif referenced_rs:
            number_status = "not_used_plan_references_other_rtstruct"
        else:
            number_status = "not_used_plan_has_no_structure_set_reference"
        roi_number_binding.append(
            {
                "plan_sop_instance_uid": plan.get("plan_sop_instance_uid"),
                "referenced_rtstruct_sop_instance_uids": referenced_rs,
                "contracted_rtstruct_sop_instance_uid": contracted_uid or None,
                "status": number_status,
                "roi_number_reference_count": len(numbered),
            }
        )
        for ref in references:
            evidence = {
                "plan_sop_instance_uid": plan.get("plan_sop_instance_uid"),
                "dose_reference_number": ref.get("dose_reference_number"),
                "dose_reference_type": ref.get("dose_reference_type"),
                "structure_type": ref.get("structure_type"),
            }
            key = _normalize_plan_target_name(ref.get("description"))
            if key:
                description_keys.setdefault(key, []).append(
                    {**evidence, "method": "dose_reference_description",
                     "description": ref.get("description")}
                )
            if number_status == "used" and ref.get("referenced_roi_number") is not None:
                number_keys.setdefault(int(ref["referenced_roi_number"]), []).append(
                    {**evidence, "method": "dose_reference_roi_number",
                     "referenced_roi_number": int(ref["referenced_roi_number"])}
                )

    bindings: dict[int, list[dict[str, object]]] = {}
    for position, row in enumerate(rows):
        found = list(description_keys.get(_normalize_plan_target_name(_row_roi_name(row)), []))
        number = _row_roi_number(row)
        if (
            number is not None
            and contracted_uid
            and str(row.get("rtstruct_sop_instance_uid") or "") == contracted_uid
        ):
            found.extend(number_keys.get(number, []))
        if found:
            bindings[position] = found
    number_bound_names = {
        _normalize_plan_target_name(_row_roi_name(rows[position]))
        for position, found in bindings.items()
        if any(item["method"] == "dose_reference_roi_number" for item in found)
    }
    for position, row in enumerate(rows):
        key = _normalize_plan_target_name(_row_roi_name(row))
        if key and key in number_bound_names and not any(
            item["method"] == "dose_reference_roi_number" for item in bindings.get(position, [])
        ):
            bindings.setdefault(position, []).append(
                {"method": "name_of_roi_number_bound_roi"}
            )

    def describe(position: int) -> dict[str, object]:
        row = rows[position]
        return {
            "roi_name": _row_roi_name(row),
            "roi_number": _row_roi_number(row),
            "segmentation_source": row.get("Segmentation_Source"),
            "rtstruct_sop_instance_uid": row.get("rtstruct_sop_instance_uid"),
            "D95Gy": _finite_d95_gy(row),
            "zero_dose_status": row.get("zero_dose_status"),
            "dose_grid_coverage_status": row.get("dose_grid_coverage_status"),
            "binding_methods": sorted({str(item["method"]) for item in bindings.get(position, [])}),
            "binding_evidence": bindings.get(position, []),
        }

    bound_targets = [
        position for position in bindings if bool(rows[position].get("target_like"))
    ]
    anchored = any(
        item.get("method") != "name_of_roi_number_bound_roi"
        and item.get("dose_reference_type") in {None, "TARGET"}
        for position in bound_targets
        for item in bindings[position]
    )
    near_zero_positions = [
        position for position, row in enumerate(rows) if _is_near_zero_target_row(row)
    ]

    # Fallback binding by prescription coverage, only when the plan's dose references
    # bind no target at all. It needs a resolved course prescription and resolved
    # delivery, and binds only target-like rows fully on the selected grid whose D95
    # reaches the fraction of that prescription. Rows sharing a bound row's normalized
    # name (derived copies) are bound too, so they cannot be excluded as unbound.
    prescription_coverage: dict[str, object] = {"used": False}
    if not bound_targets:
        # The DVH writer passes the course prescription and delivery state explicitly:
        # it attaches the Prescribed_/Delivered_ row fields only after this decision.
        # Rows are the fallback source (direct callers and tests).
        if course_prescription_gy is not None or course_delivery_resolved is not None:
            rows_for_rx = [
                {
                    "Prescribed_Dose_Gy": course_prescription_gy,
                    "Prescribed_Dose_Status": "resolved" if course_prescription_gy is not None else "unresolved",
                    "Delivered_Dose_Status": "resolved" if course_delivery_resolved else "unresolved",
                }
            ]
        else:
            rows_for_rx = rows
        prescriptions = {
            float(row.get("Prescribed_Dose_Gy"))
            for row in rows_for_rx
            if str(row.get("Prescribed_Dose_Status") or "") == "resolved"
            and isinstance(row.get("Prescribed_Dose_Gy"), (int, float, np.integer, np.floating))
            and np.isfinite(float(row.get("Prescribed_Dose_Gy")))
            and float(row.get("Prescribed_Dose_Gy")) > 0
        }
        delivery_resolved = bool(rows_for_rx) and all(
            str(row.get("Delivered_Dose_Status") or "") == "resolved" for row in rows_for_rx
        )
        prescription_coverage = {
            "used": False,
            "fraction": PRESCRIPTION_COVERAGE_BINDING_FRACTION,
            "course_prescription_gy": next(iter(prescriptions)) if len(prescriptions) == 1 else None,
            "delivery_resolved": delivery_resolved,
        }
        if len(prescriptions) == 1 and delivery_resolved:
            rx = next(iter(prescriptions))
            covered = [
                position
                for position, row in enumerate(rows)
                if bool(row.get("target_like"))
                and str(row.get("dose_grid_coverage_status") or "") == "fully_covered"
                and _finite_d95_gy(row) is not None
                and float(_finite_d95_gy(row)) >= PRESCRIPTION_COVERAGE_BINDING_FRACTION * rx
            ]
            if covered:
                covered_names = {
                    _normalize_plan_target_name(_row_roi_name(rows[position]))
                    for position in covered
                }
                for position, row in enumerate(rows):
                    key = _normalize_plan_target_name(_row_roi_name(row))
                    if position in covered:
                        bindings.setdefault(position, []).append(
                            {"method": "prescription_coverage", "course_prescription_gy": rx}
                        )
                    elif key and key in covered_names and bool(row.get("target_like")):
                        bindings.setdefault(position, []).append(
                            {"method": "name_of_prescription_covered_roi"}
                        )
                bound_targets = [
                    position for position in bindings if bool(rows[position].get("target_like"))
                ]
                anchored = True
                prescription_coverage["used"] = True

    def measured_above_threshold(row: Mapping[str, object]) -> bool:
        d95 = _finite_d95_gy(row)
        return bool(
            str(row.get("dose_grid_coverage_status") or "") == "fully_covered"
            and d95 is not None
            and d95 > NEAR_ZERO_TARGET_D95_GY
        )

    rules: list[str] = []
    if unreadable:
        rules.append("selected_plan_unreadable")
    if not bound_targets or not anchored:
        rules.append("no_plan_bound_target_identified")
    if any(_is_near_zero_target_row(rows[position]) for position in bound_targets):
        rules.append("plan_bound_target_near_zero")
    if any(
        not _is_near_zero_target_row(rows[position])
        and not measured_above_threshold(rows[position])
        for position in bound_targets
    ):
        rules.append("plan_bound_target_not_measured_on_selected_dose_grid")

    unbound_near_zero = [
        position for position in near_zero_positions if position not in bindings
    ]
    if not near_zero_rows:
        decision = "not_required_no_near_zero_targets"
    elif rules:
        decision = "course_quarantined_pending_plan_target_reconciliation"
    else:
        decision = "unbound_near_zero_targets_excluded"
    return {
        "decision": decision,
        "course_quarantine": bool(near_zero_rows and rules),
        "quarantine_rules": rules if near_zero_rows else [],
        "near_zero_target_d95_threshold_gy": NEAR_ZERO_TARGET_D95_GY,
        "name_normalization": "casefold, trim, collapse internal whitespace; exact match only",
        "contracted_rtstruct_sop_instance_uid": contracted_uid or None,
        "selected_plan_count": len(plans) + len(unreadable),
        "unreadable_plans": unreadable,
        "roi_number_binding": roi_number_binding,
        "dose_references": [
            {"plan_sop_instance_uid": plan.get("plan_sop_instance_uid"), **ref}
            for plan in plans
            for ref in plan.get("dose_references") or []
        ],
        "prescription_coverage_binding": prescription_coverage,
        "plan_bound_targets": [describe(position) for position in bound_targets],
        "plan_bound_non_target_rois": [
            describe(position) for position in bindings if position not in bound_targets
        ],
        "near_zero_target_row_count": len(near_zero_positions),
        "unbound_near_zero_targets": [describe(position) for position in unbound_near_zero],
        "excluded_row_indices": unbound_near_zero if decision == "unbound_near_zero_targets_excluded" else [],
    }


def apply_unbound_target_exclusion(
    rows: list[dict], reconciliation: Mapping[str, object]
) -> None:
    """Exclude unbound near-zero targets from dose-response; keep measured values."""
    if reconciliation.get("decision") != "unbound_near_zero_targets_excluded":
        return
    bound_names = sorted(
        {str(item["roi_name"]) for item in reconciliation.get("plan_bound_targets") or []}
    )
    # Same column layout as a quarantined course; a null reason means no quarantine.
    for row in rows:
        row.setdefault("dose_response_quarantine_reason", None)
    coverage = reconciliation.get("prescription_coverage_binding") or {}
    if isinstance(coverage, Mapping) and coverage.get("used"):
        basis = (
            "The selected course plan(s) name no ROI in their DoseReferenceSequence, so "
            f"the plan-bound targets ({', '.join(bound_names)}) are those measured fully on "
            f"the selected grid with D95Gy >= {float(coverage.get('fraction') or 0):g} x the "
            f"resolved course prescription ({float(coverage.get('course_prescription_gy') or 0):g} Gy); "
            "this ROI is not one of them"
        )
    else:
        basis = (
            "no DoseReferenceSequence item of the selected course plan(s) binds it by "
            "ReferencedROINumber or exact DoseReferenceDescription. Every plan-bound "
            f"target ({', '.join(bound_names)}) is measured above {NEAR_ZERO_TARGET_D95_GY:g} Gy "
            "on the selected dose grid"
        )
    for position in reconciliation.get("excluded_row_indices") or []:
        row = rows[int(position)]
        reason = (
            f"Target-like ROI has D95Gy <= {NEAR_ZERO_TARGET_D95_GY:g} Gy and {basis}, "
            "so this ROI alone is excluded from dose-response. "
            "Its physical DVH values are retained as measured."
        )
        row["dose_response_quarantine_status"] = EXCLUDED_TARGET_NOT_BOUND_STATUS
        row["dose_response_quarantine_reason"] = reason
        row["dose_response_eligible"] = False
        row["dose_metric_usable_for_dose_response"] = False
        for column in ("dose_metric_status", "relative_metric_status"):
            if row.get(column) == "quarantined_near_zero_requires_reconciliation":
                row[column] = EXCLUDED_TARGET_NOT_BOUND_STATUS
                row[column.replace("_status", "_reason")] = reason


def annotate_dvh_metrics(
    metrics: dict,
    *,
    technique: str,
    structure_name: str,
    structure_interpreted_type: str | None = None,
    target_like: bool | None = None,
    prescription_resolved: bool = True,
    dose_response_eligible: bool = True,
    rtstruct_sop_instance_uid: str | None,
    rtstruct_path: Path | None,
    structure_provenance_type: str = "RTSTRUCT",
    structure_provenance_path: Path | None = None,
    zero_dose_status: str = "not_zero",
    zero_dose_reason: str = "DmaxGy is positive.",
    zero_dose_trigger_metric: str | None = None,
    zero_dose_trigger_value_gy: float | None = None,
    dose_response_ineligibility_reason: str | None = None,
    quarantine_near_zero: bool = False,
    grid_coverage: Mapping[str, object] | None = None,
    covered_metrics: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Attach technique, provenance, missingness, and near-zero semantics."""
    output = dict(metrics)
    normalized_technique = str(technique or "UNKNOWN").strip().upper() or "UNKNOWN"
    normalized_roi_type = str(structure_interpreted_type or "").strip().upper()
    target_structure = (
        bool(target_like)
        if target_like is not None
        else _is_target_structure(structure_name, normalized_roi_type)
    )
    is_ebrt = normalized_technique == "EBRT"
    if not dose_response_eligible or quarantine_near_zero:
        relative_status = (
            "quarantined_near_zero_requires_reconciliation"
            if quarantine_near_zero
            else "excluded_dose_response_ineligible"
        )
        relative_reason = (
            dose_response_ineligibility_reason
            or "Prescription-relative DVH metrics are excluded because the "
            "authoritative course contract marks this course as dose-response ineligible."
        )
        for column in RELATIVE_DVH_METRIC_COLUMNS:
            output[column] = None
    elif not is_ebrt:
        relative_status = "suppressed_non_ebrt"
        relative_reason = (
            "Prescription-relative DVH metrics are suppressed because EBRT, "
            "brachytherapy, and mixed courses are not comparable on this scale."
        )
        for column in RELATIVE_DVH_METRIC_COLUMNS:
            output[column] = None
    elif prescription_resolved:
        relative_status = "computed"
        relative_reason = "Prescription-relative metrics use the resolved course prescription."
    else:
        relative_status = "unavailable_prescription_unresolved"
        relative_reason = (
            "Prescription-relative DVH metrics are unavailable because the course "
            "prescription was not resolved."
        )
        for column in RELATIVE_DVH_METRIC_COLUMNS:
            output[column] = None

    if zero_dose_status == "zero_dose_outside_dose_grid":
        for column in tuple(output):
            if _is_dose_derived_metric_column(column):
                output[column] = None
        dose_metric_status = "not_measurable_outside_dose_grid"
        dose_metric_reason = (
            "Dose-derived metrics are null because the ROI does not intersect the selected "
            "RTDOSE grid. Zero would be a measurement claim unsupported by this geometry."
        )
        geometry_usable_for_dose_response = False
    elif zero_dose_status == "zero_dose_partly_inside_dose_grid":
        dose_metric_status = "computed_partial_dose_grid_coverage"
        dose_metric_reason = (
            "Dose-derived metrics are retained for audit, but the ROI is only partly inside "
            "the selected RTDOSE grid and the values are not valid whole-ROI dose-response "
            "measurements."
        )
        geometry_usable_for_dose_response = False
    elif zero_dose_status == "zero_dose_geometry_unresolved":
        dose_metric_status = "computed_geometry_unresolved"
        dose_metric_reason = (
            "Dose-derived metrics are retained, but near-zero dose-grid coverage could not "
            "be adjudicated from RTSTRUCT contour geometry."
        )
        geometry_usable_for_dose_response = False
    elif zero_dose_status == "zero_dose_in_grid":
        dose_metric_status = "computed_in_grid_near_zero"
        dose_metric_reason = (
            "Dose-derived metrics are retained because the complete ROI contour set is "
            "inside the selected RTDOSE grid."
        )
        geometry_usable_for_dose_response = True
    else:
        dose_metric_status = "computed"
        dose_metric_reason = "Dose metrics did not meet the near-zero geometry-QC trigger."
        geometry_usable_for_dose_response = True

    if quarantine_near_zero:
        dose_metric_status = "quarantined_near_zero_requires_reconciliation"
        dose_metric_reason = (
            "Near-zero target dose is retained for audit but quarantined pending "
            "course-plan and target reconciliation. Low D95 alone does not establish "
            "non-treatment or permit reassignment."
        )
        geometry_usable_for_dose_response = False
        dose_response_eligible = False
    elif not dose_response_eligible and dose_response_ineligibility_reason:
        dose_metric_reason = dose_response_ineligibility_reason

    if not target_structure:
        output["HI%"] = None
        output["HI_status"] = "not_applicable_non_target"
        output["HI_reason"] = "HI% is emitted only for target structures."
    elif zero_dose_status == "zero_dose_outside_dose_grid":
        output["HI_status"] = "not_measurable_outside_dose_grid"
        output["HI_reason"] = dose_metric_reason
    elif not dose_response_eligible:
        output["HI_status"] = "excluded_dose_response_ineligible"
        output["HI_reason"] = relative_reason
    elif not is_ebrt:
        output["HI_status"] = "suppressed_non_ebrt"
        output["HI_reason"] = relative_reason
    elif not prescription_resolved:
        output["HI_status"] = "unavailable_prescription_unresolved"
        output["HI_reason"] = relative_reason
    elif output.get("HI%") is None or not np.isfinite(float(output["HI%"])):
        output["HI_status"] = "not_computable"
        output["HI_reason"] = "HI% could not be computed from the target DVH."
    else:
        output["HI_status"] = "computed"
        output["HI_reason"] = "HI% was computed for a target structure."

    provenance_type = str(structure_provenance_type or "").strip() or "UNKNOWN"
    if provenance_type == "RTSTRUCT" and rtstruct_sop_instance_uid and rtstruct_path:
        provenance_status = "traceable"
        provenance_reason = "ROI is traceable to the contracted RTSTRUCT SOP instance and path."
        rtstruct_provenance_status = "traceable"
        rtstruct_provenance_reason = provenance_reason
    elif provenance_type in {"NIFTI_MASK", "DERIVED_NIFTI_MASK"} and structure_provenance_path:
        try:
            identity = (nifti_identity(structure_provenance_path)
                        if provenance_type == "NIFTI_MASK"
                        else validate_derived_mask(structure_provenance_path))
            output["structure_provenance_sha256"] = identity["sha256"]
            provenance_status = "traceable"
            provenance_reason = "Source bytes and mask identity were validated."
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            provenance_status = "invalid_mask_provenance"
            provenance_reason = str(exc)
            geometry_usable_for_dose_response = False
        rtstruct_provenance_status = "not_applicable"
        rtstruct_provenance_reason = (
            "ROI was computed from a NIfTI mask, so RTSTRUCT identity is not applicable."
        )
    else:
        provenance_status = "unresolved"
        provenance_reason = "ROI lacks a usable source structure identity and path."
        rtstruct_provenance_status = "unresolved"
        rtstruct_provenance_reason = provenance_reason
    if grid_coverage is None:
        grid_coverage = {"status": "coverage_unresolved", "fraction": None, "method": "not_evaluated"}
    if grid_coverage is not None:
        coverage_status = str(grid_coverage["status"])
        output["dose_grid_coverage_status"] = coverage_status
        output["dose_grid_coverage_fraction"] = grid_coverage.get("fraction")
        output["dose_grid_coverage_method"] = grid_coverage.get("method")
        output["dose_grid_coverage_reason"] = grid_coverage.get("reason")
        output["dose_grid_coverage_reason_code"] = grid_coverage.get("reason_code")
        output["dose_grid_covered_volume_cm3"] = grid_coverage.get("covered_volume_cm3")
        output["dose_grid_roi_volume_cm3"] = grid_coverage.get("roi_volume_cm3")
        if coverage_status == "partial_grid":
            output["Volume (cm³)"] = grid_coverage.get("roi_volume_cm3")
        if grid_coverage.get("evidence") is not None:
            output["dvh_nonmeasurement_evidence"] = json.dumps(grid_coverage["evidence"], sort_keys=True)
        if coverage_status != "fully_covered":
            # Legacy values may contain zero padding. Never label them covered-volume
            # or whole-ROI measurements. True covered diagnostics have separate keys.
            for column in tuple(output):
                if _is_dose_derived_metric_column(column):
                    output["diagnostic_legacy_" + column] = output[column]
                    output[column] = None
            for column, value in (covered_metrics or {}).items():
                output["covered_" + column] = value
            output["covered_metric_status"] = ("computed" if covered_metrics else "unavailable")
            output["D0.03cc_status"] = coverage_status
            if "D2cc_status" in output:
                output["D2cc_status"] = coverage_status
            dose_metric_status = coverage_status
            dose_metric_reason = "Whole-ROI metrics require complete independent dose-grid support."
            relative_status = "unavailable_" + coverage_status
            relative_reason = dose_metric_reason
            if target_structure:
                output["HI_status"] = "unavailable_" + coverage_status
                output["HI_reason"] = dose_metric_reason
            geometry_usable_for_dose_response = False
    output.update(
        {
            "dose_response_eligible": bool(dose_response_eligible),
            "dose_metric_usable_for_dose_response": bool(
                dose_response_eligible and geometry_usable_for_dose_response
            ),
            "dose_metric_status": dose_metric_status,
            "dose_metric_reason": dose_metric_reason,
            "dose_response_quarantine_status": (
                "pending_plan_target_reconciliation"
                if quarantine_near_zero
                else None
            ),
            "target_like": target_structure,
            "ROI_Interpreted_Type": normalized_roi_type or None,
            "treatment_technique": normalized_technique,
            "treatment_technique_source": "DICOM_RTPLAN",
            "relative_metric_status": relative_status,
            "relative_metric_reason": relative_reason,
            "rtstruct_sop_instance_uid": rtstruct_sop_instance_uid,
            "rtstruct_path": str(logical_path(rtstruct_path)) if rtstruct_path else None,
            "structure_provenance_type": provenance_type,
            "structure_provenance_status": provenance_status,
            "structure_provenance_reason": provenance_reason,
            "structure_provenance_path": (
                str(structure_provenance_path)
                if structure_provenance_path
                else str(logical_path(rtstruct_path)) if rtstruct_path else None
            ),
            "rtstruct_provenance_status": rtstruct_provenance_status,
            "rtstruct_provenance_reason": rtstruct_provenance_reason,
            "zero_dose_status": zero_dose_status,
            "zero_dose_reason": zero_dose_reason,
            "zero_dose_trigger_metric": zero_dose_trigger_metric,
            "zero_dose_trigger_value_gy": zero_dose_trigger_value_gy,
        }
    )
    return output

from .config import DEFAULT_MAX_TOTAL_DOSE_GY
from .layout import build_course_dirs
from .course_contract import (
    DOSE_GRID_SEMANTICS,
    DOSE_RESPONSE_FIELD,
    CourseContractError,
    load_course_contract,
    require_physical_gy_dose,
)

from .utils import sanitize_rtstruct, run_tasks_with_adaptive_workers, dose_on_contour_planes
from .custom_models import list_custom_model_outputs

# Compatibility shim for dicompyler-core with pydicom>=3
# Only apply when dicompyler-core cannot work natively with current pydicom
try:
    import dicompylercore.dicomparser as _dicomparser_test  # noqa: F401
    _NEEDS_SHIM = False
except (ImportError, AttributeError):
    _NEEDS_SHIM = True

if _NEEDS_SHIM:
    try:
        import sys as _sys, types as _types, pydicom as _pyd
        try:
            from pydicom.pixels.utils import pixel_dtype as _pixel_dtype
        except ImportError:  # pydicom < 3
            from pydicom.pixel_data_handlers.util import pixel_dtype as _pixel_dtype
        _m = _sys.modules.get('dicom') or _types.ModuleType('dicom')
        _m.read_file = getattr(_pyd, 'dcmread', None)
        _sys.modules['dicom'] = _m
        _mds = _types.ModuleType('dicom.dataset')
        _mds.Dataset = _pyd.dataset.Dataset
        _mds.FileDataset = _pyd.dataset.FileDataset
        _mds.pixel_dtype = _pixel_dtype
        _sys.modules['dicom.dataset'] = _mds
        _mtag = _types.ModuleType('dicom.tag')
        _mtag.Tag = _pyd.tag.Tag
        _sys.modules['dicom.tag'] = _mtag
        _muid = _types.ModuleType('dicom.uid')
        _muid.UID = _pyd.uid.UID
        _sys.modules['dicom.uid'] = _muid
        # Patch pydicom.filewriter API expected by older libs
        try:
            import pydicom.filewriter as _fw
            def _compat_validate_file_meta(*args, **kwargs):  # type: ignore
                return True
            _mds.validate_file_meta = getattr(_fw, 'validate_file_meta', _compat_validate_file_meta)  # type: ignore[attr-defined]
        except Exception:
            pass
    except (ImportError, AttributeError) as e:
        logger.warning("Failed to set up dicompyler-core compatibility: %s", e)
    except Exception as e:
        logger.error("Unexpected error in dicompyler-core compatibility setup: %s", e)

try:
    from dicompylercore import dvhcalc
    import dicompylercore.dicomparser as _dicomparser
    # Patch missing validate_file_meta into dicompyler-core modules for pydicom>=3
    # NOTE: We intentionally do NOT patch builtins (global namespace pollution is dangerous)
    # Only patch the specific dicompylercore modules that need it
    try:
        import sys as _sys2
        try:
            from pydicom.pixels.utils import pixel_dtype as _pixel_dtype2
        except ImportError:  # pydicom < 3
            from pydicom.pixel_data_handlers.util import pixel_dtype as _pixel_dtype2
        def _validate_file_meta(*args, **kwargs):  # type: ignore
            return True
        # Patch only dicompylercore modules (scoped, not global)
        _modules = [
            (_name, _mod)
            for _name, _mod in list(_sys2.modules.items())
            if _name and _name.startswith('dicompylercore')
        ]
        _modules.append(('dicompylercore.dicomparser', _dicomparser))
        for _name, _mod in _modules:
            if _name and _name.startswith('dicompylercore') and hasattr(_mod, '__dict__'):
                if 'validate_file_meta' not in _mod.__dict__:
                    try:
                        _mod.validate_file_meta = _validate_file_meta  # type: ignore[attr-defined]
                    except Exception:
                        logger.debug("Failed to patch validate_file_meta into %s", _name)
                if 'pixel_dtype' not in _mod.__dict__:
                    try:
                        _mod.pixel_dtype = _pixel_dtype2  # type: ignore[attr-defined]
                    except Exception:
                        logger.debug("Failed to patch pixel_dtype into %s", _name)
    except Exception as e:
        logger.debug("dicompyler-core compatibility patching failed: %s", e)
except ImportError as e:
    logger.error("Failed to import dicompylercore: %s. Install with: pip install dicompyler-core", e)
    raise


_PLAN_DOSE_TYPES = {"PLAN", "PLAN_SUM"}
_DICOM_EXTENSIONS = {".dcm", ".dicom", ".ima"}


@dataclass
class DVHDoseResolution:
    rd_path: Optional[Path]
    rp_path: Optional[Path]
    classification: str
    reason: str
    source_dose_sop_instance_uids: List[str]
    source_dose_summation_types: List[str]
    output_dose_sop_instance_uid: Optional[str]
    output_dose_summation_type: Optional[str]
    source_plan_sop_instance_uids: List[str]
    skip_reason: Optional[str] = None
    selected_plan_paths: List[Path] | None = None
    selected_dose_paths: List[Path] | None = None
    dose_grid_semantics: Optional[str] = None
    prescribed_dose_gy: Optional[float] = None
    resolved_prescribed_dose_total_gy: Optional[float] = None
    prescription_source: Optional[str] = None
    clinical_prescription_outcome: Optional[str] = None
    delivered_dose_gy: Optional[float] = None
    delivered_dose_provenance: Optional[str] = None
    delivery_status: Optional[str] = None
    dose_response_dose_field: str = DOSE_RESPONSE_FIELD
    dose_response_eligible: bool = False
    dose_qc_status: Optional[str] = None
    dose_qc_pass: Optional[bool] = None
    dose_qc_reasons: List[str] | None = None
    contract_path: Optional[Path] = None
    dvh_decision: Dict[str, object] | None = None
    planning_dose_basis: Optional[str] = None
    planning_dose_selection_sha256: Optional[str] = None
    planning_dose_refusal_reason: Optional[str] = None
    composite_dose_basis: Optional[str] = None
    composite_dose_sidecar_sha256: Optional[str] = None
    composite_dose_refusal_reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.rd_path is not None and self.rp_path is not None and self.skip_reason is None


@dataclass(frozen=True)
class DVHDosePlanScope:
    status: str
    reason: str
    course_treatment_plan_count: int
    dose_grid_plan_count: int
    unrepresented_treatment_plan_uids: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return self.status == "complete_course_plan_set"


def classify_dvh_dose_plan_scope(
    contract: object, source_plan_sop_instance_uids: Iterable[object]
) -> DVHDosePlanScope:
    """Compare plans represented by the dose grid with the course plan set."""
    expected: set[str] = set()
    completeness: dict[str, object] | None = None
    try:
        raw_data = getattr(contract, "data")
        candidate = raw_data.get("dose_completeness")
        if isinstance(candidate, dict):
            completeness = candidate
            for value in candidate.get("expected_plan_uids") or []:
                uid = str(value).strip()
                if uid:
                    expected.add(uid)
    except (AttributeError, TypeError):
        pass
    try:
        delivery = getattr(contract, "delivery")
        if not expected:
            for item in delivery.get("per_plan") or []:
                uid = str(item.get("plan_sop_uid") or "").strip()
                if uid:
                    expected.add(uid)
    except (AttributeError, TypeError):
        pass
    if not expected:
        try:
            for item in getattr(contract, "selected_plans"):
                uid = str(item.get("sop_instance_uid") or "").strip()
                if uid:
                    expected.add(uid)
        except (AttributeError, TypeError):
            pass
    represented = {
        str(uid).strip() for uid in source_plan_sop_instance_uids if str(uid).strip()
    }
    missing = tuple(sorted(expected - represented))
    unexpected = tuple(sorted(represented - expected)) if expected else ()
    matched = represented & expected
    if not expected:
        return DVHDosePlanScope(
            status="course_plan_set_unresolved",
            reason=(
                "The authoritative course contract does not expose a plan set against "
                "which the selected dose grid can be checked."
            ),
            course_treatment_plan_count=0,
            dose_grid_plan_count=len(represented),
            unrepresented_treatment_plan_uids=(),
        )
    if not represented:
        return DVHDosePlanScope(
            status="dose_grid_plan_linkage_unresolved",
            reason=(
                "The selected RTDOSE does not expose a referenced RTPLAN UID, so course "
                "plan-set coverage is not established."
            ),
            course_treatment_plan_count=len(expected),
            dose_grid_plan_count=0,
            unrepresented_treatment_plan_uids=tuple(sorted(expected)),
        )
    if not matched:
        return DVHDosePlanScope(
            status="dose_grid_plan_set_mismatch",
            reason=(
                "The selected dose grid references no plan UID in the authoritative "
                "course treatment plan set."
            ),
            course_treatment_plan_count=len(expected),
            dose_grid_plan_count=0,
            unrepresented_treatment_plan_uids=tuple(sorted(expected)),
        )
    if missing:
        return DVHDosePlanScope(
            status="partial_course_plan_set",
            reason=(
                f"The selected dose grid represents {len(matched)} of "
                f"{len(expected)} course treatment plans; {len(missing)} plan(s) are not "
                "represented."
            ),
            course_treatment_plan_count=len(expected),
            dose_grid_plan_count=len(matched),
            unrepresented_treatment_plan_uids=missing,
        )
    if unexpected:
        return DVHDosePlanScope(
            status="dose_grid_plan_set_mismatch",
            reason=(
                "The selected dose grid references plan UIDs outside the authoritative "
                "course plan set."
            ),
            course_treatment_plan_count=len(expected),
            dose_grid_plan_count=len(represented),
            unrepresented_treatment_plan_uids=(),
        )
    if completeness is not None and completeness.get("status") != "eligible":
        return DVHDosePlanScope(
            status="dose_course_incomplete",
            reason=str(
                completeness.get("reason")
                or "The course-level dose completeness contract is not eligible."
            ),
            course_treatment_plan_count=len(expected),
            dose_grid_plan_count=len(represented),
            unrepresented_treatment_plan_uids=missing,
        )
    return DVHDosePlanScope(
        status="complete_course_plan_set",
        reason=(
            f"The selected dose grid represents all {len(expected)} plan(s) in the "
            "authoritative course treatment plan set."
        ),
        course_treatment_plan_count=len(expected),
        dose_grid_plan_count=len(represented),
        unrepresented_treatment_plan_uids=(),
    )


@dataclass(frozen=True)
class CourseTreatmentIsocenterGeometry:
    status: str
    reason: str
    isocenter_count: int
    max_separation_mm: float | None
    plan_count: int
    readable_plan_count: int


def summarize_plan_isocenter_positions(
    plan_positions: Mapping[str, Iterable[Iterable[float]]],
    *,
    expected_plan_count: int | None = None,
) -> CourseTreatmentIsocenterGeometry:
    """Summarize objective plan-isocenter evidence without inferring treated regions."""
    unique_positions: set[tuple[float, float, float]] = set()
    readable_plan_count = 0
    for positions in plan_positions.values():
        plan_has_position = False
        for position in positions:
            try:
                coordinates = tuple(round(float(value), 3) for value in position)
            except (TypeError, ValueError):
                continue
            if len(coordinates) != 3 or not all(np.isfinite(coordinates)):
                continue
            unique_positions.add(coordinates)  # type: ignore[arg-type]
            plan_has_position = True
        if plan_has_position:
            readable_plan_count += 1
    plan_count = expected_plan_count if expected_plan_count is not None else len(plan_positions)
    max_separation_mm: float | None = None
    if len(unique_positions) >= 2:
        vectors = [np.asarray(position, dtype=float) for position in unique_positions]
        max_separation_mm = max(
            float(np.linalg.norm(left - right))
            for index, left in enumerate(vectors)
            for right in vectors[index + 1 :]
        )
    if plan_count <= 0 or readable_plan_count < plan_count:
        status = "plan_isocenter_geometry_unresolved"
        reason = (
            f"Isocenter geometry was readable for {readable_plan_count} of {plan_count} "
            "course plans. No treated-region count is inferred."
        )
    elif len(unique_positions) > 1:
        status = "multiple_plan_isocenters"
        reason = (
            f"DICOM RTPLAN records contain {len(unique_positions)} distinct isocenters. "
            "This makes spatial multiplicity visible but does not by itself establish "
            "the number of anatomically separate treated regions."
        )
    elif len(unique_positions) == 1:
        status = "single_plan_isocenter"
        reason = (
            "DICOM RTPLAN records contain one distinct isocenter. Isocenter count is not "
            "a treated-region count."
        )
    else:
        status = "plan_isocenter_geometry_unresolved"
        reason = "No valid DICOM RTPLAN isocenter coordinates were available."
    return CourseTreatmentIsocenterGeometry(
        status=status,
        reason=reason,
        isocenter_count=len(unique_positions),
        max_separation_mm=max_separation_mm,
        plan_count=plan_count,
        readable_plan_count=readable_plan_count,
    )


def course_treatment_isocenter_geometry(contract: object) -> CourseTreatmentIsocenterGeometry:
    """Read course RTPLAN headers and summarize their isocenter geometry."""
    delivery = getattr(contract, "delivery", {}) or {}
    entries = list(delivery.get("per_plan") or []) if isinstance(delivery, dict) else []
    if not entries:
        entries = list(getattr(contract, "selected_plans", []) or [])
    plan_positions: dict[str, list[tuple[float, float, float]]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        plan_uid = str(entry.get("plan_sop_uid") or entry.get("sop_instance_uid") or index)
        raw_path = entry.get("plan_path") or entry.get("path")
        if not raw_path:
            plan_positions[plan_uid] = []
            continue
        try:
            resolver = getattr(contract, "resolve_path")
            plan_path = resolver(raw_path, f"course plan {index}")
        except Exception:
            plan_path = None
        if plan_path is None or not Path(plan_path).is_file():
            plan_positions[plan_uid] = []
            continue
        try:
            plan = pydicom.dcmread(str(plan_path), stop_before_pixels=True)
        except Exception:
            plan_positions[plan_uid] = []
            continue
        positions: list[tuple[float, float, float]] = []
        for beam in getattr(plan, "BeamSequence", []) or []:
            for control_point in getattr(beam, "ControlPointSequence", []) or []:
                raw_position = getattr(control_point, "IsocenterPosition", None)
                if raw_position is None:
                    continue
                try:
                    position = tuple(float(value) for value in raw_position)
                except (TypeError, ValueError):
                    continue
                if len(position) == 3:
                    positions.append(position)  # type: ignore[arg-type]
        plan_positions[plan_uid] = positions
    return summarize_plan_isocenter_positions(
        plan_positions, expected_plan_count=len(entries)
    )


@dataclass
class DVHRTStructSource:
    path: Path
    source_label: str
    sop_instance_uid: Optional[str]


@dataclass
class DVHStructureResolution:
    sources: List[DVHRTStructSource]
    classification: str
    reason: str
    plan_referenced_rtstruct_sop_instance_uids: List[str]
    selected_rtstruct_sop_instance_uids: List[str]
    allow_nifti_direct: bool
    skip_reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return bool(self.sources) and self.skip_reason is None


def _read_header(path: Path) -> Optional[pydicom.dataset.FileDataset]:
    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception:
        try:
            return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception as exc:
            logger.debug("Failed to read DICOM header %s: %s", path, exc)
            return None


def _looks_like_dicom(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() in _DICOM_EXTENSIONS:
        return True
    try:
        if path.stat().st_size <= 1024:
            return False
        with open(path, "rb") as fh:
            header = fh.read(132)
        return header[128:132] == b"DICM" or header[:2] in (b"\x08\x00", b"\x00\x08")
    except OSError:
        return False


def _iter_dicom_files(subdir: Path) -> List[Path]:
    if not subdir.is_dir():
        return []
    return [path for path in sorted(subdir.iterdir()) if _looks_like_dicom(path)]


def _sop_uid(path: Path) -> str:
    ds = _read_header(path)
    if ds is not None and str(getattr(ds, "Modality", "")) == "RTSTRUCT":
        from .rtstruct_identity import validate_rtstruct_identity
        return validate_rtstruct_identity(ds)
    return str(getattr(ds, "SOPInstanceUID", "") or "") if ds is not None else ""


def _dedupe_by_sop(paths: List[Path]) -> List[Path]:
    out: List[Path] = []
    seen: set[str] = set()
    for path in paths:
        if not path.exists() or not path.is_file():
            continue
        uid = _sop_uid(path)
        key = uid or str(path.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _dose_frame_of_reference_uid(path: Path) -> str:
    ds = _read_header(path)
    return str(getattr(ds, "FrameOfReferenceUID", "") or "").strip() if ds is not None else ""


def _rtstruct_frame_of_reference_uids(path: Path) -> set[str]:
    ds = _read_header(path)
    if ds is None:
        return set()
    uids: set[str] = set()
    uid = str(getattr(ds, "FrameOfReferenceUID", "") or "").strip()
    if uid:
        uids.add(uid)
    for ref_for in getattr(ds, "ReferencedFrameOfReferenceSequence", []) or []:
        uid = str(getattr(ref_for, "FrameOfReferenceUID", "") or "").strip()
        if uid:
            uids.add(uid)
    return uids


def _ct_frame_of_reference_uids(ct_dir: Path | None) -> set[str]:
    uids: set[str] = set()
    if ct_dir is None:
        return uids
    for ct_path in _iter_dicom_files(ct_dir)[:5]:
        ds = _read_header(ct_path)
        uid = str(getattr(ds, "FrameOfReferenceUID", "") or "").strip() if ds is not None else ""
        if uid:
            uids.add(uid)
    return uids


def _skip_dose_resolution(reason: str, classification: str = "unresolved") -> DVHDoseResolution:
    return DVHDoseResolution(
        rd_path=None,
        rp_path=None,
        classification=classification,
        reason=reason,
        source_dose_sop_instance_uids=[],
        source_dose_summation_types=[],
        output_dose_sop_instance_uid=None,
        output_dose_summation_type=None,
        source_plan_sop_instance_uids=[],
        skip_reason=reason,
    )


def _contract_dose_response_eligible(contract) -> bool:
    """Read the scope eligibility flag, with legacy-contract compatibility."""

    value = contract.delivery.get("dose_response_eligible")
    if isinstance(value, bool):
        return value
    return contract.resolved_prescribed_dose_total_gy is not None


def _apply_composite_dose_sidecar(course_dir: Path, contract, resolution) -> None:
    """Use a revalidated RF19 composite course dose; the contract stays unchanged."""
    from .composite_course_dose import BASIS, OUTPUT, SIDECAR, load_composite_sidecar
    from .planning_dose_selection import _sha256
    selection = load_composite_sidecar(course_dir)
    if selection.reason_code == "sidecar_missing":
        return
    if not selection.accepted:
        resolution.composite_dose_refusal_reason = selection.reason_code
        resolution.skip_reason = "Composite course dose sidecar refused: " + selection.reason_code
        return
    output = Path(course_dir) / OUTPUT
    dose_header = pydicom.dcmread(output, stop_before_pixels=True)
    source_headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in selection.dose_paths]
    resolution.rd_path = output
    resolution.rp_path = selection.plan_artifact
    resolution.selected_plan_paths = list(selection.plan_paths)
    resolution.classification = BASIS
    resolution.reason = (
        "Delivered plans on one planning-CT frame summed as physical dose with "
        "RTRECORD delivered/planned fraction weights."
    )
    resolution.skip_reason = None
    resolution.source_dose_sop_instance_uids = [str(ds.SOPInstanceUID) for ds in source_headers]
    resolution.source_dose_summation_types = [str(ds.DoseSummationType).upper() for ds in source_headers]
    resolution.output_dose_sop_instance_uid = str(dose_header.SOPInstanceUID)
    resolution.output_dose_summation_type = str(dose_header.DoseSummationType).upper()
    resolution.selected_dose_paths = list(selection.dose_paths)
    resolution.dose_grid_semantics = BASIS
    resolution.dose_response_eligible = False
    resolution.composite_dose_basis = BASIS
    resolution.composite_dose_sidecar_sha256 = _sha256(Path(course_dir) / SIDECAR)
    resolution.dvh_decision = {
        "status": "ready", "metrics_status": "computed",
        "reason_code": BASIS, "output": "dvh_metrics.xlsx",
        "dose_response_eligible": False,
    }


def _resolve_dvh_dose(
    course_dir: Path,
    course_dirs,
    rs_manual: Path,
    max_total_dose_gy: float | None = DEFAULT_MAX_TOTAL_DOSE_GY,
) -> DVHDoseResolution:
    """Load organize's authoritative course dose decision without re-deriving it."""
    del course_dirs, rs_manual
    contract = load_course_contract(course_dir)

    configured_threshold = float(max_total_dose_gy) if max_total_dose_gy is not None else None
    contract_threshold = contract.dose_qc.get("threshold_gy")
    if configured_threshold is not None and contract_threshold not in (None, ""):
        if abs(configured_threshold - float(contract_threshold)) > 1e-9:
            raise CourseContractError(
                "stale course contract: dose-QC threshold "
                f"{float(contract_threshold):.6g} Gy does not match configured "
                f"{configured_threshold:.6g} Gy"
            )

    selected_plan_paths = [
        contract.resolve_path(item.get("path"), f"selected_plans[{index}].path")
        for index, item in enumerate(contract.selected_plans)
    ]
    selected_dose_paths = [
        contract.resolve_path(item.get("path"), f"selected_doses[{index}].path")
        for index, item in enumerate(contract.selected_doses)
    ]
    if any(path is None for path in selected_plan_paths + selected_dose_paths):
        raise CourseContractError("course contract contains an empty selected artifact path")

    dose_grid = contract.data.get("dose_grid")
    classification = contract.data.get("dose_classification")
    if not isinstance(classification, dict):
        classification = {}
    source_plan_uids = [
        str(item.get("sop_instance_uid") or "") for item in contract.selected_plans
    ]
    source_dose_uids = [
        str(item.get("sop_instance_uid") or "") for item in contract.selected_doses
    ]
    if dose_grid is None:
        if source_plan_uids:
            contract.require_dvh_artifacts()
        dvh_decision = dict(contract.data["dvh"])
        resolution = DVHDoseResolution(
            rd_path=None,
            rp_path=None,
            classification=str(classification.get("classification") or "contract_no_dose_grid"),
            reason="Organize recorded no authoritative treatment dose grid",
            source_dose_sop_instance_uids=source_dose_uids,
            source_dose_summation_types=[
                str(item.get("dose_summation_type") or "") for item in contract.selected_doses
            ],
            output_dose_sop_instance_uid=None,
            output_dose_summation_type=None,
            source_plan_sop_instance_uids=source_plan_uids,
            skip_reason="Organize recorded no authoritative treatment dose grid",
            selected_plan_paths=[path for path in selected_plan_paths if path is not None],
            selected_dose_paths=[path for path in selected_dose_paths if path is not None],
            prescribed_dose_gy=contract.prescribed_dose_gy,
            resolved_prescribed_dose_total_gy=contract.resolved_prescribed_dose_total_gy,
            prescription_source=str(contract.delivery.get("prescription_source") or "") or None,
            clinical_prescription_outcome=str((contract.data.get("clinical_prescription_evidence") or {}).get("outcome") or "") or None,
            delivered_dose_gy=contract.delivered_dose_gy,
            delivered_dose_provenance=str(
                contract.delivery.get("delivered_dose_provenance") or ""
            ) or None,
            delivery_status=str(contract.delivery.get("status") or ""),
            dose_response_dose_field=str(contract.delivery.get("dose_response_field") or ""),
            dose_response_eligible=_contract_dose_response_eligible(contract),
            dose_qc_status=str(contract.dose_qc.get("status") or ""),
            dose_qc_pass=bool(contract.dose_qc.get("pass")),
            dose_qc_reasons=[str(value) for value in contract.dose_qc.get("reasons") or []],
            contract_path=contract.metadata_path,
            dvh_decision=dvh_decision,
        )
        if not contract.selected_doses:
            from .planning_dose_selection import BASIS, SIDECAR, _sha256, load_planning_dose_sidecar
            selection = load_planning_dose_sidecar(course_dir)
            if selection.accepted:
                dose_header = pydicom.dcmread(selection.dose_path, stop_before_pixels=True)
                resolution.rd_path = selection.dose_path
                resolution.rp_path = selection.plan_path
                resolution.classification = BASIS
                resolution.reason = "Single approved plan and planning dose; delivery is unlinked."
                resolution.skip_reason = None
                resolution.source_dose_sop_instance_uids = [str(dose_header.SOPInstanceUID)]
                resolution.source_dose_summation_types = [str(dose_header.DoseSummationType).upper()]
                resolution.output_dose_sop_instance_uid = str(dose_header.SOPInstanceUID)
                resolution.output_dose_summation_type = str(dose_header.DoseSummationType).upper()
                resolution.selected_dose_paths = [selection.dose_path]
                resolution.dose_grid_semantics = BASIS
                resolution.dose_response_eligible = False
                resolution.planning_dose_basis = BASIS
                resolution.planning_dose_selection_sha256 = _sha256(course_dir / SIDECAR)
                resolution.dvh_decision = {
                    "status": "ready", "metrics_status": "computed",
                    "reason_code": BASIS, "output": "dvh_metrics.xlsx",
                    "dose_response_eligible": False,
                }
            elif selection.reason_code != 'sidecar_missing':
                resolution.planning_dose_refusal_reason = selection.reason_code
                resolution.skip_reason = "Planning-dose sidecar refused: " + selection.reason_code
            else:
                _apply_composite_dose_sidecar(course_dir, contract, resolution)
        return resolution
    if not isinstance(dose_grid, dict):
        raise CourseContractError("course contract dose_grid must be an object or null")
    plan_path, dose_path = contract.require_computable_dvh_artifacts()
    source_dose_types = [
        str(item.get("dose_summation_type") or "").upper()
        for item in contract.selected_doses
    ]
    return DVHDoseResolution(
        rd_path=dose_path,
        rp_path=plan_path,
        classification=str(classification.get("classification") or "contract_selected"),
        reason=str(
            classification.get("reason")
            or "Organize course contract selected the plan and dose membership"
        ),
        source_dose_sop_instance_uids=source_dose_uids,
        source_dose_summation_types=source_dose_types,
        output_dose_sop_instance_uid=str(dose_grid.get("sop_instance_uid") or "") or None,
        output_dose_summation_type=str(dose_grid.get("dose_summation_type") or "").upper() or None,
        source_plan_sop_instance_uids=source_plan_uids,
        selected_plan_paths=[path for path in selected_plan_paths if path is not None],
        selected_dose_paths=[path for path in selected_dose_paths if path is not None],
        dose_grid_semantics=str(dose_grid.get("semantics") or ""),
        prescribed_dose_gy=contract.prescribed_dose_gy,
        resolved_prescribed_dose_total_gy=contract.resolved_prescribed_dose_total_gy,
        prescription_source=str(contract.delivery.get("prescription_source") or "") or None,
        clinical_prescription_outcome=str((contract.data.get("clinical_prescription_evidence") or {}).get("outcome") or "") or None,
        delivered_dose_gy=contract.delivered_dose_gy,
        delivered_dose_provenance=str(
            contract.delivery.get("delivered_dose_provenance") or ""
        ) or None,
        delivery_status=str(contract.delivery.get("status") or ""),
        dose_response_dose_field=DOSE_RESPONSE_FIELD,
        dose_response_eligible=_contract_dose_response_eligible(contract),
        dose_qc_status=str(contract.dose_qc.get("status") or ""),
        dose_qc_pass=bool(contract.dose_qc.get("pass")),
        dose_qc_reasons=[str(value) for value in contract.dose_qc.get("reasons") or []],
        contract_path=contract.metadata_path,
        dvh_decision=dict(contract.data["dvh"]),
    )

def _is_rtstruct_path(path: Path) -> bool:
    ds = _read_header(path)
    if ds is None:
        return False
    modality = str(getattr(ds, "Modality", "") or "").strip().upper()
    sop_class = str(getattr(ds, "SOPClassUID", "") or "").strip()
    return modality == "RTSTRUCT" or sop_class == "1.2.840.10008.5.1.4.1.1.481.3"


def _rtstruct_matches_dose_for(rs_path: Path, dose_for_uid: str) -> bool:
    if not dose_for_uid:
        return True
    rs_for_uids = _rtstruct_frame_of_reference_uids(rs_path)
    return bool(rs_for_uids) and dose_for_uid in rs_for_uids


def _resolve_dvh_structures(
    course_dir: Path,
    course_dirs,
    rtplan_path: Path,
    rtdose: pydicom.dataset.FileDataset,
    rs_manual: Path,
    rs_auto: Path,
    rs_custom: Optional[Path],
) -> DVHStructureResolution:
    """Use the contracted manual RTSTRUCT and optional downstream-derived sets."""
    del rtplan_path, rs_manual
    contract = load_course_contract(course_dir)
    authoritative = contract.data.get("authoritative_rtstruct")
    authoritative_uid = (
        str(authoritative.get("sop_instance_uid") or "")
        if isinstance(authoritative, dict)
        else ""
    )
    authoritative_path = contract.authoritative_rtstruct_path
    dose_for_uid = str(getattr(rtdose, "FrameOfReferenceUID", "") or "").strip()
    selected: List[DVHRTStructSource] = []
    selected_uids: List[str] = []
    reasons: List[str] = []

    if authoritative_path is not None:
        selected.append(DVHRTStructSource(
            authoritative_path, "Manual",
            authoritative_uid or _sop_uid(authoritative_path) or None,
        ))
        if authoritative_uid:
            selected_uids.append(authoritative_uid)
        reasons.append("Using organize's authoritative RTSTRUCT")

    planning_ct_dir = contract.planning_ct_dir
    course_ct_for = _ct_frame_of_reference_uids(planning_ct_dir)
    allow_nifti_direct = bool(not dose_for_uid or not course_ct_for or dose_for_uid in course_ct_for)
    if not allow_nifti_direct:
        logger.warning(
            "Skipping CT/NIfTI-derived DVH structures for %s: contracted planning CT "
            "FrameOfReferenceUID %s does not match selected RTDOSE FrameOfReferenceUID %s",
            course_dir,
            sorted(course_ct_for),
            dose_for_uid,
        )

    candidate_sources: List[tuple[Optional[Path], str]] = [
        (rs_custom if rs_custom and rs_custom.exists() else None, "Merged"),
        (rs_auto if rs_auto.exists() else None, "AutoRTS"),
    ]
    selected_path_keys = {src.path.resolve(strict=False) for src in selected}
    for candidate, label in candidate_sources:
        if candidate is None or not _is_rtstruct_path(candidate):
            continue
        key = candidate.resolve(strict=False)
        if key in selected_path_keys:
            continue
        sop_uid = _sop_uid(candidate)
        if sop_uid and sop_uid in selected_uids:
            continue
        selected.append(DVHRTStructSource(candidate, label, sop_uid or None))
        selected_path_keys.add(key)
        if sop_uid:
            selected_uids.append(sop_uid)

    if not selected:
        reason = (
            "No contracted or downstream-derived RTSTRUCT is compatible with the "
            "authoritative treatment dose grid"
        )
        return DVHStructureResolution(
            sources=[],
            classification="missing_compatible_rtstruct",
            reason=reason,
            plan_referenced_rtstruct_sop_instance_uids=(
                [authoritative_uid] if authoritative_uid else []
            ),
            selected_rtstruct_sop_instance_uids=[],
            allow_nifti_direct=allow_nifti_direct,
            skip_reason=reason,
        )

    return DVHStructureResolution(
        sources=selected,
        classification="contract_rtstruct",
        reason="; ".join(reasons) if reasons else "Using downstream-derived RTSTRUCT",
        plan_referenced_rtstruct_sop_instance_uids=(
            [authoritative_uid] if authoritative_uid else []
        ),
        selected_rtstruct_sop_instance_uids=selected_uids,
        allow_nifti_direct=allow_nifti_direct,
    )

def _dose_at_fraction(bins, cumulative, fraction: float) -> float:
    V_total = cumulative[0]
    target = fraction * V_total
    # At an exact plateau, the endpoint is the minimum dose to the hottest
    # qualifying volume. Use the hot edge of the plateau.
    at_target = np.flatnonzero(np.isclose(cumulative, target, rtol=8*np.finfo(float).eps, atol=0.))
    if at_target.size:
        return float(bins[at_target[-1]])
    idx = np.where(cumulative < target)[0]
    if idx.size == 0:
        return float(bins[-1])
    i = int(idx[0])
    if i == 0:
        return float(bins[0])
    x0, x1 = float(bins[i - 1]), float(bins[i])
    y0, y1 = float(cumulative[i - 1]), float(cumulative[i])
    if y1 == y0:
        return x0
    return x0 + (target - y0) * (x1 - x0) / (y1 - y0)


def _bounded_dose_at_fraction(
    bins,
    cumulative,
    fraction: float,
    minimum: float,
    maximum: float,
) -> float:
    value = float(_dose_at_fraction(bins, cumulative, fraction))
    if not np.isfinite(value):
        return value
    lower = float(minimum)
    upper = float(maximum)
    if np.isfinite(lower):
        value = max(value, lower)
    if np.isfinite(upper):
        value = min(value, upper)
    return float(value)


def _get_volume_at_threshold(bins, cumulative, threshold: float) -> float:
    V_total = cumulative[0]
    if threshold <= bins[0]:
        return float(V_total)
    if threshold > bins[-1]:
        return 0.0
    idx = np.where(bins >= threshold)[0]
    if idx.size == 0:
        return 0.0
    i = int(idx[0])
    if i == 0:
        return float(V_total)
    x0, x1 = float(bins[i - 1]), float(bins[i])
    y0, y1 = float(cumulative[i - 1]), float(cumulative[i])
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (threshold - x0) / (x1 - x0)


def _small_volume_dose(bins, cumulative, volume_cm3, minimum, maximum, requested_cm3):
    """Same cumulative interpolation and min/max clamp as D1cc and D0.1cc.

    The exact volume boundary is inclusive. No tolerance promotes a smaller ROI.
    """
    if volume_cm3 < requested_cm3:
        return None, f"roi_below_{requested_cm3:g}cc"
    if requested_cm3 == 2.0 and volume_cm3 == requested_cm3:
        # Whole-ROI D2cc is Dmin, even when the first bin centre is above zero.
        value = float(minimum)
    else:
        value = _bounded_dose_at_fraction(bins, cumulative, requested_cm3 / volume_cm3, minimum, maximum)
    return (value, "available") if np.isfinite(value) else (None, "not_computable")


def _automatic_rtstruct_source(course_dir, source_label, rtstruct_path):
    """Return producer-established automatic provenance bound to current bytes."""
    if source_label == 'AutoRTS':
        from .auto_rtstruct import (_read_rs_auto_origin, RS_AUTO_ORIGIN_COPY,
                                    RS_AUTO_ORIGIN_MASKS, RS_AUTO_MASK_LAYOUT)
        origin = _read_rs_auto_origin(course_dir, rtstruct_path)
        if origin and (origin.get('origin') == RS_AUTO_ORIGIN_COPY or
                       (origin.get('origin') == RS_AUTO_ORIGIN_MASKS and
                        origin.get('mask_layout') == RS_AUTO_MASK_LAYOUT)):
            return {'source': source_label, **origin}
    elif source_label.startswith('CustomModel:'):
        return {'source': source_label, 'origin': 'custom_model_rtstruct',
                'rtstruct_sha256': sha256_file(rtstruct_path)}
    return None


def _axial_contour_planes(rtss, roi_number):
    parsed = rtss.GetStructureCoordinates(roi_number)
    # Dicompyler groups on rounded keys. Use physical positions for the
    # slab widths and keep distinct planes even if the keys coincide.
    contours = [(float(np.mean(np.asarray(item["data"])[:, 2])), item)
                for group in parsed.values() for item in group]
    planes = {}
    for z, contour in sorted(contours, key=lambda pair: pair[0]):
        if planes and abs(z - next(reversed(planes))) <= .001:
            z = next(reversed(planes))
        planes.setdefault(z, []).append(contour)
    return planes


def _axial_planes(dose, planes):
    from .utils import _axial_dose_plane_positions

    parser = _dicomparser.DicomParser(dose)
    dose_z = _axial_dose_plane_positions(dose)
    lower, upper = min(dose_z), max(dose_z)
    slab_widths = contour_slab_widths(list(planes))
    dd, image = parser.GetDoseData(), parser.GetImageData()
    x_index = dd['x_lut_index']
    x, y = np.meshgrid(dd['lut'][x_index], dd['lut'][1-x_index])
    points = np.column_stack((x.ravel(), y.ravel()))

    def sampled_planes(composite_grid=None):
        for (z, plane), thickness in zip(planes.items(), slab_widths):
            if thickness <= 0 or not lower - .001 <= z <= upper + .001:
                continue
            doseplane = parser.GetDoseGrid(z, threshold=.0011)
            if doseplane.size:
                if composite_grid is not None:
                    xyz = np.column_stack((points, np.full(len(points), z)))
                    _, supported = composite_grid.support_at(xyz)
                    plane_mask = supported.reshape(y.shape)
                    if x_index:
                        plane_mask = plane_mask.T
                    doseplane = np.ma.array(doseplane, mask=~plane_mask)
                yield plane, doseplane, thickness

    return dd, image, points, sampled_planes


def _rtstruct_dose_summary(rtstruct, dose, roi_number):
    rtss = _dicomparser.DicomParser(rtstruct)
    dd, image, points, sampled_planes = _axial_planes(dose, _axial_contour_planes(rtss, roi_number))
    return combine_dose_summaries(
        unbinned_plane_summary(plane, doseplane, points, dd, image, thickness)
        for plane, doseplane, thickness in sampled_planes()
    )


def _axial_roi_dvh(rtstruct, dose, roi_number, *, calculate_full_volume=True, composite_grid=None):
    rtss = _dicomparser.DicomParser(rtstruct)
    planes = _axial_contour_planes(rtss, roi_number)
    positions = np.asarray(list(planes))
    intervals = np.diff(positions)
    uniform = intervals.size < 2 or np.allclose(intervals, intervals[0], rtol=0, atol=1e-9)
    exact_keys = np.allclose(positions, np.round(positions, 2), rtol=0, atol=1e-9)
    if composite_grid is None and uniform and exact_keys:
        return dvhcalc.get_dvh(rtstruct, dose, roi_number, calculate_full_volume=calculate_full_volume)
    name = rtss.GetStructures()[roi_number]['name']
    dd, image, points, sampled_planes = _axial_planes(dose, planes)
    return weighted_plane_dvh(name, sampled_planes(composite_grid), dd, image, points)


# A sample or bin edge this close below a Vx threshold counts as reaching it.
# Interpolating a dose grid in floating point returns values a few units in the
# last place away from the nominal dose: a uniform 20 Gy field sampled between
# grid points gives 19.999999999999996 Gy. The tolerance is five orders above
# that rounding error at clinical doses and below the dose resolution a DICOM
# dose grid can store (about 2e-8 Gy for a 32-bit grid spanning 80 Gy).
_VX_THRESHOLD_TOLERANCE_GY = 1e-9


def _first_index_reaching(sorted_doses, thresholds):
    """First position in ascending doses that reaches each Vx threshold."""
    return np.searchsorted(sorted_doses,
                           np.asarray(thresholds, dtype=float) - _VX_THRESHOLD_TOLERANCE_GY,
                           side="left")


def _sample_endpoint(doses, cumulative, target):
    # Target can equal an accumulated weight within floating-point summation error.
    meeting = cumulative >= target * (1. - 8*np.finfo(float).eps)
    return float(doses[np.flatnonzero(meeting)[-1]]) if meeting.any() else float(doses[0])


def _apply_sample_metrics(metrics, distribution, cumulative, rx_dose, *, collapsed=False):
    doses, sampled_cumulative = distribution
    volume = metrics["Volume (cm³)"]
    if collapsed:
        metrics["DminGy"] = float(doses[0])
    # Use exact samples for collapsed bins and for hot-side ties spanning
    # multiple histogram bins. Other Dx endpoints retain cGy interpolation.
    hi_changed = False
    for name, fraction in (("D98", .98), ("D95", .95), ("D50", .50), ("D2", .02),
                           ("D1cc", 1./volume), ("D0.1cc", .1/volume),
                           ("D0.03cc", .03/volume), ("D2cc", 2./volume)):
        key = name + "Gy"
        if metrics[key] is None:
            continue
        if collapsed or np.count_nonzero(np.isclose(cumulative, fraction*cumulative[0],
                                                    rtol=8*np.finfo(float).eps, atol=0.)) > 1:
            metrics[key] = _sample_endpoint(doses, sampled_cumulative, fraction*sampled_cumulative[0])
            hi_changed |= name in {"D98", "D50", "D2"}
            if rx_dose and name in {"D98", "D95", "D50", "D2"}:
                metrics[name + "%"] = metrics[key] / rx_dose * 100.
    if collapsed:
        metrics["SpreadGy"] = metrics["DmaxGy"] - metrics["DminGy"]
        if rx_dose:
            for name in ("Dmean", "Dmax", "Dmin", "Spread"):
                metrics[name + "%"] = metrics[name + "Gy"] / rx_dose * 100.
    if hi_changed:
        metrics["HI"] = ((metrics["D2Gy"] - metrics["D98Gy"]) / metrics["D50Gy"]
                         if metrics["D50Gy"] else float("nan"))
        if rx_dose:
            metrics["HI%"] = ((metrics["D2%"] - metrics["D98%"]) / metrics["D50%"]
                              if metrics["D50%"] else float("nan"))
    thresholds = [(f"V{x}Gy", float(x)) for x in range(1, 61)]
    if rx_dose:
        thresholds.extend((("V95%Rx", .95*rx_dose), ("V100%Rx", rx_dose)))
    positions = _first_index_reaching(doses, [threshold for _, threshold in thresholds])
    for (name, _), index in zip(thresholds, positions):
        # Every Vx threshold is positive. The zero-padded volume in a
        # full-ROI histogram belongs in the denominator alone.
        hot_volume = min(volume, float(sampled_cumulative[index])) if index < len(doses) else 0.
        metrics[name + " (cm³)"] = hot_volume
        metrics[name + " (%)"] = hot_volume / volume * 100.


def _compute_metrics(abs_dvh, rx_dose: Optional[float], dose_summary=None) -> Optional[Dict[str, object]]:
    """Extract cGy histogram metrics and use physical samples when available."""
    rx_dose = rx_dose if rx_dose is not None and rx_dose > 0 else None
    bins_abs = abs_dvh.bincenters
    cum_abs = abs_dvh.counts
    if cum_abs.size == 0 or cum_abs[0] == 0:
        return None
    V_total = float(cum_abs[0])
    DmeanGy = float(abs_dvh.mean)
    DmaxGy = float(abs_dvh.max)
    DminGy = float(abs_dvh.min)
    D95Gy = _bounded_dose_at_fraction(bins_abs, cum_abs, 0.95, DminGy, DmaxGy)
    D98Gy = _bounded_dose_at_fraction(bins_abs, cum_abs, 0.98, DminGy, DmaxGy)
    D2Gy = _bounded_dose_at_fraction(bins_abs, cum_abs, 0.02, DminGy, DmaxGy)
    D50Gy = _bounded_dose_at_fraction(bins_abs, cum_abs, 0.50, DminGy, DmaxGy)
    HI_abs = (D2Gy - D98Gy) / D50Gy if D50Gy != 0 else float("nan")
    SpreadGy = DmaxGy - DminGy

    def binned_threshold(threshold):
        edges = getattr(abs_dvh, "bins", None)
        if edges is None:
            return _get_volume_at_threshold(bins_abs, cum_abs, threshold)
        index = int(_first_index_reaching(edges[:-1], threshold))
        return float(cum_abs[index]) if index < len(cum_abs) else 0.

    V_abs: Dict[str, float] = {}
    V_rel: Dict[str, float] = {}
    for x in range(1, 61):
        vol = binned_threshold(float(x))
        V_abs[f"V{x}Gy (cm³)"] = float(vol)
        V_rel[f"V{x}Gy (%)"] = float((vol / V_total) * 100.0)

    IntegralDose = DmeanGy * V_total

    # Additional clinically useful metrics
    # Hottest small volumes (absolute), commonly used for OARs
    D1ccGy = None
    D0_1ccGy = None
    try:
        if V_total > 0:
            if V_total >= 1.0:
                D1ccGy = _bounded_dose_at_fraction(
                    bins_abs, cum_abs, 1.0 / V_total, DminGy, DmaxGy
                )
            if V_total >= 0.1:
                D0_1ccGy = _bounded_dose_at_fraction(
                    bins_abs, cum_abs, 0.1 / V_total, DminGy, DmaxGy
                )
    except Exception as exc:
        logger.debug("Failed computing D1cc/D0.1cc metrics: %s", exc)

    D0_03ccGy, D0_03cc_status = _small_volume_dose(
        bins_abs, cum_abs, V_total, DminGy, DmaxGy, 0.03
    )
    D2ccGy, D2cc_status = _small_volume_dose(
        bins_abs, cum_abs, V_total, DminGy, DmaxGy, 2.0
    )

    # Coverage at 95% and 100% of Rx dose
    V95Rx_cc = None
    V95Rx_pct = None
    V100Rx_cc = None
    V100Rx_pct = None
    
    Dmean_pct = None
    Dmax_pct = None
    Dmin_pct = None
    D95_pct = None
    D98_pct = None
    D2_pct = None
    D50_pct = None
    HI_pct = None
    Spread_pct = None

    if rx_dose and rx_dose > 0:
        try:
            V95Rx_cc = binned_threshold(0.95 * rx_dose)
            V100Rx_cc = binned_threshold(rx_dose)
            V95Rx_pct = (V95Rx_cc / V_total) * 100.0 if V_total > 0 else None
            V100Rx_pct = (V100Rx_cc / V_total) * 100.0 if V_total > 0 else None

            rel_dvh = abs_dvh.relative_dose(float(rx_dose))
            bins_rel = rel_dvh.bincenters
            cum_rel = rel_dvh.counts
            Dmean_pct = float(rel_dvh.mean)
            Dmax_pct = float(rel_dvh.max)
            Dmin_pct = float(rel_dvh.min)
            D95_pct = _bounded_dose_at_fraction(bins_rel, cum_rel, 0.95, Dmin_pct, Dmax_pct)
            D98_pct = _bounded_dose_at_fraction(bins_rel, cum_rel, 0.98, Dmin_pct, Dmax_pct)
            D2_pct = _bounded_dose_at_fraction(bins_rel, cum_rel, 0.02, Dmin_pct, Dmax_pct)
            D50_pct = _bounded_dose_at_fraction(bins_rel, cum_rel, 0.50, Dmin_pct, Dmax_pct)
            HI_pct = (D2_pct - D98_pct) / D50_pct if D50_pct != 0 else float("nan")
            Spread_pct = Dmax_pct - Dmin_pct
        except Exception as exc:
            logger.debug("Failed computing relative DVH metrics (Rx=%.2f): %s", rx_dose, exc)

    metrics: Dict[str, object] = {
        "DmeanGy": DmeanGy,
        "DmaxGy": DmaxGy,
        "DminGy": DminGy,
        "D95Gy": D95Gy,
        "D98Gy": D98Gy,
        "D2Gy": D2Gy,
        "D50Gy": D50Gy,
        "HI": HI_abs,
        "SpreadGy": SpreadGy,
        "D1ccGy": D1ccGy,
        "D0.1ccGy": D0_1ccGy,
        "D0.03ccGy": D0_03ccGy,
        "D0.03cc_status": D0_03cc_status,
        "D2ccGy": D2ccGy,
        "D2cc_status": D2cc_status,
        "Dmean%": Dmean_pct,
        "Dmax%": Dmax_pct,
        "Dmin%": Dmin_pct,
        "D95%": D95_pct,
        "D98%": D98_pct,
        "D2%": D2_pct,
        "D50%": D50_pct,
        "HI%": HI_pct,
        "Spread%": Spread_pct,
        "Volume (cm³)": V_total,
        "IntegralDose_Gycm3": float(IntegralDose),
        "V95%Rx (cm³)": V95Rx_cc,
        "V95%Rx (%)": V95Rx_pct,
        "V100%Rx (cm³)": V100Rx_cc,
        "V100%Rx (%)": V100Rx_pct,
    }
    metrics.update(V_abs)
    metrics.update(V_rel)
    metrics['dose_summary_basis'] = 'binned'
    notes = getattr(abs_dvh, 'notes', None)
    summary = dose_summary or (notes.get('_unbinned_dose_summary') if isinstance(notes, dict) else None)
    summary = summary() if callable(summary) else summary
    collapsed = cum_abs.size <= 1 or DmaxGy == 0
    if collapsed:
        if summary is None:
            raise ValueError('A collapsed DVH needs unbinned in-mask dose samples')
        mean, maximum = float(summary['mean']), float(summary['max'])
        if not (np.isfinite(mean) and np.isfinite(maximum) and 0 <= mean <= maximum):
            raise ValueError('Invalid unbinned in-mask dose summary')
        metrics.update(DmeanGy=mean, DmaxGy=maximum,
                       IntegralDose_Gycm3=mean * V_total, dose_summary_basis='unbinned_subcentigray')
    if summary is not None and summary.get('distribution') is not None:
        _apply_sample_metrics(metrics, summary['distribution'], cum_abs, rx_dose, collapsed=collapsed)

    return metrics


def _compute_metrics_from_arrays(
    dose_values: np.ndarray,
    voxel_vol_cm3: float,
    max_dose_gy: float,
    rx_dose: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    """Compute DVH metrics from unbinned doses within a NIfTI mask."""
    rx_dose = rx_dose if rx_dose is not None and rx_dose > 0 else None
    if dose_values.size == 0:
        return None

    V_total = float(dose_values.size) * voxel_vol_cm3
    if V_total <= 0:
        return None

    DmeanGy = float(np.mean(dose_values))
    DmaxGy = float(np.max(dose_values))
    DminGy = float(np.min(dose_values))

    # Build cumulative DVH (0.01 Gy bins = 1 cGy, matching dicompyler-core)
    bin_width = 0.01
    n_bins = max(int(np.ceil(max_dose_gy / bin_width)) + 1, 2)
    bin_edges = np.linspace(0, n_bins * bin_width, n_bins + 1)
    hist, _ = np.histogram(dose_values, bins=bin_edges)
    cumulative_counts = np.cumsum(hist[::-1])[::-1]
    cumulative_vol = cumulative_counts.astype(np.float64) * voxel_vol_cm3
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    D95Gy = _bounded_dose_at_fraction(bin_centers, cumulative_vol, 0.95, DminGy, DmaxGy)
    D98Gy = _bounded_dose_at_fraction(bin_centers, cumulative_vol, 0.98, DminGy, DmaxGy)
    D2Gy = _bounded_dose_at_fraction(bin_centers, cumulative_vol, 0.02, DminGy, DmaxGy)
    D50Gy = _bounded_dose_at_fraction(bin_centers, cumulative_vol, 0.50, DminGy, DmaxGy)
    HI_abs = (D2Gy - D98Gy) / D50Gy if D50Gy != 0 else float("nan")
    SpreadGy = DmaxGy - DminGy

    V_abs: Dict[str, float] = {}
    V_rel: Dict[str, float] = {}
    for x in range(1, 61):
        vol = _get_volume_at_threshold(bin_centers, cumulative_vol, float(x))
        V_abs[f"V{x}Gy (cm³)"] = float(vol)
        V_rel[f"V{x}Gy (%)"] = float((vol / V_total) * 100.0)

    IntegralDose = DmeanGy * V_total

    D1ccGy = None
    D0_1ccGy = None
    try:
        if V_total > 0:
            if V_total >= 1.0:
                D1ccGy = _bounded_dose_at_fraction(
                    bin_centers, cumulative_vol, 1.0 / V_total, DminGy, DmaxGy
                )
            if V_total >= 0.1:
                D0_1ccGy = _bounded_dose_at_fraction(
                    bin_centers, cumulative_vol, 0.1 / V_total, DminGy, DmaxGy
                )
    except Exception:
        pass

    D0_03ccGy, D0_03cc_status = _small_volume_dose(
        bin_centers, cumulative_vol, V_total, DminGy, DmaxGy, 0.03
    )
    D2ccGy, D2cc_status = _small_volume_dose(
        bin_centers, cumulative_vol, V_total, DminGy, DmaxGy, 2.0
    )

    V95Rx_cc = V95Rx_pct = V100Rx_cc = V100Rx_pct = None
    Dmean_pct = Dmax_pct = Dmin_pct = D95_pct = D98_pct = D2_pct = D50_pct = None
    HI_pct = Spread_pct = None

    if rx_dose and rx_dose > 0:
        try:
            V95Rx_cc = _get_volume_at_threshold(bin_centers, cumulative_vol, 0.95 * rx_dose)
            V100Rx_cc = _get_volume_at_threshold(bin_centers, cumulative_vol, 1.00 * rx_dose)
            V95Rx_pct = (V95Rx_cc / V_total) * 100.0 if V_total > 0 else None
            V100Rx_pct = (V100Rx_cc / V_total) * 100.0 if V_total > 0 else None

            Dmean_pct = DmeanGy / rx_dose * 100.0
            Dmax_pct = DmaxGy / rx_dose * 100.0
            Dmin_pct = DminGy / rx_dose * 100.0
            rel_bin_centers = bin_centers / rx_dose * 100.0
            D95_pct = _bounded_dose_at_fraction(
                rel_bin_centers, cumulative_vol, 0.95, Dmin_pct, Dmax_pct
            )
            D98_pct = _bounded_dose_at_fraction(
                rel_bin_centers, cumulative_vol, 0.98, Dmin_pct, Dmax_pct
            )
            D2_pct = _bounded_dose_at_fraction(
                rel_bin_centers, cumulative_vol, 0.02, Dmin_pct, Dmax_pct
            )
            D50_pct = _bounded_dose_at_fraction(
                rel_bin_centers, cumulative_vol, 0.50, Dmin_pct, Dmax_pct
            )
            HI_pct = (D2_pct - D98_pct) / D50_pct if D50_pct != 0 else float("nan")
            Spread_pct = Dmax_pct - Dmin_pct
        except Exception:
            pass

    metrics: Dict[str, float] = {
        "DmeanGy": DmeanGy,
        "DmaxGy": DmaxGy,
        "DminGy": DminGy,
        "D95Gy": D95Gy,
        "D98Gy": D98Gy,
        "D2Gy": D2Gy,
        "D50Gy": D50Gy,
        "HI": HI_abs,
        "SpreadGy": SpreadGy,
        "D1ccGy": D1ccGy,
        "D0.1ccGy": D0_1ccGy,
        "D0.03ccGy": D0_03ccGy,
        "D0.03cc_status": D0_03cc_status,
        "D2ccGy": D2ccGy,
        "D2cc_status": D2cc_status,
        "Dmean%": Dmean_pct,
        "Dmax%": Dmax_pct,
        "Dmin%": Dmin_pct,
        "D95%": D95_pct,
        "D98%": D98_pct,
        "D2%": D2_pct,
        "D50%": D50_pct,
        "HI%": HI_pct,
        "Spread%": Spread_pct,
        "Volume (cm³)": V_total,
        "IntegralDose_Gycm3": float(IntegralDose),
        "V95%Rx (cm³)": V95Rx_cc,
        "V95%Rx (%)": V95Rx_pct,
        "V100%Rx (cm³)": V100Rx_cc,
        "V100%Rx (%)": V100Rx_pct,
    }
    metrics.update(V_abs)
    metrics.update(V_rel)
    doses, counts = np.unique(dose_values, return_counts=True)
    exact_cumulative = np.cumsum(counts[::-1])[::-1] * voxel_vol_cm3
    _apply_sample_metrics(metrics, (doses, exact_cumulative), cumulative_vol, rx_dose,
                          collapsed=DmaxGy < bin_width)
    return metrics


def _is_rs_custom_stale(
    rs_custom_path: Path,
    config_path: Optional[Union[str, Path]],
    rs_manual: Optional[Path],
    rs_auto: Optional[Path]
) -> bool:
    """
    Check if RS_custom.dcm needs to be regenerated.

    Returns True if RS_custom.dcm is stale (needs regeneration), False if it's current.
    """
    if not rs_custom_path.exists():
        return True  # Doesn't exist, needs to be created

    try:
        rs_custom_mtime = rs_custom_path.stat().st_mtime

        # Check if config file is newer
        if config_path:
            config_path = Path(config_path)
            if config_path.exists() and config_path.stat().st_mtime > rs_custom_mtime:
                logger.info("Custom structures config is newer than RS_custom.dcm, regenerating")
                return True

        # Check if source RTSTRUCT files are newer
        for source_rs in [rs_manual, rs_auto]:
            if source_rs and Path(source_rs).exists():
                if Path(source_rs).stat().st_mtime > rs_custom_mtime:
                    logger.info("Source RTSTRUCT %s is newer than RS_custom.dcm, regenerating", source_rs.name)
                    return True

        # Check for TotalSegmentator output changes
        course_dir = rs_custom_path.parent
        seg_root = course_dir / "Segmentation_TotalSegmentator"
        if seg_root.exists():
            for item in seg_root.rglob("*.nii.gz"):
                if item.stat().st_mtime > rs_custom_mtime:
                    logger.info("TotalSegmentator output is newer than RS_custom.dcm, regenerating")
                    return True

        logger.debug("RS_custom.dcm is up-to-date, reusing existing file")
        return False  # RS_custom is current

    except Exception as e:
        logger.warning("Failed to check RS_custom.dcm staleness: %s, regenerating", e)
        return True  # If we can't check, regenerate to be safe


def _normalize_structure_name(name: object) -> str:
    return str(name or "").strip().lower().removesuffix("__partial")


def _expected_custom_structure_names(config_path: Optional[Union[str, Path]]) -> List[str]:
    if not config_path:
        return []
    try:
        from .custom_structures import CustomStructureProcessor

        processor = CustomStructureProcessor()
        processor.load_config(config_path)
        return [cfg.name for cfg in processor.custom_configs]
    except Exception as exc:
        logger.warning("Failed to load custom structure expectations from %s: %s", config_path, exc)
        return []


def _mask_name_from_path(mask_path: Path) -> str:
    name = mask_path.name
    if name.endswith(".nii.gz"):
        name = name[:-7]
    elif name.endswith(".nii"):
        name = name[:-4]
    if "--" in name:
        name = name.split("--", 1)[1]
    return name.strip()


def _iter_totalseg_masks(seg_root: Path):
    """Yield (structure_name, mask_path) from flat and manifest-based TotalSegmentator outputs."""
    if not seg_root.exists():
        return

    seen: set[Path] = set()
    for nii_file in sorted(seg_root.glob("*.nii.gz")):
        resolved = nii_file.resolve(strict=False)
        seen.add(resolved)
        yield _mask_name_from_path(nii_file), nii_file

    for manifest_path in sorted(seg_root.glob("*/manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for model in data.get("models", []):
            for mask_file in model.get("masks", []):
                candidate = manifest_path.parent / mask_file
                if not candidate.exists():
                    continue
                resolved = candidate.resolve(strict=False)
                if resolved in seen:
                    continue
                seen.add(resolved)
                yield _mask_name_from_path(candidate), candidate

    for nii_file in sorted(seg_root.glob("*/*.nii.gz")):
        resolved = nii_file.resolve(strict=False)
        if resolved in seen:
            continue
        seen.add(resolved)
        yield _mask_name_from_path(nii_file), nii_file


def _dvh_has_expected_custom_structures(dvh_path: Path, expected_names: List[str]) -> bool:
    if not expected_names:
        return True
    try:
        df = pd.read_excel(dvh_path, usecols=lambda c: c in {"ROI_Name", "ROI_OriginalName"})
    except Exception as exc:
        logger.debug("Failed to inspect custom DVH structures in %s: %s", dvh_path, exc)
        return False
    present: set[str] = set()
    for column in ("ROI_Name", "ROI_OriginalName"):
        if column in df:
            present.update(_normalize_structure_name(value) for value in df[column].dropna().tolist())
    return all(_normalize_structure_name(name) in present for name in expected_names)


def _insert_course_publication_key(frame: pd.DataFrame, course_dir: Path) -> None:
    """Carry the publication key in the course's own DVH output.

    ``patient_id``/``course_id`` used to exist only on the aggregate, which the
    aggregation step inserted while reading each course. A per-course DVH file
    therefore could not be reconciled against the aggregate rows it produced:
    every source row was key-unusable, so source-to-aggregate content matching
    was impossible and no consumer could tell which course a file described.

    The course directory is the authoritative identity. The course manifest
    confines every course to ``output_dir/<patient>/<course>``, so these are the
    same two values the aggregation step would have inserted.
    """
    course_dir = Path(course_dir)
    for position, (column, value) in enumerate(
        (("patient_id", course_dir.parent.name), ("course_id", course_dir.name))
    ):
        if column in frame.columns:
            frame[column] = frame[column].fillna(value)
        else:
            frame.insert(position, column, value)


def _contract_digest(course_dir: Path) -> str | None:
    path = course_dir / "metadata" / "case_metadata.json"
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def summarize_target_near_zero_rows(
    rows: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Return mutually exclusive target near-zero geometry counts for one course."""
    status_order = (
        "zero_dose_outside_dose_grid",
        "zero_dose_partly_inside_dose_grid",
        "zero_dose_in_grid",
        "zero_dose_geometry_unresolved",
    )
    counts = {status: 0 for status in status_order}
    for row in rows:
        if not bool(row.get("target_like")):
            continue
        status = str(row.get("zero_dose_status") or "")
        if status in counts:
            counts[status] += 1
    total = sum(counts.values())
    if total == 0:
        course_status = "no_near_zero_targets"
    elif counts["zero_dose_outside_dose_grid"]:
        course_status = "near_zero_target_outside_selected_dose_grid"
    elif counts["zero_dose_partly_inside_dose_grid"]:
        course_status = "near_zero_target_partly_inside_selected_dose_grid"
    elif counts["zero_dose_geometry_unresolved"]:
        course_status = "near_zero_target_geometry_unresolved"
    else:
        course_status = "near_zero_targets_inside_selected_dose_grid"
    return {
        "status": course_status,
        "near_zero_target_row_count": total,
        "outside_dose_grid_count": counts["zero_dose_outside_dose_grid"],
        "partly_inside_dose_grid_count": counts[
            "zero_dose_partly_inside_dose_grid"
        ],
        "inside_dose_grid_count": counts["zero_dose_in_grid"],
        "geometry_unresolved_count": counts["zero_dose_geometry_unresolved"],
    }


def _write_dvh_qc(
    course_dir: Path,
    df: pd.DataFrame,
    expected_custom_names: List[str],
    rx_source: str,
    rx_dose_gy: Optional[float] = None,
    rx_recovery_attempted: bool = True,
    dose_resolution: Optional[DVHDoseResolution] = None,
    structure_resolution: Optional[DVHStructureResolution] = None,
    treatment_technique: str = "UNKNOWN",
    dose_plan_scope: DVHDosePlanScope | None = None,
    isocenter_geometry: CourseTreatmentIsocenterGeometry | None = None,
    plan_target_reconciliation: Mapping[str, object] | None = None,
    dose_grid_resampling: Mapping[str, object] | None = None,
) -> None:
    present: set[str] = set()
    partial: set[str] = set()
    for column in ("ROI_Name", "ROI_OriginalName"):
        if column not in df:
            continue
        for value in df[column].dropna().tolist():
            text = str(value)
            normalized = _normalize_structure_name(text)
            present.add(normalized)
            if text.endswith("__partial"):
                partial.add(normalized)
    missing_custom = [
        name for name in expected_custom_names
        if _normalize_structure_name(name) not in present
    ]
    target_coverage = summarize_target_near_zero_rows(df.to_dict("records"))
    measured = bool(measured_rows(df).any())
    payload = {
        "status": "ok" if measured and not missing_custom else "degraded",
        "metric_version": DVH_METRIC_VERSION,
        "code_sources_sha256": _current_dvh_measurement_code_sha256(),
        "rx_source": rx_source,
        "rx_relative_metrics_available": bool(
            "relative_metric_status" in df
            and df["relative_metric_status"].eq("computed").any()
        ),
        "treatment_technique": treatment_technique,
        "relative_metric_status_counts": (
            df["relative_metric_status"].value_counts(dropna=False).to_dict()
            if "relative_metric_status" in df
            else {}
        ),
        "rtstruct_provenance_status_counts": (
            df["rtstruct_provenance_status"].value_counts(dropna=False).to_dict()
            if "rtstruct_provenance_status" in df
            else {}
        ),
        "zero_dose_status_counts": (
            df["zero_dose_status"].value_counts(dropna=False).to_dict()
            if "zero_dose_status" in df
            else {}
        ),
        "dose_plane_alignment_counts": (
            df["dose_plane_alignment"].dropna().value_counts().to_dict()
            if "dose_plane_alignment" in df else {}
        ),
        "dose_plane_alignment": next((method for method in
            ("DOSE_Z_INTERPOLATED", "EXACT", "NO_IN_RANGE_PLANE")
            if "dose_plane_alignment" in df
            and df["dose_plane_alignment"].eq(method).any()), None),
        "target_near_zero_dose_grid_coverage": target_coverage,
        "rx_recovery_attempted": rx_recovery_attempted,
        "custom_structures_expected": expected_custom_names,
        "custom_structures_missing": missing_custom,
        "custom_structures_partial": sorted(partial),
        "row_count": int(len(df)),
        "course_contract_sha256": _contract_digest(course_dir),
    }
    if dose_resolution is not None and dose_resolution.planning_dose_basis:
        payload.update({
            "dose_basis": dose_resolution.planning_dose_basis,
            "planning_dose_basis": dose_resolution.planning_dose_basis,
            "dose_response_eligible": False,
            "planning_dose_selection_sha256": dose_resolution.planning_dose_selection_sha256,
        })
    if dose_resolution is not None and dose_resolution.composite_dose_basis:
        payload.update({
            "dose_basis": dose_resolution.composite_dose_basis,
            "composite_dose_basis": dose_resolution.composite_dose_basis,
            "dose_provenance": "composite",
            "dose_response_eligible": False,
            "composite_dose_sidecar_sha256": dose_resolution.composite_dose_sidecar_sha256,
        })
    if dose_grid_resampling is not None:
        payload["dose_grid_resampling"] = dict(dose_grid_resampling)
    if rx_dose_gy is not None and rx_dose_gy > 0:
        payload["rx_dose_gy"] = float(rx_dose_gy)
    if not measured:
        payload["warning"] = "No whole-ROI dose measurements were available."
    elif rx_source == "none":
        payload["warning"] = "Prescription-relative DVH metrics are unavailable; absolute Gy/cc metrics are present."
    elif dose_plan_scope is not None and not dose_plan_scope.complete:
        payload["warning"] = (
            "The selected dose grid does not represent the complete course treatment plan set. "
            "Absolute metrics retain selected-grid meaning; prescription-relative dose-response "
            "metrics are suppressed."
        )
    if dose_plan_scope is not None:
        payload["dose_plan_scope"] = {
            "status": dose_plan_scope.status,
            "reason": dose_plan_scope.reason,
            "course_treatment_plan_count": dose_plan_scope.course_treatment_plan_count,
            "dose_grid_plan_count": dose_plan_scope.dose_grid_plan_count,
            "unrepresented_treatment_plan_uids": list(
                dose_plan_scope.unrepresented_treatment_plan_uids
            ),
            "dose_response_eligible": bool(
                dose_resolution is not None
                and dose_resolution.dose_response_eligible
                and dose_plan_scope.complete
            ),
        }
    if plan_target_reconciliation is not None:
        payload["plan_target_reconciliation"] = dict(plan_target_reconciliation)
    if isocenter_geometry is not None:
        payload["course_treatment_isocenter_geometry"] = {
            "status": isocenter_geometry.status,
            "reason": isocenter_geometry.reason,
            "isocenter_count": isocenter_geometry.isocenter_count,
            "max_separation_mm": isocenter_geometry.max_separation_mm,
            "plan_count": isocenter_geometry.plan_count,
            "readable_plan_count": isocenter_geometry.readable_plan_count,
            "treated_region_count": None,
        }
    if dose_resolution is not None:
        payload["dose_resolution"] = {
            "classification": dose_resolution.classification,
            "reason": dose_resolution.reason,
            "rd_path": str(dose_resolution.rd_path) if dose_resolution.rd_path else None,
            "rp_path": str(dose_resolution.rp_path) if dose_resolution.rp_path else None,
            "source_dose_sop_instance_uids": dose_resolution.source_dose_sop_instance_uids,
            "source_dose_summation_types": dose_resolution.source_dose_summation_types,
            "output_dose_sop_instance_uid": dose_resolution.output_dose_sop_instance_uid,
            "output_dose_summation_type": dose_resolution.output_dose_summation_type,
            "source_plan_sop_instance_uids": dose_resolution.source_plan_sop_instance_uids,
            "selected_plan_paths": [str(path) for path in dose_resolution.selected_plan_paths or []],
            "selected_dose_paths": [str(path) for path in dose_resolution.selected_dose_paths or []],
            "dose_grid_semantics": dose_resolution.dose_grid_semantics,
            "prescribed_dose_gy": dose_resolution.prescribed_dose_gy,
            "resolved_prescribed_dose_total_gy": dose_resolution.resolved_prescribed_dose_total_gy,
            "delivered_dose_gy": dose_resolution.delivered_dose_gy,
            "delivery_status": dose_resolution.delivery_status,
            "dose_response_dose_field": dose_resolution.dose_response_dose_field,
            "dose_response_eligible": bool(
                dose_resolution.dose_response_eligible
                and (dose_plan_scope is None or dose_plan_scope.complete)
            ),
            "dose_qc_status": dose_resolution.dose_qc_status,
            "dose_qc_pass": dose_resolution.dose_qc_pass,
            "dose_qc_reasons": dose_resolution.dose_qc_reasons or [],
            "contract_path": str(dose_resolution.contract_path) if dose_resolution.contract_path else None,
            "dvh": dose_resolution.dvh_decision,
        }
    if structure_resolution is not None:
        payload["structure_resolution"] = {
            "classification": structure_resolution.classification,
            "reason": structure_resolution.reason,
            "plan_referenced_rtstruct_sop_instance_uids": structure_resolution.plan_referenced_rtstruct_sop_instance_uids,
            "selected_rtstruct_sop_instance_uids": structure_resolution.selected_rtstruct_sop_instance_uids,
            "selected_rtstruct_paths": [str(logical_path(source.path)) for source in structure_resolution.sources],
            "allow_nifti_direct": structure_resolution.allow_nifti_direct,
        }
    meta_dir = output_path(course_dir, "metadata")
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload["opencv_runtime"] = opencv_runtime_provenance()
    (meta_dir / "dvh_qc.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_dvh_skip_qc(
    course_dir: Path,
    dose_resolution: DVHDoseResolution,
    reason: Optional[str] = None,
    structure_resolution: Optional[DVHStructureResolution] = None,
) -> None:
    payload = {
        "status": "skipped",
        "metric_version": DVH_METRIC_VERSION,
        "code_sources_sha256": _current_dvh_measurement_code_sha256(),
        "reason": reason or dose_resolution.skip_reason or dose_resolution.reason,
        "course_contract_sha256": _contract_digest(course_dir),
        "dose_resolution": {
            "classification": dose_resolution.classification,
            "reason": dose_resolution.reason,
            "rd_path": str(dose_resolution.rd_path) if dose_resolution.rd_path else None,
            "rp_path": str(dose_resolution.rp_path) if dose_resolution.rp_path else None,
            "source_dose_sop_instance_uids": dose_resolution.source_dose_sop_instance_uids,
            "source_dose_summation_types": dose_resolution.source_dose_summation_types,
            "source_plan_sop_instance_uids": dose_resolution.source_plan_sop_instance_uids,
            "selected_plan_paths": [str(path) for path in dose_resolution.selected_plan_paths or []],
            "selected_dose_paths": [str(path) for path in dose_resolution.selected_dose_paths or []],
            "dose_grid_semantics": dose_resolution.dose_grid_semantics,
            "prescribed_dose_gy": dose_resolution.prescribed_dose_gy,
            "resolved_prescribed_dose_total_gy": dose_resolution.resolved_prescribed_dose_total_gy,
            "delivered_dose_gy": dose_resolution.delivered_dose_gy,
            "delivery_status": dose_resolution.delivery_status,
            "dose_response_dose_field": dose_resolution.dose_response_dose_field,
            "dose_response_eligible": dose_resolution.dose_response_eligible,
            "dose_qc_status": dose_resolution.dose_qc_status,
            "dose_qc_pass": dose_resolution.dose_qc_pass,
            "dose_qc_reasons": dose_resolution.dose_qc_reasons or [],
            "contract_path": str(dose_resolution.contract_path) if dose_resolution.contract_path else None,
            "dvh": dose_resolution.dvh_decision,
        },
    }
    if dose_resolution.planning_dose_refusal_reason:
        payload["planning_dose_refusal_reason"] = dose_resolution.planning_dose_refusal_reason
    if dose_resolution.planning_dose_basis:
        payload.update({"dose_basis": dose_resolution.planning_dose_basis,
                        "planning_dose_basis": dose_resolution.planning_dose_basis,
                        "dose_response_eligible": False})
    if dose_resolution.composite_dose_refusal_reason:
        payload["composite_dose_refusal_reason"] = dose_resolution.composite_dose_refusal_reason
    if structure_resolution is not None:
        payload["structure_resolution"] = {
            "classification": structure_resolution.classification,
            "reason": structure_resolution.reason,
            "plan_referenced_rtstruct_sop_instance_uids": structure_resolution.plan_referenced_rtstruct_sop_instance_uids,
            "selected_rtstruct_sop_instance_uids": structure_resolution.selected_rtstruct_sop_instance_uids,
            "selected_rtstruct_paths": [str(logical_path(source.path)) for source in structure_resolution.sources],
            "allow_nifti_direct": structure_resolution.allow_nifti_direct,
        }
    meta_dir = output_path(course_dir, "metadata")
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload["opencv_runtime"] = opencv_runtime_provenance()
    (meta_dir / "dvh_qc.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _invalidate_dvh_outputs(course_dir: Path) -> None:
    """Remove outputs and success markers that must not survive a DVH skip."""
    for name in ("dvh_metrics.xlsx", "dvh_metrics.parquet", ".dvh_done"):
        path = output_path(course_dir, name)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not invalidate stale DVH output %s", path)


def _removed_custom_model_sources(parquet_frame: "pd.DataFrame", course_dir: Path) -> list[str]:
    """Custom-model sources in a DVH table whose RTSTRUCT output no longer exists.

    A removed output (for example an RTsegmentator model that found nothing when
    resubmitted) changes no file time, so reuse compares the recorded sources instead.
    """
    if "Segmentation_Source" not in parquet_frame.columns:
        return []
    recorded = {
        str(source).partition(":")[2]
        for source in parquet_frame["Segmentation_Source"].dropna()
        if str(source).startswith("CustomModel:")
    }
    current = {name for name, _ in list_custom_model_outputs(course_dir)}
    return sorted(recorded - current)


def _is_dvh_up_to_date(
    course_dir: Path,
    dvh_path: Path,
    custom_structures_config: Optional[Union[str, Path]] = None,
    *,
    settings: Optional[Mapping[str, Any]] = None,
) -> bool:
    """
    Validate the exact generation and legacy dependency checks for the caller.

    The production generation runner owns reuse. Direct callers of the legacy
    checker can supply the same effective settings as their computation.
    """
    from .dvh_generation import binding, current, effective_settings
    try:
        current(course_dir, binding(course_dir, effective_settings() if settings is None else settings,
                                    custom_structures_config))
    except Exception:
        return False
    if not dvh_path.exists():
        return False

    try:
        parquet_path = dvh_path.with_suffix(".parquet")
        if not parquet_path.exists():
            logger.info("Typed DVH Parquet sidecar is missing; regenerating")
            return False
        parquet_frame = pd.read_parquet(parquet_path)
        required_columns = {
            "D0.03ccGy", "D0.03cc_status",
            "dose_grid_coverage_fraction", "dose_grid_coverage_status",
            "dose_response_eligible",
            "dose_metric_usable_for_dose_response",
            "dose_metric_status",
            "target_like",
            "ROI_Interpreted_Type",
            "treatment_technique",
            "relative_metric_status",
            "structure_provenance_status",
            "zero_dose_status",
            "zero_dose_trigger_metric",
            "Dose_Plan_Scope_Status",
            "Course_Treatment_Isocenter_Status",
            "Course_Treatment_Isocenter_Count",
            "Course_Target_Dose_Coverage_Status",
        }
        if not required_columns.issubset(parquet_frame.columns):
            logger.info("Typed DVH Parquet sidecar has an old schema; regenerating")
            return False

        for row in parquet_frame.to_dict("records"):
            if row.get('dvh_nonmeasurement_class') in {'nonmeasurable_auto_sliver', 'degenerate_contours'}:
                try:
                    evidence = json.loads(row['dvh_nonmeasurement_evidence'])
                    current_source = _automatic_rtstruct_source(
                        course_dir, str(row.get('Segmentation_Source') or ''), Path(row['rtstruct_path']))
                    if evidence['automatic_source'] != current_source:
                        return False
                except (OSError, ValueError, KeyError, TypeError):
                    return False
            kind = row.get("structure_provenance_type")
            if kind in {"NIFTI_MASK", "DERIVED_NIFTI_MASK"}:
                try:
                    source = row["structure_provenance_path"]
                    expected = row.get("structure_provenance_sha256")
                    if not isinstance(expected, str) or len(expected) != 64:
                        return False
                    identity = (nifti_identity(source) if kind == "NIFTI_MASK"
                                else validate_derived_mask(source, expected))
                    if identity["sha256"] != expected:
                        return False
                except (OSError, ValueError, KeyError, RuntimeError):
                    return False

        expected_custom = _expected_custom_structure_names(custom_structures_config)
        if expected_custom and not _dvh_has_expected_custom_structures(dvh_path, expected_custom):
            logger.info("DVH output is missing expected custom structures; regenerating")
            return False

        qc_path = course_dir / "metadata" / "dvh_qc.json"
        if not qc_path.exists():
            logger.info("DVH QC metadata is missing; regenerating")
            return False
        try:
            qc_data = json.loads(qc_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.info("DVH QC metadata is unreadable (%s); regenerating", exc)
            return False
        if str(qc_data.get("status") or "").strip().lower() != "ok":
            logger.info("DVH QC status is not ok; regenerating")
            return False
        if qc_data.get("course_contract_sha256") != _contract_digest(course_dir):
            logger.info("DVH QC is bound to a different course contract; regenerating")
            return False
        if qc_data.get("metric_version") != DVH_METRIC_VERSION:
            logger.info("DVH metric version is stale or missing; regenerating")
            return False
        current_code = _current_dvh_measurement_code_sha256()
        if current_code is None or qc_data.get("code_sources_sha256") != current_code:
            logger.info(
                "DVH output was produced by different code (recorded %s, current %s); regenerating",
                qc_data.get("code_sources_sha256") or "unrecorded",
                current_code,
            )
            return False
        if int(qc_data.get("row_count") or 0) <= 0:
            logger.info("DVH QC row count is empty; regenerating")
            return False
        if qc_data.get("custom_structures_missing"):
            logger.info("DVH QC reports missing custom structures; regenerating")
            return False
        if (
            not qc_data.get("rx_relative_metrics_available")
            and not qc_data.get("rx_recovery_attempted")
        ):
            logger.info("DVH output predates Rx recovery QC; regenerating")
            return False
        if not qc_data.get("structure_resolution"):
            logger.info("DVH output predates RTSTRUCT provenance QC; regenerating")
            return False

        dvh_mtime = dvh_path.stat().st_mtime

        # Only contracted RT inputs are dependencies. Extra copied candidates
        # do not alter the organize-stage decision.
        contract = load_course_contract(course_dir)
        if custom_structures_config:
            from .custom_structures_rtstruct import _is_rs_custom_stale
            if _is_rs_custom_stale(
                course_dir / "RS_custom.dcm", custom_structures_config,
                contract.authoritative_rtstruct_path, course_dir / "RS_auto.dcm",
            ):
                return False
        deps = [
            Path(custom_structures_config) if custom_structures_config else None,
            contract.metadata_path,
            contract.plan_artifact_path,
            contract.dose_grid_path,
            contract.authoritative_rtstruct_path,
            course_dir / "RS_auto.dcm",
            course_dir / "RS_auto_cropped.dcm",
            course_dir / "RS_custom.dcm",
            course_dir / "metadata" / "rs_auto_origin.json",
            course_dir / "cropping_metadata.json",  # Ensure DVH reruns if cropping config changes
        ]
        if not contract.selected_doses and contract.data.get("dose_grid") is None:
            from .planning_dose_selection import BASIS, SIDECAR, _sha256, load_planning_dose_sidecar
            selection = load_planning_dose_sidecar(course_dir)
            if selection.reason_code == "sidecar_missing":
                from . import composite_course_dose as composite
                chosen = composite.load_composite_sidecar(course_dir)
                if not chosen.accepted:
                    return False
                if (qc_data.get("composite_dose_basis") != composite.BASIS
                        or qc_data.get("composite_dose_sidecar_sha256")
                        != _sha256(course_dir / composite.SIDECAR)):
                    return False
                if "composite_dose_basis" not in parquet_frame.columns:
                    return False
                if (not parquet_frame["composite_dose_basis"].eq(composite.BASIS).all()
                        or parquet_frame["dose_response_eligible"].ne(False).any()):
                    return False
                deps.extend([course_dir / composite.SIDECAR, course_dir / composite.OUTPUT,
                             chosen.plan_artifact, *chosen.dose_paths])
            elif not selection.accepted:
                return False
            else:
                if (qc_data.get("planning_dose_basis") != BASIS
                        or qc_data.get("planning_dose_selection_sha256") != _sha256(course_dir / SIDECAR)):
                    return False
                if not {"dose_basis", "planning_dose_basis"}.issubset(parquet_frame.columns):
                    return False
                if (not parquet_frame["planning_dose_basis"].eq(BASIS).all()
                        or parquet_frame["dose_response_eligible"].ne(False).any()):
                    return False
                deps.extend([course_dir / SIDECAR, selection.dose_path, selection.plan_path])
        structure_meta = qc_data.get("structure_resolution") or {}
        for dep_path in structure_meta.get("selected_rtstruct_paths") or []:
            if dep_path:
                deps.append(Path(dep_path))

        # Check custom model outputs
        for model_name, model_course_dir in list_custom_model_outputs(course_dir):
            deps.append(model_course_dir / "rtstruct.dcm")
        removed_models = _removed_custom_model_sources(parquet_frame, course_dir)
        if removed_models:
            logger.info(
                "DVH output includes custom-model sources that no longer exist (%s); regenerating",
                ", ".join(removed_models),
            )
            return False

        # If any dependency is newer than DVH output, it's stale
        for dep in deps:
            if dep is not None and dep.exists() and dep.stat().st_mtime > dvh_mtime:
                logger.debug("DVH dependency %s is newer than dvh_metrics.xlsx", dep.name)
                return False

        # Check TotalSegmentator NIfTI outputs
        seg_root = course_dir / "Segmentation_TotalSegmentator"
        if seg_root.exists():
            for _name, nii_file in _iter_totalseg_masks(seg_root):
                if nii_file.stat().st_mtime > dvh_mtime:
                    logger.debug("TotalSegmentator NIfTI %s is newer than dvh_metrics.xlsx", nii_file.name)
                    return False

        return True

    except (OSError, ValueError, TypeError) as e:
        logger.debug("Failed to check DVH staleness: %s", e)
        return False


def _create_custom_structures_rtstruct(
    course_dir: Path,
    config_path: Optional[Union[str, Path]] = None,
    rs_manual: Optional[Path] = None,
    rs_auto: Optional[Path] = None,
) -> Optional[Path]:
    """Delegate all DVH-side RS_custom publication to the governed builder."""

    from .custom_structures_rtstruct import _create_custom_structures_rtstruct as create

    return create(course_dir, config_path, rs_manual, rs_auto)


class NiftiSnapshotError(OSError):
    """The private copy of an automatic mask could not be made (temporary storage)."""


def _read_nifti_mask(path, ct_image):
    # SimpleITK opens a filename itself. Hash a private copy as it is written
    # so a replacement at the source path cannot change the bytes it decodes.
    # A mask that cannot be opened is skipped, as before; a copy that cannot
    # be written stops the course rather than silently dropping the mask.
    digest = hashlib.sha256()
    try:
        workspace = TemporaryDirectory(ignore_cleanup_errors=True)
        snapshot = Path(workspace.name) / path.name
    except OSError as exc:
        raise NiftiSnapshotError(f"cannot create a private copy of {path}: {exc}") from exc
    try:
        with path.open("rb") as source:
            try:
                with snapshot.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
                        digest.update(chunk)
            except OSError as exc:
                raise NiftiSnapshotError(f"cannot write a private copy of {path}: {exc}") from exc
        image = _resample_mask_to_ct_if_equivalent(sitk.ReadImage(str(snapshot)), ct_image)
    finally:
        workspace.cleanup()
    if image is None:
        logger.warning(
            "NIfTI DVH: rejected %s because its physical voxel grid does not match the planning CT",
            path,
        )
    return image, digest.hexdigest()


def _inspect_nifti_mask(path, ct_image, pack, spool):
    from .dvh_nifti_masks import PackedMask, mask_box

    try:
        image, digest = _read_nifti_mask(path, ct_image)
        if image is None:
            return None
        view = sitk.GetArrayViewFromImage(image)
        box = mask_box(view)
    except NiftiSnapshotError:
        raise
    except Exception as exc:
        logger.debug("NIfTI DVH: Failed to load %s: %s", path, exc)
        return None
    if box is None:
        return None
    packed = PackedMask.write(box, view[box], spool) if pack else None
    return path, digest, packed


def _compute_nifti_based_dvh(
    course_dir: Path,
    custom_structures_config: Optional[Union[str, Path]],
    rtdose_ds: pydicom.dataset.FileDataset,
    rd_path: Path,
    rx_est: Optional[float],
    existing_roi_names: set,
    technique: str = "UNKNOWN",
    prescription_resolved: bool = False,
    dose_response_eligible: bool = True,
    dose_response_ineligibility_reason: str | None = None,
    derived_mask_output_dir: Path | None = None,
    rotated_grid=None,
    composite_grid=None,
) -> List[Dict]:
    """Compute DVH for TotalSegmentator and custom composite structures directly from NIfTI masks.

    This bypasses RTStructBuilder, which may have geometry mismatches when CT DICOM
    directories contain duplicate slices at the same z-position.  Instead, the dose
    grid is resampled to the (deduplicated) CT geometry, and DVH is computed via
    numpy boolean indexing on the aligned arrays.
    """
    results: List[Dict] = []
    seg_root = course_dir / "Segmentation_TotalSegmentator"
    if not seg_root.exists():
        return results

    contract = load_course_contract(course_dir)
    ct_dir = contract.planning_ct_dir
    if ct_dir is None:
        return results

    from .nonuniform_ct_conversion import planning_ct_equalization

    equalized_nifti, _ = planning_ct_equalization(contract)
    if equalized_nifti:
        try:
            ct_image = sitk.ReadImage(str(equalized_nifti))
        except (OSError, RuntimeError) as exc:
            logger.warning("NIfTI DVH: Failed to load CT: %s", exc)
            return results
        ct_files = [equalized_nifti, contract.course_dir / contract.planning_ct["nifti_provenance"]["sidecar_path"]]
    else:
        # --- Load CT with deduplication ---
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(ct_dir))
        if not series_ids:
            return results
        dicom_files = list(reader.GetGDCMSeriesFileNames(str(ct_dir), series_ids[0]))

        try:
            seen_z: Dict[float, str] = {}
            for fpath in dicom_files:
                ds = pydicom.dcmread(fpath, stop_before_pixels=True)
                z = float(ds.ImagePositionPatient[2])
                if z not in seen_z:
                    seen_z[z] = fpath
            deduped = [seen_z[z] for z in sorted(seen_z.keys())]
            if len(deduped) < len(dicom_files):
                logger.info("NIfTI DVH: CT dedup %d -> %d slices", len(dicom_files), len(deduped))
            dicom_files = deduped
        except Exception:
            pass

        reader.SetFileNames(dicom_files)
        try:
            ct_image = reader.Execute()
        except Exception as exc:
            logger.warning("NIfTI DVH: Failed to load CT: %s", exc)
            return results
        ct_files = dicom_files

    ct_spacing = ct_image.GetSpacing()  # (x, y, z) mm

    from .dvh_rotation import PatientDoseGrid
    try:
        grid = rotated_grid or composite_grid or PatientDoseGrid(rtdose_ds)
        dose_ct_arr, grid_support_ct = grid.sample_image(
            ct_image, half_voxel_edges=rotated_grid is None)
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        logger.warning("NIfTI DVH: failed to sample the RTDOSE geometry in %s: %s", rd_path, exc)
        return results
    max_dose_gy = float(np.max(dose_ct_arr)) if dose_ct_arr.size > 0 else 0.0
    ct_voxel_vol_cm3 = (ct_spacing[0] * ct_spacing[1] * ct_spacing[2]) / 1000.0

    from .dvh_nifti_masks import NiftiCustomStructureProcessor, SPOOL_LIMIT_BYTES
    from tempfile import SpooledTemporaryFile

    with SpooledTemporaryFile(max_size=SPOOL_LIMIT_BYTES) as spool:
        processor = None
        candidates = list(_iter_totalseg_masks(seg_root))
        source_names = set()
        if custom_structures_config:
            try:
                processor = NiftiCustomStructureProcessor(ct_spacing, dose_ct_arr.shape, spool)
                processor.load_config(custom_structures_config)
                source_names = processor.source_candidates(name for name, _ in candidates)
            except Exception as exc:
                logger.warning("NIfTI DVH: Failed to build custom composites: %s", exc)
                processor = None

        # Inventory before resuming so the durable protocol sees exactly the
        # original keys, including later valid replacements for duplicate names.
        automatic_masks = {}
        existing_lower = {n.lower().replace("__partial", "") for n in existing_roi_names}
        for name, path in candidates:
            pack = name in source_names or name.lower() not in existing_lower
            entry = _inspect_nifti_mask(path, ct_image, pack, spool)
            if entry is not None:
                automatic_masks[name] = entry
        logger.info("NIfTI DVH: Loaded %d TotalSegmentator masks", len(automatic_masks))

        custom_masks = {}
        definitions = []
        if processor is not None:
            try:
                from dataclasses import asdict
                available = {
                    name: packed if name in source_names else None
                    for name, (_, _, packed) in automatic_masks.items()
                }
                custom_masks = processor.build_masks(available)
                definitions = [asdict(cfg) for cfg in processor.custom_configs]
            except OSError:
                raise
            except Exception as exc:
                logger.warning("NIfTI DVH: Failed to build custom composites: %s", exc)

        component_sha256 = {path: digest for path, digest, _ in automatic_masks.values()}
        all_masks = automatic_masks | {
            name: (None, None, packed) for name, packed in custom_masks.items()
        }
        masks_to_compute = {n: m for n, m in all_masks.items() if n.lower() not in existing_lower}
        logger.info(
            "NIfTI DVH: Computing DVH for %d structures (skipping %d already in RTSTRUCT)",
            len(masks_to_compute), len(all_masks) - len(masks_to_compute),
        )

        from .dvh_generation import roi_progress, roi_key, roi_resume, commit_roi
        from .durable_progress import DurableProgressError
        progress = roi_progress()
        cached_rows = roi_resume([(name, "NIFTI_Direct") for name in masks_to_compute], progress)

        def measure(name, source_path, source_sha256, packed):
            task = (name, "NIFTI_Direct")
            cached = cached_rows.get(roi_key(task))
            if cached is not None and (source_path is None or (
                cached.get("structure_provenance_path") == str(source_path)
                and cached.get("structure_provenance_sha256") == source_sha256
            )):
                results.append(copy.deepcopy(cached))
                return
            mask_zyx = packed.unpack()
            box = packed.box
            try:
                roi_support = grid_support_ct[box]
                roi_dose = dose_ct_arr[box]
                coverage = mask_grid_coverage(mask_zyx, roi_support, ct_voxel_vol_cm3)
                if composite_grid is not None:
                    coverage["method"] = "composite_all_source_grid_support"
                dose_values = roi_dose[mask_zyx]
                if dose_values.size == 0:
                    return

                metrics = _compute_metrics_from_arrays(
                    dose_values, ct_voxel_vol_cm3, max_dose_gy, rx_est,
                )
                if metrics is None:
                    return
                if rotated_grid is not None:
                    from .dvh_rotation import add_brachy_metrics_from_values
                    metrics = add_brachy_metrics_from_values(
                        dose_values, ct_voxel_vol_cm3, max_dose_gy, metrics)

                target_like = _is_target_structure(name)
                zero_qc = _near_zero_dose_geometry_qc(
                    metrics,
                    target_like=target_like,
                    rtstruct_ds=None,
                    roi_number=None,
                    dose_ds=None,
                )
                covered = None
                if coverage["status"] == "partial_grid":
                    covered_values = roi_dose[mask_zyx & roi_support]
                    covered = _compute_metrics_from_arrays(
                        covered_values, ct_voxel_vol_cm3, max_dose_gy, rx_est,
                    )
                    if rotated_grid is not None and covered is not None:
                        covered = add_brachy_metrics_from_values(
                            covered_values, ct_voxel_vol_cm3, max_dose_gy, covered)
                    del covered_values
                if zero_qc["trigger_metric"] is not None:
                    zero_qc["status"] = {"fully_covered": "zero_dose_in_grid",
                                         "partial_grid": "zero_dose_partly_inside_dose_grid",
                                         "outside_grid": "zero_dose_outside_dose_grid"}.get(coverage["status"], "zero_dose_geometry_unresolved")
                    zero_qc["reason"] = "Independent resampled RTDOSE support was measured for the ROI."
                provenance_type = "NIFTI_MASK"
                if name in custom_masks:
                    full_mask = np.zeros(dose_ct_arr.shape, dtype=bool)
                    full_mask[box] = mask_zyx
                    source_path = publish_derived_mask(
                        derived_mask_output_dir or course_dir / "metadata" / "dvh_derived_masks",
                        name, full_mask, ct_image, component_sha256, custom_structures_config,
                        definitions, processor.structure_outcomes, ct_files,
                        component_sha256=component_sha256,
                    )
                    del full_mask
                    provenance_type = "DERIVED_NIFTI_MASK"
                metrics = annotate_dvh_metrics(
                    metrics,
                    technique=technique,
                    structure_name=name,
                    target_like=target_like,
                    prescription_resolved=prescription_resolved,
                    dose_response_eligible=dose_response_eligible,
                    dose_response_ineligibility_reason=dose_response_ineligibility_reason,
                    quarantine_near_zero=bool(
                        target_like
                        and zero_qc.get("trigger_value_gy") is not None
                        and float(zero_qc["trigger_value_gy"]) <= 0.1
                    ),
                    rtstruct_sop_instance_uid=None,
                    rtstruct_path=None,
                    structure_provenance_type=provenance_type,
                    grid_coverage=coverage,
                    covered_metrics=covered,
                    structure_provenance_path=source_path,
                    zero_dose_status=str(zero_qc["status"]),
                    zero_dose_reason=str(zero_qc["reason"]),
                    zero_dose_trigger_metric=(
                        str(zero_qc["trigger_metric"])
                        if zero_qc["trigger_metric"] is not None
                        else None
                    ),
                    zero_dose_trigger_value_gy=(
                        float(zero_qc["trigger_value_gy"])
                        if zero_qc["trigger_value_gy"] is not None
                        else None
                    ),
                )

                if (source_sha256 is not None
                        and metrics.get("structure_provenance_sha256") != source_sha256):
                    logger.warning("NIfTI DVH: Cannot bind measurements to source bytes for %s", source_path)
                    return

                cropped = any(s.start == 0 or s.stop == length
                              for s, length in zip(box, dose_ct_arr.shape))

                display_name = name
                if cropped and not display_name.endswith("__partial"):
                    display_name = f"{display_name}__partial"

                # Build curve data for JSON export
                curve_points: list = []
                try:
                    bin_width = 0.01
                    n_bins = max(int(np.ceil(max_dose_gy / bin_width)) + 1, 2)
                    bin_edges = np.linspace(0, n_bins * bin_width, n_bins + 1)
                    hist, _ = np.histogram(dose_values, bins=bin_edges)
                    cum_counts = np.cumsum(hist[::-1])[::-1]
                    if cum_counts[0] > 0 and coverage["status"] == "fully_covered":
                        vol_pct = cum_counts.astype(float) / cum_counts[0] * 100.0
                        centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
                        for d, v in zip(centers, vol_pct):
                            curve_points.append({"x": float(d), "y": float(v)})
                except Exception:
                    pass

                metrics.update({
                    "ROI_Number": -1,
                    "ROI_Name": display_name,
                    "ROI_OriginalName": name,
                    "Segmentation_Source": "NIfTI_Direct",
                    "structure_cropped": cropped,
                    "_curve_data": curve_points,
                })
                commit_roi(task, metrics, progress)
                results.append(metrics)
                logger.debug(
                    "NIfTI DVH: %s -> Dmean=%s Gy, Vol=%.1f cm³",
                    name, metrics["DmeanGy"], metrics["Volume (cm³)"],
                )

            except DurableProgressError:
                raise
            except Exception as exc:
                logger.debug("NIfTI DVH: Failed for %s: %s", name, exc)

        for name, (path, digest, packed) in masks_to_compute.items():
            measure(name, path, digest, packed)

    logger.info("NIfTI DVH: Computed DVH for %d structures", len(results))
    return results


def _publish_skipped_course_rs_custom(
    course_dir: Path,
    custom_structures_config: Optional[Union[str, Path]],
    rs_manual: Path,
) -> None:
    """Publish the main-runtime custom artifact even when no dose is available.

    Custom derivation always uses uncropped RS_auto. DVH measurement may use
    RS_auto_cropped, but all consumers validate the same uncropped derivation.
    A configured artifact that cannot be built fails the owning DVH stage.
    """
    if not custom_structures_config:
        return
    rs_custom = output_path(course_dir, "RS_custom.dcm")
    rs_auto = course_dir / "RS_auto.dcm"
    from .custom_structures_rtstruct import (
        _create_custom_structures_rtstruct as _create_governed_rs_custom,
        _is_rs_custom_stale as _governed_rs_custom_is_stale,
    )

    if not staging() and not _governed_rs_custom_is_stale(
        rs_custom, custom_structures_config, rs_manual, rs_auto
    ):
        return
    logger.info("Publishing RS_custom.dcm for course %s", course_dir.name)
    published = _create_governed_rs_custom(
        course_dir, custom_structures_config, rs_manual, rs_auto
    )
    if published is None:
        raise RuntimeError(f"RS_custom could not be built for {course_dir}")


def _nominal_dvh_prescription(contract):
    """Convert the verified nominal source prescription to total-course Gy."""
    confirmed = contract.resolved_prescribed_dose_total_gy
    if confirmed is None:
        return None
    delivery = contract.delivery
    if delivery.get("prescription_source") == "CLINICAL_RECORD":
        return confirmed

    from .prescription import (aggregate_course_prescription_values,
                               contracted_source_prescription)
    classification = contract.data["dose_classification"]
    prescription_uids = set(classification.get("prescription_plan_uids") or [])
    nominal_totals = []
    for plan in contract.selected_plans:
        if prescription_uids and plan["sop_instance_uid"] not in prescription_uids:
            continue
        groups = plan["prescription_groups"]
        if len(groups) != 1:
            nominal_totals.append(None)
            continue
        group = groups[0]
        source = group.get("source_prescribed_dose_gy")
        scope = group.get("prescribed_dose_scope")
        if (group.get("source_prescribed_dose_tag_path") or "").startswith("DoseReferenceSequence["):
            path = contract.resolve_path(plan["path"], "selected_plans.path")
            current = contracted_source_prescription(pydicom.dcmread(path, stop_before_pixels=True))
            if (current is None or current["tag_path"] != group["source_prescribed_dose_tag_path"]):
                nominal_totals.append(None)
                continue
        if source is None or scope not in {"TOTAL", "PER_FRACTION", "INDETERMINATE_SINGLE_FRACTION"}:
            nominal_totals.append(None)
        elif scope == "PER_FRACTION":
            nominal_totals.append(source * group["planned_fractions"])
        else:
            nominal_totals.append(source)
    sum_all = (delivery.get("prescribed_dose_scope") == "COURSE_TOTAL_SUMMED"
               or bool(classification.get("should_sum") and len(contract.selected_doses) > 1))
    return aggregate_course_prescription_values(nominal_totals, sum_all=sum_all)


# Fresh curves measured about 269 RSS bytes/bin/ROI at 83 Gy. Retaining
# prior rows, parsed cache entries and decoded rows measured about 1,029.
# Allow for these durable-resume representations and export.
_DVH_CURVE_BYTES_PER_BIN_ROI = 1152


def estimate_dvh_peak_bytes(
    ct_grid_size: tuple[int, int, int],
    dose_grid_size: tuple[int, int, int],
    dvh_threads: int,
    *,
    max_dose_gy: float = 0.0,
    measured_rois: int = 0,
) -> int:
    """Estimate course RSS from (columns, rows, frames), workers and curve sizes.

    The dose alignment estimate assumes contours lie on CT planes.
    Includes a full-grid custom margin and curves retained across measurement
    phases. Supply the maximum physical dose and a count of candidate ROI rows.
    """
    ct_x, ct_y, ct_z = map(index, ct_grid_size)
    dose_x, dose_y, dose_z = map(index, dose_grid_size)
    threads = index(dvh_threads)
    if min(ct_x, ct_y, ct_z, dose_x, dose_y, dose_z, threads) < 1:
        raise ValueError("DVH grid dimensions and thread count must be positive integers")
    roi_count = index(measured_rois)
    if roi_count < 0 or not isfinite(max_dose_gy) or max_dose_gy < 0:
        raise ValueError("DVH ROI count and maximum dose must be nonnegative and finite")

    ct_voxels = prod((ct_x, ct_y, ct_z))
    dose_voxels = prod((dose_x, dose_y, dose_z))
    fixed_allowance = 1280 * 1024**2
    dose_storage = 48 * dose_voxels
    # SciPy's 3-D feature indices and float distances can coexist at 48
    # bytes/voxel. Add the CT image, sampled float64 dose and mask workspace.
    nifti_phase = 80 * ct_voxels + dose_storage
    # Estimate float64 dose alignment assuming contours lie on CT planes.
    aligned_dose = 8 * ct_z * dose_y * dose_x
    rtstruct_phase = (8 * ct_voxels + dose_storage
                      + threads * (2 * ct_voxels + 80 * dose_voxels + aligned_dose))
    bins = max(ceil(max_dose_gy / 0.01) + 1, 2)
    curves = _DVH_CURVE_BYTES_PER_BIN_ROI * bins * roi_count
    return fixed_allowance + max(nifti_phase, rtstruct_phase) + curves


def _dvh_candidate_roi_count(course_dir, rs_manual, rs_auto, custom_config):
    """Count possible rows before publication, including separate source copies."""
    def count_rtstruct(path):
        if path is None or not path.is_file():
            return 0
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True,
                             specific_tags=["StructureSetROISequence"])
        return len(getattr(ds, "StructureSetROISequence", []) or [])

    manual = count_rtstruct(rs_manual)
    source_auto = course_dir / "RS_auto.dcm"
    automatic = count_rtstruct(rs_auto if rs_auto is not None else source_auto)
    merged = count_rtstruct(output_path(course_dir, "RS_custom.dcm"))
    definitions = len(_expected_custom_structure_names(custom_config))
    model_root = course_dir / "Segmentation_CustomModels"
    model_masks = sum(path.is_file() for path in model_root.glob("*/*.nii.gz"))
    if custom_config:
        # The governed builder uses the uncropped automatic source, and
        # can publish model masks even when there is no model RTSTRUCT.
        uncropped = automatic if rs_auto is None or rs_auto == source_auto else count_rtstruct(source_auto)
        merged = max(merged, manual + uncropped + model_masks + definitions)
    else:
        merged += model_masks
    models = sum(count_rtstruct(path / "rtstruct.dcm")
                 for _, path in list_custom_model_outputs(course_dir))
    seg_root = course_dir / "Segmentation_TotalSegmentator"
    nifti = sum(1 for _ in _iter_totalseg_masks(seg_root)) + definitions if seg_root.exists() else 0
    return manual + automatic + merged + models + nifti


def _log_dvh_memory_estimate(
    course_dir, ct_dir, dose, worker_cap, *, rs_manual=None, rs_auto=None, custom_config=None,
):
    if ct_dir is None:
        logger.info("DVH peak memory estimate unavailable for %s (no planning CT directory)", course_dir.name)
        return
    try:
        columns = rows = ct_frames = 0
        for path in ct_dir.rglob("*"):
            if not path.is_file() or path.suffix == ".age":
                continue
            header = _read_header(path)
            if getattr(header, "Modality", None) == "CT":
                columns = max(columns, int(header.Columns))
                rows = max(rows, int(header.Rows))
                ct_frames += int(getattr(header, "NumberOfFrames", None) or 1)
        if not ct_frames:
            raise ValueError("no CT image header")
        ct_size = (columns, rows, ct_frames)
        dose_frames = getattr(dose, "NumberOfFrames", None)
        if not dose_frames:
            offsets = getattr(dose, "GridFrameOffsetVector", None)
            dose_frames = len(offsets) if hasattr(offsets, "__len__") else 1
        dose_size = (int(dose.Columns), int(dose.Rows), int(dose_frames) or 1)
        roi_count = _dvh_candidate_roi_count(course_dir, rs_manual, rs_auto, custom_config)
        max_dose_gy = (max(0.0, float(np.max(dose.pixel_array)) * float(dose.DoseGridScaling))
                       if roi_count else 0.0)
        estimate = estimate_dvh_peak_bytes(
            ct_size, dose_size, worker_cap, max_dose_gy=max_dose_gy, measured_rois=roi_count,
        )
    except (AttributeError, OSError, OverflowError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("DVH peak memory estimate unavailable for %s (%s)", course_dir.name, exc)
        return

    logger.info(
        "Estimated DVH peak for %s is %d bytes (CT %s, dose %s, ROI threads %d, "
        "up to %d ROI rows at %.6g Gy maximum dose, assumes contours lie on CT planes)",
        course_dir.name, estimate, ct_size, dose_size, worker_cap, roi_count, max_dose_gy,
    )


def _compute_dvh_for_course(
    course_dir: Path,
    custom_structures_config: Optional[Union[str, Path]] = None,
    parallel_workers: Optional[int] = None,
    use_cropped: bool = True,
    estimate_rx_from_ctv1: bool = False,
    rx_dose_gy: Optional[float] = None,
    max_total_dose_gy: float | None = DEFAULT_MAX_TOTAL_DOSE_GY,
) -> Optional[Path]:
    """
    Compute DVH metrics for a treatment course.

    Args:
        course_dir: Path to the treatment course directory.
        custom_structures_config: Path to custom structures YAML config.
        parallel_workers: Max parallel workers for DVH computation.
        use_cropped: Whether to use systematically cropped RTSTRUCT if available.
        estimate_rx_from_ctv1: If True, estimate Rx from CTV1 D95 when no explicit
                              Rx is provided. WARNING: This heuristic is NOT valid
                              for SIB plans or heterogeneity-corrected prescriptions.
                              Default False (opt-in) to avoid silent methodological errors.
        rx_dose_gy: Explicit prescription dose in Gy. Takes precedence over estimation.

    Returns:
        Path to ``dvh_metrics.xlsx`` when dose metrics were computed. Returns
        ``None`` after writing ``metadata/dvh_qc.json`` when the validated
        contract declares that metrics are not computable, or when computation
        fails to produce a valid result. The CLI wrapper distinguishes those
        cases from the validated contract and QC record.
    """
    contract = load_course_contract(course_dir)
    treatment_technique = str(
        contract.treatment_technique.get("classification") or "UNKNOWN"
    ).strip().upper()
    contract_dose_response_eligible = _contract_dose_response_eligible(contract)
    contract_dose_completeness_reason = str(
        contract.delivery.get("dose_response_ineligibility_reason") or ""
    ).strip()

    out_xlsx = output_path(course_dir, "dvh_metrics.xlsx")
    # Resolve and enforce the contract before cache reuse. A newly failing
    # dose-QC verdict must invalidate an older workbook.
    course_dirs = build_course_dirs(course_dir)
    rs_manual = (
        contract.authoritative_rtstruct_path
        or course_dir / "metadata" / ".contract-rtstruct-absent"
    )
    dose_resolution = _resolve_dvh_dose(
        course_dir,
        course_dirs,
        rs_manual,
        max_total_dose_gy=max_total_dose_gy,
    )
    if not dose_resolution.ok or dose_resolution.dose_qc_pass is False:
        if dose_resolution.dose_qc_pass is False:
            dose_resolution.skip_reason = (
                "Course failed organize dose QC: "
                + "; ".join(dose_resolution.dose_qc_reasons or ["unspecified dose-QC failure"])
            )
        logger.warning(
            "Skipping DVH for %s: %s",
            course_dir,
            dose_resolution.skip_reason or dose_resolution.reason,
        )
        _invalidate_dvh_outputs(course_dir)
        if not contract.selected_doses and contract.data.get("dose_grid") is None:
            output_path(course_dir, "dvh_curves.json").unlink(missing_ok=True)
        _write_dvh_skip_qc(course_dir, dose_resolution)
        _publish_skipped_course_rs_custom(
            course_dir, custom_structures_config, rs_manual
        )
        return None

    dose_plan_scope = classify_dvh_dose_plan_scope(
        contract, dose_resolution.source_plan_sop_instance_uids
    )
    isocenter_geometry = course_treatment_isocenter_geometry(contract)
    dose_response_eligible = bool(
        contract_dose_response_eligible and dose_plan_scope.complete
        and not dose_resolution.planning_dose_basis
        and not dose_resolution.composite_dose_basis
    )
    rx_est = _nominal_dvh_prescription(contract)
    prescription_resolved = bool(dose_response_eligible and rx_est is not None)

    # Check if DVH is already up-to-date (skip recomputation on re-runs).
    if not staging() and _is_dvh_up_to_date(
        course_dir, out_xlsx, custom_structures_config,
        settings=effective_settings(use_cropped, estimate_rx_from_ctv1, rx_dose_gy, max_total_dose_gy),
    ):
        logger.info("DVH up-to-date for %s; reusing existing results", course_dir.name)
        return out_xlsx

    # A rejected cached measurement must not remain visible after a failed rebuild.
    _invalidate_dvh_outputs(course_dir)
    planning_ct_dir = contract.planning_ct_dir
    rs_auto = course_dir / "RS_auto.dcm"

    # Check for systematically cropped RTSTRUCT
    rs_auto_cropped = course_dir / "RS_auto_cropped.dcm"
    cropping_metadata_path = course_dir / "cropping_metadata.json"

    if use_cropped and rs_auto_cropped.exists() and cropping_metadata_path.exists():
        try:
            with open(cropping_metadata_path) as f:
                crop_meta = json.load(f)
            logger.info(
                f"Using systematically cropped RTSTRUCT for DVH "
                f"(region: {crop_meta.get('region', 'unknown')}, "
                f"superior: {crop_meta.get('superior_z_mm', 0):.1f}mm, "
                f"inferior: {crop_meta.get('inferior_z_mm', 0):.1f}mm)"
            )
            # Replace RS_auto with cropped version
            rs_auto = rs_auto_cropped
        except Exception as e:
            logger.warning(f"Failed to load cropping metadata from {cropping_metadata_path}: {e}")

    rd = dose_resolution.rd_path
    rp = dose_resolution.rp_path
    if rd is None or rp is None or not rd.exists() or not rp.exists():
        reason = "Resolved RP/RD path is missing on disk"
        logger.warning("Skipping DVH for %s: %s", course_dir, reason)
        _invalidate_dvh_outputs(course_dir)
        _write_dvh_skip_qc(course_dir, _skip_dose_resolution(reason, "resolved_path_missing"))
        _publish_skipped_course_rs_custom(
            course_dir, custom_structures_config, rs_manual
        )
        return None
    try:
        rtdose = pydicom.dcmread(str(rd))
        rtplan = pydicom.dcmread(str(rp))
    except Exception:
        # Retry with force=True for DICOM files missing preamble/meta header
        try:
            rtdose = pydicom.dcmread(str(rd), force=True)
            rtplan = pydicom.dcmread(str(rp), force=True)
            logger.info("Read RP/RD with force=True (missing DICOM preamble) in %s", course_dir)
        except Exception as e:
            logger.error("Failed to read RP/RD even with force=True: %s", e)
            return None

    require_physical_gy_dose(rtdose)
    worker_cap = max(1, parallel_workers or ((os.cpu_count() or 2) - 1))
    _log_dvh_memory_estimate(
        course_dir, planning_ct_dir, rtdose, worker_cap, rs_manual=rs_manual, rs_auto=rs_auto,
        custom_config=custom_structures_config,
    )

    from .dvh_rotation import (prepare_rotated_dose, DoseOrientationError,
                               DoseGridCoordinates, PatientDoseGrid,
                               add_brachy_metrics, MAX_ROTATION_DEGREES)
    dose_frame = str(getattr(rtdose, "FrameOfReferenceUID", "") or "").strip()
    composite_grid = None
    source_grids = ()
    if str(rtdose.SOPInstanceUID) not in dose_resolution.source_dose_sop_instance_uids:
        source_grids = tuple(DoseGridCoordinates(pydicom.dcmread(path, stop_before_pixels=True))
                             for path in dose_resolution.selected_dose_paths or [])
        if not source_grids:
            raise CourseContractError("COMPOSITE_DOSE_SUPPORT_UNAVAILABLE")
    rotated_grid = None
    rotation_error = None
    rotation_metadata = None
    try:
        rotated_grid = prepare_rotated_dose(rtdose, source_grids=source_grids)
        if rotated_grid is not None:
            rotation_metadata = rotated_grid.provenance
            composite_grid = rotated_grid if source_grids else None
        elif source_grids:
            composite_grid = PatientDoseGrid(rtdose, source_grids=source_grids)
    except DoseOrientationError as exc:
        rotation_error = str(exc)
        try:
            orientation_evidence = [float(v) if np.isfinite(float(v)) else None for v in
                                    getattr(rtdose, "ImageOrientationPatient", [])]
        except (TypeError, ValueError):
            orientation_evidence = None
        rotation_metadata = {"status": "refused", "reason": rotation_error,
                             "original_orientation": orientation_evidence,
                             "rotation_angle_degrees": exc.rotation_angle_degrees,
                             "rotation_tolerance_degrees": MAX_ROTATION_DEGREES}

    if rotation_metadata is not None:
        # A refused/empty rotated rebuild must not leave curves from an older run.
        output_path(course_dir, "dvh_curves.json").unlink(missing_ok=True)

    results: List[Dict] = []

    try:
        from rt_utils import RTStructBuilder
    except Exception:
        RTStructBuilder = None  # type: ignore

    builder_cache = {}
    crop_series = None

    def _get_builder(rs_path: Path):
        nonlocal crop_series
        if RTStructBuilder is None or planning_ct_dir is None:
            return None
        if rs_path in builder_cache:
            return builder_cache[rs_path]
        try:
            from .dvh_rtstruct_crop import (
                create_crop_builder, load_crop_series, supports_geometry_only_builder,
            )

            if supports_geometry_only_builder():
                if crop_series is None:
                    crop_series = load_crop_series(planning_ct_dir)
                builder = create_crop_builder(crop_series, rs_path)
            else:
                builder = RTStructBuilder.create_from(
                    dicom_series_path=str(planning_ct_dir), rt_struct_path=str(rs_path))
        except Exception as exc:
            logger.debug("RTSTRUCT crop geometry could not be prepared for %s: %s", rs_path, exc)
            builder = None
        builder_cache[rs_path] = builder
        return builder

    from .dvh_generation import roi_progress, roi_key, roi_resume, commit_roi
    progress = roi_progress()
    reused_rois = {}

    def _calc_roi(task: tuple) -> Optional[Dict]:
        key = roi_key(task)
        if key in reused_rois:
            return copy.deepcopy(reused_rois[key])
        row = _calculate_roi(task)
        commit_roi(task, row, progress)
        return row

    def _calculate_roi(task: tuple) -> Optional[Dict]:
        (
            roi_number,
            roi_name,
            roi_interpreted_type,
            source_label,
            rx_value,
            rtstruct_ds,
            geometry_rtstruct_ds,
            builder_obj,
            rtstruct_sop_uid,
            rtstruct_path,
            automatic_source,
            roi_frame,
            geometry_sha256,
        ) = task
        coverage = None
        if not roi_frame or not dose_frame:
            coverage = {"status": "roi_frame_of_reference_unresolved",
                        "reason_code": "ROI_FRAME_OF_REFERENCE_UNRESOLVED",
                        "reason": "An explicit ROI and RTDOSE frame is required."}
        elif roi_frame != dose_frame:
            coverage = {"status": "roi_frame_of_reference_mismatch",
                        "reason_code": "ROI_FRAME_OF_REFERENCE_MISMATCH",
                        "reason": "The declared ROI frame differs from the RTDOSE frame."}
        if coverage is None:
            coverage = roi_nonvolume_coverage(geometry_rtstruct_ds, roi_number,
                                              automatic_source=automatic_source)
        if coverage is None:
            coverage = (rotated_grid.coverage(geometry_rtstruct_ds, int(roi_number))
                    if rotated_grid is not None else
                    rtstruct_grid_coverage(geometry_rtstruct_ds, int(roi_number), rtdose))
        alignment = None
        identity = {"ROI_Number": roi_number, "ROI_Name": roi_name,
                    "ROI_OriginalName": roi_name, "Segmentation_Source": source_label,
                    "roi_geometry_sha256": geometry_sha256}

        def unavailable(status, reason=None, error=None):
            disposition = dict(coverage)
            if coverage["status"] == "fully_covered" or (
                    error is None and coverage["status"] != "partial_grid"):
                disposition["status"] = status
            if reason is not None:
                disposition.update(reason=reason, reason_code=status.upper())
            metrics = annotate_dvh_metrics(
                {**dict.fromkeys(RELATIVE_DVH_METRIC_COLUMNS), "Volume (cm³)": None,
                 "DmeanGy": None, "DmaxGy": None, "DminGy": None,
                 "D98Gy": None, "D95Gy": None, "D50Gy": None, "D2Gy": None,
                 "D0.03ccGy": None, "D0.1ccGy": None, "D1ccGy": None,
                 "D90Gy": None, "D2ccGy": None, "D2cc_status": status},
                technique=treatment_technique, structure_name=roi_name,
                structure_interpreted_type=roi_interpreted_type,
                target_like=_is_target_structure(roi_name, roi_interpreted_type),
                prescription_resolved=prescription_resolved,
                dose_response_eligible=dose_response_eligible,
                dose_response_ineligibility_reason=contract_dose_completeness_reason,
                rtstruct_sop_instance_uid=rtstruct_sop_uid, rtstruct_path=rtstruct_path,
                grid_coverage=disposition,
            )
            metrics.update(identity, row_status="not_computed", dvh_nonmeasurement_class=status,
                           _curve_data=[])
            if error is not None:
                metrics["dvh_computation_error"] = error
            if alignment is not None:
                metrics["dose_plane_alignment"] = alignment
            return metrics

        if coverage["status"] in {"declared_empty", "non_volumetric", "degenerate_contours",
                                  "nonmeasurable_auto_sliver", "roi_frame_of_reference_mismatch",
                                  "roi_frame_of_reference_unresolved"}:
            return unavailable(coverage["status"])
        contours, unresolved = _dose_grid_contour_coordinates(geometry_rtstruct_ds, roi_number)
        try:
            if rotation_error:
                raise DoseOrientationError(rotation_error)
            roi_dose = rtdose
            if rotated_grid is None:
                positions = [float(p[:, 2].mean()) for p in contours]
                if not unresolved and positions and max(positions) - min(positions) <= .001:
                    return unavailable("insufficient_contour_planes_for_volume",
                                       "Fewer than two contour planes bound a volume.")
                roi_dose, alignment = dose_on_contour_planes(rtstruct_ds, rtdose, roi_number)
            abs_dvh = (rotated_grid.get_dvh(rtstruct_ds, roi_number)
                       if rotated_grid is not None else
                       _axial_roi_dvh(rtstruct_ds, roi_dose, roi_number, composite_grid=composite_grid))
            if composite_grid is not None and contours and not unresolved:
                complete = (abs_dvh.notes["all_in_plane_samples_supported"]
                            and all(composite_grid.support_at(p)[1].all() for p in contours))
                if coverage["status"] == "fully_covered" and not complete:
                    coverage = {**coverage, "status": "partial_grid" if abs_dvh.volume else "outside_grid",
                                "fraction": None if abs_dvh.volume else 0.,
                                "method": "composite_all_source_grid_support",
                                "reason": "Complete composite dose requires support from every source grid."}
            if abs_dvh.volume == 0 and coverage["status"] in {"fully_covered", "partial_grid"}:
                if coverage["status"] == "partial_grid":
                    volume = coverage.get("roi_volume_cm3")
                    if volume is None and not unresolved:
                        volume = contour_geometry_volume(contours)
                    coverage = {**coverage, "roi_volume_cm3": volume, "covered_volume_cm3": 0.}
                return unavailable("no_dose_grid_point_sampled",
                                   "No supported dose-grid point was sampled inside the ROI contours.")
            summary = (None if isinstance(getattr(abs_dvh, "notes", None), dict) or rotated_grid is not None else
                       lambda: _rtstruct_dose_summary(rtstruct_ds, roi_dose, roi_number))
            metrics = _compute_metrics(abs_dvh, rx_value, summary)
        except MemoryError:
            raise
        except DoseOrientationError as exc:
            if str(exc) == "rotated_dose_insufficient_contour_planes_for_volume":
                return unavailable("insufficient_contour_planes_for_volume",
                                   "Fewer than two contour planes bound a volume.")
            logger.error("DVH failed for ROI %s: %s", roi_name, exc)
            return unavailable("dvh_computation_failed", error=str(exc))
        except Exception as exc:
            logger.error("DVH failed for ROI %s: %s", roi_name, exc)
            return unavailable("dvh_computation_failed", error=str(exc))
        if abs_dvh.volume < 1.0:
            logger.warning(
                "Structure '%s' has very small volume (%.3f cc); "
                "DVH interpolation may be unreliable for dose-volume metrics.",
                roi_name, abs_dvh.volume,
            )
        if rotated_grid is not None:
            metrics = add_brachy_metrics(abs_dvh, metrics)
        if metrics is None:
            metrics = {"DmeanGy": None, "DmaxGy": None, "DminGy": None,
                       "D0.03ccGy": None, "D0.03cc_status": "not_computable",
                       "D2ccGy": None, "D2cc_status": "not_computable",
                       "Volume (cm³)": coverage.get("roi_volume_cm3")}
        covered = None
        if coverage["status"] == "partial_grid":
            if rotated_grid is not None or composite_grid is not None:
                covered, covered_dvh = metrics, abs_dvh
            else:
                covered_dvh = _axial_roi_dvh(rtstruct_ds, roi_dose, roi_number, calculate_full_volume=False)
                covered_summary = (None if isinstance(getattr(covered_dvh, "notes", None), dict) else
                                   lambda: _rtstruct_dose_summary(rtstruct_ds, roi_dose, roi_number))
                covered = _compute_metrics(covered_dvh, rx_value, covered_summary)
            volume = coverage.get("roi_volume_cm3")
            if volume is None and not unresolved:
                volume = contour_geometry_volume(contours)
            coverage = {**coverage, "roi_volume_cm3": volume,
                        "covered_volume_cm3": float(covered_dvh.volume)}
        target_like = _is_target_structure(roi_name, roi_interpreted_type)
        zero_qc = _near_zero_dose_geometry_qc(
            metrics,
            target_like=target_like,
            rtstruct_ds=geometry_rtstruct_ds,
            roi_number=int(roi_number),
            dose_ds=rtdose,
        )
        metrics = annotate_dvh_metrics(
            metrics,
            technique=treatment_technique,
            structure_name=roi_name,
            structure_interpreted_type=roi_interpreted_type,
            target_like=target_like,
            prescription_resolved=prescription_resolved,
            dose_response_eligible=dose_response_eligible,
            dose_response_ineligibility_reason=contract_dose_completeness_reason,
            quarantine_near_zero=bool(
                target_like
                and zero_qc.get("trigger_value_gy") is not None
                and float(zero_qc["trigger_value_gy"]) <= 0.1
            ),
            rtstruct_sop_instance_uid=rtstruct_sop_uid,
            rtstruct_path=rtstruct_path,
            grid_coverage=coverage,
            covered_metrics=covered,
            zero_dose_status=str(zero_qc["status"]),
            zero_dose_reason=str(zero_qc["reason"]),
            zero_dose_trigger_metric=zero_qc["trigger_metric"],
            zero_dose_trigger_value_gy=zero_qc["trigger_value_gy"],
        )
        cropped = False
        if builder_obj is not None:
            try:
                from .dvh_rtstruct_crop import roi_is_cropped
                cropped = roi_is_cropped(builder_obj, roi_name, roi_number)
            except Exception:
                cropped = False
        display_name = roi_name
        if cropped and not display_name.endswith("__partial"):
            display_name = f"{display_name}__partial"
            
        # Extract curve points for plotting
        curve_points = []
        try:
            # Resample if too many points to keep JSON size manageable
            # dicompyler-core uses 1 cGy bin width by default, which is fine
            # but we can skip zero-volume tails
            if (
                abs_dvh.counts[0] > 0
                and coverage["status"] == "fully_covered"
            ):
                # Normalize to percent volume
                vol_pct = (abs_dvh.counts / abs_dvh.counts[0]) * 100.0
                # Create points list
                for d, v in zip(abs_dvh.bincenters, vol_pct):
                    curve_points.append({"x": float(d), "y": float(v)})
        except Exception as exc:
            logger.debug("Failed to extract curve points for ROI %s: %s", roi_name, exc)

        metrics.update(
            {
                **identity,
                "ROI_Name": display_name,
                "structure_cropped": cropped,
                "rtstruct_sop_instance_uid": rtstruct_sop_uid,
                "rtstruct_path": str(logical_path(rtstruct_path)),
                "_curve_data": curve_points, # Internal key for JSON export
            }
        )
        if alignment is not None:
            metrics["dose_plane_alignment"] = alignment
        return metrics

    def process_struct(rs_source: DVHRTStructSource, rx_dose: Optional[float]) -> None:
        rs_path = rs_source.path
        from .rtstruct_identity import require_rtstruct_identity
        require_rtstruct_identity(rs_path, rs_source.sop_instance_uid)
        try:
            rtstruct = pydicom.dcmread(str(rs_path))
        except Exception as e:
            logger.warning("Cannot read RTSTRUCT %s: %s", rs_path, e)
            return

        # Both DVH and coverage use the original contour planes. Dose alignment
        # creates a private working dose for each axial ROI inside _calc_roi.
        geometry_rtstruct = rtstruct

        automatic_source = _automatic_rtstruct_source(course_dir, rs_source.source_label, rs_path)

        builder = _get_builder(rs_path)
        roi_interpreted_types = _roi_interpreted_type_map(geometry_rtstruct)
        rois = list(getattr(rtstruct, "StructureSetROISequence", []) or [])
        if not rois:
            return
        geometry_records = {}
        for item in getattr(rtstruct, "ROIContourSequence", []) or []:
            try:
                number = int(item.ReferencedROINumber)
            except (AttributeError, TypeError, ValueError):
                continue
            geometry_records.setdefault(number, []).append(item.to_json())
        tasks = []
        for roi in rois:
            roi_name = str(getattr(roi, "ROIName", ""))
            try:
                roi_number = int(roi.ROINumber)
            except Exception:
                continue
            if roi_number < 0:
                continue
            roi_frame = str(getattr(roi, "ReferencedFrameOfReferenceUID", "") or "").strip()
            records = geometry_records.get(roi_number)
            geometry_sha256 = (hashlib.sha256(json.dumps([roi_frame, records]).encode()).hexdigest()
                               if records else None)
            tasks.append((
                roi_number,
                roi_name,
                roi_interpreted_types.get(roi_number, ""),
                rs_source.source_label,
                rx_dose,
                rtstruct,
                geometry_rtstruct,
                builder,
                rs_source.sop_instance_uid,
                logical_path(rs_path),
                automatic_source,
                roi_frame,
                geometry_sha256,
            ))

        if not tasks:
            return

        reused_rois.clear()
        reused_rois.update(roi_resume(tasks, progress))
        task_results = run_tasks_with_adaptive_workers(
            f"DVH ({rs_source.source_label})",
            tasks,
            _calc_roi,
            max_workers=worker_cap,
            logger=logger,
            use_processes=False,  # Use threads: DVH is numpy-bound (releases GIL), avoids pickling large DICOM datasets
        )
        for item in task_results:
            if item:
                results.append(item)

    rx_source = "course_contract_resolved_total" if rx_est is not None else "none"
    rx_recovery_attempted = True
    if rx_dose_gy is not None and rx_dose_gy > 0:
        if rx_est is None or abs(float(rx_dose_gy) - float(rx_est)) > 1e-6:
            raise CourseContractError(
                "explicit DVH prescription disagrees with the authoritative course contract: "
                f"explicit={float(rx_dose_gy):.6g} Gy, contract={rx_est!r}"
            )
    if estimate_rx_from_ctv1:
        logger.warning(
            "Ignoring estimate_rx_from_ctv1 for %s because prescription must come from the course contract",
            course_dir.name,
        )
    if rx_est is None:
        logger.info(
            "Course contract has no prescribed dose for %s; relative DVH metrics will be missing",
            course_dir.name,
        )

    # Use RS_custom.dcm if it exists and is up-to-date
    rs_custom = output_path(course_dir, "RS_custom.dcm")

    # Derivation uses uncropped RS_auto; measurement below may use cropped ROIs.
    _publish_skipped_course_rs_custom(course_dir, custom_structures_config, rs_manual)

    structure_resolution = _resolve_dvh_structures(
        course_dir=course_dir,
        course_dirs=course_dirs,
        rtplan_path=rp,
        rtdose=rtdose,
        rs_manual=rs_manual,
        rs_auto=rs_auto,
        rs_custom=rs_custom if rs_custom and rs_custom.exists() else None,
    )
    if not structure_resolution.ok:
        logger.warning(
            "Skipping DVH for %s: %s",
            course_dir,
            structure_resolution.skip_reason or structure_resolution.reason,
        )
        _write_dvh_skip_qc(
            course_dir,
            dose_resolution,
            reason=structure_resolution.skip_reason or structure_resolution.reason,
            structure_resolution=structure_resolution,
        )
        return None

    for rs_source in structure_resolution.sources:
        process_struct(rs_source, rx_est)

    # Always include per-model custom segmentation outputs if present
    for model_name, model_course_dir in list_custom_model_outputs(course_dir):
        rs_model = model_course_dir / "rtstruct.dcm"
        if not rs_model.exists():
            continue
        if not structure_resolution.allow_nifti_direct:
            logger.warning(
                "Skipping custom model RTSTRUCT %s: structure geometry is not compatible with selected RTDOSE",
                rs_model,
            )
            continue
        source_label = f"CustomModel:{model_name}"
        process_struct(DVHRTStructSource(rs_model, source_label, _sop_uid(rs_model) or None), rx_est)

    # --- Direct NIfTI-based DVH for TotalSegmentator + custom structures ---
    # Bypasses RTStructBuilder to avoid geometry mismatches from duplicate CT slices
    existing_roi_names = {r.get("ROI_OriginalName", r.get("ROI_Name", "")) for r in results}
    if structure_resolution.allow_nifti_direct and rotation_error is None:
        nifti_results = _compute_nifti_based_dvh(
            course_dir=course_dir,
            custom_structures_config=custom_structures_config,
            rtdose_ds=rtdose,
            rd_path=rd,
            rotated_grid=rotated_grid,
            composite_grid=composite_grid,
            rx_est=rx_est,
            existing_roi_names=existing_roi_names,
            technique=treatment_technique,
            prescription_resolved=prescription_resolved,
            dose_response_eligible=dose_response_eligible,
            dose_response_ineligibility_reason=contract_dose_completeness_reason,
        )
        results.extend(nifti_results)
    else:
        logger.warning(
            "Skipping NIfTI-based DVH for %s because selected RTDOSE is not in course CT geometry",
            course_dir,
        )

    if not results:
        logger.info("No DVH results for %s", course_dir)
        return None

    # Extract curve data before creating DataFrame
    curve_data_export = []
    clean_results = []
    curve_points_by_row: list[list] = []
    for res in results:
        # Deep copy to avoid modifying original if needed (though we consume it here)
        r_copy = res.copy()
        points = r_copy.pop("_curve_data", [])
        r_copy["rx_source"] = rx_source
        r_copy["dose_resolution"] = dose_resolution.classification
        r_copy["dose_resolution_reason"] = dose_resolution.reason
        r_copy["dose_sop_instance_uid"] = dose_resolution.output_dose_sop_instance_uid
        r_copy["dose_summation_type"] = dose_resolution.output_dose_summation_type
        r_copy["source_dose_sop_instance_uids"] = ";".join(dose_resolution.source_dose_sop_instance_uids)
        r_copy["source_dose_summation_types"] = ";".join(dose_resolution.source_dose_summation_types)
        r_copy["source_plan_sop_instance_uids"] = ";".join(dose_resolution.source_plan_sop_instance_uids)
        r_copy["rtstruct_resolution"] = structure_resolution.classification
        r_copy["rtstruct_resolution_reason"] = structure_resolution.reason
        r_copy["plan_referenced_rtstruct_sop_instance_uids"] = ";".join(
            structure_resolution.plan_referenced_rtstruct_sop_instance_uids
        )
        clean_results.append(r_copy)
        curve_points_by_row.append(points)

    target_coverage = summarize_target_near_zero_rows(clean_results)
    near_zero_count = target_coverage.get("near_zero_target_row_count")
    course_near_zero_quarantine = bool(
        isinstance(near_zero_count, (int, float)) and near_zero_count > 0
    )
    contracted_rtstruct_uid = next(
        (
            source.sop_instance_uid
            for source in structure_resolution.sources
            if source.source_label == "Manual"
        ),
        None,
    )
    try:
        plan_target_reconciliation = reconcile_near_zero_plan_targets(
            clean_results,
            read_plan_dose_references(dose_resolution.selected_plan_paths or [rp]),
            contracted_rtstruct_uid,
            # Same conditions as the rows' Prescribed_Dose_Status / Delivered_Dose_Status
            # "resolved", which are attached after this call.
            course_prescription_gy=(
                rx_est if dose_plan_scope.complete else None
            ),
            course_delivery_resolved=bool(
                dose_plan_scope.complete and dose_resolution.delivered_dose_gy is not None
            ),
        )
    except Exception as exc:
        # Binding evidence that cannot be evaluated leaves the course rule unchanged.
        logger.warning("Plan-target reconciliation failed for %s: %s", course_dir, exc)
        plan_target_reconciliation = {
            "decision": (
                "course_quarantined_pending_plan_target_reconciliation"
                if course_near_zero_quarantine
                else "not_required_no_near_zero_targets"
            ),
            "course_quarantine": course_near_zero_quarantine,
            "quarantine_rules": (
                ["plan_target_reconciliation_failed"] if course_near_zero_quarantine else []
            ),
            "error": str(exc),
        }
    if (
        course_near_zero_quarantine
        and plan_target_reconciliation.get("decision")
        == "unbound_near_zero_targets_excluded"
    ):
        course_near_zero_quarantine = False
        apply_unbound_target_exclusion(clean_results, plan_target_reconciliation)
    if course_near_zero_quarantine:
        dose_response_eligible = False
        quarantine_reason = (
            "At least one target-like ROI has D95Gy <= 0.1 Gy. The course is "
            "quarantined pending plan-target reconciliation; this is not an automatic "
            "clinical exclusion or dose reassignment."
        )
        apply_course_dose_quarantine(clean_results, quarantine_reason)

    for row, points in zip(clean_results, curve_points_by_row):
        if points:
            curve_data_export.append({
                "roi_name": row.get("ROI_Name", "Unknown"),
                "source": row.get("Segmentation_Source", "Unknown"),
                "volume_cm3": row.get("Volume (cm³)", 0),
                "dose_metric_status": row.get("dose_metric_status"),
                "zero_dose_status": row.get("zero_dose_status"),
                "dose_grid_coverage_status": row.get("dose_grid_coverage_status"),
                "dose_plane_alignment": row.get("dose_plane_alignment"),
                "measurement_scope": "whole_roi",
                "data": points,
            })

    # Save curve data to JSON
    if curve_data_export:
        try:
            json_path = output_path(course_dir, "dvh_curves.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"points": curve_data_export}, f, ensure_ascii=False)
        except Exception as e:
            logger.warning("Failed to save DVH curves JSON: %s", e)

    for row in clean_results:
        mean = row.get("DmeanGy")
        row.setdefault("row_status", "computed" if mean is not None and np.isfinite(mean) else "not_computed")
        if rotation_metadata is not None:
            row.setdefault("D90Gy", None)
            row.setdefault("D2ccGy", None)
            row.setdefault("D2cc_status", "not_computable")
            row["dose_grid_resampling_status"] = (
                "refused" if rotation_error else rotation_metadata["method"])
            row["dose_grid_rotation_angle_degrees"] = rotation_metadata.get("rotation_angle_degrees")
            row["dose_grid_sampling_lattice"] = (
                "ct_voxel_centres" if row.get("Segmentation_Source") == "NIfTI_Direct"
                else "native_contour_plane_in_patient_coordinates")
        row["Dose_Grid_Semantics"] = dose_resolution.dose_grid_semantics
        row["Dose_Plan_Scope_Status"] = dose_plan_scope.status
        row["Dose_Plan_Scope_Reason"] = dose_plan_scope.reason
        row["Course_Treatment_Plan_Count"] = dose_plan_scope.course_treatment_plan_count
        row["Dose_Grid_Plan_Count"] = dose_plan_scope.dose_grid_plan_count
        row["Unrepresented_Treatment_Plan_Count"] = len(
            dose_plan_scope.unrepresented_treatment_plan_uids
        )
        row["Unrepresented_Treatment_Plan_UIDs"] = ";".join(
            dose_plan_scope.unrepresented_treatment_plan_uids
        )
        row["Course_Treatment_Isocenter_Status"] = isocenter_geometry.status
        row["Course_Treatment_Isocenter_Reason"] = isocenter_geometry.reason
        row["Course_Treatment_Isocenter_Count"] = isocenter_geometry.isocenter_count
        row["Course_Treatment_Isocenter_Max_Separation_mm"] = (
            isocenter_geometry.max_separation_mm
        )
        row["Course_Treatment_Isocenter_Readable_Plan_Count"] = (
            isocenter_geometry.readable_plan_count
        )
        row["Course_Target_Dose_Coverage_Status"] = target_coverage["status"]
        row["Course_Target_Near_Zero_Row_Count"] = target_coverage[
            "near_zero_target_row_count"
        ]
        row["Course_Target_Outside_Dose_Grid_Count"] = target_coverage[
            "outside_dose_grid_count"
        ]
        row["Course_Target_Partly_Inside_Dose_Grid_Count"] = target_coverage[
            "partly_inside_dose_grid_count"
        ]
        row["Course_Target_In_Grid_Near_Zero_Count"] = target_coverage[
            "inside_dose_grid_count"
        ]
        row["Course_Target_Geometry_Unresolved_Count"] = target_coverage[
            "geometry_unresolved_count"
        ]
        nominal_source = dose_resolution.prescribed_dose_gy
        row["Prescribed_Dose_Gy"] = rx_est if rx_est is not None else nominal_source
        if rx_est is not None and nominal_source != rx_est:
            row["Source_Prescribed_Dose_Gy"] = nominal_source
        row["Prescription_Normalization_Gy"] = (
            rx_est if row.get("relative_metric_status") == "computed" else None
        )
        row["Prescribed_Dose_Status"] = (
            "resolved" if dose_plan_scope.complete and rx_est is not None
            else "resolved_selected_plan_scope_only" if rx_est is not None
            else "unresolved"
        )
        row["Prescribed_Dose_Reason"] = (
            "Prescription total is available for the complete course plan set."
            if dose_plan_scope.complete and rx_est is not None
            else (
                "The prescription is resolved for the selected dose plan scope, but the "
                "dose grid does not represent the complete course treatment plan set."
            )
            if rx_est is not None else "Prescription is present but its course total is unresolved."
            if nominal_source is not None else "Prescription is absent from the authoritative course contract."
        )
        row["Delivered_Dose_Gy"] = dose_resolution.delivered_dose_gy
        row["Delivered_Dose_Provenance"] = dose_resolution.delivered_dose_provenance
        row["Physical_Delivered_Dose_Grid_Available"] = False
        row["Delivered_Dose_Status"] = (
            "resolved"
            if dose_plan_scope.complete and dose_resolution.delivered_dose_gy is not None
            else "resolved_selected_plan_scope_only"
            if dose_resolution.delivered_dose_gy is not None
            else "unresolved"
        )
        row["Delivered_Dose_Reason"] = (
            "A nominal delivered total was derived from RTRECORD fraction counts and "
            "planned RTPLAN dose references for the complete plan set. The physical "
            "dose grid is RTDOSE-based planned dose, not measured delivered dose."
            if dose_plan_scope.complete and dose_resolution.delivered_dose_gy is not None
            else (
                "A nominal delivered total was derived from RTRECORD fraction counts "
                "and planned RTPLAN dose references for the selected plan scope only. "
                "The physical dose grid is RTDOSE-based planned dose, and the course "
                "plan set is incomplete."
            )
            if dose_resolution.delivered_dose_gy is not None
            else (
                "Delivered dose is not available in the authoritative course contract. "
                "This row remains valid for planned-dose DVH analysis only."
            )
        )
        row["Delivery_Status"] = dose_resolution.delivery_status
        row["Dose_Response_Field"] = dose_resolution.dose_response_dose_field
        row["Dose_Response_Eligible"] = dose_response_eligible
        row["Prescription_Source"] = dose_resolution.prescription_source
        row["Clinical_Prescription_Outcome"] = dose_resolution.clinical_prescription_outcome
        row["dose_metric_usable_for_dose_response"] = bool(
            row.get("dose_metric_usable_for_dose_response")
            and dose_response_eligible
        )
        row["Dose_QC_Status"] = dose_resolution.dose_qc_status
        if dose_resolution.planning_dose_basis:
            row["dose_basis"] = dose_resolution.planning_dose_basis
            row["planning_dose_basis"] = dose_resolution.planning_dose_basis
            row["dose_response_eligible"] = False
        if dose_resolution.composite_dose_basis:
            row["dose_basis"] = dose_resolution.composite_dose_basis
            row["composite_dose_basis"] = dose_resolution.composite_dose_basis
            row["dose_provenance"] = "composite"
            row["dose_response_eligible"] = False

    df = pd.DataFrame(clean_results)
    _insert_course_publication_key(df, course_dir)
    # Publish text as Arrow-backed strings in both pandas 2 and 3. The explicit
    # dtype keeps Parquet large_string fields independent of inference defaults;
    # numeric, boolean, mixed-object and all-null columns retain their types.
    with pd.option_context("future.infer_string", True, "mode.string_storage", "pyarrow"):
        for column in df:
            if pd.api.types.infer_dtype(df[column], skipna=True) == "string":
                df[column] = pd.array(df[column], dtype="str")
    # Pin workbook packaging and plain headers to the production pandas 3
    # layout; pandas 2 otherwise adds its own bold/bordered header style.
    from datetime import datetime
    with pd.ExcelWriter(out_xlsx, engine="xlsxwriter") as writer:
        writer.book.set_properties({"created": datetime(1980, 1, 1)})
        sheet = writer.book.add_worksheet("Sheet1")
        sheet.write_row(0, 0, list(df.columns))
        df.to_excel(writer, sheet_name="Sheet1", index=False, header=False, startrow=1)
    try:
        df.to_parquet(out_xlsx.with_suffix(".parquet"), index=False)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to write typed course DVH sidecar {out_xlsx.with_suffix('.parquet')}: {exc}"
        ) from exc
    expected_custom = _expected_custom_structure_names(custom_structures_config)
    if expected_custom:
        missing_custom = [
            name for name in expected_custom
            if not _dvh_has_expected_custom_structures(out_xlsx, [name])
        ]
        if missing_custom:
            logger.warning(
                "DVH output for %s is missing expected custom structures: %s",
                course_dir.name,
                ", ".join(missing_custom),
            )
    _write_dvh_qc(
        course_dir,
        df,
        expected_custom,
        rx_source,
        rx_est,
        rx_recovery_attempted,
        dose_resolution,
        structure_resolution,
        treatment_technique=treatment_technique,
        dose_plan_scope=dose_plan_scope,
        isocenter_geometry=isocenter_geometry,
        plan_target_reconciliation=plan_target_reconciliation,
        dose_grid_resampling=rotation_metadata,
    )
    return out_xlsx


def dvh_for_course(course_dir, custom_structures_config=None, parallel_workers=None,
                   use_cropped=True, estimate_rx_from_ctv1=False, rx_dose_gy=None,
                   max_total_dose_gy=DEFAULT_MAX_TOTAL_DOSE_GY, *, retry_failed=False):
    """Compute or reuse one exact-bound, verified durable course generation."""
    from .dvh_generation import run, effective_settings
    settings = effective_settings(use_cropped, estimate_rx_from_ctv1, rx_dose_gy, max_total_dose_gy)
    configfile = os.environ.get("RTPIPELINE_CONFIGFILE")
    if configfile:
        import yaml
        configured = (yaml.safe_load(Path(configfile).read_text()) or {}).get("dvh") or {}
        retry_failed = retry_failed or configured.get("retry_failed") is True
    return run(Path(course_dir), settings, custom_structures_config,
               lambda: _compute_dvh_for_course(Path(course_dir), custom_structures_config,
                   parallel_workers, use_cropped, estimate_rx_from_ctv1, rx_dose_gy,
                   max_total_dose_gy), retry_failed=retry_failed)
