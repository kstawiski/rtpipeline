"""Private 7b1f4c0 reference with only its name and import paths adapted."""

import copy
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pydicom
import SimpleITK as sitk

from rtpipeline.dvh import (
    _compute_metrics_from_arrays,
    _is_target_structure,
    _iter_totalseg_masks,
    _near_zero_dose_geometry_qc,
    _resample_mask_to_ct_if_equivalent,
    annotate_dvh_metrics,
    load_course_contract,
    mask_grid_coverage,
    publish_derived_mask,
)
from rtpipeline.utils import mask_is_cropped

logger = logging.getLogger("rtpipeline.dvh")

def _compute_nifti_based_dvh_7b1f4c0(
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

    ct_spacing = ct_image.GetSpacing()  # (x, y, z) mm

    from rtpipeline.dvh_rotation import PatientDoseGrid
    try:
        grid = rotated_grid or composite_grid or PatientDoseGrid(rtdose_ds)
        dose_ct_arr, grid_support_ct = grid.sample_image(
            ct_image, half_voxel_edges=rotated_grid is None)
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        logger.warning("NIfTI DVH: failed to sample the RTDOSE geometry in %s: %s", rd_path, exc)
        return results
    max_dose_gy = float(np.max(dose_ct_arr)) if dose_ct_arr.size > 0 else 0.0
    ct_voxel_vol_cm3 = (ct_spacing[0] * ct_spacing[1] * ct_spacing[2]) / 1000.0

    # --- Load TotalSegmentator NIfTI masks (resampled to CT) ---
    # Masks stored as (z, y, x) — SimpleITK native order
    ts_masks_zyx: Dict[str, np.ndarray] = {}
    ts_mask_paths: Dict[str, Path] = {}
    for ts_name, nii_file in _iter_totalseg_masks(seg_root):
        try:
            img = sitk.ReadImage(str(nii_file))
            img = _resample_mask_to_ct_if_equivalent(img, ct_image)
            if img is None:
                logger.warning(
                    "NIfTI DVH: rejected %s because its physical voxel grid does not "
                    "match the planning CT",
                    nii_file,
                )
                continue
            arr = sitk.GetArrayFromImage(img).astype(bool)
            if np.any(arr):
                ts_masks_zyx[ts_name] = arr
                ts_mask_paths[ts_name] = nii_file
        except Exception as exc:
            logger.debug("NIfTI DVH: Failed to load %s: %s", ts_name, exc)

    logger.info("NIfTI DVH: Loaded %d TotalSegmentator masks", len(ts_masks_zyx))

    # --- Build custom composite structures ---
    custom_masks_zyx: Dict[str, np.ndarray] = {}
    if custom_structures_config:
        try:
            from rtpipeline.custom_structures import CustomStructureProcessor
            processor = CustomStructureProcessor(spacing=ct_spacing)
            processor.load_config(custom_structures_config)

            # CustomStructureProcessor expects (Y, X, Z) masks (rt-utils convention)
            masks_yxz = {name: np.moveaxis(m, 0, -1) for name, m in ts_masks_zyx.items()}
            custom_yxz = processor.process_all_custom_structures(masks_yxz)

            # Convert back to (Z, Y, X) for dose array indexing
            for name, mask in custom_yxz.items():
                arr = np.moveaxis(mask.astype(bool), -1, 0)
                if np.any(arr):
                    custom_masks_zyx[name] = arr
        except Exception as exc:
            logger.warning("NIfTI DVH: Failed to build custom composites: %s", exc)

    # --- Merge all masks, skip already-computed structures ---
    all_masks = {}
    all_masks.update(ts_masks_zyx)
    all_masks.update(custom_masks_zyx)

    existing_lower = {n.lower().replace("__partial", "") for n in existing_roi_names}
    masks_to_compute = {n: m for n, m in all_masks.items() if n.lower() not in existing_lower}

    logger.info(
        "NIfTI DVH: Computing DVH for %d structures (skipping %d already in RTSTRUCT)",
        len(masks_to_compute), len(all_masks) - len(masks_to_compute),
    )

    # --- Compute DVH for each mask ---
    from rtpipeline.dvh_generation import roi_progress, roi_key, roi_resume, commit_roi
    from rtpipeline.durable_progress import DurableProgressError
    progress = roi_progress()
    cached_rows = roi_resume([(name, "NIFTI_Direct") for name in masks_to_compute], progress)
    for name, mask_zyx in masks_to_compute.items():
        task = (name, "NIFTI_Direct")
        if roi_key(task) in cached_rows:
            results.append(copy.deepcopy(cached_rows[roi_key(task)]))
            continue
        try:
            coverage = mask_grid_coverage(mask_zyx, grid_support_ct, ct_voxel_vol_cm3)
            if composite_grid is not None:
                coverage["method"] = "composite_all_source_grid_support"
            dose_values = dose_ct_arr[mask_zyx]
            if dose_values.size == 0:
                continue

            metrics = _compute_metrics_from_arrays(
                dose_values, ct_voxel_vol_cm3, max_dose_gy, rx_est,
            )
            if metrics is None:
                continue
            if rotated_grid is not None:
                from rtpipeline.dvh_rotation import add_brachy_metrics_from_values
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
            covered_values = dose_ct_arr[mask_zyx & grid_support_ct]
            covered = (_compute_metrics_from_arrays(covered_values, ct_voxel_vol_cm3, max_dose_gy, rx_est)
                       if coverage["status"] == "partial_grid" else None)
            if rotated_grid is not None and covered is not None:
                covered = add_brachy_metrics_from_values(
                    covered_values, ct_voxel_vol_cm3, max_dose_gy, covered)
            if zero_qc["trigger_metric"] is not None:
                zero_qc["status"] = {"fully_covered": "zero_dose_in_grid",
                                     "partial_grid": "zero_dose_partly_inside_dose_grid",
                                     "outside_grid": "zero_dose_outside_dose_grid"}.get(coverage["status"], "zero_dose_geometry_unresolved")
                zero_qc["reason"] = "Independent resampled RTDOSE support was measured for the ROI."
            source_path = ts_mask_paths.get(name)
            provenance_type = "NIFTI_MASK"
            if name in custom_masks_zyx:
                from dataclasses import asdict
                source_path = publish_derived_mask(
                    derived_mask_output_dir or course_dir / "metadata" / "dvh_derived_masks",
                    name, mask_zyx, ct_image, list(ts_mask_paths.values()), custom_structures_config,
                    [asdict(cfg) for cfg in processor.custom_configs], processor.structure_outcomes,
                    dicom_files,
                )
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

            # Check if mask is cropped at image boundary
            cropped = False
            try:
                mask_yxz = np.moveaxis(mask_zyx, 0, -1)
                cropped = mask_is_cropped(mask_yxz)
            except Exception:
                pass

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

    logger.info("NIfTI DVH: Computed DVH for %d structures", len(results))
    return results
