"""Course memory planning inputs and startup logging."""

import logging

import pytest

from rtpipeline.dvh import _log_dvh_memory_estimate, estimate_dvh_peak_bytes
from test_dvh_nifti_memory import make_course


@pytest.mark.parametrize("ct_size,peak_kib", [
    ((256, 256, 150), 2_317_776),
    ((512, 512, 300), 2_619_420),
])
def test_estimate_covers_benchmark_peak(ct_size, peak_kib):
    assert estimate_dvh_peak_bytes(ct_size, (172, 172, 201), 1) >= peak_kib * 1024


def test_estimate_increases_with_concurrent_dose_alignment():
    ct_size, dose_size = (128, 128, 100), (172, 172, 201)
    assert estimate_dvh_peak_bytes(ct_size, dose_size, 4) > estimate_dvh_peak_bytes(
        ct_size, dose_size, 1)
    with pytest.raises(ValueError, match="positive integers"):
        estimate_dvh_peak_bytes(ct_size, dose_size, 0)


def test_startup_estimate_uses_actual_ct_and_dose_dimensions(tmp_path, caplog):
    ct_size, dose_size = (29, 26, 13), (25, 24, 9)
    course, _, _, dose = make_course(tmp_path, ct_size[::-1], dose_shape=dose_size[::-1])
    expected = estimate_dvh_peak_bytes(ct_size, dose_size, 2)
    with caplog.at_level(logging.INFO, logger="rtpipeline.dvh"):
        _log_dvh_memory_estimate(course, course / "DICOM/CT", dose, 2)
    assert f"Estimated DVH peak for {course.name} is {expected} bytes" in caplog.text


def test_estimate_covers_concurrent_alignment_with_more_ct_than_dose_frames():
    # A measured peak of 4,370,720 KiB with twelve workers and a five-frame
    # RTDOSE interpolated to contours on 150 distinct CT planes.
    ct_size, dose_size, workers = (64, 64, 150), (512, 512, 5), 12
    assert estimate_dvh_peak_bytes(ct_size, dose_size, workers) >= 4_370_720 * 1024


def _write_ct_header(path, number, frames, modality="CT"):
    from pydicom.uid import CTImageStorage
    from dvh_plan_target_fixtures import _file_dataset, UID_ROOT

    header = _file_dataset(path, CTImageStorage, f"{UID_ROOT}.500.{number}")
    header.Modality = modality
    header.Columns, header.Rows = 512, 512
    if frames != "absent":
        header.NumberOfFrames = frames
    header.save_as(path, enforce_file_format=True)


def test_startup_estimate_sums_multiframe_and_single_frame_ct(tmp_path, caplog):
    from pydicom.dataset import Dataset

    ct_dir = tmp_path / "CT"
    ct_dir.mkdir()
    _write_ct_header(ct_dir / "multi.dcm", 1, 300)
    _write_ct_header(ct_dir / "empty.dcm", 2, None)
    _write_ct_header(ct_dir / "single.dcm", 3, "absent")
    _write_ct_header(ct_dir / "other.dcm", 4, 20, modality="MR")
    dose = Dataset()
    dose.Columns, dose.Rows, dose.NumberOfFrames = 172, 172, 201
    with caplog.at_level(logging.INFO, logger="rtpipeline.dvh"):
        _log_dvh_memory_estimate(tmp_path, ct_dir, dose, 1)
    assert "CT (512, 512, 302), dose (172, 172, 201)" in caplog.text


@pytest.mark.parametrize("frames,offsets,expected_frames", [
    (None, [0, 2, 4], 3),
    (None, None, 1),
    ("absent", [0, 2], 2),
    ("absent", 0, 1),
    ("absent", None, 1),
    (5, [0, 2], 5),
])
def test_startup_estimate_falls_back_to_dose_offsets_or_one(
    tmp_path, caplog, frames, offsets, expected_frames,
):
    from pydicom.dataset import Dataset

    ct_dir = tmp_path / "CT"
    ct_dir.mkdir()
    _write_ct_header(ct_dir / "ct.dcm", 1, "absent")
    dose = Dataset()
    dose.Columns, dose.Rows = 172, 172
    if frames != "absent":
        dose.NumberOfFrames = frames
    if offsets is not None:
        dose.GridFrameOffsetVector = offsets
    with caplog.at_level(logging.INFO, logger="rtpipeline.dvh"):
        _log_dvh_memory_estimate(tmp_path, ct_dir, dose, 1)
    assert f"dose (172, 172, {expected_frames})" in caplog.text


def test_startup_estimate_budgets_curves_at_maximum_dose(tmp_path, caplog):
    import math
    import re
    import numpy as np
    from test_dvh_nifti_memory import write_mask

    shape = (12, 24, 24)
    ct_size, dose_size = shape[::-1], (26, 26, 14)
    course, ct, _, dose = make_course(
        tmp_path, shape, spacing=(1, 1, 2), dose_shape=dose_size[::-1],
        dose_spacing=(1, 1, 2), dose_factor=55,
    )
    mask = np.zeros(shape, dtype=bool)
    mask[3:7, 6:12, 6:12] = True
    for i in range(5):
        write_mask(course / "Segmentation_TotalSegmentator" / f"roi_{i}.nii.gz", mask, ct)

    with caplog.at_level(logging.INFO, logger="rtpipeline.dvh"):
        _log_dvh_memory_estimate(course, course / "DICOM/CT", dose, 1)
    actual = int(re.search(r"is (\d+) bytes", caplog.text)[1])
    max_dose = float(dose.pixel_array.max()) * float(dose.DoseGridScaling)
    bins = math.ceil(max_dose / .01) + 1
    no_curves = estimate_dvh_peak_bytes(ct_size, dose_size, 1)
    assert actual - no_curves >= 269 * bins * 5
    assert f"up to 5 ROI rows at {max_dose:.6g} Gy maximum dose" in caplog.text


def test_estimate_adds_curves_to_either_measurement_phase():
    from rtpipeline.dvh import _DVH_CURVE_BYTES_PER_BIN_ROI

    for ct_size, dose_size, workers in (
        ((512, 512, 300), (172, 172, 201), 1),
        ((64, 64, 150), (512, 512, 5), 12),
    ):
        base = estimate_dvh_peak_bytes(ct_size, dose_size, workers)
        budget = estimate_dvh_peak_bytes(ct_size, dose_size, workers, max_dose_gy=83.04, measured_rois=50)
        assert budget - base == _DVH_CURVE_BYTES_PER_BIN_ROI * 8305 * 50


def test_startup_estimate_reports_assumption_for_off_ct_plane_contours(tmp_path, caplog):
    from copy import deepcopy
    from pydicom import dcmread

    ct_size, dose_size = (64, 64, 16), (512, 512, 5)
    course, _, _, dose = make_course(
        tmp_path, ct_size[::-1], spacing=(1., 1., 10.), dose_shape=dose_size[::-1],
        dose_spacing=(1., 1., 37.5), dose_factor=5,
    )
    manual_path = course / "DICOM/RTSTRUCT/rs.dcm"
    manual = dcmread(manual_path)
    roi = manual.ROIContourSequence[0]
    contour = roi.ContourSequence[0]
    roi.ContourSequence = []
    for index in range(180):
        entry = deepcopy(contour)
        points = list(entry.ContourData)
        points[2::3] = [2. + index * .8] * entry.NumberOfContourPoints
        entry.ContourData = points
        del entry.ContourImageSequence
        roi.ContourSequence.append(entry)
    manual.save_as(manual_path, enforce_file_format=True)

    max_dose_gy = float(dose.pixel_array.max()) * float(dose.DoseGridScaling)
    expected = estimate_dvh_peak_bytes(ct_size, dose_size, 12, max_dose_gy=max_dose_gy, measured_rois=1)
    with caplog.at_level(logging.INFO, logger="rtpipeline.dvh"):
        _log_dvh_memory_estimate(course, course / "DICOM/CT", dose, 12, rs_manual=manual_path)
    assert f"Estimated DVH peak for {course.name} is {expected} bytes" in caplog.text
    assert "assumes contours lie on CT planes" in caplog.text


def test_startup_estimate_unavailable_without_planning_ct_directory(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="rtpipeline.dvh"):
        _log_dvh_memory_estimate(tmp_path, None, None, 1)
    assert caplog.messages == [
        f"DVH peak memory estimate unavailable for {tmp_path.name} (no planning CT directory)",
    ]


@pytest.mark.parametrize("configured", [False, True], ids=["no-config", "with-config"])
def test_startup_estimate_counts_nifti_only_custom_model_masks(tmp_path, caplog, configured):
    import numpy as np
    from test_dvh_nifti_memory import write_mask

    shape = (12, 24, 24)
    course, ct, _, dose = make_course(tmp_path, shape)
    mask = np.zeros(shape, dtype=bool)
    mask[3:7, 6:12, 6:12] = True
    model = course / "Segmentation_CustomModels" / "model"
    write_mask(model / "structure_1.nii.gz", mask, ct)
    write_mask(model / "structure_2.nii.gz", mask, ct)
    custom_config = None
    if configured:
        custom_config = tmp_path / "custom.yaml"
        custom_config.write_text("custom_structures: []\n")

    max_dose_gy = float(dose.pixel_array.max()) * float(dose.DoseGridScaling)
    dose_size = (int(dose.Columns), int(dose.Rows), int(dose.NumberOfFrames))
    expected = estimate_dvh_peak_bytes(
        shape[::-1], dose_size, 1, max_dose_gy=max_dose_gy, measured_rois=2,
    )
    with caplog.at_level(logging.INFO, logger="rtpipeline.dvh"):
        _log_dvh_memory_estimate(course, course / "DICOM/CT", dose, 1, custom_config=custom_config)
    assert f"up to 2 ROI rows at {max_dose_gy:.6g} Gy maximum dose" in caplog.text
    assert f"Estimated DVH peak for {course.name} is {expected} bytes" in caplog.text
