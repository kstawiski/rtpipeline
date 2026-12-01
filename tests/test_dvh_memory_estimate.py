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
