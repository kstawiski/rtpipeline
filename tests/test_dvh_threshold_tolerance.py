"""Vx thresholds count doses that reach them within floating-point rounding."""
from types import SimpleNamespace

import numpy as np
import pytest

from rtpipeline import dvh

ULP_BELOW_20 = np.nextafter(20.0, 0.0)


def _metrics(volume):
    names = ("D98", "D95", "D50", "D2", "D1cc", "D0.1cc", "D0.03cc", "D2cc")
    return {"Volume (cm³)": volume, **{name + "Gy": None for name in names}}


def _sampled(doses, volumes):
    doses = np.asarray(doses, dtype=float)
    cumulative = np.cumsum(np.asarray(volumes, dtype=float)[::-1])[::-1]
    return doses, cumulative


def test_interpolated_uniform_dose_is_the_value_the_benchmark_reported():
    assert ULP_BELOW_20 == 19.999999999999996


@pytest.mark.parametrize("dose, reaches", [
    (20.0, True),
    (ULP_BELOW_20, True),
    (20.0 - 4e-14, True),
    (20.0 - 0.5e-9, True),
    (20.0 - 2e-9, False),
    (19.999, False),
])
def test_sample_just_below_a_threshold(dose, reaches):
    doses, cumulative = _sampled([5.0, dose, 30.0], [1.0, 2.0, 4.0])
    metrics = _metrics(7.0)
    dvh._apply_sample_metrics(metrics, (doses, cumulative), np.array([7.0]), None)
    assert metrics["V20Gy (cm³)"] == pytest.approx(6.0 if reaches else 4.0, abs=0)
    assert metrics["V20Gy (%)"] == pytest.approx((6.0 if reaches else 4.0) / 7.0 * 100.0)
    # Thresholds away from the sample are unaffected.
    assert metrics["V19Gy (cm³)"] == 6.0
    assert metrics["V21Gy (cm³)"] == 4.0
    assert metrics["V5Gy (cm³)"] == 7.0
    assert metrics["V31Gy (cm³)"] == 0.0


def test_uniform_field_one_unit_in_the_last_place_low_is_fully_covered():
    doses, cumulative = _sampled([ULP_BELOW_20], [1000.0])
    metrics = _metrics(1000.0)
    dvh._apply_sample_metrics(metrics, (doses, cumulative), np.array([1000.0]), 20.0)
    assert metrics["V20Gy (cm³)"] == 1000.0
    assert metrics["V20Gy (%)"] == 100.0
    assert metrics["V100%Rx (cm³)"] == 1000.0
    assert metrics["V95%Rx (cm³)"] == 1000.0
    assert metrics["V21Gy (cm³)"] == 0.0


def test_prescription_thresholds_use_the_same_rule():
    rx = 3 * 0.1 * 100  # 30.000000000000004
    doses, cumulative = _sampled([28.5, 30.0], [1.0, 3.0])
    metrics = _metrics(4.0)
    dvh._apply_sample_metrics(metrics, (doses, cumulative), np.array([4.0]), rx)
    assert metrics["V100%Rx (cm³)"] == 3.0
    assert metrics["V95%Rx (cm³)"] == 4.0


def test_first_index_reaching_matches_exact_comparison_away_from_ties():
    rng = np.random.default_rng(307)
    doses = np.sort(rng.uniform(0.0, 70.0, 5000))
    thresholds = np.arange(1, 61, dtype=float)
    gap = np.min(np.abs(doses[:, None] - thresholds[None, :]))
    assert gap > 10 * dvh._VX_THRESHOLD_TOLERANCE_GY
    assert np.array_equal(dvh._first_index_reaching(doses, thresholds),
                          np.searchsorted(doses, thresholds, side="left"))


@pytest.mark.parametrize("edge", [ULP_BELOW_20, 20.0, np.nextafter(20.0, 40.0)])
def test_bin_edge_at_a_threshold_keeps_its_bin(edge):
    edges = np.array([19.98, 19.99, edge, 20.01, 20.02])
    assert int(dvh._first_index_reaching(edges[:-1], 20.0)) == 2


def test_tolerance_is_below_stored_dose_resolution_and_above_rounding():
    assert dvh._VX_THRESHOLD_TOLERANCE_GY < 80.0 / 2**32
    assert dvh._VX_THRESHOLD_TOLERANCE_GY > 1e4 * np.spacing(80.0)
