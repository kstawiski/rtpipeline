import numpy as np
import pandas as pd
import pingouin as pg
import pytest

from rtpipeline.radiomics_robustness import ICCConfig, compute_icc_pingouin


ICC_TYPES = {
    "ICC1": "ICC(1,1)",
    "ICC2": "ICC(A,1)",
    "ICC3": "ICC(C,1)",
    "ICC1k": "ICC(1,k)",
    "ICC2k": "ICC(A,k)",
    "ICC3k": "ICC(C,k)",
}
ICC_FIELDS = ("icc", "icc_ci95_low", "icc_ci95_high")


def _rating_frame(matrix):
    return (pd.DataFrame(matrix).rename_axis(index="subject", columns="rater")
            .stack().rename("value").reset_index())


def _icc_tuple(result):
    return tuple(result[key] for key in ICC_FIELDS)


def test_compute_icc_accepts_current_pingouin_ci_column_name():
    frame = pd.DataFrame(
        {
            "subject": ["A", "A", "B", "B", "C", "C", "D", "D"],
            "rater": ["original", "perturbed"] * 4,
            "value": [1.0, 1.1, 2.0, 2.1, 3.0, 3.1, 4.0, 4.1],
        }
    )
    result = compute_icc_pingouin(frame, ICCConfig(icc_type="ICC3", ci=True))
    assert result["icc"] > 0.9
    assert result["icc_ci95_low"] <= result["icc"] <= result["icc_ci95_high"] <= 1.0


@pytest.mark.parametrize(
    ("ratings", "target_icc"),
    [
        ([1.02, 1.98, 3.02, 3.98], 1.0),
        ([3.0, 1.0, 4.0, 1.98], 0.0),
    ],
    ids=["near-one", "near-zero"],
)
def test_compute_icc_returns_pingouins_unrounded_limits(ratings, target_icc, monkeypatch):
    frame = pd.DataFrame(
        {
            "subject": np.repeat(np.arange(4), 2),
            "rater": ["original", "perturbed"] * 4,
            "value": np.column_stack(([1.0, 2.0, 3.0, 4.0], ratings)).ravel(),
        }
    )
    options = pg.options.copy()
    result = compute_icc_pingouin(frame, ICCConfig(icc_type="ICC3", ci=True))
    assert pg.options == options
    assert result["icc"] == pytest.approx(target_icc, abs=0.01)
    assert result["icc_ci95_low"] <= result["icc"] <= result["icc_ci95_high"]

    for column in ("CI95%", "CI95"):
        monkeypatch.setitem(pg.options, f"round.column.{column}", None)
    table = pg.intraclass_corr(data=frame, targets="subject", raters="rater", ratings="value")
    row = table.loc[table["Type"].isin(["ICC3", "ICC(C,1)"])].iloc[0]
    ci_column = "CI95%" if "CI95%" in row.index else "CI95"
    assert result["icc"] == row["ICC"]
    assert (result["icc_ci95_low"], result["icc_ci95_high"]) == tuple(row[ci_column])


def test_compute_icc_restores_options_when_pingouin_raises(monkeypatch):
    monkeypatch.setitem(pg.options, "round", 6)
    monkeypatch.setitem(pg.options, "round.cell.[2]x[CI95]", 2)
    options = pg.options.copy()

    def fail(**kwargs):
        pg.options["round.row.MS"] = 5
        raise ValueError("invalid ANOVA")

    monkeypatch.setattr(pg, "intraclass_corr", fail)
    frame = pd.DataFrame({"subject": [1, 1, 2, 2], "rater": [1, 2, 1, 2], "value": [2, 3, 4, 5]})
    with pytest.raises(ValueError, match="invalid ANOVA"):
        compute_icc_pingouin(frame, ICCConfig(icc_type="ICC3", ci=True))
    assert pg.options == options


@pytest.mark.parametrize(
    "ratings",
    [[48.3, 20.7, 15.5, 42.5, 7.1], [16.1, 20.4, 47.1, 10.9, 49.4]],
    ids=["inverted-limits", "upper-limit-over-one"],
)
def test_icc2_exact_agreement(ratings):
    result = compute_icc_pingouin(_rating_frame(np.column_stack([ratings, ratings])),
                                   ICCConfig(icc_type="ICC2"))
    assert _icc_tuple(result) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("icc_type", ICC_TYPES)
def test_exact_agreement_sweep(icc_type):
    rng = np.random.default_rng(3012)
    for _ in range(200):
        n, k = rng.integers(2, 12, size=2)
        ratings = rng.normal(size=(n, 1)) * 10.0 ** rng.integers(-6, 7)
        result = compute_icc_pingouin(_rating_frame(np.repeat(ratings, k, axis=1)),
                                       ICCConfig(icc_type=icc_type))
        assert _icc_tuple(result) == (1.0, 1.0, 1.0)


def test_icc3_with_large_rater_shifts():
    subject = np.array([1.0, 1.5, 1.7, -0.2])[:, None]
    shift = np.array([-49974859.0, 9959750.0, 12834321.0, -73422189.0])
    residual = np.array([
        [-0.1, 0.2, 0.3, 0.0],
        [-0.1, -0.1, -0.2, -0.1],
        [0.1, 0.0, 0.2, 0.0],
        [0.1, 0.0, 0.3, -0.2],
    ])
    result = compute_icc_pingouin(_rating_frame(subject + shift + residual),
                                   ICCConfig(icc_type="ICC3"))
    assert _icc_tuple(result) == pytest.approx(
        (0.9747385040457864, 0.8809198021340868, 0.9982232508592914), abs=1e-9, rel=0,
    )


@pytest.mark.parametrize("n,k", [(5, 2), (9, 4), (16, 8)])
def test_all_icc_types_match_unrounded_pingouin(n, k, monkeypatch):
    rng = np.random.default_rng(42)
    frame = _rating_frame(rng.normal(size=(n, 1)) + rng.normal(size=(n, k)) / 3
                          + rng.normal(size=k) / 5)
    for column in ("CI95%", "CI95"):
        monkeypatch.setitem(pg.options, f"round.column.{column}", None)
    table = pg.intraclass_corr(data=frame, targets="subject", raters="rater", ratings="value")
    ci_column = "CI95%" if "CI95%" in table else "CI95"
    for old_type, new_type in ICC_TYPES.items():
        row = table.loc[table["Type"].isin([old_type, new_type])].iloc[0]
        for icc_type in (old_type, new_type):
            result = compute_icc_pingouin(frame, ICCConfig(icc_type=icc_type))
            low, icc, high = (result[key] for key in ("icc_ci95_low", "icc", "icc_ci95_high"))
            assert low <= icc <= high <= 1.0
            assert _icc_tuple(result) == pytest.approx((row["ICC"], *row[ci_column]), abs=1e-12, rel=0)


def test_compute_icc_neutralizes_every_caller_rounding_option(monkeypatch):
    frame = _rating_frame(np.column_stack(([1., 2., 3., 4.], [1.02, 1.98, 3.02, 3.98])))
    config = ICCConfig(icc_type="ICC3")
    expected = _icc_tuple(compute_icc_pingouin(frame, config))
    for key, value in {
        "round": 2,
        "round.row.2": 2,
        "round.column.ICC": 2,
        "round.cell.[2]x[CI95]": 2,
        "round.cell.[2]x[CI95%]": 2,
    }.items():
        monkeypatch.setitem(pg.options, key, value)
    options = pg.options.copy()
    actual_call = pg.intraclass_corr

    def check_options(**kwargs):
        assert all(value is None for key, value in pg.options.items()
                   if key == "round" or key.startswith(("round.row.", "round.column.", "round.cell.")))
        return actual_call(**kwargs)

    monkeypatch.setattr(pg, "intraclass_corr", check_options)
    result = compute_icc_pingouin(frame, config)
    assert _icc_tuple(result) == expected
    assert pg.options == options


def test_constant_ratings_have_undefined_icc(caplog):
    result = compute_icc_pingouin(_rating_frame(np.ones((4, 3))), ICCConfig())
    assert np.isnan(_icc_tuple(result)).all()
    assert "all ratings are constant" in caplog.text


@pytest.mark.parametrize("icc_type", ["ICC1k", "ICC2k", "ICC3k"])
def test_average_ratings_icc_with_no_between_subject_variation(icc_type, caplog):
    ratings = [[1, 3], [3, 1], [2, 2]]
    result = compute_icc_pingouin(_rating_frame(ratings), ICCConfig(icc_type=icc_type))
    assert np.isnan(_icc_tuple(result)).all()
    assert "mean squares yield no finite ICC" in caplog.text


def test_icc_with_confidence_limits_disabled():
    frame = _rating_frame([[1, 2], [4, 3], [6, 5], [7, 7]])
    expected = compute_icc_pingouin(frame, ICCConfig())
    point_only = compute_icc_pingouin(frame, ICCConfig(ci=False))
    assert point_only["icc"] == expected["icc"]
    assert np.isnan([point_only["icc_ci95_low"], point_only["icc_ci95_high"]]).all()
