import numpy as np
import pandas as pd
import pingouin as pg
import pytest

from rtpipeline.radiomics_robustness import ICCConfig, compute_icc_pingouin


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
    options = pg.options.copy()

    def fail(**kwargs):
        pg.options["round"] = None
        raise ValueError("invalid ANOVA")

    monkeypatch.setattr(pg, "intraclass_corr", fail)
    frame = pd.DataFrame({"subject": [1, 1, 2, 2], "rater": [1, 2, 1, 2], "value": [2, 3, 4, 5]})
    with pytest.raises(ValueError, match="invalid ANOVA"):
        compute_icc_pingouin(frame, ICCConfig(icc_type="ICC3", ci=True))
    assert pg.options == options
