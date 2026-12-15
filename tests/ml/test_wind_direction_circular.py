"""ML-015: wind direction evaluation must use circular (wrapped) error, not
plain degree subtraction.

training/metrics.py's circular_score/circular_diff_degrees are Package 1's
unit-test territory (don't duplicate their formula tests here) -- this file
instead checks that the PIPELINE actually uses circular scoring with real
pipeline data/artifacts, which is the ML-pipeline-specific angle for this
slice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_wraparound_case_is_scored_as_close_not_far():
    """The textbook case the test plan names explicitly: 359 degrees and
    1 degrees are 2 degrees apart on a compass, not 358."""
    from training.metrics import circular_score

    true = pd.Series([359.0, 10.0, 180.0])
    pred = pd.Series([1.0, 8.0, 182.0])

    circ = circular_score(true, pred)
    assert circ["mae"] == pytest.approx((2 + 2 + 2) / 3, abs=1e-6)

    # A naive plain-degree-difference evaluator (what ML-015 warns against)
    # would instead see |359-1| = 358 for the first pair -- wildly wrong.
    naive_mae = float(np.abs(true.to_numpy() - pred.to_numpy()).mean())
    assert naive_mae > 100, "sanity check: the naive (wrong) approach should look much worse"
    assert circ["mae"] < 5


def test_wind_direction_baseline_uses_circular_score_not_plain_r2(cached_data, dashboard_metrics):
    """training/promote.py:63-72 wind_direction_baseline_val_r2 explicitly
    reconstructs degrees via atan2 and scores with circular_score (not
    sklearn's r2_score on raw degrees). Recompute it now from the real
    cached val split and cross-check against the deployed dashboard number
    -- both must be circular R^2, so they should land close together even
    though neither is a hardcoded constant."""
    from training.promote import wind_direction_baseline_val_r2

    recomputed = wind_direction_baseline_val_r2(cached_data)
    deployed = dashboard_metrics["metrics"]["wind_direction"]["models"]["baseline"]["val"]["r2"]

    assert recomputed == pytest.approx(deployed, abs=0.05)
    # A circular R^2 close to the deployed ~0.02 would look nothing like
    # what you'd get scoring the same predictions with plain sklearn
    # r2_score on raw degrees (which mishandles every wraparound pair) --
    # spot check that reconstructing with a naive linear R^2 on the same
    # data gives a materially different number, confirming the pipeline's
    # choice of circular_score over plain R^2 actually changes the result
    # (i.e. it isn't a no-op).
    from sklearn.metrics import r2_score

    from training.metrics import from_circular_components

    X_val, y_val = cached_data["X_val"], cached_data["y_val"]
    baseline_deg = from_circular_components(X_val["wind_direction_sin"], X_val["wind_direction_cos"])
    paired = pd.DataFrame({"true": y_val["target_wind_direction"], "pred": baseline_deg}).dropna()
    naive_r2 = r2_score(paired["true"], paired["pred"])

    assert naive_r2 != pytest.approx(recomputed, abs=1e-6), (
        "plain (non-circular) R^2 landed exactly on the circular R^2 -- the "
        "wraparound handling would be a no-op on this data, which would be "
        "surprising given wind direction crosses 0/360 regularly"
    )


def test_every_family_reports_a_wind_direction_row_scored_circularly():
    """Each training script (training/statistical.py, training/classical.py,
    training/deep.py) writes its own wind_direction row into metrics.csv
    using circular_score's output keys (rmse/mae/r2/n) -- same shape as
    every other metric's row, confirmed structurally here rather than by
    re-deriving the scores."""
    from tests.ml.conftest import METRICS_DIR

    for family in ("statistical", "classical", "deep"):
        path = METRICS_DIR / f"{family}.csv"
        if not path.exists():
            pytest.skip(f"{path} not present")
        df = pd.read_csv(path)
        wd_rows = df[df["metric"] == "wind_direction"]
        assert not wd_rows.empty, f"{family}.csv has no wind_direction rows"
        assert set(wd_rows.columns) >= {"model", "split", "metric", "rmse", "mae", "r2", "n"}
        # circular RMSE must be a plausible wrapped-degree value: at most
        # 180 (the largest possible wrapped angular error), never up near
        # 358 the way an unwrapped degree RMSE could be.
        assert (wd_rows["rmse"] <= 180.0 + 1e-6).all(), (
            f"{family}.csv wind_direction RMSE exceeds 180 degrees -- suggests "
            f"plain (unwrapped) degree error leaked in somewhere"
        )
