"""ML-005 (RMSE/MAE/R2 evaluation), ML-006 (naive baseline comparison),
ML-010 (per-metric model selection).

Everything here calls real production functions from training/promote.py
and training/metrics.py against files already on disk (artifacts/metrics/*.csv,
dashboard/public/data/model_metrics.json, data/cache/*.parquet) -- no
Hopsworks calls except the cache-gated `cached_data` fixture, which only
ever reads local parquet (see tests/ml/conftest.py)."""
from __future__ import annotations

import pandas as pd
import pytest

from tests.ml.conftest import METRICS_DIR

ALL_METRICS_WITH_WIND_DIR = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind", "wind_direction"]


# ---------------------------------------------------------------------------
# ML-005: each family's metrics.csv is internally well-formed and complete
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["statistical", "classical", "deep"])
def test_family_metrics_csv_covers_every_metric_on_val_and_test(family):
    path = METRICS_DIR / f"{family}.csv"
    if not path.exists():
        pytest.skip(f"{path} not present")
    df = pd.read_csv(path)

    candidate_model = {"statistical": "sarimax", "classical": "classical_best", "deep": "lstm"}[family]
    sub = df[df["model"] == candidate_model]

    for split in ("val", "test"):
        split_metrics = set(sub[sub["split"] == split]["metric"])
        missing = set(ALL_METRICS_WITH_WIND_DIR) - split_metrics
        assert not missing, f"{family}.csv candidate '{candidate_model}' missing {split} rows for {missing}"

    # every row's RMSE/MAE must be finite and non-negative, R^2 finite
    assert (sub["rmse"] >= 0).all()
    assert (sub["mae"] >= 0).all()
    assert sub["rmse"].notna().all() and sub["mae"].notna().all() and sub["r2"].notna().all()


# ---------------------------------------------------------------------------
# ML-006: naive baseline computed live (not hardcoded) and comparable
# ---------------------------------------------------------------------------

def test_baseline_val_r2_matches_deployed_dashboard_numbers(cached_data, dashboard_metrics):
    """training/promote.py's baseline_val_r2() recomputes the persistence
    baseline from the real val split every time it's called (docstring:
    'not the hardcoded numbers each training script prints') -- cross-check
    that recomputing it now from today's cache matches, almost exactly,
    the numbers already deployed to the dashboard
    (dashboard/public/data/model_metrics.json), which were themselves
    produced by the same function during the last real training run."""
    from training.promote import baseline_val_r2

    recomputed = baseline_val_r2()

    for metric in ALL_METRICS_WITH_WIND_DIR:
        deployed = dashboard_metrics["metrics"][metric]["models"]["baseline"]["val"]["r2"]
        got = recomputed[metric]
        assert got == pytest.approx(deployed, abs=0.05), (
            f"{metric}: baseline val R^2 recomputed={got!r} vs deployed dashboard={deployed!r}"
        )


def test_baseline_predict_is_pure_persistence_not_hardcoded():
    """training/metrics.py:17-19 baseline_predict: target_<metric> predicted
    as <metric>_value (yesterday's reading). Confirms this against a tiny
    synthetic frame so the check doesn't depend on any cached/live data.
    baseline_predict builds one column per common.config.METRICS entry, so
    the fixture must supply all of them even though we only assert two."""
    from common.config import METRICS
    from training.metrics import baseline_predict

    X = pd.DataFrame({f"{m}_value": [float(i) for i in range(3)] for m in METRICS})
    X["aqi_value"] = [10.0, 20.0, 30.0]
    X["temperature_value"] = [1.0, 2.0, 3.0]

    pred = baseline_predict(X)
    assert list(pred["target_aqi"]) == [10.0, 20.0, 30.0]
    assert list(pred["target_temperature"]) == [1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# ML-010: per-metric winner selection follows the documented policy
# (highest validation R^2, deterministic tie-break), and matches the
# promoted/deployed state.
# ---------------------------------------------------------------------------

def test_best_candidate_per_metric_follows_highest_val_r2_policy():
    """training/promote.py:91-107 best_candidate_per_metric(): picks the
    family with the highest val R^2 per metric, purely from the three
    families' metrics.csv files (no Hopsworks dependency) -- safe to call
    directly."""
    if not all((METRICS_DIR / f"{f}.csv").exists() for f in ("statistical", "classical", "deep")):
        pytest.skip(f"{METRICS_DIR} does not have all 3 family metrics.csv files")
    from training.promote import ALL_METRICS, FAMILY_CANDIDATE, _family_val_r2, best_candidate_per_metric

    per_family = {f: _family_val_r2(f) for f in FAMILY_CANDIDATE}
    best = best_candidate_per_metric()

    for metric in ALL_METRICS:
        available = {fam: r2.get(metric) for fam, r2 in per_family.items() if metric in r2}
        expected_family = max(available, key=available.get)
        assert best[metric]["family"] == expected_family, (
            f"{metric}: selected {best[metric]['family']} but highest val R^2 among "
            f"{available} belongs to {expected_family}"
        )
        assert best[metric]["val_r2"] == pytest.approx(available[expected_family])


def test_best_candidate_per_metric_matches_deployed_winner_family(dashboard_metrics):
    """Cross-check training/promote.py's selection against
    dashboard/public/data/model_metrics.json's winner_family/winner_detail
    for all 7 targets -- confirms the documented selection policy is what
    actually got promoted and deployed, not just what the function would
    pick in the abstract."""
    if not all((METRICS_DIR / f"{f}.csv").exists() for f in ("statistical", "classical", "deep")):
        pytest.skip(f"{METRICS_DIR} does not have all 3 family metrics.csv files")
    from training.promote import ALL_METRICS, best_candidate_per_metric

    best = best_candidate_per_metric()
    for metric in ALL_METRICS:
        deployed_family = dashboard_metrics["metrics"][metric]["winner_family"]
        assert best[metric]["family"] == deployed_family, (
            f"{metric}: recomputed winner family={best[metric]['family']!r} vs "
            f"deployed={deployed_family!r}"
        )
