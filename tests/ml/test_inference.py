"""ML-001 (model loading), ML-002 (prediction shape), ML-003 (timestamp
alignment), ML-004 (metric domain validation), ML-012 (extreme inputs),
ML-013 (missing feature inference).

These call the REAL inference code in agents/model_registry.py (the live
forecast path), staged with training/promote.py's own `_stage_artifacts`
helper against the real local artifacts in artifacts/models/** -- the same
files that would be uploaded to the Model Registry. No Hopsworks call is
made anywhere in this file: `_stage_artifacts` only copies local files, and
`_forecast_classical`/`_forecast_deep` only read a local directory.

Architecture note read directly from the code (agents/model_registry.py,
agents/forecast.py, training/data.py, training/deep.py): this project's
forecast is a single POINT prediction per metric for exactly one target
time (now + FORECAST_HORIZON_HOURS = 24h) -- NOT a 24-value hourly curve.
Every target column (`target_<metric>`) is defined upstream
(ingestion/backfill.py) as "the raw value 24h after this row", a single
number, and the LSTM's output layer has `n_outputs = len(TARGET_COLS)` (one
scalar per metric, not one scalar per hour). `forecast_metric()` returns
`{"value": float, ...}` -- a scalar, and `agents/forecast.py` logs exactly
one `target_timestamp` per run. This is a deliberate, consistently-applied
design decision across data/training/promotion/inference/logging, not a
shape bug -- so ML-002/ML-003 below are written against the real contract
(one value, one target timestamp, 24h ahead) rather than the generic test
plan's literal "24 hourly predictions" wording.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from tests.ml.conftest import MODELS_DIR


def _stage(metric: str, family: str, staging: Path) -> dict:
    """Mirrors training/promote.py's promote() staging step (lines
    189-203) exactly enough to drive agents/model_registry.py's real
    `_forecast_*` functions, without ever calling Hopsworks."""
    from training.promote import _stage_artifacts

    extra_meta = _stage_artifacts(metric, family, staging)
    meta = {"metric": metric, "family": family, **extra_meta}
    (staging / "metadata.json").write_text(json.dumps(meta, default=float))
    return meta


def _artifacts_present(family: str) -> bool:
    d = MODELS_DIR / family
    return d.exists() and any(d.iterdir())


# ---------------------------------------------------------------------------
# ML-001: model loading (the 3 families that actually exist here -- no
# Prophet anywhere in this codebase, so that part of the generic plan does
# not apply).
# ---------------------------------------------------------------------------

def test_statistical_sarimax_models_load_with_documented_order():
    """training/statistical.py:59-60 ORDER=(1,0,0) SEASONAL_ORDER=(0,1,1,24)
    for every metric. Load each saved SARIMAXResults and confirm the
    persisted model actually used that spec."""
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

    from common.config import METRICS
    from training.statistical import ORDER, SEASONAL_ORDER

    if not _artifacts_present("statistical"):
        pytest.skip("artifacts/models/statistical not present")

    for metric in METRICS:
        path = MODELS_DIR / "statistical" / f"{metric}.pkl"
        if not path.exists():
            pytest.skip(f"{path} not present")
        results = SARIMAXResults.load(str(path))
        assert tuple(results.model.order) == ORDER
        assert tuple(results.model.seasonal_order) == SEASONAL_ORDER


@pytest.mark.parametrize("metric", ["temperature", "aqi", "humidity"])
def test_classical_model_loads_and_matches_recorded_winner(metric):
    """training/classical.py writes winners.json (ridge vs random_forest per
    metric). Load the winning joblib directly and confirm it's a fitted
    estimator of the recorded type."""
    winners_path = MODELS_DIR / "classical" / "winners.json"
    if not winners_path.exists():
        pytest.skip(f"{winners_path} not present")
    winners = json.loads(winners_path.read_text())
    winner = winners[metric]
    import joblib

    model = joblib.load(MODELS_DIR / "classical" / f"{metric}_{winner}.joblib")
    assert hasattr(model, "predict"), f"{metric}'s recorded winner {winner!r} isn't a fitted estimator"


def test_deep_lstm_loads_with_config_matching_training_contract():
    from common.lstm_model import LSTMForecaster
    import torch

    config_path = MODELS_DIR / "deep" / "config.json"
    weights_path = MODELS_DIR / "deep" / "lstm.pt"
    if not (config_path.exists() and weights_path.exists()):
        pytest.skip("artifacts/models/deep not present")
    config = json.loads(config_path.read_text())

    model = LSTMForecaster(
        n_features=config["n_features"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        n_outputs=len(config["target_columns"]),
        dropout=config["dropout"],
    )
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)  # raises if shapes mismatch the saved checkpoint
    assert config["lookback"] == 48
    assert set(config["target_columns"]) == {
        "target_aqi", "target_temperature", "target_precipitation", "target_humidity",
        "target_uv_index", "target_wind", "target_wind_direction_sin", "target_wind_direction_cos",
    }


# ---------------------------------------------------------------------------
# ML-002 / ML-003: real forecast shape + timestamp alignment, against the
# actual contract (see module docstring).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["classical", "deep"])
def test_real_forecast_is_a_single_finite_scalar_per_metric(family, X_test_raw):
    """End-to-end real inference (agents/model_registry.py's
    _forecast_classical/_forecast_deep) against staged real artifacts:
    confirms the actual output contract is one finite float per metric, not
    an array -- matching forecast_metric()'s own `{"value": float, ...}`
    return type and the forecast_ledger's one-column-per-metric schema."""
    from agents import model_registry as mr

    if not _artifacts_present(family):
        pytest.skip(f"artifacts/models/{family} not present")

    metric = "temperature"
    forecaster = {"classical": mr._forecast_classical, "deep": mr._forecast_deep}[family]
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        _stage(metric, family, staging)
        value = forecaster(staging, metric, X_test_raw)

    assert isinstance(value, float)
    assert math.isfinite(value)


def test_wind_direction_forecast_is_wrapped_into_0_360(X_test_raw):
    """Circular reconstruction (training/metrics.py:58-61
    from_circular_components, via atan2) must always land in [0, 360) --
    this is the one metric where the pipeline *does* enforce a domain
    constraint, by construction rather than by an explicit validation
    layer. Contrast with test_extreme_linear_metric_input_is_not_domain_validated
    below, which shows the linear metrics have no such guarantee."""
    from agents import model_registry as mr

    if not _artifacts_present("classical"):
        pytest.skip("artifacts/models/classical not present")

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        _stage("wind_direction", "classical", staging)
        value = mr._forecast_classical(staging, "wind_direction", X_test_raw)

    assert 0.0 <= value < 360.0


def test_forecast_target_timestamp_is_exactly_horizon_hours_ahead_of_origin():
    """agents/forecast.py:41-42: target_ts = origin_ts + FORECAST_HORIZON_HOURS.
    Pure-arithmetic check of the documented contract (one forecast, one
    target time, exactly 24h out) -- doesn't require a live run."""
    from datetime import datetime, timezone

    from common.config import FORECAST_HORIZON_HOURS

    assert FORECAST_HORIZON_HOURS == 24
    origin_ts = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    target_ts = origin_ts + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)
    assert (target_ts - origin_ts) == pd.Timedelta(hours=24)
    assert target_ts > origin_ts


# ---------------------------------------------------------------------------
# ML-004 / ML-012: domain validation & extreme-input handling -- GAP FOUND
# (see tests/ml/RESULTS.md "Bugs found"; these tests document the real,
# current behavior rather than asserting a validation layer that doesn't
# exist anywhere in agents/ or training/).
# ---------------------------------------------------------------------------

def test_extreme_linear_metric_input_is_not_domain_validated(X_test_raw):
    """ML-004/ML-012 finding: feeding a physically-impossible
    humidity_value (-500%) into the real classical inference path produces
    a finite, physically-impossible forecast (negative humidity) with no
    error, warning, or flag anywhere in agents/model_registry.py or
    training/*.py -- there is no clip/clamp/isfinite/range-check call in
    either module (confirmed by grep). This test documents the gap rather
    than a passing contract; see RESULTS.md."""
    from agents import model_registry as mr

    if not _artifacts_present("classical"):
        pytest.skip("artifacts/models/classical not present")

    X_extreme = X_test_raw.copy()
    X_extreme.loc[X_extreme.index[-1], "humidity_value"] = -500.0

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        _stage("humidity", "classical", staging)
        value = mr._forecast_classical(staging, "humidity", X_extreme)

    assert math.isfinite(value)
    # Documents the gap: a real humidity forecast must be in [0, 100], but
    # nothing in the pipeline enforces that, so an extreme/garbage input can
    # silently produce an out-of-range forecast.
    assert not (0.0 <= value <= 100.0), (
        "if this now fails, a domain-validation layer has been added upstream -- "
        "great, downgrade the corresponding ML-004/ML-012 finding in RESULTS.md"
    )


# ---------------------------------------------------------------------------
# ML-013: missing feature inference
# ---------------------------------------------------------------------------

def test_missing_required_feature_raises_clearly_rather_than_guessing(X_test_raw):
    """ML-013 finding: agents/model_registry.py's _forecast_classical does
    `history.iloc[[-1]][feature_columns]` with no existence check. Removing
    a required column entirely (as opposed to it being NaN, which the
    imputer *does* handle) raises a KeyError instead of silently imputing
    or returning a documented 'unavailable' result. This is "refuses"
    rather than "approved imputation path" or "clear unavailable result" --
    a real but low-severity gap (no silent wrong answer, but no clean
    contract either); see RESULTS.md."""
    from agents import model_registry as mr

    if not _artifacts_present("classical"):
        pytest.skip("artifacts/models/classical not present")

    X_missing = X_test_raw.drop(columns=["temperature_value"])

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        _stage("temperature", "classical", staging)
        with pytest.raises(KeyError):
            mr._forecast_classical(staging, "temperature", X_missing)


def test_missing_feature_with_only_nan_is_handled_by_the_imputer(X_test_raw):
    """Contrast case for ML-013: a present-but-NaN feature (as opposed to an
    entirely missing column) IS an "approved imputation path" -- the
    median imputer saved alongside the classical models (training/classical.py:73-77)
    fills it. Confirms the distinction the task asks about actually holds
    both ways in the real code."""
    from agents import model_registry as mr

    if not _artifacts_present("classical"):
        pytest.skip("artifacts/models/classical not present")

    X_nan = X_test_raw.copy()
    X_nan.loc[X_nan.index[-1], "temperature_roc_1h"] = float("nan")

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        _stage("temperature", "classical", staging)
        value = mr._forecast_classical(staging, "temperature", X_nan)

    assert math.isfinite(value)
