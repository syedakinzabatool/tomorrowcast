"""Phase 6: load each metric's currently-promoted model from the Hopsworks
Model Registry and turn it into one 24h-ahead number.

Downloads fresh every run rather than caching -- these are the same model
files training/promote.py uploaded (a few KB to ~1.5MB each), and a
GitHub Actions runner is itself fresh every run, so there's nothing to
gain from caching across runs. Each metric's registry entry is fully
self-contained (training/promote.py copies whatever artifact that
metric's winning family needs into that metric's own model folder), so
loading metric A's model never depends on metric B's.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from common.config import METRICS
from common.hopsworks_client import get_model_registry
from common.lstm_model import LSTMForecaster
from training.metrics import from_circular_components
from training.statistical import _hourly_series

REGISTRY_MODEL_NAME = "lahore_{metric}_forecaster"

ALL_FORECAST_METRICS = METRICS + ["wind_direction"]

# Physically-possible range per metric (Lahore, generous margins -- these
# exist only to catch a clearly-broken prediction, e.g. a -500% humidity,
# not to second-guess a genuinely extreme but real forecast). wind_direction
# is excluded: from_circular_components already wraps it into [0, 360) by
# construction, so it can never be out of range.
_DOMAIN_BOUNDS = {
    "aqi": (0.0, 500.0),
    "temperature": (-10.0, 55.0),
    "precipitation": (0.0, 500.0),
    "humidity": (0.0, 100.0),
    "uv_index": (0.0, 20.0),
    "wind": (0.0, 150.0),
}


def _validate_domain(metric: str, value: float) -> tuple[float, str | None]:
    """Never raises: an out-of-domain or non-finite prediction is replaced
    with NaN so it reads as explicitly "no valid forecast" rather than a
    silently wrong number -- same "never hard-fail, always flag" philosophy
    already used throughout this project (common/llm.py's fallback chain,
    ingestion's missing-source handling)."""
    if not math.isfinite(value):
        return float("nan"), f"{metric} prediction was not finite: {value!r}"
    lo, hi = _DOMAIN_BOUNDS.get(metric, (-math.inf, math.inf))
    if not (lo <= value <= hi):
        return float("nan"), f"{metric} prediction {value:.2f} outside plausible range [{lo}, {hi}]"
    return value, None


def _catch_up_and_forecast(model_path: Path, col: str, history: pd.DataFrame, label: str) -> float:
    """Shared by both the plain and circular (sin/cos) statistical
    forecast paths: load a saved SARIMAX, extend it with every real
    observation since the model was fit, then forecast 24 steps ahead."""
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

    results = SARIMAXResults.load(str(model_path))
    model_last_ts = results.data.dates[-1]
    series = _hourly_series(history, col)
    # Label-slice (`.loc`), not boolean-mask filter: boolean indexing on a
    # DatetimeIndex drops its `.freq`, and SARIMAX's `extend()` requires
    # the new data's index to carry a freq that continues the model's own.
    next_ts = model_last_ts + series.index.freq
    new_points = series.loc[next_ts:]
    if new_points.empty:
        raise RuntimeError(
            f"statistical model for {label} has no newer observations to catch up on "
            f"(model ends {model_last_ts}, history ends {series.index[-1]}); cannot forecast."
        )
    for i in range(len(new_points)):
        results = results.extend(new_points.iloc[i : i + 1])
    return float(results.get_forecast(steps=24).predicted_mean.iloc[-1])


def _download_latest(mr, metric: str) -> Path:
    model = mr.get_model(REGISTRY_MODEL_NAME.format(metric=metric))
    if model is None:
        raise RuntimeError(f"No promoted model found for metric={metric!r} -- Phase 5 promotion hasn't run for it yet.")
    return Path(model.download())


def _forecast_classical(model_dir: Path, metric: str, history: pd.DataFrame) -> float:
    meta = json.loads((model_dir / "metadata.json").read_text())
    feature_columns = meta["feature_columns"]
    imputer = joblib.load(model_dir / "imputer.joblib")

    latest = history.iloc[[-1]][feature_columns]
    imputed = pd.DataFrame(imputer.transform(latest), columns=feature_columns)

    if meta.get("circular"):
        model_sin = joblib.load(model_dir / "model_sin.joblib")
        model_cos = joblib.load(model_dir / "model_cos.joblib")
        sin_pred = model_sin.predict(imputed)[0]
        cos_pred = model_cos.predict(imputed)[0]
        return float(from_circular_components(sin_pred, cos_pred))

    model = joblib.load(model_dir / "model.joblib")
    return float(model.predict(imputed)[0])


def _forecast_statistical(model_dir: Path, metric: str, history: pd.DataFrame) -> float:
    meta = json.loads((model_dir / "metadata.json").read_text())
    if meta.get("circular"):
        sin_pred = _catch_up_and_forecast(model_dir / "model_sin.pkl", "wind_direction_sin", history, f"{metric} (sin)")
        cos_pred = _catch_up_and_forecast(model_dir / "model_cos.pkl", "wind_direction_cos", history, f"{metric} (cos)")
        return float(from_circular_components(sin_pred, cos_pred))
    return _catch_up_and_forecast(model_dir / "model.pkl", f"{metric}_value", history, metric)


def _forecast_deep(model_dir: Path, metric: str, history: pd.DataFrame) -> float:
    meta = json.loads((model_dir / "metadata.json").read_text())
    config = json.loads((model_dir / "config.json").read_text())
    feature_columns = config["feature_columns"]
    target_columns = config["target_columns"]
    lookback = config["lookback"]

    window = history.iloc[-lookback:].copy()
    if len(window) < lookback:
        raise RuntimeError(f"Need {lookback}h of history for the LSTM, only have {len(window)}.")
    window[feature_columns] = window[feature_columns].fillna(0.0)

    feat_mean = np.array(config["feature_mean"])
    feat_std = np.array(config["feature_std"])
    target_mean = np.array(config["target_mean"])
    target_std = np.array(config["target_std"])

    feats = window[feature_columns].to_numpy(dtype=np.float64)
    scaled = (feats - feat_mean) / feat_std
    x = torch.from_numpy(scaled.astype(np.float32)).unsqueeze(0)  # (1, lookback, n_features)

    model = LSTMForecaster(
        n_features=len(feature_columns),
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        n_outputs=len(target_columns),
        dropout=config["dropout"],
    )
    model.load_state_dict(torch.load(model_dir / "lstm.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        pred_scaled = model(x).numpy()[0]
    pred_raw = pred_scaled * target_std + target_mean

    if meta.get("circular"):
        idx_sin = target_columns.index("target_wind_direction_sin")
        idx_cos = target_columns.index("target_wind_direction_cos")
        return float(from_circular_components(pred_raw[idx_sin], pred_raw[idx_cos]))

    idx = target_columns.index(f"target_{metric}")
    return float(pred_raw[idx])


_FORECASTERS = {
    "classical": _forecast_classical,
    "statistical": _forecast_statistical,
    "deep": _forecast_deep,
}


def forecast_metric(mr, metric: str, history: pd.DataFrame) -> dict:
    """Returns {"value": float, "family": str, "model_version": int, "error": str | None}.
    Never raises: a problem with one metric alone (no promoted model yet, a
    feature column missing from `history`, a corrupt artifact, an
    out-of-domain prediction) must not take down every other metric's
    forecast in the same run -- see forecast_all(), a dict comprehension
    over every metric that depends on this never raising."""
    try:
        model = mr.get_model(REGISTRY_MODEL_NAME.format(metric=metric))
        if model is None:
            raise RuntimeError(f"No promoted model found for metric={metric!r}.")
        model_dir = Path(model.download())
        meta = json.loads((model_dir / "metadata.json").read_text())
        family = meta["family"]
        value = _FORECASTERS[family](model_dir, metric, history)
    except Exception as exc:
        return {"value": float("nan"), "family": "unavailable", "model_version": -1, "error": str(exc)}

    validated_value, domain_error = _validate_domain(metric, value)
    return {"value": validated_value, "family": family, "model_version": model.version, "error": domain_error}


def forecast_all(history: pd.DataFrame) -> dict[str, dict]:
    mr = get_model_registry()
    results = {metric: forecast_metric(mr, metric, history) for metric in ALL_FORECAST_METRICS}
    for metric, result in results.items():
        if result["error"]:
            print(f"Forecast Agent: {metric} forecast unavailable -- {result['error']}")
    return results


def get_promoted_metadata(mr, metric: str) -> dict:
    """Just the metadata.json a promoted model carries (val/test scores,
    family) -- used by the Drift Agent, which needs the promotion-time
    test_rmse but not the model artifact itself."""
    model_dir = _download_latest(mr, metric)
    return json.loads((model_dir / "metadata.json").read_text())
