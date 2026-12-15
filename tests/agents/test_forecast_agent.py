"""FA-001..FA-008: Forecast Agent tests.

Mocks the Model Registry (agents.model_registry) and the forecast-logging
path (agents.logs.log_forecast) -- never touches real Hopsworks. All
"model download" paths use a tmp_path-backed fake model directory, never
real registry artifacts.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from agents import forecast, model_registry
from common.config import METRICS


def _history_df(n=48, start="2026-01-01"):
    idx = pd.date_range(start, periods=n, freq="h")
    data = {"timestamp": idx}
    for metric in METRICS:
        data[f"{metric}_value"] = np.linspace(1, 2, n)
    return pd.DataFrame(data)


class _FakeModel:
    def __init__(self, model_dir, version=7):
        self._dir = model_dir
        self.version = version

    def download(self):
        return str(self._dir)


class _FakeRegistry:
    def __init__(self, model=None):
        self._model = model

    def get_model(self, name):
        return self._model


# --- FA-001 Approved model retrieval ---

def test_fa001_approved_model_loads_correct_version(tmp_path, monkeypatch):
    model_dir = tmp_path / "aqi_model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text(json.dumps({"family": "classical"}))
    monkeypatch.setitem(model_registry._FORECASTERS, "classical", lambda d, m, h: 42.0)

    mr = _FakeRegistry(_FakeModel(model_dir, version=7))
    result = model_registry.forecast_metric(mr, "aqi", _history_df())

    assert result == {"value": 42.0, "family": "classical", "model_version": 7, "error": None}


# --- FA-002 Model unavailable fallback ---

def test_fa002_missing_model_marked_unavailable_not_fabricated(monkeypatch):
    # forecast_metric() never raises (see agents/model_registry.py docstring) --
    # a missing promoted model for one metric must not crash the whole run.
    # It returns an explicit "unavailable" result with the reason recorded,
    # rather than fabricating a value or letting the exception propagate.
    mr = _FakeRegistry(model=None)
    result = model_registry.forecast_metric(mr, "aqi", _history_df())

    assert math.isnan(result["value"])
    assert result["family"] == "unavailable"
    assert result["model_version"] == -1
    assert "No promoted model" in result["error"]


def test_fa002_run_does_not_log_a_forecast_when_models_unavailable(monkeypatch):
    logged = []
    monkeypatch.setattr(forecast, "log_forecast", lambda row: logged.append(row))
    monkeypatch.setattr(forecast, "forecast_all", lambda history: (_ for _ in ()).throw(
        RuntimeError("No promoted model found for metric='aqi'.")))

    with pytest.raises(RuntimeError):
        forecast.run(_history_df())

    # Confirms no fabricated/partial forecast ever reaches the ledger --
    # but also confirms there is no graceful "mark forecast unavailable and
    # log that" path either: the run just crashes (same gap as AG-007).
    assert logged == []


# --- FA-003 Seven-metric completeness (6 METRICS + wind_direction) ---

def test_fa003_all_seven_metrics_present_in_ledger_row(monkeypatch):
    fake_results = {m: {"value": 1.0, "family": "classical", "model_version": 1} for m in METRICS}
    fake_results["wind_direction"] = {"value": 180.0, "family": "classical", "model_version": 1}
    monkeypatch.setattr(forecast, "forecast_all", lambda history: fake_results)
    monkeypatch.setattr(forecast, "fetch_precipitation_probability_at", lambda ts: 55)
    logged = []
    monkeypatch.setattr(forecast, "log_forecast", lambda row: logged.append(row))

    out = forecast.run(_history_df())

    assert set(out["forecasts"]) == set(METRICS) | {"wind_direction"}
    row = logged[0]
    for metric in METRICS:
        assert f"{metric}_forecast" in row and f"{metric}_model_family" in row and f"{metric}_model_version" in row
    assert "wind_direction_forecast" in row
    assert row["precipitation_rain_probability_pct"] == 55


# --- FA-004 24-hour horizon ---
# Architecture note: this is a single 24h-ahead point forecast (one
# target_timestamp = origin + 24h), not a 24-step hourly series -- locked
# architecture decision, not a gap. Verified below.

def test_fa004_target_timestamp_is_24h_ahead_of_origin(monkeypatch):
    fake_results = {m: {"value": 1.0, "family": "classical", "model_version": 1} for m in METRICS}
    fake_results["wind_direction"] = {"value": 1.0, "family": "classical", "model_version": 1}
    monkeypatch.setattr(forecast, "forecast_all", lambda history: fake_results)
    monkeypatch.setattr(forecast, "fetch_precipitation_probability_at", lambda ts: None)
    monkeypatch.setattr(forecast, "log_forecast", lambda row: None)

    out = forecast.run(_history_df())
    assert out["target_timestamp"] - out["timestamp"] == pd.Timedelta(hours=24)


# --- FA-005 Forecast persistence / FA-006 Forecast Ledger write ---

def test_fa005_fa006_ledger_row_has_required_fields(monkeypatch):
    fake_results = {m: {"value": 3.3, "family": "deep", "model_version": 2} for m in METRICS}
    fake_results["wind_direction"] = {"value": 99.0, "family": "deep", "model_version": 2}
    monkeypatch.setattr(forecast, "forecast_all", lambda history: fake_results)
    monkeypatch.setattr(forecast, "fetch_precipitation_probability_at", lambda ts: 10)
    logged = []
    monkeypatch.setattr(forecast, "log_forecast", lambda row: logged.append(row))

    forecast.run(_history_df())
    row = logged[0]

    assert "timestamp" in row and "target_timestamp" in row
    for metric in METRICS:
        assert row[f"{metric}_forecast"] == 3.3
        assert row[f"{metric}_model_version"] == 2
    # Gap, consistent with AG-009/LOG-005: no run-id field on the ledger row.
    assert "run_id" not in row


# --- FA-007 Stale feature detection ---
# Confirmed via code reading (agents/forecast.py, agents/model_registry.py):
# there is NO check anywhere comparing history's latest timestamp against
# wall-clock "now". A stale feature set (e.g. ingestion stopped running)
# still produces a forecast with no warning, refusal, or "stale" flag.
# Demonstrated below: 10-day-old history still forecasts silently.

def test_fa007_stale_history_is_not_flagged(monkeypatch):
    stale_history = _history_df(start="2025-12-01")  # ~10+ days old relative to "today" in this suite
    fake_results = {m: {"value": 1.0, "family": "classical", "model_version": 1} for m in METRICS}
    fake_results["wind_direction"] = {"value": 1.0, "family": "classical", "model_version": 1}
    monkeypatch.setattr(forecast, "forecast_all", lambda history: fake_results)
    monkeypatch.setattr(forecast, "fetch_precipitation_probability_at", lambda ts: None)
    logged = []
    monkeypatch.setattr(forecast, "log_forecast", lambda row: logged.append(row))

    out = forecast.run(stale_history)  # no exception, no warning field anywhere
    assert "stale" not in logged[0]
    assert out["forecasts"] is fake_results


# --- FA-008 Invalid prediction handling ---
# Confirmed: forecast_metric/forecast.run apply no isnan/isinf/domain check
# to a model's prediction before logging it. A NaN or inf forecast is
# logged and presented exactly like a normal one.

def test_fa008_nan_prediction_is_not_rejected(monkeypatch):
    fake_results = {m: {"value": 1.0, "family": "classical", "model_version": 1} for m in METRICS}
    fake_results["aqi"] = {"value": float("nan"), "family": "classical", "model_version": 1}
    fake_results["wind_direction"] = {"value": 1.0, "family": "classical", "model_version": 1}
    monkeypatch.setattr(forecast, "forecast_all", lambda history: fake_results)
    monkeypatch.setattr(forecast, "fetch_precipitation_probability_at", lambda ts: None)
    logged = []
    monkeypatch.setattr(forecast, "log_forecast", lambda row: logged.append(row))

    forecast.run(_history_df())
    assert math.isnan(logged[0]["aqi_forecast"])  # written straight through, no flag/rejection


def test_fa008_inf_prediction_is_not_rejected(monkeypatch):
    fake_results = {m: {"value": 1.0, "family": "classical", "model_version": 1} for m in METRICS}
    fake_results["temperature"] = {"value": float("inf"), "family": "classical", "model_version": 1}
    fake_results["wind_direction"] = {"value": 1.0, "family": "classical", "model_version": 1}
    monkeypatch.setattr(forecast, "forecast_all", lambda history: fake_results)
    monkeypatch.setattr(forecast, "fetch_precipitation_probability_at", lambda ts: None)
    logged = []
    monkeypatch.setattr(forecast, "log_forecast", lambda row: logged.append(row))

    forecast.run(_history_df())
    assert math.isinf(logged[0]["temperature_forecast"])
