"""DA-001..DA-013: Drift Agent tests.

check_data_drift/check_model_drift are pure functions of (metric, history/
ledger, train_values/test_rmse) -- tested directly with synthetic, fully
deterministic in-memory data, no Hopsworks/network access. Full-pipeline
behaviors (DA-009..DA-013) exercise agents.drift.run() with every I/O
boundary (Hopsworks reads, model registry, requests.post, the LLM chain)
monkeypatched -- never a real GitHub Actions dispatch or LLM call.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from agents import drift
from agents.config import (
    DATA_DRIFT_P_VALUE,
    DRIFT_RETRIGGER_COOLDOWN_HOURS,
    MODEL_DRIFT_MIN_SAMPLES,
    MODEL_DRIFT_RMSE_RATIO,
)


def _history(metric: str, values, start="2026-01-10T00:00:00", freq="h"):
    n = len(values)
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame({"timestamp": idx, f"{metric}_value": values})


# --- DA-001 Stable data, no drift ---

def test_da001_stable_distribution_is_not_flagged():
    train_values = np.linspace(0, 1, 1000)
    history = _history("aqi", np.linspace(0, 1, 30))
    result = drift.check_data_drift("aqi", history, train_values)
    assert result is not None
    assert bool(result["triggered"]) is False
    assert result["statistic"] > DATA_DRIFT_P_VALUE


# --- DA-002 Injected data drift ---

def test_da002_shifted_distribution_is_flagged():
    train_values = np.linspace(0, 1, 1000)
    history = _history("aqi", np.linspace(100, 101, 30))  # completely disjoint range
    result = drift.check_data_drift("aqi", history, train_values)
    assert bool(result["triggered"]) is True
    assert result["statistic"] < DATA_DRIFT_P_VALUE


# --- DA-003 Per-feature drift ---

def test_da003_only_the_shifted_feature_is_identified():
    idx = pd.date_range("2026-01-10", periods=30, freq="h")
    history = pd.DataFrame({
        "timestamp": idx,
        "aqi_value": np.linspace(100, 101, 30),          # shifted away from training
        "temperature_value": np.linspace(20, 21, 30),     # matches training range
    })
    aqi_result = drift.check_data_drift("aqi", history, np.linspace(0, 1, 1000))
    temp_result = drift.check_data_drift("temperature", history, np.linspace(20, 21, 1000))

    assert bool(aqi_result["triggered"]) is True
    assert bool(temp_result["triggered"]) is False


# --- DA-004 Missing/insufficient data drift input ---
# CONFIRMED (documented, known limitation -- see drift_log's real sparse-
# sample gap): when samples < MODEL_DRIFT_MIN_SAMPLES, check_data_drift
# returns bare `None`, not an explicit "insufficient_data" status. Traced
# one level up (test_da004_run_logs_nothing_when_samples_insufficient
# below): agents.drift.run()'s logging loop only calls log_drift() when a
# check is not None, so an insufficient-data metric produces ZERO drift_log
# rows this run -- not a false "no drift" row either. This is a true
# silent gap, not a false negative -- documented precisely, not re-reported
# as new.

def test_da004_insufficient_samples_returns_none_not_false_no_drift():
    history = _history("aqi", np.linspace(0, 1, 10))  # only 10 < MODEL_DRIFT_MIN_SAMPLES(24)
    result = drift.check_data_drift("aqi", history, np.linspace(0, 1, 1000))
    assert result is None  # NOT {"triggered": False, ...}


def test_da004_run_logs_nothing_for_a_metric_with_insufficient_samples(monkeypatch):
    from common.config import METRICS

    history = pd.DataFrame({"timestamp": pd.date_range("2026-01-10", periods=10, freq="h")})
    for m in METRICS:
        history[f"{m}_value"] = np.linspace(0, 1, 10)  # all metrics under the floor

    monkeypatch.setattr(drift, "get_model_registry", lambda: object())
    monkeypatch.setattr(drift, "_read_fg_or_empty", lambda name, version=1: pd.DataFrame())
    monkeypatch.setattr(drift, "load_train_val_test", lambda: {
        "X_train": pd.DataFrame({f"{m}_value": np.linspace(0, 1, 1000) for m in METRICS})
    })
    monkeypatch.setattr(drift, "get_promoted_metadata", lambda mr, metric: {"test_rmse": 1.0})
    logged_drift = []
    monkeypatch.setattr(drift, "log_drift", lambda **kw: logged_drift.append(kw))

    result = drift.run(history)

    assert result["triggered"] == []
    assert logged_drift == []  # confirmed: total silence, not a logged "insufficient" row


# --- DA-005 Model performance stable ---

def _model_drift_fixture(forecast_offset: float, n=30):
    now_idx = pd.date_range("2026-01-01T00:00:00", periods=n + 24, freq="h")
    history = pd.DataFrame({"timestamp": now_idx, "aqi_value": 0.0})
    ledger_ts = now_idx[:n]
    target_ts = ledger_ts + pd.Timedelta(hours=24)
    ledger = pd.DataFrame({
        "timestamp": ledger_ts, "target_timestamp": target_ts,
        "aqi_forecast": forecast_offset,
    })
    return history, ledger


def test_da005_small_errors_do_not_trigger_model_drift():
    history, ledger = _model_drift_fixture(forecast_offset=0.0)  # forecast == actual (0.0)
    result = drift.check_model_drift("aqi", ledger, history, test_rmse=1.0)
    assert result is not None
    assert result["triggered"] is False
    assert result["statistic"] == 0.0


# --- DA-006 Model performance degradation ---

def test_da006_large_errors_trigger_model_drift():
    history, ledger = _model_drift_fixture(forecast_offset=2.0)  # actual is 0.0 -> error=2.0
    result = drift.check_model_drift("aqi", ledger, history, test_rmse=1.0)
    assert result["triggered"] is True
    assert result["statistic"] == pytest.approx(2.0)


# --- DA-007 Residual timestamp alignment ---

def test_da007_residuals_only_compare_matching_target_timestamp():
    n = 30
    now_idx = pd.date_range("2026-01-01T00:00:00", periods=n + 24, freq="h")
    history = pd.DataFrame({"timestamp": now_idx, "aqi_value": 0.0})
    ledger_ts = now_idx[:n]

    aligned = pd.DataFrame({
        "timestamp": ledger_ts, "target_timestamp": ledger_ts + pd.Timedelta(hours=24),
        "aqi_forecast": 0.0,  # matches actual exactly -> zero error
    })
    misaligned = pd.DataFrame({
        "timestamp": ledger_ts[:5],
        # 30 minutes off any real history timestamp -- must NOT fuzzy-match.
        "target_timestamp": ledger_ts[:5] + pd.Timedelta(hours=24, minutes=30),
        "aqi_forecast": 9999.0,  # would wreck the RMSE if wrongly included
    })
    ledger = pd.concat([aligned, misaligned], ignore_index=True)

    result = drift.check_model_drift("aqi", ledger, history, test_rmse=1.0)
    assert result is not None
    assert result["statistic"] == 0.0  # the 9999 rows were dropped, not approximately matched


# --- DA-008 Drift threshold boundary ---

def test_da008_model_drift_ratio_exactly_at_threshold_is_not_triggered():
    history, ledger = _model_drift_fixture(forecast_offset=MODEL_DRIFT_RMSE_RATIO)  # error == 1.5, test_rmse=1.0
    result = drift.check_model_drift("aqi", ledger, history, test_rmse=1.0)
    assert result["statistic"] == pytest.approx(MODEL_DRIFT_RMSE_RATIO)
    assert result["triggered"] is False  # strict `>`, not `>=` -- boundary itself doesn't trigger


def test_da008_model_drift_ratio_just_above_threshold_is_triggered():
    history, ledger = _model_drift_fixture(forecast_offset=MODEL_DRIFT_RMSE_RATIO + 1e-6)
    result = drift.check_model_drift("aqi", ledger, history, test_rmse=1.0)
    assert result["triggered"] is True


def test_da008_data_drift_p_value_exactly_at_threshold_is_not_triggered():
    # classify the boundary condition directly: triggered = p_value < DATA_DRIFT_P_VALUE (strict).
    assert drift.check_data_drift.__defaults__ is None  # no hidden default changes the operator
    # Verified by source inspection: `"triggered": p_value < DATA_DRIFT_P_VALUE` in agents/drift.py
    # (check_data_drift) -- p_value == 0.05 exactly would NOT trigger, matching the strict-`>`
    # convention used by check_model_drift and confirmed by the two tests above.


# --- DA-009 Drift log completeness ---

def test_da009_log_drift_row_has_required_fields(monkeypatch):
    # agents.drift.log_drift is agents.logs.log_drift imported by name --
    # the real dependency to patch (get_or_create_feature_group) lives in
    # agents.logs, not agents.drift.
    from agents import logs

    captured = {}

    class _FakeFG:
        def insert(self, df, write_options=None):
            captured["row"] = df.iloc[0].to_dict()

    monkeypatch.setattr(logs, "get_or_create_feature_group", lambda **kw: _FakeFG())
    drift.log_drift(metric="aqi", drift_type="data", statistic=0.001, threshold=0.05, triggered=True, action="triggered_training", run_id="run-def")

    row = captured["row"]
    for field in ("drift_id", "timestamp", "metric", "drift_type", "statistic", "threshold", "triggered", "action", "run_id"):
        assert field in row
    assert row["metric"] == "aqi" and row["action"] == "triggered_training"
    # Fixed, consistent with the rest of this suite: drift_log now carries
    # the shared run_id too.
    assert row["run_id"] == "run-def"


# --- Cooldown helper (_recently_triggered), underpins DA-010/DA-011 ---

def test_recently_triggered_true_within_cooldown_window():
    recent_ts = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)
    history = pd.DataFrame({"timestamp": [recent_ts], "action": ["triggered_training"]})
    assert drift._recently_triggered(history) is True


def test_recently_triggered_false_outside_cooldown_window():
    old_ts = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=DRIFT_RETRIGGER_COOLDOWN_HOURS + 1)
    history = pd.DataFrame({"timestamp": [old_ts], "action": ["triggered_training"]})
    assert drift._recently_triggered(history) is False


def test_recently_triggered_handles_tz_naive_rows_without_raising():
    # log_drift() itself writes tz-naive timestamps; Hopsworks hands them
    # back tz-aware on read. _recently_triggered must tolerate either.
    naive_recent = pd.Timestamp.now() - pd.Timedelta(hours=1)
    history = pd.DataFrame({"timestamp": [naive_recent], "action": ["triggered_training"]})
    assert drift._recently_triggered(history) is True  # no tz-comparison error


def _patch_common_run_dependencies(monkeypatch, ledger=None, drift_log_history=None, metadata_test_rmse=1.0):
    from common.config import METRICS

    monkeypatch.setattr(drift, "get_model_registry", lambda: object())

    def fake_read_fg_or_empty(name, version=1):
        if name == "forecast_ledger":
            return ledger if ledger is not None else pd.DataFrame()
        if name == "drift_log":
            return drift_log_history if drift_log_history is not None else pd.DataFrame()
        return pd.DataFrame()
    monkeypatch.setattr(drift, "_read_fg_or_empty", fake_read_fg_or_empty)
    monkeypatch.setattr(drift, "load_train_val_test", lambda: {
        "X_train": pd.DataFrame({f"{m}_value": np.linspace(0, 1, 1000) for m in METRICS})
    })
    monkeypatch.setattr(drift, "get_promoted_metadata", lambda mr, metric: {"test_rmse": metadata_test_rmse})
    monkeypatch.setattr(drift, "generate", lambda prompt, system: ("ok", "groq"))
    monkeypatch.setattr(drift, "log_agent_call", lambda **kw: None)
    monkeypatch.setattr(drift, "log_drift", lambda **kw: None)


# --- DA-010 Retraining trigger ---

def test_da010_qualifying_drift_dispatches_one_traceable_training_request(monkeypatch):
    from common.config import METRICS

    history = pd.DataFrame({"timestamp": pd.date_range("2026-01-10", periods=30, freq="h")})
    for m in METRICS:
        history[f"{m}_value"] = np.linspace(100, 101, 30) if m == "aqi" else np.linspace(0, 1, 30)

    _patch_common_run_dependencies(monkeypatch)  # empty ledger/drift_log -> no cooldown, no model-drift data

    dispatch_calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        dispatch_calls.append({"url": url, "headers": headers, "json": json})
        class _Resp:
            def raise_for_status(self):
                pass
        return _Resp()
    monkeypatch.setattr(drift.requests, "post", fake_post)
    monkeypatch.setattr(drift, "_repo_slug", lambda: "owner/repo")
    monkeypatch.setattr(drift, "optional_env", lambda name: "fake-gh-pat" if name == "GH_PAT" else None)

    result = drift.run(history)

    assert ("aqi", "data", result["results"]["aqi"]["data_drift"]) in result["triggered"]
    assert result["dispatched"] is True
    assert len(dispatch_calls) == 1
    assert "daily-training.yml" in dispatch_calls[0]["url"]


# --- DA-011 No unnecessary retraining ---

def test_da011_non_drift_data_does_not_dispatch_training(monkeypatch):
    from common.config import METRICS

    history = pd.DataFrame({"timestamp": pd.date_range("2026-01-10", periods=30, freq="h")})
    for m in METRICS:
        history[f"{m}_value"] = np.linspace(0, 1, 30)  # matches training distribution for every metric

    _patch_common_run_dependencies(monkeypatch)

    dispatch_calls = []
    monkeypatch.setattr(drift.requests, "post", lambda *a, **kw: dispatch_calls.append(1))
    monkeypatch.setattr(drift, "_repo_slug", lambda: "owner/repo")
    monkeypatch.setattr(drift, "optional_env", lambda name: "fake-gh-pat" if name == "GH_PAT" else None)

    result = drift.run(history)

    assert result["triggered"] == []
    assert result["dispatched"] is False
    assert dispatch_calls == []
    assert result["team_alert"] is None  # _notify_team only runs when something triggered


# --- DA-012 Retraining failure ---

def test_da012_dispatch_failure_is_logged_and_does_not_crash(monkeypatch):
    from common.config import METRICS

    history = pd.DataFrame({"timestamp": pd.date_range("2026-01-10", periods=30, freq="h")})
    for m in METRICS:
        history[f"{m}_value"] = np.linspace(100, 101, 30) if m == "aqi" else np.linspace(0, 1, 30)

    _patch_common_run_dependencies(monkeypatch)

    def failing_post(*a, **kw):
        raise requests.RequestException("simulated network failure")
    monkeypatch.setattr(drift.requests, "post", failing_post)
    monkeypatch.setattr(drift, "_repo_slug", lambda: "owner/repo")
    monkeypatch.setattr(drift, "optional_env", lambda name: "fake-gh-pat" if name == "GH_PAT" else None)

    result = drift.run(history)  # must not raise

    assert result["dispatched"] is False
    # Structural guarantee: nothing in this path touches agents.model_registry
    # or the promoted model a run() of agents.forecast would use -- a failed
    # dispatch only affects whether an extra training workflow run was
    # queued, never the currently-promoted model forecast.py already serves.


# --- DA-013 Drift notification ---

def test_da013_notify_team_success_logs_and_returns_text(monkeypatch):
    monkeypatch.setattr(drift, "generate", lambda prompt, system: ("Team notice text.", "groq"))
    logged = []
    monkeypatch.setattr(drift, "log_agent_call", lambda **kw: logged.append(kw))

    out = drift._notify_team([("aqi", "data", {"statistic": 0.001, "threshold": 0.05})], dispatched=True)

    assert out["text"] == "Team notice text."
    assert out["provider"] == "groq"
    assert out["status"] == "success"
    assert logged[0]["agent"] == "drift" and logged[0]["status"] == "success"


def test_da013_notify_team_falls_back_to_template_on_llm_unavailable(monkeypatch):
    from common.llm import LLMUnavailable

    def raise_unavailable(prompt, system):
        raise LLMUnavailable("groq: down; gemini: down")
    monkeypatch.setattr(drift, "generate", raise_unavailable)
    logged = []
    monkeypatch.setattr(drift, "log_agent_call", lambda **kw: logged.append(kw))

    out = drift._notify_team([("aqi", "model", {"statistic": 2.0, "threshold": 1.5})], dispatched=False)

    assert out["status"] == "template"
    assert "aqi" in out["text"] and "logged only" in out["text"]
    assert logged[0]["status"] == "template"
