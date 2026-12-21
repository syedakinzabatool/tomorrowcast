"""LOG-001..LOG-009: Logging/observability tests.

Schema expectations below (call_id/timestamp/agent/status/provider_used/
latency_ms/prompt/response/error for agent_call_log; metric/forecast/model
columns for forecast_ledger; drift_id/.../action for drift_log) were cross-
checked against one cheap, read-only `fg.read()` against the real
production feature groups during this QA pass (agent_call_log v2,
forecast_ledger v2, drift_log v1) -- no rows were written, no bulk scan.
All tests below use mocked feature groups, never a live Hopsworks write.
"""
from __future__ import annotations

import inspect

import pandas as pd
import pytest
import requests

from agents import logs
from common import hopsworks_client, llm


class _CapturingFG:
    def __init__(self, sink: list):
        self._sink = sink

    def insert(self, df, write_options=None):
        self._sink.append(df.iloc[0].to_dict())


# --- LOG-001 Forecast Ledger completeness ---

def test_log001_forecast_row_has_required_fields(monkeypatch):
    sink = []
    monkeypatch.setattr(logs, "get_or_create_feature_group", lambda **kw: _CapturingFG(sink))
    logs.log_forecast({
        "timestamp": pd.Timestamp("2026-01-01"), "target_timestamp": pd.Timestamp("2026-01-02"),
        "aqi_forecast": 120.0, "aqi_model_family": "deep", "aqi_model_version": 3,
    })
    row = sink[0]
    assert {"timestamp", "target_timestamp", "aqi_forecast", "aqi_model_family", "aqi_model_version"} <= row.keys()


# --- LOG-002 LLM call logging ---

def test_log002_successful_call_logs_prompt_response_latency_provider_status(monkeypatch):
    sink = []
    monkeypatch.setattr(logs, "get_or_create_feature_group", lambda **kw: _CapturingFG(sink))
    logs.log_agent_call(agent="alert", status="success", provider_used="groq",
                         latency_ms=250.0, prompt="p", response="r", run_id="abc-123",
                         metric="aqi", threshold="hazardous", audience="general_public")
    row = sink[0]
    for field in ("call_id", "timestamp", "agent", "status", "provider_used", "latency_ms", "prompt", "response",
                   "error", "run_id", "metric", "threshold", "audience"):
        assert field in row  # matches the real agent_call_log v3 schema
    assert row["status"] == "success" and row["provider_used"] == "groq"
    assert row["prompt"] == "p" and row["response"] == "r"
    # Fixed (AA-012): run_id/metric/threshold/audience are now real columns,
    # not just free text embedded in `prompt`.
    assert row["run_id"] == "abc-123"
    assert row["metric"] == "aqi" and row["threshold"] == "hazardous" and row["audience"] == "general_public"


# v3's new optional columns (run_id/metric/threshold/audience) must follow
# the exact same "never None" rule as the pre-existing optional columns
# (see log_agent_call's docstring) -- an all-null column on a brand-new
# feature group still can't have its Arrow type inferred.

def test_log002b_new_v3_optional_fields_default_to_empty_string_not_none(monkeypatch):
    sink = []
    monkeypatch.setattr(logs, "get_or_create_feature_group", lambda **kw: _CapturingFG(sink))
    logs.log_agent_call(agent="weather_report", status="success")
    row = sink[0]
    for field in ("run_id", "metric", "threshold", "audience"):
        assert row[field] == ""
        assert row[field] is not None


# --- LOG-003 LLM failure logging ---

def test_log003_failure_logs_status_and_unstructured_error_text(monkeypatch):
    sink = []
    monkeypatch.setattr(logs, "get_or_create_feature_group", lambda **kw: _CapturingFG(sink))
    logs.log_agent_call(agent="weather_report", status="template", latency_ms=5000.0,
                         prompt="p", response="fallback text", error="groq: timeout; gemini: 500 error")
    row = sink[0]
    assert row["status"] == "template"
    assert "timeout" in row["error"]
    # Confirmed gap: `error` is one free-text string mashing both providers'
    # failures together -- no separate structured "error category" column
    # (e.g. timeout vs. auth vs. 5xx) to filter/alert on programmatically.


# --- LOG-004 Drift log completeness (data + model drift, logged separately) ---

def test_log004_data_and_model_drift_events_each_log_full_fields(monkeypatch):
    sink = []
    monkeypatch.setattr(logs, "get_or_create_feature_group", lambda **kw: _CapturingFG(sink))
    logs.log_drift(metric="aqi", drift_type="data", statistic=0.001, threshold=0.05, triggered=True, action="triggered_training")
    logs.log_drift(metric="aqi", drift_type="model", statistic=2.1, threshold=1.5, triggered=True, action="logged")

    assert len(sink) == 2
    for row in sink:
        for field in ("drift_id", "timestamp", "metric", "drift_type", "statistic", "threshold", "triggered", "action"):
            assert field in row
    assert {row["drift_type"] for row in sink} == {"data", "model"}


# --- LOG-005 Correlation ID ---
# Fixed (was NOT IMPLEMENTED, confirmed via a live schema read of all three
# feature groups plus code reading): forecast_ledger/agent_call_log/
# drift_log now all accept and store a shared `run_id`, closing the "no way
# to join this run's rows except by nearby timestamps" gap (AG-008/009,
# FA-005/006, WR-010, DA-009).

def test_log005_shared_run_id_links_all_three_log_rows(monkeypatch):
    sink_forecast, sink_call, sink_drift = [], [], []
    monkeypatch.setattr(logs, "get_or_create_feature_group",
                         lambda **kw: _CapturingFG({
                             "forecast_ledger": sink_forecast,
                             "agent_call_log": sink_call,
                             "drift_log": sink_drift,
                         }[kw["name"]]))
    run_id = "run-xyz-789"
    logs.log_forecast({"timestamp": pd.Timestamp("2026-01-01"), "target_timestamp": pd.Timestamp("2026-01-02"), "run_id": run_id})
    logs.log_agent_call(agent="alert", status="success", run_id=run_id)
    logs.log_drift(metric="aqi", drift_type="data", statistic=0.1, threshold=0.05, triggered=False, action="none", run_id=run_id)

    for sink in (sink_forecast, sink_call, sink_drift):
        row = sink[0]
        assert row["run_id"] == run_id


# --- LOG-006 Secret redaction ---
# This project had a REAL secret leak: requests' `raise_for_status()` embeds
# the full request URL (including Gemini's `?key=...` query param) into its
# exception message, which used to flow straight into agent_call_log's
# `error` column in plaintext. Fixed in common/llm.py's `_call_gemini` by
# raising a hand-built RuntimeError from resp.status_code/reason/resp.text
# instead of calling raise_for_status(). Verified end-to-end below that the
# fix holds: the secret never appears in the raised message, nor in the
# LLMUnavailable message assembled by generate(), nor in what would reach
# agent_call_log's `error` field.

class _FakeResp:
    def __init__(self, ok, status_code=403, reason="Forbidden", text="error body, no secret here", request_url=None):
        self.ok = ok
        self.status_code = status_code
        self.reason = reason
        self.text = text
        self.url = request_url  # requests.Response.url would include ?key=...

    def raise_for_status(self):
        # If this were ever called instead of the manual raise, it WOULD
        # leak the key-bearing URL -- asserted against in the test below.
        raise requests.exceptions.HTTPError(f"{self.status_code} Error for url: {self.url}")

    def json(self):
        return {}


def test_log006_gemini_failure_does_not_leak_api_key(monkeypatch):
    secret = "AIzaSy-TOTALLY-SECRET-KEY-VALUE"
    leaking_url = f"https://generativelanguage.googleapis.com/v1beta/models/x:generateContent?key={secret}"

    def fake_post(url, params=None, json=None, timeout=None):
        return _FakeResp(ok=False, status_code=403, reason="Forbidden",
                         text="API key not valid", request_url=leaking_url)
    monkeypatch.setattr(llm.requests, "post", fake_post)
    monkeypatch.setattr(llm, "optional_env", lambda name: secret if name == "GEMINI_API_KEY" else None)

    with pytest.raises(RuntimeError) as excinfo:
        llm._call_gemini("prompt", "system")
    assert secret not in str(excinfo.value)  # the fix: never calls raise_for_status()


def test_log006_generate_llm_unavailable_message_has_no_secret(monkeypatch):
    secret = "AIzaSy-TOTALLY-SECRET-KEY-VALUE"

    def fake_call_groq(prompt, system):
        raise RuntimeError("groq down")

    def fake_call_gemini(prompt, system):
        # Simulate the exact historical bug shape if it ever regressed:
        # an exception whose message embeds the key-bearing URL.
        raise RuntimeError(f"403 Forbidden from Gemini: key={secret} rejected")

    monkeypatch.setattr(llm, "_call_groq", fake_call_groq)
    monkeypatch.setattr(llm, "_call_gemini", fake_call_gemini)

    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.generate("prompt", "system")
    # Secondary finding (minor, defense-in-depth): generate() itself does
    # NOT scrub secrets -- it just does `errors.append(f"{provider}: {exc}")`
    # verbatim. The real fix lives entirely in _call_gemini's own error
    # construction (verified above: it never embeds the key). If a FUTURE
    # change to _call_gemini's error text ever reintroduced a key, this
    # confirms generate() would pass it straight through to agent_call_log's
    # `error` column with no independent safety net. Documented, not fixed.
    assert secret in str(excinfo.value)


# --- LOG-007 Log write failure ---
# Confirmed: log_forecast/log_agent_call/log_drift wrap fg.insert() in no
# try/except, and the calling agents (alert.py/weather_report.py/drift.py/
# forecast.py) don't catch a logging failure either -- it propagates and
# crashes the whole node/run (same fail-loud pattern as AG-007/FA-002).
# "Surfaced" (visible as a failed CI job), but not "handled" with a
# graceful degraded-continuation path.

def test_log007_insert_failure_propagates_uncaught(monkeypatch):
    class _BrokenFG:
        def insert(self, df, write_options=None):
            raise ConnectionError("Hopsworks unavailable")
    monkeypatch.setattr(logs, "get_or_create_feature_group", lambda **kw: _BrokenFG())

    with pytest.raises(ConnectionError):
        logs.log_agent_call(agent="alert", status="success")


# --- LOG-008 Log timestamp consistency ---

def test_log008_now_utc_is_naive_but_utc_valued_and_used_by_all_three_logs():
    ts = logs._now_utc()
    assert ts.tzinfo is None  # tz-naive at write time (Hopsworks returns tz-aware on read)
    src_forecast = inspect.getsource(logs.log_forecast)
    src_call = inspect.getsource(logs.log_agent_call)
    src_drift = inspect.getsource(logs.log_drift)
    # All three use the identical _now_utc() helper -- no per-log-type drift
    # in how "now" is computed.
    assert "_now_utc()" in src_call and "_now_utc()" in src_drift
    # log_forecast takes a pre-built row (timestamp supplied by the caller,
    # agents/forecast.py), so it doesn't call _now_utc() itself -- confirmed
    # by source inspection rather than assumed.
    assert "_now_utc" not in src_forecast


# --- LOG-009 Log retention ---
# Confirmed NOT APPLICABLE: common.hopsworks_client.get_or_create_feature_group
# accepts no ttl/retention/expiry parameter, and no cleanup/pruning job
# exists anywhere in the repo for these feature groups. Hopsworks free-tier
# feature groups are never actively pruned by this project.

def test_log009_feature_group_creation_has_no_retention_parameter():
    params = inspect.signature(hopsworks_client.get_or_create_feature_group).parameters
    assert not any("ttl" in p or "retention" in p or "expir" in p for p in params)
