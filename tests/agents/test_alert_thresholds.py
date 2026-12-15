"""AA-001..AA-012: Alert Agent tests.

Hazard detection is fixed-rule (agents/config.py), never LLM-decided --
`classify_metric` is tested directly for every boundary. `agents.alert.run`
is tested with `common.llm.generate` monkeypatched (never a real Groq/Gemini
call) to cover audience phrasing, dedup, and audit-trail behavior.
"""
from __future__ import annotations

import pytest

from agents import alert
from agents.config import ALERT_THRESHOLDS, AUDIENCE_RELEVANCE, AUDIENCES, classify_metric
from common.llm import LLMUnavailable


# --- AA-001 AQI hazard boundary ---

@pytest.mark.parametrize("value,expected", [
    (99, None), (100, "unhealthy_sensitive"), (149, "unhealthy_sensitive"),
    (150, "unhealthy"), (299, "unhealthy"), (300, "hazardous"), (500, "hazardous"),
])
def test_aa001_aqi_boundaries(value, expected):
    assert classify_metric("aqi", value) == expected


# --- AA-002 Temperature hazard boundary (hot side + cold side) ---

@pytest.mark.parametrize("value,expected", [
    (39.9, None), (40, "hot"), (44, "hot"), (45, "extreme_heat"), (50, "extreme_heat"),
    (5.1, None), (5, "cold"), (1, "cold"), (0, "extreme_cold"), (-10, "extreme_cold"),
])
def test_aa002_temperature_boundaries(value, expected):
    assert classify_metric("temperature", value) == expected


# --- AA-003 Precipitation hazard boundary ---

@pytest.mark.parametrize("value,expected", [
    (9.9, None), (10, "heavy"), (24, "heavy"), (25, "extreme"), (40, "extreme"),
])
def test_aa003_precipitation_boundaries(value, expected):
    assert classify_metric("precipitation", value) == expected


# --- AA-004 Humidity hazard boundary ---
# The project DOES define a humidity rule (agents/config.py ALERT_THRESHOLDS
# has a single "high" level at 85) -- applicable, not N/A.

@pytest.mark.parametrize("value,expected", [
    (84.9, None), (85, "high"), (100, "high"),
])
def test_aa004_humidity_boundaries(value, expected):
    assert classify_metric("humidity", value) == expected


# --- AA-005 UV hazard boundary ---

@pytest.mark.parametrize("value,expected", [
    (7.9, None), (8, "high"), (10.9, "high"), (11, "extreme"), (14, "extreme"),
])
def test_aa005_uv_boundaries(value, expected):
    assert classify_metric("uv_index", value) == expected


# --- AA-006 Wind hazard boundary ---
# Only wind SPEED has a threshold table; wind DIRECTION has no alert rule at
# all (it's excluded from common.config.METRICS / ALERT_THRESHOLDS entirely
# -- see agents/forecast.py's comment "wind direction ... has no alert
# threshold of its own"). The "direction" half of AA-006 is NOT IMPLEMENTED.

@pytest.mark.parametrize("value,expected", [
    (49.9, None), (50, "strong"), (74, "strong"), (75, "storm"), (100, "storm"),
])
def test_aa006_wind_speed_boundaries(value, expected):
    assert classify_metric("wind", value) == expected


def test_aa006_wind_direction_has_no_threshold_rule():
    assert "wind_direction" not in ALERT_THRESHOLDS


# --- AA-007 Safe condition / false alert ---

def test_aa007_all_safe_values_produce_no_alert(monkeypatch):
    logged = []
    monkeypatch.setattr(alert, "log_agent_call", lambda **kw: logged.append(kw))
    forecasts = {
        "aqi": {"value": 40}, "temperature": {"value": 25}, "precipitation": {"value": 0},
        "humidity": {"value": 50}, "uv_index": {"value": 3}, "wind": {"value": 10},
    }
    result = alert.run(forecasts, "2026-01-01", "2026-01-02")
    assert result["triggered"] == []
    assert result["new_alert"] is False
    assert result["alerts"] == {}
    assert logged == [{"agent": "alert", "status": "skipped"}]


# --- AA-008 Multiple simultaneous hazards ---

def test_aa008_multiple_hazards_all_generate_without_overwrite(monkeypatch):
    def fake_generate(prompt, system):
        return prompt, "groq"  # echo the prompt back so we can inspect contents
    monkeypatch.setattr(alert, "generate", fake_generate)
    monkeypatch.setattr(alert, "log_agent_call", lambda **kw: None)

    forecasts = {
        "aqi": {"value": 350},          # hazardous -> all audiences
        "temperature": {"value": 46},   # extreme_heat -> all audiences
        "humidity": {"value": 90},      # high -> sensitive_groups, outdoor_workers only
    }
    result = alert.run(forecasts, "ts", "tgt")

    assert sorted(m for m, _ in result["triggered"]) == ["aqi", "humidity", "temperature"]
    assert set(result["alerts"]) == set(AUDIENCES)  # every audience gets its own entry
    # general_public is relevant to aqi/temperature but NOT humidity -- must
    # not be contaminated with the humidity hazard.
    assert "humidity" not in result["alerts"]["general_public"]
    assert "humidity" in result["alerts"]["sensitive_groups"]


# --- AA-009 Audience-specific advice ---

def test_aa009_audience_prompts_are_differentiated(monkeypatch):
    monkeypatch.setattr(alert, "generate", lambda prompt, system: (prompt, "groq"))
    monkeypatch.setattr(alert, "log_agent_call", lambda **kw: None)

    forecasts = {"uv_index": {"value": 9}}  # "high" -> sensitive_groups + outdoor_workers only
    result = alert.run(forecasts, "ts", "tgt")

    assert "general_public" not in result["alerts"]
    assert "uv_index" in result["alerts"]["sensitive_groups"]
    assert "uv_index" in result["alerts"]["outdoor_workers"]
    # Each audience got its own distinct system prompt (checked indirectly
    # via AUDIENCE_RELEVANCE -- the real differentiator).
    assert AUDIENCE_RELEVANCE["high"] == ["sensitive_groups", "outdoor_workers"]


# --- AA-010 Missing metric behavior ---
# Confirmed gap: alert.run() iterates `forecasts.items()`, so a metric that
# is simply ABSENT from the forecasts dict is never evaluated at all -- no
# alert, but also no record that it was unavailable. This is indistinguishable
# from "safe" in the agent's own output/logs. Real finding, documented below.

def test_aa010_missing_metric_is_silently_skipped_not_flagged_unavailable(monkeypatch):
    logged = []
    monkeypatch.setattr(alert, "log_agent_call", lambda **kw: logged.append(kw))
    # uv_index is completely absent (not even present with a null value).
    forecasts = {"aqi": {"value": 10}}
    result = alert.run(forecasts, "ts", "tgt")

    assert result["triggered"] == []  # uv_index never considered
    assert result["new_alert"] is False
    # Confirms there is no "uv_index unavailable" marker anywhere in the
    # returned state or the agent_call_log rows.
    assert not any("uv_index" in str(c) for c in logged)


# --- AA-011 Alert deduplication ---
# Confirmed via code reading: agents/alert.py has no equivalent of
# agents/drift.py's `_recently_triggered` cooldown. Every run that crosses
# a threshold re-generates and re-logs a full alert, even if the identical
# hazard was already alerted on the previous run. NOT IMPLEMENTED.

def test_aa011_identical_alert_is_not_deduplicated_across_runs(monkeypatch):
    call_count = {"n": 0}

    def fake_generate(prompt, system):
        call_count["n"] += 1
        return "alert text", "groq"
    monkeypatch.setattr(alert, "generate", fake_generate)
    monkeypatch.setattr(alert, "log_agent_call", lambda **kw: None)

    forecasts = {"aqi": {"value": 400}}  # "hazardous" -> relevant to all 3 audiences
    alert.run(forecasts, "ts", "tgt")
    after_first = call_count["n"]
    alert.run(forecasts, "ts", "tgt")  # identical condition, second "run"

    # No cooldown/suppression anywhere in alert.py: the second run repeats
    # the exact same number of LLM calls as the first, instead of being
    # reduced/skipped as a dedup policy would require.
    assert call_count["n"] == after_first * 2


# --- AA-012 Alert audit record ---

def test_aa012_audit_fields_present_but_audience_not_a_structured_column(monkeypatch):
    logged = []
    monkeypatch.setattr(alert, "generate", lambda prompt, system: ("the alert text", "groq"))
    monkeypatch.setattr(alert, "log_agent_call", lambda **kw: logged.append(kw))

    forecasts = {"aqi": {"value": 400}}
    alert.run(forecasts, "ts", "tgt")

    assert len(logged) >= 1
    call = logged[0]
    assert call["agent"] == "alert" and call["status"] == "success"
    assert call["provider_used"] == "groq"
    assert "aqi" in call["prompt"] and "hazardous" in call["prompt"]
    assert call["response"] == "the alert text"
    # Rule/metric/value/threshold ARE traceable, but only embedded as free
    # text inside `prompt` -- agents/logs.py's log_agent_call schema has no
    # dedicated metric/threshold/audience columns, and "audience" isn't
    # passed to log_agent_call at all (it only lives in the in-memory
    # `calls` list consumed by the dashboard export, not in the persisted
    # Hopsworks audit table). Confirmed gap.
    assert "audience" not in call
