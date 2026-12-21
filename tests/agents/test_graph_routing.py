"""AG-001..AG-009: LangGraph/shared-graph tests.

Architecture note (see agents/graph.py's module docstring): every run is a
fresh GitHub Actions process. There is no in-memory checkpointer persisting
state *across* runs -- state is reloaded from Hopsworks at the start of each
run and written back via each agent's log at the end. Tests here judge
AG-006/AG-008 against that model, not a long-running-server assumption.
"""
from __future__ import annotations

import pandas as pd
import pytest

from agents import graph


def _history_df():
    return pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=3, freq="h")})


# --- AG-001 Graph compilation ---

def test_ag001_graph_compiles_with_expected_nodes():
    app = graph.build_graph()
    nodes = set(app.get_graph().nodes.keys())
    assert {"forecast", "alert", "drift", "weather_report", "__start__", "__end__"} <= nodes


# --- AG-002 Node execution ---

def test_ag002_forecast_node_returns_required_updates(monkeypatch):
    fake_result = {
        "history": _history_df(), "timestamp": pd.Timestamp("2026-01-01"),
        "target_timestamp": pd.Timestamp("2026-01-02"), "forecasts": {"aqi": {"value": 50}},
        "stale": False, "staleness_hours": 0.0,
    }
    monkeypatch.setattr(graph.forecast, "run", lambda history, run_id=None: fake_result)
    out = graph._forecast_node({})
    assert set(out) == {"history", "timestamp", "target_timestamp", "forecasts", "stale", "staleness_hours"}


def test_ag002_alert_node_returns_required_updates(monkeypatch):
    fake_result = {"triggered": [("aqi", "hazardous")], "alerts": {"general_public": "x"},
                    "providers": {"general_public": "groq"}, "new_alert": True, "calls": []}
    monkeypatch.setattr(graph.alert, "run", lambda forecasts, ts, tgt, run_id=None: fake_result)
    out = graph._alert_node({"forecasts": {}, "timestamp": 1, "target_timestamp": 2})
    assert out == {
        "triggered": fake_result["triggered"], "alerts": fake_result["alerts"],
        "alert_providers": fake_result["providers"], "new_alert": True,
        "alert_calls": fake_result["calls"],
    }


def test_ag002_drift_node_returns_required_updates(monkeypatch):
    fake_result = {"triggered": [], "dispatched": False, "results": {}, "team_alert": None}
    monkeypatch.setattr(graph.drift, "run", lambda history, run_id=None: fake_result)
    out = graph._drift_node({"history": _history_df()})
    assert out == {
        "drift_triggered": [], "drift_dispatched": False, "drift_results": {}, "drift_team_alert": None,
    }


def test_ag002_weather_report_node_returns_required_updates(monkeypatch):
    fake_result = {"report": "hello", "provider": "groq", "latency_ms": 12.3, "status": "success"}
    monkeypatch.setattr(graph.weather_report, "run", lambda forecasts, tgt, alerts, run_id=None: fake_result)
    out = graph._weather_report_node({"forecasts": {}, "target_timestamp": 1, "alerts": {}})
    assert out == {
        "report": "hello", "report_provider": "groq",
        "report_latency_ms": 12.3, "report_status": "success",
    }


# --- AG-003 State schema validation ---
# AgentState is a `TypedDict(total=False)`: a purely static-typing construct
# with NO runtime enforcement. Confirmed behavior: a node that indexes a
# required key with `state["key"]` (alert/drift/weather_report nodes) raises
# a plain KeyError if the upstream node didn't populate it -- there is no
# validation layer and no documented default for those. Only
# `_route_after_drift` uses `state.get(...)`, which *does* default missing
# `force_report`/`new_alert` to falsy. Both behaviors are verified below.

def test_ag003_missing_required_key_raises_keyerror_not_silently_handled():
    with pytest.raises(KeyError):
        graph._alert_node({"timestamp": 1, "target_timestamp": 2})  # no "forecasts"


def test_ag003_routing_keys_default_via_get():
    # force_report/new_alert absent entirely -> treated as falsy, not an error.
    assert graph._route_after_drift({}) == "end"


# --- AG-004 State handoff ---

def test_ag004_forecast_output_flows_to_alert_and_weather_report(monkeypatch):
    captured = {}
    forecasts = {"aqi": {"value": 10}}
    ts, tgt = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")

    monkeypatch.setattr(graph.forecast, "run", lambda history, run_id=None: {
        "history": _history_df(), "timestamp": ts, "target_timestamp": tgt, "forecasts": forecasts,
        "stale": False, "staleness_hours": 0.0,
    })

    def fake_alert_run(fcs, timestamp, target_timestamp, run_id=None):
        captured["alert_saw"] = (fcs, timestamp, target_timestamp)
        return {"triggered": [], "alerts": {}, "providers": {}, "new_alert": False, "calls": []}
    monkeypatch.setattr(graph.alert, "run", fake_alert_run)
    monkeypatch.setattr(graph.drift, "run", lambda history, run_id=None: {
        "triggered": [], "dispatched": False, "results": {}, "team_alert": None,
    })

    def fake_wr_run(fcs, target_timestamp, alerts, run_id=None):
        captured["wr_saw"] = (fcs, target_timestamp, alerts)
        return {"report": "r", "provider": "template", "latency_ms": 0.0, "status": "template"}
    monkeypatch.setattr(graph.weather_report, "run", fake_wr_run)

    final_state = graph.run(force_report=True)

    assert captured["alert_saw"] == (forecasts, ts, tgt)
    assert captured["wr_saw"][0] == forecasts
    assert captured["wr_saw"][1] == tgt
    assert final_state["forecasts"] == forecasts
    assert final_state["report"] == "r"


# --- AG-005 Conditional routing ---

@pytest.mark.parametrize("force_report,new_alert,expected", [
    (False, False, "end"),
    (True, False, "weather_report"),
    (False, True, "weather_report"),
    (True, True, "weather_report"),
])
def test_ag005_route_after_drift(force_report, new_alert, expected):
    state = {"force_report": force_report, "new_alert": new_alert}
    assert graph._route_after_drift(state) == expected


# --- AG-006 State persistence (judged against the "reload from Hopsworks
# each run" model -- there is no multi-run in-memory checkpointer to test) ---

def test_ag006_no_checkpointer_is_configured():
    # build_graph() calls .compile() with no checkpointer argument, so
    # langgraph holds no state between separate run() calls -- by design,
    # state is meant to come from Hopsworks reads inside each node, not an
    # in-memory store. We confirm compile() accepts/needs no checkpointer
    # and that two independent run() calls don't see each other's state.
    from agents.graph import AgentState  # noqa: F401 -- confirms import path stable
    import inspect
    src = inspect.getsource(graph.build_graph)
    assert "checkpointer" not in src


def test_ag006_two_runs_do_not_share_state(monkeypatch):
    calls = {"n": 0}

    def fake_forecast_run(history, run_id=None):
        calls["n"] += 1
        return {
            "history": _history_df(), "timestamp": pd.Timestamp("2026-01-01"),
            "target_timestamp": pd.Timestamp("2026-01-02"),
            "forecasts": {"run": calls["n"]},  # differs each call
            "stale": False, "staleness_hours": 0.0,
        }
    monkeypatch.setattr(graph.forecast, "run", fake_forecast_run)
    monkeypatch.setattr(graph.alert, "run", lambda f, t, tt, run_id=None: {
        "triggered": [], "alerts": {}, "providers": {}, "new_alert": False, "calls": []})
    monkeypatch.setattr(graph.drift, "run", lambda h, run_id=None: {
        "triggered": [], "dispatched": False, "results": {}, "team_alert": None})

    first = graph.run(force_report=False)
    second = graph.run(force_report=False)
    # Each run() builds a brand-new graph and starts from an empty input
    # state -- the second run must not inherit the first run's forecasts.
    assert first["forecasts"] == {"run": 1}
    assert second["forecasts"] == {"run": 2}


# --- AG-007 Node failure handling ---
# Confirmed finding: graph.py wraps no node in try/except and
# build_graph()/run() define no error-recovery edge. An exception raised
# inside any node propagates out of app.invoke() uncaught -- the whole
# process crashes. There is no "defined recovery path"; the only recovery
# is GitHub Actions marking the job failed. Documented here, not fixed
# (out of this agent's scope).

def test_ag007_node_exception_propagates_uncaught(monkeypatch):
    def boom(history, run_id=None):
        raise RuntimeError("simulated forecast failure")
    monkeypatch.setattr(graph.forecast, "run", boom)

    with pytest.raises(RuntimeError, match="simulated forecast failure"):
        graph.run(force_report=False)


# --- AG-008 Duplicate run protection ---
# Confirmed via code reading (agents/graph.py, agents/logs.py) and a repo
# grep for run_id/correlation/idempot/dedup patterns: there is no run
# identifier generated or checked anywhere in the agent pipeline. Two
# identical scheduled invocations both execute every node and every log
# write in full -- NOT IMPLEMENTED, not a bug per se (GitHub Actions'
# `schedule` trigger doesn't naturally double-fire), but worth flagging
# since workflow_dispatch + schedule running close together could.

def test_ag008_duplicate_invocations_both_execute_fully(monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(graph.forecast, "run", lambda history, run_id=None: calls.__setitem__("n", calls["n"] + 1) or {
        "history": _history_df(), "timestamp": pd.Timestamp("2026-01-01"),
        "target_timestamp": pd.Timestamp("2026-01-02"), "forecasts": {},
        "stale": False, "staleness_hours": 0.0,
    })
    monkeypatch.setattr(graph.alert, "run", lambda f, t, tt, run_id=None: {
        "triggered": [], "alerts": {}, "providers": {}, "new_alert": False, "calls": []})
    monkeypatch.setattr(graph.drift, "run", lambda h, run_id=None: {
        "triggered": [], "dispatched": False, "results": {}, "team_alert": None})

    graph.run(force_report=False)
    graph.run(force_report=False)
    # Fixed since this gap was documented: each run() invocation now gets its
    # own run_id (AG-008/009/FA-005/WR-010/DA-009/LOG-005), so the two runs
    # ARE now distinguishable after the fact -- but that's traceability, not
    # dedup. Nothing stops both from still executing every node in full; a
    # genuine duplicate-run guard (skip/merge a second concurrent invocation)
    # remains NOT IMPLEMENTED, deliberately out of scope for this fix.
    assert calls["n"] == 2  # no dedup -- both "scheduled runs" executed in full


# --- AG-009 Execution trace ---

def test_ag009_final_state_exposes_inspectable_run_data(monkeypatch):
    ts, tgt = pd.Timestamp("2026-01-01T00:00:00"), pd.Timestamp("2026-01-02T00:00:00")
    seen_run_ids = {}

    def fake_forecast_run(history, run_id=None):
        seen_run_ids["forecast"] = run_id
        return {"history": _history_df(), "timestamp": ts, "target_timestamp": tgt, "forecasts": {"aqi": {"value": 1}},
                "stale": False, "staleness_hours": 0.0}
    monkeypatch.setattr(graph.forecast, "run", fake_forecast_run)

    def fake_alert_run(f, t, tt, run_id=None):
        seen_run_ids["alert"] = run_id
        return {"triggered": [], "alerts": {}, "providers": {}, "new_alert": False, "calls": []}
    monkeypatch.setattr(graph.alert, "run", fake_alert_run)

    def fake_drift_run(h, run_id=None):
        seen_run_ids["drift"] = run_id
        return {"triggered": [], "dispatched": False, "results": {}, "team_alert": None}
    monkeypatch.setattr(graph.drift, "run", fake_drift_run)

    final_state = graph.run(force_report=False)
    # Node order is fixed by the graph's edges (forecast->alert->drift->...)
    # and each log row (forecast_ledger/agent_call_log/drift_log) carries
    # its own timestamp, so a run was already reconstructable after the fact
    # by timestamp alone -- but until this fix there was no single run-id
    # field tying those rows together inside one run (AG-008/009, FA-005/006,
    # WR-010, DA-009, LOG-005). Fixed: agents/graph.py's run() now generates
    # one run_id per invocation and threads it into every node, so all three
    # Hopsworks logs for one run now share a single real identifier.
    assert final_state["timestamp"] == ts
    assert final_state["target_timestamp"] == tgt
    assert isinstance(final_state["run_id"], str) and final_state["run_id"]
    # Every node received the SAME run_id this run generated -- that's the
    # actual fix, not just a field existing on the final state.
    assert seen_run_ids == {
        "forecast": final_state["run_id"], "alert": final_state["run_id"], "drift": final_state["run_id"],
    }
