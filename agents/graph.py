"""Phase 6: wires the 4 agents into one LangGraph graph.

State model: every run is a fresh process (a GitHub Actions job), so
"shared state between runs" means state is reloaded from Hopsworks at the
start of a run (Forecast Agent reads the feature group; Drift Agent reads
the Forecast Ledger and drift_log) and written back at the end (each
agent's log). There is no LangGraph checkpointer persisting state *across*
runs -- only this one run's state flows between nodes in memory, via the
plain StateGraph below.

Graph shape: forecast -> alert -> drift -> (conditional) weather_report.
The Weather Report Agent only runs if this run forced it (the daily
workflow's "forced Weather Report run") or the Alert Agent produced a
genuinely new alert this run (per the brief: "invoked once/day and
immediately after any new alert") -- otherwise the run ends after drift,
since re-generating a report every single hour would be noise.

Run as a script: `.venv/Scripts/python.exe -m agents.graph` (hourly-style
run, i.e. force_report=False -- weather_report only runs if an alert fired).
"""
from __future__ import annotations

import uuid
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from agents import alert, drift, forecast, weather_report


class AgentState(TypedDict, total=False):
    run_id: str
    history: pd.DataFrame
    timestamp: pd.Timestamp
    target_timestamp: pd.Timestamp
    forecasts: dict
    stale: bool
    staleness_hours: float
    triggered: list
    alerts: dict
    alert_providers: dict
    alert_calls: list
    new_alert: bool
    force_report: bool
    report: str
    report_provider: str
    report_latency_ms: float
    report_status: str
    drift_triggered: list
    drift_dispatched: bool
    drift_results: dict
    drift_team_alert: dict | None


def _forecast_node(state: AgentState) -> dict:
    result = forecast.run(state.get("history"), run_id=state.get("run_id"))
    return {
        "history": result["history"],
        "timestamp": result["timestamp"],
        "target_timestamp": result["target_timestamp"],
        "forecasts": result["forecasts"],
        "stale": result["stale"],
        "staleness_hours": result["staleness_hours"],
    }


def _alert_node(state: AgentState) -> dict:
    result = alert.run(state["forecasts"], state["timestamp"], state["target_timestamp"], run_id=state.get("run_id"))
    return {
        "triggered": result["triggered"], "alerts": result["alerts"],
        "alert_providers": result["providers"], "new_alert": result["new_alert"],
        "alert_calls": result["calls"],
    }


def _drift_node(state: AgentState) -> dict:
    result = drift.run(state["history"], run_id=state.get("run_id"))
    return {
        "drift_triggered": result["triggered"], "drift_dispatched": result["dispatched"],
        "drift_results": result["results"], "drift_team_alert": result["team_alert"],
    }


def _weather_report_node(state: AgentState) -> dict:
    result = weather_report.run(state["forecasts"], state["target_timestamp"], state.get("alerts"), run_id=state.get("run_id"))
    return {
        "report": result["report"], "report_provider": result["provider"],
        "report_latency_ms": result["latency_ms"], "report_status": result["status"],
    }


def _route_after_drift(state: AgentState) -> str:
    if state.get("force_report") or state.get("new_alert"):
        return "weather_report"
    return "end"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast", _forecast_node)
    graph.add_node("alert", _alert_node)
    graph.add_node("drift", _drift_node)
    graph.add_node("weather_report", _weather_report_node)

    graph.set_entry_point("forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "drift")
    graph.add_conditional_edges("drift", _route_after_drift, {"weather_report": "weather_report", "end": END})
    graph.add_edge("weather_report", END)
    return graph.compile()


def run(force_report: bool = False) -> AgentState:
    app = build_graph()
    return app.invoke({"force_report": force_report, "run_id": str(uuid.uuid4())})


if __name__ == "__main__":
    import sys

    # Phase 7's daily workflow calls this with --force-report (after
    # training) so the Weather Report Agent runs regardless of whether an
    # alert fired this run; the hourly workflow calls it with no args.
    force_report = "--force-report" in sys.argv

    final_state = run(force_report=force_report)
    print("\n=== Run summary ===")
    print(f"run_id={final_state.get('run_id')}  "
          f"new_alert={final_state.get('new_alert')}  "
          f"drift_triggered={final_state.get('drift_triggered')}  "
          f"report_produced={'report' in final_state}")

    # Phase 8: write this run's state into the static JSON the dashboard
    # reads -- entirely from what's already in memory, no extra Hopsworks
    # reads (see dashboard/export_data.py's module docstring for why).
    from dashboard.export_data import export_run
    export_run(final_state)
