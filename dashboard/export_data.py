"""Phase 8: exports the pipeline's results into the static JSON (and copied
image) files the React dashboard reads via plain `fetch()`.

Two entry points, called from the two places real results exist:

- `export_run(state)` -- called from agents/graph.py's __main__, right
  after a hourly/daily agent run. Writes only from the in-memory LangGraph
  state that run already produced -- no extra Hopsworks reads, because the
  forecast/alert/report/drift data was never persisted anywhere queryable
  as readable text (forecast_ledger/drift_log store numbers, not the LLM's
  prose; agent_call_log stores call metadata, not the alert/report text
  itself -- see agents/logs.py). This is the one place that text exists.

- `export_training_artifacts()` -- called from training/run_training.py's
  main(), right after promotion. Reads the freshly-written, but gitignored
  and CI-ephemeral, artifacts/metrics/*.csv + artifacts/shap/* and turns
  them into files this repo actually commits, before the CI runner (and
  its artifacts/ directory) disappears at the end of the job.

Both write into dashboard/public/data/ -- Vite copies `public/` verbatim
into the built site, so these are served as-is, and the workflow commits
them back to `main` so the dashboard's data updates each run.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd

from common.config import METRICS
from training.promote import ALL_METRICS

DASHBOARD_DIR = Path(__file__).resolve().parent
DATA_DIR = DASHBOARD_DIR / "public" / "data"
SHAP_DIR = DATA_DIR / "shap"

ARTIFACTS_DIR = DASHBOARD_DIR.parent / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
MODELS_DIR = ARTIFACTS_DIR / "models"
SHAP_SRC_DIR = ARTIFACTS_DIR / "shap"

MAX_ALERT_HISTORY = 20
MAX_AGENT_ACTIVITY_HISTORY = 50
MAX_DRIFT_EVENT_HISTORY = 100
RECENT_HISTORY_HOURS = 72


def _iso(ts) -> str | None:
    if ts is None:
        return None
    return pd.Timestamp(ts).isoformat()


def _sanitize_nan(obj):
    """Replace non-finite floats (NaN/Infinity/-Infinity) with None.

    Python's json.dumps emits bare NaN/Infinity tokens by default, which
    are not valid JSON -- the browser's JSON.parse() throws on them, which
    previously took down an entire exported object (e.g. a NaN precipitation
    forecast broke every metric card, not just precipitation).
    """
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nan(v) for v in obj]
    return obj


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _sanitize_nan(data)
    path.write_text(json.dumps(data, indent=2, default=float, allow_nan=False), encoding="utf-8")


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


# --- export_run: from agents/graph.py's final LangGraph state ---

def _recent_series(history: pd.DataFrame, metric: str, cutoff: pd.Timestamp) -> list[dict]:
    # `history` is agents/forecast.py's already-in-memory lahore_engineered_features
    # read -- slicing a sparkline's worth of it here costs nothing extra.
    col = f"{metric}_value"
    recent = history.loc[history["timestamp"] > cutoff, ["timestamp", col]].dropna()
    return [{"t": _iso(row.timestamp), "v": getattr(row, col)} for row in recent.itertuples()]


def _export_forecast(state: dict) -> None:
    history = state.get("history")
    # Derive the cutoff from history's own (possibly tz-aware) timestamp
    # column, not state["timestamp"] (always tz-naive, per agents/logs.py's
    # _now_utc) -- agents/drift.py already learned this lesson the hard way
    # (_recently_triggered's docstring): comparing a naive and an aware
    # Timestamp raises instead of coercing, and a live fg.read() can come
    # back tz-aware. This crashed every hourly run in production until fixed.
    cutoff = history["timestamp"].max() - pd.Timedelta(hours=RECENT_HISTORY_HOURS) if history is not None else None

    metrics = {}
    for metric in METRICS:
        result = state["forecasts"][metric]
        metrics[metric] = {
            "value": result["value"],
            "family": result["family"],
            "model_version": result["model_version"],
            "recent": _recent_series(history, metric, cutoff) if history is not None else [],
        }
    # Wind direction and rain probability are "wind"/"precipitation"'s
    # second sub-component (brief: "Wind (speed and direction)",
    # "Precipitation (mm and rain probability)") -- surfaced on those same
    # cards rather than as 2 more top-level metric cards.
    wd = state["forecasts"].get("wind_direction")
    if wd is not None:
        metrics["wind"]["direction_degrees"] = wd["value"]
        metrics["wind"]["direction_family"] = wd["family"]
        metrics["wind"]["direction_model_version"] = wd["model_version"]
    metrics["precipitation"]["rain_probability_pct"] = state["forecasts"]["precipitation"].get("rain_probability_pct")

    _write_json(DATA_DIR / "forecast.json", {
        "generated_at": _iso(state["timestamp"]),
        "target_timestamp": _iso(state["target_timestamp"]),
        "stale": state.get("stale", False),
        "staleness_hours": state.get("staleness_hours"),
        "run_id": state.get("run_id"),
        "metrics": metrics,
    })


def _export_drift(state: dict) -> None:
    """Writes both the latest snapshot (current per-metric status, shown in
    DriftPanel's table) and a rolling `events` history (brief: "show drift
    events" -- plural; until now only the single latest check was ever kept,
    same class of gap the Agent Call Log panel closed for failed LLM calls).
    `events` accumulates the same way agent_activity.json does: read what's
    already committed, prepend this run's events, cap the length -- no extra
    Hopsworks read, drift_log already has the full history if a deeper
    backfill is ever needed."""
    results = state.get("drift_results") or {}
    metrics = {}
    for metric in METRICS:
        r = results.get(metric, {})
        metrics[metric] = {"data_drift": r.get("data_drift"), "model_drift": r.get("model_drift")}

    triggered = [[m, t] for m, t, _ in state.get("drift_triggered", [])]
    generated_at = _iso(state["timestamp"])

    new_events = [
        {
            "generated_at": generated_at, "metric": metric, "drift_type": drift_type,
            "statistic": check["statistic"], "threshold": check["threshold"],
            "triggered": True, "action": "triggered_training" if state.get("drift_dispatched") else "logged",
        }
        for metric, drift_type, check in state.get("drift_triggered", [])
    ]

    path = DATA_DIR / "drift.json"
    previous = _read_json(path, {})
    events = new_events + previous.get("events", [])

    _write_json(path, {
        "generated_at": generated_at,
        "metrics": metrics,
        "triggered": triggered,
        "dispatched_training": bool(state.get("drift_dispatched")),
        "team_alert": state.get("drift_team_alert"),
        "events": events[:MAX_DRIFT_EVENT_HISTORY],
    })


def _export_report(state: dict) -> None:
    # Only overwrite when this run actually produced one (hourly runs with
    # no new alert skip the Weather Report node entirely) -- otherwise the
    # dashboard would blank out a perfectly good report every quiet hour.
    if "report" not in state:
        return
    _write_json(DATA_DIR / "report.json", {
        "generated_at": _iso(state["timestamp"]),
        "target_timestamp": _iso(state["target_timestamp"]),
        "text": state["report"],
        "provider": state.get("report_provider"),
    })


def _export_alerts(state: dict) -> None:
    # Same rule as the report: only append when a new alert actually fired
    # this run. Keeps a rolling history (most recent first), capped so the
    # committed JSON file doesn't grow without bound.
    if not state.get("new_alert"):
        return
    path = DATA_DIR / "alerts.json"
    history = _read_json(path, [])
    history.insert(0, {
        "generated_at": _iso(state["timestamp"]),
        "target_timestamp": _iso(state["target_timestamp"]),
        "triggered": [[m, lvl] for m, lvl in state.get("triggered", [])],
        "alerts": state.get("alerts", {}),
        "providers": state.get("alert_providers", {}),
    })
    _write_json(path, history[:MAX_ALERT_HISTORY])


def _export_agent_activity(state: dict) -> None:
    """Rolling history of every real LLM call attempt this run made (Alert,
    Weather Report, and Drift's team-notify -- the only 3 places
    common.llm.generate() is ever called), built entirely from this run's
    in-memory state -- no extra Hopsworks read, same "nothing queryable as
    readable text anywhere else" reasoning as _export_alerts. Satisfies the
    brief's dashboard requirement for an Agent Activity panel showing
    "failed agent calls", which until now was only inferable indirectly
    from an alert's own per-audience provider tag."""
    run_id = state.get("run_id")
    new_entries = [
        {"generated_at": _iso(state["timestamp"]), "agent": c["agent"], "audience": c.get("audience"),
         "provider": c["provider"], "status": c["status"], "latency_ms": c.get("latency_ms"),
         "metric": c.get("metric"), "threshold": c.get("threshold"), "run_id": run_id}
        for c in state.get("alert_calls", [])
    ]
    if "report_status" in state:
        new_entries.append({
            "generated_at": _iso(state["timestamp"]), "agent": "weather_report", "audience": None,
            "provider": state.get("report_provider"), "status": state["report_status"],
            "latency_ms": state.get("report_latency_ms"), "metric": None, "threshold": None,
            "run_id": run_id,
        })
    team_alert = state.get("drift_team_alert")
    if team_alert:
        new_entries.append({
            "generated_at": _iso(state["timestamp"]), "agent": "drift", "audience": "team",
            "provider": team_alert.get("provider"), "status": team_alert.get("status"),
            "latency_ms": team_alert.get("latency_ms"), "metric": None, "threshold": None,
            "run_id": run_id,
        })
    if not new_entries:
        return

    path = DATA_DIR / "agent_activity.json"
    history = _read_json(path, [])
    history = new_entries[::-1] + history  # most recent first, same order as alerts.json
    _write_json(path, history[:MAX_AGENT_ACTIVITY_HISTORY])


def export_run(state: dict) -> None:
    _export_forecast(state)
    _export_drift(state)
    _export_report(state)
    _export_alerts(state)
    _export_agent_activity(state)
    print(f"dashboard/export_data: wrote run data to {DATA_DIR}")


# --- export_training_artifacts: from training/run_training.py, local files only ---

_FAMILY_FILES = {"classical": "classical.csv", "statistical": "statistical.csv", "deep": "deep.csv"}
_FAMILY_CANDIDATE_ROW = {"classical": "classical_best", "statistical": "sarimax", "deep": "lstm"}


def _baseline_rows() -> pd.DataFrame:
    from training.data import load_train_val_test
    from training.metrics import baseline_predict, circular_score, from_circular_components, score_long

    data = load_train_val_test()
    rows = [score_long(data["y_val"], baseline_predict(data["X_val"]), "baseline", "val")]
    rows.append(score_long(data["y_test"], baseline_predict(data["X_test"]), "baseline", "test"))

    # wind_direction isn't in common.config.METRICS -- it's circular, so it
    # needs its own sin/cos-based persistence baseline rather than
    # baseline_predict's plain subtraction (same reasoning as
    # training/promote.py's wind_direction_baseline_val_r2, mirrored here
    # for the full rmse/mae/r2/n row rather than just r2).
    for split in ("val", "test"):
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        baseline_deg = from_circular_components(X["wind_direction_sin"], X["wind_direction_cos"])
        scored = circular_score(y["target_wind_direction"], baseline_deg)
        if scored:
            rows.append(pd.DataFrame([{"model": "baseline", "split": split, "metric": "wind_direction", **scored}]))
    return pd.concat(rows, ignore_index=True)


def _model_metrics_table() -> dict:
    frames = [_baseline_rows()]
    for family, filename in _FAMILY_FILES.items():
        path = METRICS_DIR / filename
        if path.exists():
            frames.append(pd.read_csv(path))
    all_rows = pd.concat(frames, ignore_index=True)

    winners_path = MODELS_DIR / "classical" / "winners.json"
    classical_winners = json.loads(winners_path.read_text()) if winners_path.exists() else {}

    metrics_out = {}
    # ALL_METRICS = METRICS + ["wind_direction"] (training/promote.py) --
    # wind_direction is promoted and compared exactly like the other 6, so
    # its model-vs-baseline chart belongs on the dashboard too; it was
    # missing until now simply because this loop never looked past METRICS.
    for metric in ALL_METRICS:
        sub = all_rows[all_rows["metric"] == metric]
        models = {}
        for model_name, g in sub.groupby("model"):
            entry = {}
            for _, row in g.iterrows():
                entry[row["split"]] = {"rmse": row["rmse"], "mae": row["mae"], "r2": row["r2"], "n": int(row["n"])}
            models[model_name] = entry

        # Winning family per FAMILY_CANDIDATE_ROW, by val R^2 (same rule as training/promote.py).
        candidates = {fam: models.get(row)["val"]["r2"] for fam, row in _FAMILY_CANDIDATE_ROW.items()
                      if row in models and "val" in models[row]}
        baseline_r2 = models.get("baseline", {}).get("val", {}).get("r2")
        winner_family = max(candidates, key=candidates.get) if candidates else None
        beats_baseline = winner_family is not None and baseline_r2 is not None and candidates[winner_family] > baseline_r2

        metrics_out[metric] = {
            "models": models,
            "winner_family": winner_family if beats_baseline else "baseline",
            "winner_detail": classical_winners.get(metric) if winner_family == "classical" and beats_baseline else None,
        }
    return metrics_out


def _export_shap() -> None:
    if not SHAP_SRC_DIR.exists():
        return
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    for png in SHAP_SRC_DIR.glob("*_summary.png"):
        shutil.copy(png, SHAP_DIR / png.name)
    notes_path = SHAP_SRC_DIR / "notes.txt"
    if notes_path.exists():
        notes = {}
        for line in notes_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                metric, text = line.split(":", 1)
                notes[metric.strip()] = text.strip()
        _write_json(SHAP_DIR / "notes.json", notes)


def export_training_artifacts() -> None:
    _write_json(DATA_DIR / "model_metrics.json", {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "metrics": _model_metrics_table(),
    })
    _export_shap()
    print(f"dashboard/export_data: wrote training artifacts to {DATA_DIR}")
