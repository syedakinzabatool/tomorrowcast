"""Phase 6: Drift Agent.

Two independent checks per metric:
  - data drift: two-sample KS test comparing the last week of live
    `<metric>_value` readings against the training distribution. A low
    p-value means the live distribution has shifted from what the models
    were trained on.
  - model drift: RMSE of recent forecasts (Forecast Ledger predictions
    whose 24h target has since arrived) vs. actuals, compared against the
    test_rmse recorded in the registry model's metadata at promotion time
    (the closest stored analogue to "validation-time error" for an
    already-promoted model).

Either crossing its threshold logs a drift event and (subject to a
cooldown, so one ongoing cause doesn't re-dispatch training every hour)
fires a GitHub Actions `workflow_dispatch` for the daily training
workflow via the GH_PAT secret -- Phase 7 wires up the actual workflow
file this dispatches; until then the dispatch call fails gracefully and
is just logged, never a hard failure for the Drift Agent itself.

Brief: a triggered run must also "alert the team" -- distinct from
logging the drift event itself. `_notify_team` phrases a short internal
ops notice via the same Groq -> Gemini -> deterministic-template chain
the Alert Agent uses for its public-facing alerts, logged the same way
via agent_call_log (agent="drift").

Run as a script: `.venv/Scripts/python.exe -m agents.drift`
"""
from __future__ import annotations

import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp

# See agents/alert.py's identical guard: LLM output can contain characters
# outside Windows' default console codepage.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from agents.config import (
    DATA_DRIFT_P_VALUE,
    DATA_DRIFT_WINDOW_HOURS,
    DRIFT_RETRIGGER_COOLDOWN_HOURS,
    MODEL_DRIFT_MIN_SAMPLES,
    MODEL_DRIFT_RMSE_RATIO,
    MODEL_DRIFT_WINDOW_HOURS,
)
from agents.logs import DRIFT_LOG_VERSION, FORECAST_LEDGER_VERSION, log_agent_call, log_drift
from agents.model_registry import get_promoted_metadata
from common.config import METRICS, optional_env
from common.hopsworks_client import get_feature_store, get_model_registry
from common.llm import LLMUnavailable, generate
from training.data import load_train_val_test

TRAINING_WORKFLOW_FILE = "daily-training.yml"

_TEAM_ALERT_SYSTEM_PROMPT = (
    "You are an internal ops notice writer for the AgentWeather forecasting pipeline "
    "(Lahore, Pakistan). Write a short (2-3 sentence), plain-language internal notice for "
    "the engineering team about detected drift. State which metric(s) drifted, what kind "
    "of drift (data vs. model), and whether extra training was dispatched or only logged. "
    "No markdown, no greeting."
)


def _template_team_alert(triggered_metrics: list[tuple[str, str, dict]], dispatched: bool) -> str:
    """Deterministic fallback -- no LLM involved, mirrors agents/alert.py's
    _template_alert."""
    hazards = "; ".join(f"{metric} ({drift_type} drift)" for metric, drift_type, _ in triggered_metrics)
    action = "extra training was dispatched" if dispatched else "logged only (cooldown active or dispatch unavailable)"
    return f"Drift Agent notice: {hazards} crossed threshold this run; {action}."


def _build_team_alert_prompt(triggered_metrics: list[tuple[str, str, dict]], dispatched: bool) -> str:
    lines = ["Drift Agent run detected the following:"]
    for metric, drift_type, check in triggered_metrics:
        lines.append(f"- {metric}: {drift_type} drift, statistic={check['statistic']:.4g}, threshold={check['threshold']:.4g}")
    lines.append(f"Extra training {'was dispatched' if dispatched else 'was NOT dispatched (cooldown active or dispatch unavailable)'}.")
    lines.append("Write the internal team notice now.")
    return "\n".join(lines)


def _notify_team(triggered_metrics: list[tuple[str, str, dict]], dispatched: bool, run_id: str | None = None) -> dict:
    prompt = _build_team_alert_prompt(triggered_metrics, dispatched)
    metric_field = ",".join(m for m, _, _ in triggered_metrics)
    threshold_field = ",".join(t for _, t, _ in triggered_metrics)
    t0 = time.time()
    try:
        text, provider = generate(prompt, _TEAM_ALERT_SYSTEM_PROMPT)
        latency_ms = (time.time() - t0) * 1000
        status = "success"
        log_agent_call(
            agent="drift", status=status, provider_used=provider,
            latency_ms=latency_ms, prompt=prompt, response=text,
            run_id=run_id, metric=metric_field, threshold=threshold_field,
            audience="team",
        )
    except LLMUnavailable as exc:
        latency_ms = (time.time() - t0) * 1000
        text = _template_team_alert(triggered_metrics, dispatched)
        provider = "template"
        status = "template"
        log_agent_call(
            agent="drift", status=status, latency_ms=latency_ms,
            prompt=prompt, response=text, error=str(exc),
            run_id=run_id, metric=metric_field, threshold=threshold_field,
            audience="team",
        )
    # Shape matches agents/alert.py's `calls` entries (agent/provider/status/
    # latency_ms) so dashboard/export_data.py's _export_agent_activity can
    # fold this in next to alert/weather_report calls with no special-casing.
    return {"text": text, "provider": provider, "status": status, "latency_ms": latency_ms}


def _repo_slug() -> str | None:
    repo = optional_env("GITHUB_REPOSITORY")  # auto-set inside GitHub Actions
    if repo:
        return repo
    try:
        url = subprocess.check_output(
            ["git", "remote", "get-url", "origin"], text=True, timeout=5
        ).strip()
    except Exception:
        return None
    match = re.search(r"[:/]([\w.-]+/[\w.-]+?)(\.git)?$", url)
    return match.group(1) if match else None


def _read_fg_or_empty(name: str, version: int = 1) -> pd.DataFrame:
    try:
        return get_feature_store().get_feature_group(name=name, version=version).read()
    except Exception:
        return pd.DataFrame()


def check_data_drift(metric: str, history: pd.DataFrame, train_values: np.ndarray) -> dict | None:
    cutoff = history["timestamp"].max() - pd.Timedelta(hours=DATA_DRIFT_WINDOW_HOURS)
    recent = history.loc[history["timestamp"] > cutoff, f"{metric}_value"].dropna().to_numpy()
    if len(recent) < MODEL_DRIFT_MIN_SAMPLES:
        return None
    _, p_value = ks_2samp(train_values, recent)
    return {"statistic": float(p_value), "threshold": DATA_DRIFT_P_VALUE, "triggered": p_value < DATA_DRIFT_P_VALUE}


def check_model_drift(metric: str, ledger: pd.DataFrame, history: pd.DataFrame, test_rmse: float) -> dict | None:
    if ledger.empty or test_rmse is None:
        return None
    now = history["timestamp"].max()
    cutoff = now - pd.Timedelta(hours=MODEL_DRIFT_WINDOW_HOURS)
    relevant = ledger[(ledger["timestamp"] > cutoff) & (ledger["target_timestamp"] <= now)]
    if len(relevant) < MODEL_DRIFT_MIN_SAMPLES:
        return None

    actuals = history.set_index("timestamp")[f"{metric}_value"]
    merged = relevant.merge(actuals.rename("actual"), left_on="target_timestamp", right_index=True, how="inner")
    if len(merged) < MODEL_DRIFT_MIN_SAMPLES:
        return None

    errors = merged[f"{metric}_forecast"] - merged["actual"]
    recent_rmse = float(np.sqrt((errors ** 2).mean()))
    ratio = recent_rmse / test_rmse if test_rmse > 0 else float("inf")
    return {"statistic": ratio, "threshold": MODEL_DRIFT_RMSE_RATIO, "triggered": ratio > MODEL_DRIFT_RMSE_RATIO, "recent_rmse": recent_rmse}


def _recently_triggered(drift_log_history: pd.DataFrame) -> bool:
    """Hopsworks hands back `timestamp` as tz-aware (Etc/UTC) on read,
    even though log_drift() writes it tz-naive -- normalize both sides to
    tz-aware UTC via `utc=True` rather than assuming either way, since
    comparing a naive and an aware Timestamp raises instead of coercing."""
    if drift_log_history.empty:
        return False
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=DRIFT_RETRIGGER_COOLDOWN_HOURS)
    timestamps = pd.to_datetime(drift_log_history["timestamp"], utc=True)
    recent_triggers = drift_log_history[
        (drift_log_history["action"] == "triggered_training") & (timestamps > cutoff)
    ]
    return not recent_triggers.empty


def _dispatch_training_workflow(reason: str) -> bool:
    repo = _repo_slug()
    token = optional_env("GH_PAT")
    if not repo or not token:
        print(f"Drift Agent: would dispatch training ({reason}) but GITHUB_REPOSITORY/GH_PAT unavailable -- logging only.")
        return False
    url = f"https://api.github.com/repos/{repo}/actions/workflows/{TRAINING_WORKFLOW_FILE}/dispatches"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"ref": "main"},
            timeout=15,
        )
        resp.raise_for_status()
        print(f"Drift Agent: dispatched {TRAINING_WORKFLOW_FILE} ({reason}).")
        return True
    except requests.RequestException as exc:
        print(f"Drift Agent: dispatch failed ({reason}): {exc}")
        return False


def run(history: pd.DataFrame, run_id: str | None = None) -> dict:
    mr = get_model_registry()
    ledger = _read_fg_or_empty("forecast_ledger", version=FORECAST_LEDGER_VERSION)
    drift_log_history = _read_fg_or_empty("drift_log", version=DRIFT_LOG_VERSION)
    train_data = load_train_val_test()

    triggered_metrics = []
    results = {}
    for metric in METRICS:
        train_values = train_data["X_train"][f"{metric}_value"].dropna().to_numpy()
        data_drift = check_data_drift(metric, history, train_values)

        test_rmse = None
        try:
            test_rmse = get_promoted_metadata(mr, metric).get("test_rmse")
        except Exception as exc:
            print(f"Drift Agent: couldn't read promoted metadata for {metric}: {exc}")
        model_drift = check_model_drift(metric, ledger, history, test_rmse)

        results[metric] = {"data_drift": data_drift, "model_drift": model_drift}
        if data_drift and data_drift["triggered"]:
            triggered_metrics.append((metric, "data", data_drift))
        if model_drift and model_drift["triggered"]:
            triggered_metrics.append((metric, "model", model_drift))

    dispatch_this_run = bool(triggered_metrics) and not _recently_triggered(drift_log_history)
    if dispatch_this_run:
        reason = ", ".join(f"{m}:{t}" for m, t, _ in triggered_metrics)
        dispatch_this_run = _dispatch_training_workflow(reason)

    team_alert = _notify_team(triggered_metrics, dispatch_this_run, run_id=run_id) if triggered_metrics else None

    for metric, drift_type, check in triggered_metrics:
        action = "triggered_training" if dispatch_this_run else "logged"
        log_drift(metric=metric, drift_type=drift_type, statistic=check["statistic"], threshold=check["threshold"], triggered=True, action=action, run_id=run_id)
    for metric in METRICS:
        for drift_type in ("data_drift", "model_drift"):
            check = results[metric][drift_type]
            if check is not None and not check["triggered"]:
                log_drift(metric=metric, drift_type=drift_type.split("_")[0], statistic=check["statistic"], threshold=check["threshold"], triggered=False, action="none", run_id=run_id)

    if not triggered_metrics:
        print("Drift Agent: no data or model drift crossed threshold.")
    else:
        print(f"Drift Agent: drift triggered for {[(m, t) for m, t, _ in triggered_metrics]}; "
              f"{'dispatched retraining' if dispatch_this_run else 'logged only (cooldown active or dispatch unavailable)'}.")

    return {"triggered": triggered_metrics, "dispatched": dispatch_this_run, "results": results, "team_alert": team_alert}


if __name__ == "__main__":
    from agents.forecast import _load_history

    run(_load_history())
