"""Phase 6: the three Hopsworks logs every agent writes to.

- forecast_ledger: one row per Forecast Agent run -- the 24h-ahead
  prediction for all 6 metrics plus which model family served each one.
- agent_call_log: one row per LLM call attempt, successful or not. A failed
  call (both Groq and Gemini down) is logged with status="template" rather
  than dropped -- this table doubles as the failure log the brief asks for.
- drift_log: one row per metric per Drift Agent run (data drift + model
  drift are both logged, "triggered" or not).

Each uses `common.hopsworks_client.get_or_create_feature_group` (the same
helper ingestion/run_ingestion.py uses) so schema/versioning stays
consistent project-wide. Primary keys use a uuid where multiple rows can
legitimately share the same hour (agent_call_log, drift_log); timestamp
alone is unique enough for forecast_ledger (one forecast per run).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pandas as pd

from common.hopsworks_client import get_or_create_feature_group

FG_VERSION = 1

# v2 adds wind_direction_forecast/_model_family/_model_version columns.
# Bumped rather than altering v1 in place -- v1 already has real production
# rows under a locked schema, and Hopsworks doesn't support adding columns
# to an existing feature group cleanly. agents/drift.py reads this same
# version explicitly (FORECAST_LEDGER_VERSION) for its model-drift check.
# v3 adds `run_id` -- a shared identifier for every row a single LangGraph
# run writes across forecast_ledger/agent_call_log/drift_log, closing the
# "no correlation id" QA gap (AG-008/009, FA-005/006, WR-010, DA-009,
# LOG-005). Bumped for the same reason as v2: no clean in-place column add.
FORECAST_LEDGER_VERSION = 3

# v2 adds the actual prompt/response text (brief: "Agent call log: prompt,
# response, latency and status of every LLM call") -- v1 only ever stored
# prompt_chars/response_chars (lengths), not the text itself. Same
# bump-don't-alter reasoning as FORECAST_LEDGER_VERSION above.
# v3 adds `run_id` (see FORECAST_LEDGER_VERSION's v3 note) plus dedicated
# `metric`/`threshold`/`audience` columns (QA gap AA-012) -- previously
# only traceable as free text inside `prompt`, and `audience` wasn't
# persisted to Hopsworks at all.
AGENT_CALL_LOG_VERSION = 3

# drift_log's first schema bump: adds `run_id` (see above). Previously rode
# on the generic FG_VERSION=1 like every other single-version feature
# group; split into its own constant now that it needs independent
# versioning, matching the FORECAST_LEDGER_VERSION/AGENT_CALL_LOG_VERSION
# pattern.
DRIFT_LOG_VERSION = 2


def _now_utc() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)


def log_forecast(row: dict) -> None:
    fg = get_or_create_feature_group(
        name="forecast_ledger",
        version=FORECAST_LEDGER_VERSION,
        primary_key=["timestamp"],
        event_time="timestamp",
        description="v3: one row per Forecast Agent run -- 24h-ahead prediction per metric "
                     "(+ wind direction) + serving model family + run_id.",
    )
    fg.insert(pd.DataFrame([row]), write_options={"kafka_timeout": 30})


def log_agent_call(
    *, agent: str, status: str, provider_used: str | None = None,
    latency_ms: float | None = None, prompt: str | None = None,
    response: str | None = None, error: str | None = None,
    run_id: str | None = None, metric: str | None = None,
    threshold: str | None = None, audience: str | None = None,
) -> None:
    """status: "success" (LLM answered), "template" (both LLMs failed,
    deterministic fallback used), or "skipped" (no LLM call was needed,
    e.g. no hazard crossed threshold this run).

    v2: stores the actual prompt/response text (brief: "Agent call log:
    prompt, response, latency and status of every LLM call"), not just
    their lengths -- both are our own hardcoded system prompts plus
    forecast numbers, or the LLM's alert/report prose, so there's no
    credential/secret risk in logging them verbatim (unlike the exception-
    message leak this project hit once before, see PLAN.md Phase 6).

    v3 adds `run_id` (links this row to the same LangGraph run's
    forecast_ledger/drift_log rows) and `metric`/`threshold`/`audience` --
    previously only traceable as free text inside `prompt`, and `audience`
    wasn't persisted to Hopsworks at all. A call that covers more than one
    (metric, level) pair at once -- e.g. one Alert Agent audience call can
    cover several hazards -- stores them comma-joined rather than forcing
    an artificial one-call-per-metric split.

    Optional args default to "not applicable" placeholders (empty string /
    NaN), never None: on a brand-new feature group, the first-ever insert
    defines the column types, and a column that's None on every row so far
    arrow-infers as an untyped null column, which Hopsworks' schema parser
    rejects outright (hit this live -- the very first agent_call_log row,
    with no Groq/Gemini keys configured yet, had provider_used=None and
    failed table creation)."""
    row = {
        "call_id": str(uuid.uuid4()),
        "timestamp": _now_utc(),
        "agent": agent,
        "status": status,
        "provider_used": provider_used or "",
        "latency_ms": float(latency_ms) if latency_ms is not None else float("nan"),
        "prompt": prompt or "",
        "response": response or "",
        "error": error or "",
        "run_id": run_id or "",
        "metric": metric or "",
        "threshold": threshold or "",
        "audience": audience or "",
    }
    fg = get_or_create_feature_group(
        name="agent_call_log",
        version=AGENT_CALL_LOG_VERSION,
        primary_key=["call_id"],
        event_time="timestamp",
        description="v3: every LLM call attempt (full prompt/response text, latency, status, "
                     "run_id, metric/threshold/audience) -- failed calls double as the failure log.",
    )
    fg.insert(pd.DataFrame([row]), write_options={"kafka_timeout": 30})


def log_drift(
    *, metric: str, drift_type: str, statistic: float, threshold: float,
    triggered: bool, action: str, run_id: str | None = None,
) -> None:
    """drift_type: "data" (KS-test vs. training distribution) or "model"
    (rolling forecast error vs. promotion-time error). action: "none",
    "logged", or "triggered_training".

    v2 adds `run_id` (see FORECAST_LEDGER_VERSION's v3 note)."""
    row = {
        "drift_id": str(uuid.uuid4()),
        "timestamp": _now_utc(),
        "metric": metric,
        "drift_type": drift_type,
        "statistic": statistic,
        "threshold": threshold,
        "triggered": triggered,
        "action": action,
        "run_id": run_id or "",
    }
    fg = get_or_create_feature_group(
        name="drift_log",
        version=DRIFT_LOG_VERSION,
        primary_key=["drift_id"],
        event_time="timestamp",
        description="v2: per-metric data/model drift checks, whether they triggered extra "
                     "training, and the run_id that produced each check.",
    )
    fg.insert(pd.DataFrame([row]), write_options={"kafka_timeout": 30})
