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


def _now_utc() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)


def log_forecast(row: dict) -> None:
    fg = get_or_create_feature_group(
        name="forecast_ledger",
        version=FG_VERSION,
        primary_key=["timestamp"],
        event_time="timestamp",
        description="Phase 6: one row per Forecast Agent run -- 24h-ahead prediction per metric + serving model family.",
    )
    fg.insert(pd.DataFrame([row]), write_options={"kafka_timeout": 30})


def log_agent_call(
    *, agent: str, status: str, provider_used: str | None = None,
    latency_ms: float | None = None, prompt_chars: int | None = None,
    response_chars: int | None = None, error: str | None = None,
) -> None:
    """status: "success" (LLM answered), "template" (both LLMs failed,
    deterministic fallback used), or "skipped" (no LLM call was needed,
    e.g. no hazard crossed threshold this run).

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
        "prompt_chars": float(prompt_chars) if prompt_chars is not None else float("nan"),
        "response_chars": float(response_chars) if response_chars is not None else float("nan"),
        "error": error or "",
    }
    fg = get_or_create_feature_group(
        name="agent_call_log",
        version=FG_VERSION,
        primary_key=["call_id"],
        event_time="timestamp",
        description="Phase 6: every LLM call attempt (prompt/response size, latency, status) -- failed calls double as the failure log.",
    )
    fg.insert(pd.DataFrame([row]), write_options={"kafka_timeout": 30})


def log_drift(
    *, metric: str, drift_type: str, statistic: float, threshold: float,
    triggered: bool, action: str,
) -> None:
    """drift_type: "data" (KS-test vs. training distribution) or "model"
    (rolling forecast error vs. promotion-time error). action: "none",
    "logged", or "triggered_training"."""
    row = {
        "drift_id": str(uuid.uuid4()),
        "timestamp": _now_utc(),
        "metric": metric,
        "drift_type": drift_type,
        "statistic": statistic,
        "threshold": threshold,
        "triggered": triggered,
        "action": action,
    }
    fg = get_or_create_feature_group(
        name="drift_log",
        version=FG_VERSION,
        primary_key=["drift_id"],
        event_time="timestamp",
        description="Phase 6: per-metric data/model drift checks and whether they triggered extra training.",
    )
    fg.insert(pd.DataFrame([row]), write_options={"kafka_timeout": 30})
