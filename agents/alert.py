"""Phase 6: Alert Agent.

Hazard detection is fixed-rule (agents/config.py's thresholds), never
LLM-decided, per the brief. The LLM's only job -- via the Groq -> Gemini ->
template chain -- is to *phrase* an alert for three audiences once a rule
has already fired. If a threshold crosses but both LLMs are down, a
deterministic template still produces a readable alert; "never a hard
failure" applies to phrasing, not to detection.

Run as a script: `.venv/Scripts/python.exe -m agents.alert` (uses whatever
forecast agents.forecast.run() produces when invoked standalone).
"""
from __future__ import annotations

import math
import sys
import time

import pandas as pd

# See agents/weather_report.py's identical guard: LLM output can contain
# characters outside Windows' default console codepage.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from agents.config import AUDIENCE_RELEVANCE, AUDIENCES, classify_metric
from agents.logs import FORECAST_LEDGER_VERSION, log_agent_call
from common.hopsworks_client import get_feature_store
from common.llm import LLMUnavailable, generate

# How long an already-alerted hazard is held back from re-alerting/re-logging,
# unless it genuinely clears and re-crosses in between (see
# _episode_cleared_since) -- mirrors agents/drift.py's
# DRIFT_RETRIGGER_COOLDOWN_HOURS value/intent for consistency, kept as its
# own local constant rather than added to agents/config.py since nothing
# else needs it (AA-011).
ALERT_RETRIGGER_COOLDOWN_HOURS = 24
# How far back to look for a prior alert mentioning a metric, and for ledger
# rows to check whether the hazard cleared since then. Bounded so this is
# always one small, filtered read -- never a bulk one.
ALERT_EPISODE_LOOKBACK_HOURS = 24 * 3

_SYSTEM_PROMPTS = {
    "general_public": (
        "You are a public weather/air-quality alert writer for Lahore, Pakistan. "
        "Write a short (2-4 sentence), plain-language alert for the general public. "
        "Be clear and calm, no exaggeration, no markdown."
    ),
    "sensitive_groups": (
        "You are a public health alert writer for Lahore, Pakistan, writing specifically "
        "for people with asthma, respiratory/heart conditions, children, pregnant people, "
        "and the elderly. Write a short (2-4 sentence) alert with concrete precautions "
        "relevant to this group, no markdown."
    ),
    "outdoor_workers": (
        "You are a workplace-safety alert writer for Lahore, Pakistan, writing for people "
        "who work outdoors (construction, delivery, agriculture, traffic police). Write a "
        "short (2-4 sentence) alert with concrete, practical precautions for working "
        "outdoors today, no markdown."
    ),
}


def _template_alert(audience: str, triggered: list[tuple[str, str]]) -> str:
    """Deterministic fallback -- no LLM involved. Always produces a
    readable alert, just without the LLM's natural phrasing."""
    who = audience.replace("_", " ")
    hazards = "; ".join(f"{metric} at {level.replace('_', ' ')} level" for metric, level in triggered)
    return (
        f"Weather/air-quality alert for Lahore ({who}): the 24h forecast shows {hazards}. "
        f"Stay informed, limit unnecessary exposure, and follow local health guidance."
    )


def _build_prompt(triggered: list[tuple[str, str]], forecasts: dict, target_timestamp) -> str:
    lines = [f"24h-ahead forecast for Lahore, Pakistan (for {target_timestamp} UTC):"]
    for metric, level in triggered:
        value = forecasts[metric]["value"]
        lines.append(f"- {metric}: forecast value {value:.1f}, crossing the '{level}' threshold.")
    lines.append("Write the alert now.")
    return "\n".join(lines)


def _read_fg_or_empty(name: str, version: int = 1) -> pd.DataFrame:
    """Same pattern as agents/drift.py's helper of the same name --
    duplicated rather than imported so this module stays self-contained,
    matching how alert.py/drift.py already each keep their own copy of the
    Windows-console UTF-8 guard above."""
    try:
        return get_feature_store().get_feature_group(name=name, version=version).read()
    except Exception:
        return pd.DataFrame()


def _recent_alert_history() -> pd.DataFrame:
    """Module-level so tests can monkeypatch it directly, same as
    `generate`/`log_agent_call` below."""
    from agents.logs import AGENT_CALL_LOG_VERSION

    return _read_fg_or_empty("agent_call_log", version=AGENT_CALL_LOG_VERSION)


def _recent_ledger_history() -> pd.DataFrame:
    return _read_fg_or_empty("forecast_ledger", version=FORECAST_LEDGER_VERSION)


def _mentions_metric(metric_field, metric: str) -> bool:
    if not isinstance(metric_field, str) or not metric_field:
        return False
    return metric in (m.strip() for m in metric_field.split(","))


def _last_alert_timestamp(metric: str, alert_log: pd.DataFrame) -> "pd.Timestamp | None":
    """Most recent time this metric was actually alerted on (success or
    template -- both are real alert text sent out, just worded differently;
    "skipped" rows never mention a metric), within ALERT_EPISODE_LOOKBACK_HOURS.
    Uses agent_call_log's `metric` column (comma-joined per call, AA-012),
    not prompt text -- the column is the real audit trail now."""
    if alert_log.empty or "metric" not in alert_log.columns:
        return None
    mentions = alert_log["metric"].apply(lambda f: _mentions_metric(f, metric))
    mask = (
        (alert_log.get("agent") == "alert")
        & (alert_log.get("status").isin(["success", "template"]))
        & mentions
    )
    matches = alert_log.loc[mask]
    if matches.empty:
        return None
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=ALERT_EPISODE_LOOKBACK_HOURS)
    timestamps = pd.to_datetime(matches["timestamp"], utc=True)
    recent = timestamps[timestamps > cutoff]
    return recent.max() if not recent.empty else None


def _episode_cleared_since(metric: str, since_ts, ledger: pd.DataFrame) -> bool:
    """True if this metric's forecast dropped below every hazard threshold
    at any point after `since_ts` -- meaning the current crossing is a
    genuinely new episode, not a continuation of the one already alerted.
    Defaults to True (treat as cleared, i.e. don't suppress) when there
    isn't enough ledger history to tell: for a public-safety alert, a
    missed re-alert is worse than an occasional repeat."""
    col = f"{metric}_forecast"
    if ledger.empty or col not in ledger.columns:
        return True
    timestamps = pd.to_datetime(ledger["timestamp"], utc=True)
    window = ledger.loc[timestamps > since_ts, col].dropna()
    if window.empty:
        return True
    return any(classify_metric(metric, v) is None for v in window)


def _suppressed_metrics(triggered: list[tuple[str, str]]) -> dict[str, float]:
    """metric -> hours since its last alert, for every metric whose ongoing
    hazard is still within ALERT_RETRIGGER_COOLDOWN_HOURS and hasn't cleared
    in between (AA-011) -- these are held back from a fresh LLM call/log
    this run. A single filtered read each of agent_call_log/forecast_ledger,
    never bulk, per the project's Hopsworks free-tier conservation rule."""
    if not triggered:
        return {}
    alert_log = _recent_alert_history()
    ledger = _recent_ledger_history()
    now = pd.Timestamp.now(tz="UTC")
    suppressed: dict[str, float] = {}
    for metric, _level in triggered:
        last_ts = _last_alert_timestamp(metric, alert_log)
        if last_ts is None:
            continue
        hours_since = (now - last_ts).total_seconds() / 3600
        if hours_since >= ALERT_RETRIGGER_COOLDOWN_HOURS:
            continue  # cooldown ceiling reached -- periodic reminder allowed
        if _episode_cleared_since(metric, last_ts, ledger):
            continue  # genuinely new episode -- don't suppress
        suppressed[metric] = hours_since
    return suppressed


def run(forecasts: dict, timestamp, target_timestamp, run_id: str | None = None) -> dict:
    triggered = []
    unavailable = []
    for metric, result in forecasts.items():
        value = result["value"]
        if not math.isfinite(value):
            # NaN compares False against every threshold, so without this
            # check a forecast failure would silently read as "no hazard"
            # -- indistinguishable from an actually-safe reading. Record it
            # explicitly instead of letting it fall through unevaluated.
            unavailable.append(metric)
            continue
        level = classify_metric(metric, value)
        if level is not None:
            triggered.append((metric, level))

    if unavailable:
        print(f"Alert Agent: {unavailable} had no valid forecast this run -- not evaluated, not treated as safe.")

    if not triggered:
        log_agent_call(agent="alert", status="skipped", run_id=run_id)
        print("Alert Agent: no thresholds crossed, no alert this run.")
        return {"triggered": [], "alerts": {}, "new_alert": False, "providers": {}, "calls": [], "unavailable": unavailable, "suppressed": {}}

    # AA-011: hold back a metric whose hazard is still the same ongoing,
    # already-alerted episode (see _suppressed_metrics) -- `triggered` below
    # keeps reporting every currently-active hazard (dashboard/export_data.py
    # reads it as "what's hazardous right now", unchanged), while
    # `active_triggered` is what's actually eligible for a fresh alert.
    suppressed = _suppressed_metrics(triggered)
    if suppressed:
        print(f"Alert Agent: holding back a repeat alert for {list(suppressed)} -- "
              f"already alerted and still the same ongoing episode within "
              f"{ALERT_RETRIGGER_COOLDOWN_HOURS}h (hours since last alert: "
              f"{ {m: round(h, 1) for m, h in suppressed.items()} }).")
    active_triggered = [(m, lvl) for m, lvl in triggered if m not in suppressed]

    print(f"Alert Agent: thresholds crossed -- {triggered}")
    alerts: dict[str, str] = {}
    providers: dict[str, str] = {}  # audience -> "groq" / "gemini" / "template", for the dashboard's agent-activity view
    calls: list[dict] = []  # one entry per LLM call attempt, for the dashboard's failed-calls view
    for audience in AUDIENCES:
        relevant = [(m, lvl) for m, lvl in active_triggered if audience in AUDIENCE_RELEVANCE.get(lvl, [])]
        if not relevant:
            continue
        prompt = _build_prompt(relevant, forecasts, target_timestamp)
        system = _SYSTEM_PROMPTS[audience]
        metric_field = ",".join(m for m, _ in relevant)
        threshold_field = ",".join(lvl for _, lvl in relevant)

        t0 = time.time()
        try:
            text, provider = generate(prompt, system)
            latency_ms = (time.time() - t0) * 1000
            status = "success"
            log_agent_call(
                agent="alert", status="success", provider_used=provider,
                latency_ms=latency_ms, prompt=prompt, response=text,
                run_id=run_id, metric=metric_field, threshold=threshold_field,
                audience=audience,
            )
        except LLMUnavailable as exc:
            latency_ms = (time.time() - t0) * 1000
            text = _template_alert(audience, relevant)
            provider = "template"
            status = "template"
            log_agent_call(
                agent="alert", status="template", latency_ms=latency_ms,
                prompt=prompt, response=text, error=str(exc),
                run_id=run_id, metric=metric_field, threshold=threshold_field,
                audience=audience,
            )
        alerts[audience] = text
        providers[audience] = provider
        calls.append({"agent": "alert", "audience": audience, "provider": provider,
                       "status": status, "latency_ms": latency_ms,
                       "metric": metric_field, "threshold": threshold_field})

    # new_alert means "a genuinely new alert text was produced this run" --
    # False when every triggered hazard was held back by the cooldown above,
    # even though `triggered` itself is non-empty. This also naturally cuts
    # down how often the Weather Report Agent re-fires for an unchanged,
    # already-alerted hazard (agents/graph.py routes on this flag), as a
    # side effect of fixing AA-011 rather than a separate change.
    return {"triggered": triggered, "alerts": alerts, "new_alert": bool(alerts), "providers": providers, "calls": calls, "unavailable": unavailable, "suppressed": suppressed}


if __name__ == "__main__":
    from agents.forecast import run as run_forecast

    fc = run_forecast()
    result = run(fc["forecasts"], fc["timestamp"], fc["target_timestamp"])
    for audience, text in result["alerts"].items():
        print(f"\n--- {audience} ---\n{text}")
