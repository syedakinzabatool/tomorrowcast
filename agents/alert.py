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

# See agents/weather_report.py's identical guard: LLM output can contain
# characters outside Windows' default console codepage.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from agents.config import AUDIENCE_RELEVANCE, AUDIENCES, classify_metric
from agents.logs import log_agent_call
from common.llm import LLMUnavailable, generate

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


def run(forecasts: dict, timestamp, target_timestamp) -> dict:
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
        log_agent_call(agent="alert", status="skipped")
        print("Alert Agent: no thresholds crossed, no alert this run.")
        return {"triggered": [], "alerts": {}, "new_alert": False, "providers": {}, "calls": [], "unavailable": unavailable}

    print(f"Alert Agent: thresholds crossed -- {triggered}")
    alerts: dict[str, str] = {}
    providers: dict[str, str] = {}  # audience -> "groq" / "gemini" / "template", for the dashboard's agent-activity view
    calls: list[dict] = []  # one entry per LLM call attempt, for the dashboard's failed-calls view
    for audience in AUDIENCES:
        relevant = [(m, lvl) for m, lvl in triggered if audience in AUDIENCE_RELEVANCE.get(lvl, [])]
        if not relevant:
            continue
        prompt = _build_prompt(relevant, forecasts, target_timestamp)
        system = _SYSTEM_PROMPTS[audience]

        t0 = time.time()
        try:
            text, provider = generate(prompt, system)
            latency_ms = (time.time() - t0) * 1000
            status = "success"
            log_agent_call(
                agent="alert", status="success", provider_used=provider,
                latency_ms=latency_ms, prompt=prompt, response=text,
            )
        except LLMUnavailable as exc:
            latency_ms = (time.time() - t0) * 1000
            text = _template_alert(audience, relevant)
            provider = "template"
            status = "template"
            log_agent_call(
                agent="alert", status="template", latency_ms=latency_ms,
                prompt=prompt, response=text, error=str(exc),
            )
        alerts[audience] = text
        providers[audience] = provider
        calls.append({"agent": "alert", "audience": audience, "provider": provider,
                       "status": status, "latency_ms": latency_ms})

    return {"triggered": triggered, "alerts": alerts, "new_alert": True, "providers": providers, "calls": calls, "unavailable": unavailable}


if __name__ == "__main__":
    from agents.forecast import run as run_forecast

    fc = run_forecast()
    result = run(fc["forecasts"], fc["timestamp"], fc["target_timestamp"])
    for audience, text in result["alerts"].items():
        print(f"\n--- {audience} ---\n{text}")
