"""Phase 6: Weather Report Agent.

LLM-generated news-style report summarizing the 24h forecast (and any
active alerts), via the same Groq -> Gemini -> deterministic-template
chain as the Alert Agent. Invoked once/day by the daily workflow (forced)
and immediately after any new alert from the hourly workflow (see
agents/graph.py's conditional edge).

Run as a script: `.venv/Scripts/python.exe -m agents.weather_report`
"""
from __future__ import annotations

import math
import sys
import time

# LLM output can contain characters (em dashes, narrow no-break spaces,
# etc.) outside Windows' default console codepage (cp1252) -- printing it
# for local visibility crashed with UnicodeEncodeError the first time a
# real (non-template) report came back. GitHub Actions runs on Linux with
# UTF-8 already, so this only ever mattered for local Windows testing.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from agents.logs import log_agent_call
from common.config import METRICS
from common.llm import LLMUnavailable, generate

_SYSTEM_PROMPT = (
    "You are writing a short, news-style weather report for Lahore, Pakistan. "
    "Summarize the next 24 hours across air quality, temperature, precipitation, "
    "humidity, UV index, and wind in plain, readable prose -- 4-6 sentences, no "
    "markdown, no bullet points. If any active alerts are given, weave them in "
    "naturally rather than just listing them."
)


def _format_metric_value(forecasts: dict, metric: str) -> str:
    """A metric entirely missing from `forecasts`, or present with a
    non-finite value (agents/model_registry.py marks a failed/out-of-domain
    forecast as NaN), must read as explicitly unavailable -- never as a
    raw KeyError (crashes the whole report) or a literal "nan" leaking into
    report text/the LLM prompt (reads as nonsense, not a disclosed gap)."""
    value = forecasts.get(metric, {}).get("value")
    if value is None or not math.isfinite(value):
        return "unavailable"
    return f"{value:.1f}"


def _template_report(forecasts: dict, target_timestamp, alert_texts: list[str]) -> str:
    parts = [f"Lahore weather outlook for {target_timestamp} UTC (24h ahead):"]
    for metric in METRICS:
        parts.append(f"{metric.replace('_', ' ')} is forecast at {_format_metric_value(forecasts, metric)}.")
    if alert_texts:
        parts.append("Active alerts: " + " ".join(alert_texts))
    return " ".join(parts)


def _build_prompt(forecasts: dict, target_timestamp, alert_texts: list[str]) -> str:
    lines = [f"24h-ahead forecast for Lahore, Pakistan (for {target_timestamp} UTC):"]
    for metric in METRICS:
        lines.append(f"- {metric}: {_format_metric_value(forecasts, metric)}")
    lines.append(
        "\nIf any metric above is 'unavailable', say so plainly for that metric rather than "
        "inventing a value or guessing."
    )
    if alert_texts:
        lines.append("\nActive alerts to mention:")
        lines.extend(f"- {t}" for t in alert_texts)
    lines.append("\nWrite the report now.")
    return "\n".join(lines)


def run(forecasts: dict, target_timestamp, alerts: dict[str, str] | None = None, run_id: str | None = None) -> dict:
    alert_texts = list((alerts or {}).values())
    prompt = _build_prompt(forecasts, target_timestamp, alert_texts)

    t0 = time.time()
    try:
        text, provider = generate(prompt, _SYSTEM_PROMPT)
        latency_ms = (time.time() - t0) * 1000
        status = "success"
        log_agent_call(
            agent="weather_report", status="success", provider_used=provider,
            latency_ms=latency_ms, prompt=prompt, response=text, run_id=run_id,
        )
    except LLMUnavailable as exc:
        latency_ms = (time.time() - t0) * 1000
        text = _template_report(forecasts, target_timestamp, alert_texts)
        provider = "template"
        status = "template"
        log_agent_call(
            agent="weather_report", status="template", latency_ms=latency_ms,
            prompt=prompt, response=text, error=str(exc), run_id=run_id,
        )

    print(text)
    return {"report": text, "provider": provider, "latency_ms": latency_ms, "status": status}


if __name__ == "__main__":
    from agents.forecast import run as run_forecast

    fc = run_forecast()
    run(fc["forecasts"], fc["target_timestamp"])
