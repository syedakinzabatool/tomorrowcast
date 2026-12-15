"""Phase 6: the two hosted-LLM links of the brief's fallback chain
(Groq -> Google Gemini free tier -> deterministic template).

This module only owns Groq and Gemini. The final "deterministic template"
link is intentionally NOT here: an alert reads nothing like a news-style
report, so each caller (agents/alert.py, agents/weather_report.py) owns its
own template and decides what "never a hard failure" means for its own
output. Callers call `generate()` and catch `LLMUnavailable`.

Plain REST calls via `requests` rather than the groq/google-generativeai
SDKs -- keeps the dependency list small and matches the direct-call style
ingestion/sources.py already uses for every other external API here.
"""
from __future__ import annotations

import requests

from common.config import optional_env

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# llama-3.3-70b-versatile (the obvious choice at write time) was shut down
# by Groq in Aug 2026. Verified live against /openai/v1/models that this
# is a currently-active, chat-capable model -- that endpoint is the source
# of truth here since Groq deprecates model IDs often.
GROQ_MODEL = "openai/gpt-oss-120b"

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# gemini-2.0-flash (the obvious choice at write time) now 404s -- Google
# deprecates dated model IDs on a similar cadence. "-latest" is Google's
# own answer to this: it always resolves to the current Flash model, with
# 2 weeks' notice before the model behind it changes, so this shouldn't
# need bumping again as 2026's models keep rotating out.
GEMINI_MODEL = "gemini-flash-latest"

_TIMEOUT_SECONDS = 20


class LLMUnavailable(Exception):
    """Raised only when BOTH Groq and Gemini failed (missing key, API
    error, or timeout). The message carries both providers' errors so the
    agent call log records why the chain fell through to its template."""


def _call_groq(prompt: str, system: str) -> str:
    api_key = optional_env("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    resp = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
        },
        timeout=_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    if not text:
        raise RuntimeError("Groq returned an empty response")
    return text


def _call_gemini(prompt: str, system: str) -> str:
    api_key = optional_env("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    # Gemini takes its key as a query param, and requests'
    # raise_for_status() embeds the full request URL (key included) in its
    # exception message. That message ends up in agents/logs.py's
    # agent_call_log "error" column -- persisted in Hopsworks in plaintext
    # -- so every raised error here must have the key stripped first; see
    # the explicit raise below instead of calling raise_for_status().
    resp = requests.post(
        GEMINI_URL.format(model=GEMINI_MODEL),
        params={"key": api_key},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3},
        },
        timeout=_TIMEOUT_SECONDS,
    )
    if not resp.ok:
        raise RuntimeError(f"{resp.status_code} {resp.reason} from Gemini: {resp.text[:200]}")
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response")
    return text


def generate(prompt: str, system: str = "") -> tuple[str, str]:
    """Try Groq, then Gemini, in that order. Returns (text, provider_used)
    where provider_used is "groq" or "gemini". Raises LLMUnavailable only
    if both fail -- this function never raises anything else, so a caller
    only needs one except clause to reach its template fallback."""
    errors = []
    for provider, call in (("groq", _call_groq), ("gemini", _call_gemini)):
        try:
            return call(prompt, system), provider
        except Exception as exc:  # noqa: BLE001 -- any failure here just means "try the next link"
            errors.append(f"{provider}: {exc}")
    raise LLMUnavailable("; ".join(errors))
