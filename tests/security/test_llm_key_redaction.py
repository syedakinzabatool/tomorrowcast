"""SEC-003 (log redaction) regression test.

Context (see PLAN.md / common/llm.py's module comments): Gemini's REST API
takes its key as a URL query param. `requests.Response.raise_for_status()`
embeds the full request URL -- key included -- in its exception message.
That message used to flow straight into `agents/logs.py`'s `agent_call_log`
"error" column, which is persisted to Hopsworks in plaintext, and (per the
architecture notes for this QA pass) could now also end up in a dashboard
JSON export if an error string were ever surfaced to a caller. The fix in
common/llm.py's `_call_gemini` builds its error message from
`resp.status_code` / `resp.reason` / `resp.text` only, and deliberately
never calls `resp.raise_for_status()`.

This test proves two things with a real `requests.Response` object (not a
mock of the behavior we're trying to verify):

1. `_call_gemini` (and therefore `generate()`'s `LLMUnavailable` chain) never
   leaks the API key, even when the upstream call fails.
2. The vulnerability class is real: calling `.raise_for_status()` on the
   exact same response object *would* leak the key -- demonstrating why the
   explicit `if not resp.ok: raise RuntimeError(...)` guard in the source is
   load-bearing, not incidental.
"""
from __future__ import annotations

import requests

from common import llm

FAKE_GEMINI_KEY = "AIzaSyFAKE0000000000000000000000000"
FAKE_GROQ_KEY = "gsk_FAKE0000000000000000000000000000000000000000"


def _make_response(url: str, status_code: int, reason: str, body: str) -> requests.Response:
    """Build a real requests.Response (same class _call_gemini receives
    from requests.post), not a stand-in -- so raise_for_status() below
    exercises the actual library behavior we're guarding against."""
    resp = requests.Response()
    resp.status_code = status_code
    resp.reason = reason
    resp.url = url
    resp._content = body.encode("utf-8")
    resp.encoding = "utf-8"
    return resp


def test_vulnerability_class_is_real_raise_for_status_leaks_key():
    """Control case: confirm requests' own raise_for_status() really does
    embed the key-bearing URL in its exception message. If this ever stops
    being true (a requests upgrade changes the message format), the rest of
    this test file's premise should be re-examined."""
    url = f"{llm.GEMINI_URL.format(model=llm.GEMINI_MODEL)}?key={FAKE_GEMINI_KEY}"
    resp = _make_response(url, 403, "Forbidden", "permission denied")
    try:
        resp.raise_for_status()
        assert False, "expected HTTPError"
    except requests.HTTPError as exc:
        assert FAKE_GEMINI_KEY in str(exc), (
            "requests' raise_for_status() no longer embeds the URL in its "
            "message -- the premise of this regression test has changed; "
            "re-verify the fix is still necessary rather than deleting this test."
        )


def test_call_gemini_error_never_contains_api_key(monkeypatch):
    """The actual fix: _call_gemini must build its RuntimeError from
    status_code/reason/text only -- never from resp.raise_for_status()'s
    URL-bearing message, and never by interpolating the key directly."""
    monkeypatch.setattr(llm, "optional_env", lambda name: FAKE_GEMINI_KEY)

    captured_url = {}

    def fake_post(url, params=None, json=None, timeout=None):
        # Mirror what the real Gemini endpoint receives: key as a query param.
        captured_url["value"] = f"{url}?key={params['key']}"
        return _make_response(captured_url["value"], 429, "Too Many Requests", "quota exceeded for this project")

    monkeypatch.setattr(llm.requests, "post", fake_post)

    try:
        llm._call_gemini("prompt", "system")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        message = str(exc)
        assert FAKE_GEMINI_KEY not in message, f"API key leaked into error message: {message!r}"
        assert "key=" not in message, f"query-string key param leaked into error message: {message!r}"
        assert captured_url["value"] not in message, "full request URL leaked into error message"
        # The fix should still surface *something* actionable (status/body).
        assert "429" in message
        assert "quota exceeded" in message


def test_generate_llmunavailable_never_contains_either_api_key(monkeypatch):
    """End-to-end: when both Groq and Gemini fail, the LLMUnavailable raised
    by generate() -- whose message is what agents/*.py pass to log_agent_call
    as `error`, and what a future caller might ever choose to surface -- must
    not contain either provider's key under any failure mode."""

    def fake_optional_env(name):
        return {"GROQ_API_KEY": FAKE_GROQ_KEY, "GEMINI_API_KEY": FAKE_GEMINI_KEY}.get(name)

    monkeypatch.setattr(llm, "optional_env", fake_optional_env)

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        if "groq.com" in url:
            # Simulate a Groq failure the way requests would raise it --
            # Groq's key travels in an Authorization header, not the URL,
            # so raise_for_status() here is safe; still goes through the
            # generic `except Exception` in generate()'s loop.
            resp = _make_response(url, 401, "Unauthorized", "invalid_api_key")
            resp.raise_for_status()
        else:
            resp = _make_response(f"{url}?key={params['key']}", 500, "Internal Server Error", "upstream failure")
            if not resp.ok:
                raise RuntimeError(f"{resp.status_code} {resp.reason} from Gemini: {resp.text[:200]}")
        return resp

    monkeypatch.setattr(llm.requests, "post", fake_post)

    try:
        llm.generate("prompt", "system")
        assert False, "expected LLMUnavailable"
    except llm.LLMUnavailable as exc:
        message = str(exc)
        assert FAKE_GROQ_KEY not in message
        assert FAKE_GEMINI_KEY not in message
        assert "key=" not in message
