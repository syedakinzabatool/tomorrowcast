"""Unit tests for common/llm.py -- UT-022: LLM response parser.

Exercises _call_groq / _call_gemini (the actual response-shape parsers)
and generate() (the Groq -> Gemini fallback chain + LLMUnavailable), all
with requests.post mocked -- no real network calls.
"""
from __future__ import annotations

import pytest
import requests

from common import llm


class _FakeGroqResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self):
        return self._payload


class _FakeGeminiResponse:
    def __init__(self, payload, ok=True, status_code=200, reason="OK", text=""):
        self._payload = payload
        self.ok = ok
        self.status_code = status_code
        self.reason = reason
        self.text = text

    def json(self):
        return self._payload


# ---------------------------------------------------------------------------
# _call_groq: valid / malformed / missing-key fixtures
# ---------------------------------------------------------------------------


def test_call_groq_parses_a_valid_response(monkeypatch):
    monkeypatch.setattr(llm, "optional_env", lambda name: "fake-groq-key")
    fixture = {"choices": [{"message": {"content": "  Hello, Lahore.  "}}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _FakeGroqResponse(fixture))
    assert llm._call_groq("prompt", "system") == "Hello, Lahore."


def test_call_groq_without_api_key_raises():
    import common.llm as llm_mod
    original = llm_mod.optional_env
    llm_mod.optional_env = lambda name: None
    try:
        with pytest.raises(RuntimeError):
            llm_mod._call_groq("prompt", "system")
    finally:
        llm_mod.optional_env = original


def test_call_groq_malformed_response_raises_instead_of_returning_garbage(monkeypatch):
    monkeypatch.setattr(llm, "optional_env", lambda name: "fake-key")
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _FakeGroqResponse({"unexpected": "shape"}))
    with pytest.raises((KeyError, IndexError, TypeError)):
        llm._call_groq("prompt", "system")


def test_call_groq_http_error_status_raises(monkeypatch):
    monkeypatch.setattr(llm, "optional_env", lambda name: "fake-key")
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _FakeGroqResponse({}, status_code=500))
    with pytest.raises(requests.HTTPError):
        llm._call_groq("prompt", "system")


# ---------------------------------------------------------------------------
# _call_gemini: valid / malformed / error-status fixtures
# ---------------------------------------------------------------------------


def test_call_gemini_parses_a_valid_response(monkeypatch):
    monkeypatch.setattr(llm, "optional_env", lambda name: "fake-gemini-key")
    fixture = {"candidates": [{"content": {"parts": [{"text": "  Stay hydrated.  "}]}}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _FakeGeminiResponse(fixture))
    assert llm._call_gemini("prompt", "system") == "Stay hydrated."


def test_call_gemini_without_api_key_raises():
    import common.llm as llm_mod
    original = llm_mod.optional_env
    llm_mod.optional_env = lambda name: None
    try:
        with pytest.raises(RuntimeError):
            llm_mod._call_gemini("prompt", "system")
    finally:
        llm_mod.optional_env = original


def test_call_gemini_malformed_response_raises(monkeypatch):
    monkeypatch.setattr(llm, "optional_env", lambda name: "fake-key")
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _FakeGeminiResponse({"unexpected": "shape"}))
    with pytest.raises((KeyError, IndexError, TypeError)):
        llm._call_gemini("prompt", "system")


def test_call_gemini_error_status_raises_without_leaking_the_api_key(monkeypatch):
    """The module deliberately avoids resp.raise_for_status() here because
    requests embeds the full request URL (key included) in its exception
    message, which would otherwise end up persisted in agent_call_log. The
    explicit RuntimeError must carry status/text only, never the key."""
    monkeypatch.setattr(llm, "optional_env", lambda name: "super-secret-key")
    monkeypatch.setattr(
        llm.requests, "post",
        lambda *a, **k: _FakeGeminiResponse({}, ok=False, status_code=403, reason="Forbidden", text="API key not valid"),
    )
    with pytest.raises(RuntimeError) as exc_info:
        llm._call_gemini("prompt", "system")
    assert "super-secret-key" not in str(exc_info.value)
    assert "403" in str(exc_info.value)


# ---------------------------------------------------------------------------
# generate(): Groq -> Gemini fallback chain + LLMUnavailable
# ---------------------------------------------------------------------------


def _explode(message):
    def _raiser(prompt, system):
        raise RuntimeError(message)
    return _raiser


def test_generate_returns_groq_result_when_groq_succeeds(monkeypatch):
    monkeypatch.setattr(llm, "_call_groq", lambda prompt, system: "groq text")
    monkeypatch.setattr(llm, "_call_gemini", _explode("gemini must not be called"))
    assert llm.generate("p", "s") == ("groq text", "groq")


def test_generate_falls_back_to_gemini_when_groq_fails(monkeypatch):
    monkeypatch.setattr(llm, "_call_groq", _explode("groq down"))
    monkeypatch.setattr(llm, "_call_gemini", lambda prompt, system: "gemini text")
    assert llm.generate("p", "s") == ("gemini text", "gemini")


def test_generate_raises_llm_unavailable_with_both_providers_errors_when_both_fail(monkeypatch):
    monkeypatch.setattr(llm, "_call_groq", _explode("groq down"))
    monkeypatch.setattr(llm, "_call_gemini", _explode("gemini down"))
    with pytest.raises(llm.LLMUnavailable) as exc_info:
        llm.generate("p", "s")
    message = str(exc_info.value)
    assert "groq" in message and "groq down" in message
    assert "gemini" in message and "gemini down" in message


def test_generate_treats_an_empty_string_response_as_a_successful_call():
    """Documents ACTUAL behavior: generate() has no non-empty check on the
    text it gets back -- a well-formed but empty Groq response is returned
    as a 'success' with no fallback to Gemini and no error raised. This
    does not match the test plan's expected 'empty response triggers
    controlled fallback/error handling' -- see Bugs found in RESULTS.md."""
    import common.llm as llm_mod
    original_groq, original_gemini = llm_mod._call_groq, llm_mod._call_gemini
    llm_mod._call_groq = lambda prompt, system: ""
    llm_mod._call_gemini = _explode("gemini must not be called")
    try:
        assert llm_mod.generate("p", "s") == ("", "groq")
    finally:
        llm_mod._call_groq, llm_mod._call_gemini = original_groq, original_gemini
