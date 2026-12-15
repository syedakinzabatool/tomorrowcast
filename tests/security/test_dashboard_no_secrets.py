"""SEC-009 / new-exposure-surface check.

dashboard/public/data/*.json is the entire public attack surface of this
project (static site, no backend, no auth -- see tests/security/RESULTS.md
for the full architecture reasoning). Since 2026-12-14 these files carry
real LLM prompt/response TEXT (agents/logs.py's AGENT_CALL_LOG_VERSION=2),
not just char counts, which is new enough to be worth a standing regression
test rather than a one-off grep: it guards against any future change to
dashboard/export_data.py that starts forwarding agent_call_log's `error`
field (or a raw prompt/traceback) into a committed, publicly-served file.

This test scans the files actually committed under dashboard/public/data/
for anything that looks like a credential or an internal filesystem path.
It is a real static scan, not a mock -- it reads the files this repo ships.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[2] / "dashboard" / "public" / "data"

# Same key shapes the architecture notes call out, plus a couple of generic
# high-confidence credential/path patterns worth catching incidentally.
SECRET_PATTERNS = {
    "groq key": re.compile(r"gsk_[A-Za-z0-9]{10,}"),
    "google/gemini key": re.compile(r"AIza[0-9A-Za-z_-]{10,}"),
    "github PAT (classic)": re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    "github PAT (fine-grained)": re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    "aws access key": re.compile(r"AKIA[0-9A-Z]{12,}"),
    "bearer token header": re.compile(r"[Bb]earer [A-Za-z0-9._-]{10,}"),
    "windows user path": re.compile(r"[Cc]:\\Users\\[^\"\\s]+"),
    "posix home path": re.compile(r"/home/[^\"\s]+"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


def _all_json_files():
    if not DATA_DIR.exists():
        return []
    return sorted(DATA_DIR.rglob("*.json"))


@pytest.fixture(scope="module")
def dashboard_json_files():
    files = _all_json_files()
    assert files, f"expected at least one exported JSON file under {DATA_DIR}"
    return files


def test_dashboard_data_dir_exists():
    assert DATA_DIR.exists(), "dashboard/public/data is the entire public surface for this project"


@pytest.mark.parametrize("pattern_name", list(SECRET_PATTERNS))
def test_no_secret_pattern_in_any_dashboard_json(dashboard_json_files, pattern_name):
    pattern = SECRET_PATTERNS[pattern_name]
    offenders = []
    for path in dashboard_json_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        match = pattern.search(text)
        if match:
            offenders.append(f"{path.name}: {match.group(0)!r}")
    assert not offenders, f"{pattern_name} pattern found in dashboard JSON: {offenders}"


def test_agent_activity_json_never_carries_prompt_response_or_error_fields():
    """agents/logs.py's agent_call_log (Hopsworks) stores full prompt/
    response/error text (v2 schema). dashboard/export_data.py's
    _export_agent_activity must keep exporting only the metadata subset
    (agent/audience/provider/status/latency_ms) -- never those raw text
    fields -- since error text is the one column that could ever carry a
    key-bearing string (see test_llm_key_redaction.py)."""
    path = DATA_DIR / "agent_activity.json"
    if not path.exists():
        pytest.skip("agent_activity.json not present in this checkout")
    entries = json.loads(path.read_text(encoding="utf-8"))
    forbidden_keys = {"prompt", "response", "error"}
    offending_entries = [e for e in entries if forbidden_keys & e.keys()]
    assert not offending_entries, (
        f"agent_activity.json entries now carry raw text fields {forbidden_keys}: "
        f"{offending_entries[:3]} -- this is a new exposure surface, see RESULTS.md SEC-009"
    )


def test_report_and_alerts_json_text_fields_are_strings_not_error_objects():
    """report.json/alerts.json intentionally carry generated prose (`text`
    / `alerts`) -- that's by design (it's the same text already shown
    publicly). This just guards against someone accidentally serializing an
    exception object (whose str() could include a URL/key, per the Gemini
    bug class) into one of those fields instead of a plain string."""
    for name, text_keys in (("report.json", ["text"]), ("alerts.json", None)):
        path = DATA_DIR / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if name == "report.json":
            for key in text_keys:
                if key in data:
                    assert isinstance(data[key], str)
        else:
            for entry in data:
                for audience_text in entry.get("alerts", {}).values():
                    assert isinstance(audience_text, str)
