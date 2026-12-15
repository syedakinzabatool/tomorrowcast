"""EXP-001..EXP-005: Explainability tests.

SHAP (TreeExplainer) was run against the Random Forest model for the
ORIGINAL 6 metrics only -- wind_direction (added later as a 7th target)
has no SHAP summary yet. This is a known, documented, non-blocking gap,
not something re-diagnosed here as new. These tests are deliberately
offline/file-based: they do NOT re-run SHAP against a live registry model
(would need a Hopsworks model download, out of scope for this QA pass) --
EXP-001/002 are verified against the committed artifacts instead.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAP_DIR = REPO_ROOT / "artifacts" / "shap"
METRICS_WITH_SHAP = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind"]


def _is_valid_png(path: Path) -> bool:
    data = path.read_bytes()
    return data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 100


# --- EXP-001 Explanation generation ---

@pytest.mark.parametrize("metric", METRICS_WITH_SHAP)
def test_exp001_shap_summary_exists_and_is_a_valid_png(metric):
    # artifacts/ is gitignored (local-only, regenerated from a training run)
    # -- a fresh checkout (e.g. CI) genuinely has none of these files yet.
    if not SHAP_DIR.exists():
        pytest.skip(f"{SHAP_DIR} not present (artifacts/ is gitignored, local-only)")
    path = SHAP_DIR / f"{metric}_summary.png"
    assert path.exists(), f"missing SHAP summary for {metric}"
    assert _is_valid_png(path)


def test_exp001_wind_direction_has_no_shap_summary_known_gap():
    # Documented, known, non-blocking limitation -- wind_direction was added
    # as a 7th target after the SHAP pass ran. Confirmed absent, not newly
    # discovered as a surprise.
    if not SHAP_DIR.exists():
        pytest.skip(f"{SHAP_DIR} not present (artifacts/ is gitignored, local-only)")
    assert not (SHAP_DIR / "wind_direction_summary.png").exists()


# --- EXP-002 Model-feature alignment ---
# The SHAP notes name specific engineered feature columns (e.g.
# temperature_roll_24h, aqi_roc_1h, month_cos, uv_index_roll_3h). Cross-
# checked here against the real feature-engineering code
# (ingestion/features.py) to confirm these are genuine pipeline feature
# names, not stale/renamed labels left over from an earlier feature set.

def _read_shap_notes() -> str:
    # artifacts/ is gitignored (local-only, regenerated from a training run)
    # -- a fresh checkout (e.g. CI) genuinely has no notes.txt yet.
    path = SHAP_DIR / "notes.txt"
    if not path.exists():
        pytest.skip(f"{path} not present (artifacts/ is gitignored, local-only)")
    return path.read_text()


def test_exp002_notes_feature_names_are_real_engineered_columns():
    # ingestion/features.py builds rolling/roc feature names dynamically
    # (f"{metric}_roll_{window}h", f"{metric}_roc_1h"), so they never appear
    # as literal substrings in its source -- reconstruct the real set from
    # the same METRICS/ROLLING_WINDOWS_HOURS the module itself uses instead
    # of grepping for a literal string match.
    from common.config import METRICS
    from ingestion.features import ROLLING_WINDOWS_HOURS

    valid_features = {"month_sin", "month_cos", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                       "wind_direction_sin", "wind_direction_cos"}
    for metric in METRICS:
        valid_features.add(f"{metric}_value")
        valid_features.add(f"{metric}_roc_1h")
        for window in ROLLING_WINDOWS_HOURS:
            valid_features.add(f"{metric}_roll_{window}h")

    notes = _read_shap_notes()
    named_features = set(re.findall(r"\b([a-z_]+_(?:roll|roc)_\w+|month_(?:sin|cos)|hour_(?:sin|cos))\b", notes))
    assert named_features, "expected to find at least one named engineered feature in notes.txt"
    for feat in named_features:
        assert feat in valid_features, f"SHAP notes reference {feat!r}, not a real engineered feature name"


def test_exp002_notes_cover_exactly_the_six_shap_backed_metrics():
    notes = _read_shap_notes()
    for metric in METRICS_WITH_SHAP:
        assert re.search(rf"^{metric}:", notes, re.MULTILINE), f"no notes.txt line for {metric}"
    assert "wind_direction:" not in notes


# --- EXP-003 Explanation consistency ---
# NOT independently re-verified live (would require downloading a real
# promoted RandomForest model from the registry and re-running
# shap.TreeExplainer, which this QA pass deliberately avoids to conserve
# Hopsworks free-tier quota). Marked BLOCKED in RESULTS.md with this exact
# reasoning: however, TreeExplainer's algorithm for a fixed, already-fitted
# tree ensemble is a deterministic traversal of the trees' split structure
# (no sampling/randomness involved for exact tree SHAP), so repeat calls on
# the same fitted model + same input are expected to be bit-for-bit
# reproducible by construction of the method itself -- noted, not proven
# here.


# --- EXP-004 Explanation availability ---
# Fixed: dashboard/src/components/ShapSection.jsx now tracks a `failed` state
# per figure (via useState) and on image load error renders an explicit
# "SHAP summary not available" placeholder (with an ImageOff icon) instead of
# silently hiding the broken <img>. wind_direction still isn't in the
# rendered METRICS list (it has no SHAP summary at all, tracked separately as
# a documented gap, not a bug), so this test only covers the "image fails to
# load for a metric that IS rendered" case.

def test_exp004_dashboard_shows_explicit_unavailable_state_for_missing_shap_image():
    jsx = (REPO_ROOT / "dashboard" / "src" / "components" / "ShapSection.jsx").read_text()
    assert "useState" in jsx
    assert "onError" in jsx
    assert "SHAP summary not available" in jsx
    assert 'display = "none"' not in jsx  # old silent-hide pattern must be gone


def test_exp004_wind_direction_is_not_in_the_rendered_metric_list():
    # metrics.js deliberately has TWO lists: the 6-entry `METRICS` (what
    # ShapSection.jsx renders) and a separate 7-entry
    # `MODEL_PERFORMANCE_METRICS` (METRICS + wind_direction) used elsewhere
    # on the dashboard. Only the `METRICS` export is relevant to the SHAP
    # section -- isolate it rather than grepping the whole file.
    metrics_src = (REPO_ROOT / "dashboard" / "src" / "utils" / "metrics.js").read_text()
    match = re.search(r"export const METRICS = \[(.*?)\];", metrics_src, re.DOTALL)
    assert match, "could not locate the METRICS export in metrics.js"
    assert "wind_direction" not in match.group(1)


# --- EXP-005 Explanation interpretation ---
# Direct text review of the real local wording (artifacts/shap/notes.txt,
# gitignored/local-only -- see _read_shap_notes()) for causal-sounding
# language ("causes", "because", "leads to", "due to") vs.
# correlational/contribution language ("drivers", "dominates the ranking",
# "relies on"). No live call needed -- this is reading a file already on
# disk where it exists.

_CAUSAL_WORDS = ["causes", "because", "leads to", "due to", "results in"]


def test_exp005_notes_wording_avoids_causal_language():
    notes = _read_shap_notes().lower()
    found = [w for w in _CAUSAL_WORDS if w in notes]
    assert found == [], f"causal-sounding language found in SHAP notes: {found}"


def test_exp005_notes_wording_uses_contribution_framing():
    notes = _read_shap_notes().lower()
    assert "drivers" in notes or "dominates" in notes or "relies" in notes
