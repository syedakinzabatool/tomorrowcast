"""Shared fixtures for the ML/forecasting QA slice (test plan ML-001..ML-016,
DQ-011, DQ-012, HOP-009).

Hard constraint for this whole package: NEVER call Hopsworks in a way that
could trigger a Spark job (no `load_train_val_test(use_cache=False)`, no
`get_model_registry()` bulk calls, no retraining). Every fixture here reads
only local files already on disk (`data/cache/*.parquet`,
`artifacts/models/**`, `artifacts/metrics/*.csv`,
`dashboard/public/data/model_metrics.json`).

`load_train_val_test(use_cache=True)` (training/data.py) is safe to call
*only* when the on-disk cache's boundaries still match what
`_compute_boundaries()` would compute for "today" -- when they match, the
function returns straight from the parquet cache and never reaches
`get_feature_store()`. `cached_data` below checks that itself before
calling it, and skips (not fails) the dependent tests if the cache has
gone stale, so this suite never surprises a future run into a live fetch.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
MODELS_DIR = ARTIFACTS_DIR / "models"
CACHE_DIR = REPO_ROOT / "data" / "cache"
DASHBOARD_METRICS_JSON = REPO_ROOT / "dashboard" / "public" / "data" / "model_metrics.json"


def _cache_is_fresh() -> bool:
    from training.data import _compute_boundaries  # local import: needs repo on sys.path

    meta_path = CACHE_DIR / "boundaries.json"
    if not meta_path.exists():
        return False
    try:
        cached = tuple(json.loads(meta_path.read_text()))
    except Exception:
        return False
    return cached == _compute_boundaries()


@pytest.fixture(scope="session")
def cached_data() -> dict[str, pd.DataFrame]:
    """The real train/val/test split, loaded strictly from the local
    parquet cache (data/cache/*.parquet) -- skips the test if the cache is
    stale rather than ever falling through to a live Hopsworks fetch."""
    if not _cache_is_fresh():
        pytest.skip(
            "data/cache boundaries no longer match today's rolling split "
            "window; skipping rather than risking a live Hopsworks call "
            "(see tests/ml/conftest.py)."
        )
    from training.data import load_train_val_test

    return load_train_val_test(use_cache=True)


@pytest.fixture(scope="session")
def X_test_raw() -> pd.DataFrame:
    path = CACHE_DIR / "X_test.parquet"
    if not path.exists():
        pytest.skip("data/cache/X_test.parquet not present")
    return pd.read_parquet(path)


@pytest.fixture(scope="session")
def dashboard_metrics() -> dict:
    if not DASHBOARD_METRICS_JSON.exists():
        pytest.skip("dashboard/public/data/model_metrics.json not present")
    return json.loads(DASHBOARD_METRICS_JSON.read_text())
