"""Phase 5: load training data for all 6 metrics from the Phase 3 feature view.

`lahore_training_view` joins lahore_engineered_features (X) to lahore_targets
(y = target_<metric>, 24h-ahead raw values) on timestamp. We ask Hopsworks for
an explicit time-based train/validation/test split (not random) so a model
never trains on data from after the point it's evaluated on -- shuffling would
leak future information into training for a time series.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.config import EXTRA_TARGETS, METRICS
from common.hopsworks_client import get_feature_store

FEATURE_VIEW_NAME = "lahore_training_view"
# v2: joins against lahore_targets v2 (adds target_wind_direction, and is
# kept current by ingestion.backfill.refresh_targets() instead of frozen
# at the one-time backfill's end date). See ingestion/backfill.py.
FEATURE_VIEW_VERSION = 2
ALL_TARGETS = METRICS + EXTRA_TARGETS

# Hopsworks' free-tier Query Service is slow (~2.5 min/call) and we don't
# want three separate model-family scripts each re-querying it. Fetch once,
# cache locally; every later call reads the cache until someone deletes it
# (e.g. after a real data refresh) -- or until the rolling boundaries below
# have moved on, which invalidates it automatically (see _load_from_cache).
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
_SPLITS = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]

# Rolling, not frozen: test = the most recent TEST_WINDOW_DAYS, val = the
# VAL_WINDOW_DAYS before that, train = everything older. Phase 5's original
# split used fixed calendar dates (train < 2026-06-01 <= val < 2026-09-01
# <= test) -- correct for a one-off evaluation, but Phase 7's daily
# retraining would otherwise refit the same 3 families on the exact same
# historical window forever, never learning from new months of data, since
# only the open-ended test split grew. Computing both boundaries fresh each
# call from "today" means train quietly absorbs yesterday's val/test data
# as the window slides forward, while keeping roughly Phase 5's own
# validated ~90/~90-day val/test proportions.
VAL_WINDOW_DAYS = 90
TEST_WINDOW_DAYS = 90


def _compute_boundaries() -> tuple[str, str]:
    """(train_end, validation_end) as "YYYY-MM-DD" strings, floored to a
    whole day so every call within the same calendar day -- e.g. the daily
    workflow's statistical -> classical -> deep -> promote sequence --
    computes the identical boundary, even minutes apart."""
    today = pd.Timestamp.utcnow().tz_localize(None).floor("D")
    test_start = today - pd.Timedelta(days=TEST_WINDOW_DAYS)
    val_start = test_start - pd.Timedelta(days=VAL_WINDOW_DAYS)
    return val_start.strftime("%Y-%m-%d"), test_start.strftime("%Y-%m-%d")


def _split_X_y(X: pd.DataFrame, y: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows with no real target yet (the newest 24h of the full range,
    flagged by Phase 3's target_available column) and tidy up types/order.
    """
    combined = X.join(y)
    combined = combined[combined["target_available"].fillna(False)].copy()
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    X_clean = combined.drop(columns=["target_available"] + [f"target_{m}" for m in ALL_TARGETS])
    y_clean = combined[[f"target_{m}" for m in ALL_TARGETS]]
    return X_clean, y_clean


def _load_from_cache(boundaries: tuple[str, str]) -> dict[str, pd.DataFrame] | None:
    meta_path = CACHE_DIR / "boundaries.json"
    if not meta_path.exists() or not all((CACHE_DIR / f"{name}.parquet").exists() for name in _SPLITS):
        return None
    if tuple(json.loads(meta_path.read_text())) != boundaries:
        return None  # rolling window has moved on since this cache was written
    return {name: pd.read_parquet(CACHE_DIR / f"{name}.parquet") for name in _SPLITS}


def _write_cache(data: dict[str, pd.DataFrame], boundaries: tuple[str, str]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name in _SPLITS:
        data[name].to_parquet(CACHE_DIR / f"{name}.parquet")
    (CACHE_DIR / "boundaries.json").write_text(json.dumps(list(boundaries)))


def load_train_val_test(use_cache: bool = True) -> dict[str, pd.DataFrame]:
    train_end, validation_end = _compute_boundaries()

    if use_cache:
        cached = _load_from_cache((train_end, validation_end))
        if cached is not None:
            return cached

    fs = get_feature_store()
    fv = fs.get_feature_view(name=FEATURE_VIEW_NAME, version=FEATURE_VIEW_VERSION)

    X_train, X_val, X_test, y_train, y_val, y_test = fv.train_validation_test_split(
        train_start="",
        train_end=train_end,
        validation_start=train_end,
        validation_end=validation_end,
        test_start=validation_end,
        test_end="",
        event_time=True,
        description=f"Rolling time-based split (recomputed daily): train < {train_end} <= val < {validation_end} <= test",
    )

    X_train, y_train = _split_X_y(X_train, y_train)
    X_val, y_val = _split_X_y(X_val, y_val)
    X_test, y_test = _split_X_y(X_test, y_test)

    data = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }
    _write_cache(data, (train_end, validation_end))
    return data


if __name__ == "__main__":
    data = load_train_val_test(use_cache=False)
    for split in ["train", "val", "test"]:
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        print(f"{split}: {len(X)} rows, {X['timestamp'].min()} to {X['timestamp'].max()}")
