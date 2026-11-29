"""Phase 5: load training data for all 6 metrics from the Phase 3 feature view.

`lahore_training_view` joins lahore_engineered_features (X) to lahore_targets
(y = target_<metric>, 24h-ahead raw values) on timestamp. We ask Hopsworks for
an explicit time-based train/validation/test split (not random) so a model
never trains on data from after the point it's evaluated on -- shuffling would
leak future information into training for a time series.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from common.config import METRICS
from common.hopsworks_client import get_feature_store

FEATURE_VIEW_NAME = "lahore_training_view"
FEATURE_VIEW_VERSION = 1

# Hopsworks' free-tier Query Service is slow (~2.5 min/call) and we don't
# want three separate model-family scripts each re-querying it. Fetch once,
# cache locally; every later call reads the cache until someone deletes it
# (e.g. after a real data refresh).
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
_SPLITS = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]

# Train on the older ~19 months, validate on 3, test on the most recent ~3.
# Boundaries line up exactly (one split's end == the next split's start) so
# no hour is silently dropped or duplicated between splits.
TRAIN_END = "2026-06-01"
VALIDATION_END = "2026-09-01"


def _split_X_y(X: pd.DataFrame, y: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows with no real target yet (the newest 24h of the full range,
    flagged by Phase 3's target_available column) and tidy up types/order.
    """
    combined = X.join(y)
    combined = combined[combined["target_available"].fillna(False)].copy()
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    X_clean = combined.drop(columns=["target_available"] + [f"target_{m}" for m in METRICS])
    y_clean = combined[[f"target_{m}" for m in METRICS]]
    return X_clean, y_clean


def _load_from_cache() -> dict[str, pd.DataFrame] | None:
    if not all((CACHE_DIR / f"{name}.parquet").exists() for name in _SPLITS):
        return None
    return {name: pd.read_parquet(CACHE_DIR / f"{name}.parquet") for name in _SPLITS}


def _write_cache(data: dict[str, pd.DataFrame]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name in _SPLITS:
        data[name].to_parquet(CACHE_DIR / f"{name}.parquet")


def load_train_val_test(use_cache: bool = True) -> dict[str, pd.DataFrame]:
    if use_cache:
        cached = _load_from_cache()
        if cached is not None:
            return cached

    fs = get_feature_store()
    fv = fs.get_feature_view(name=FEATURE_VIEW_NAME, version=FEATURE_VIEW_VERSION)

    X_train, X_val, X_test, y_train, y_val, y_test = fv.train_validation_test_split(
        train_start="",
        train_end=TRAIN_END,
        validation_start=TRAIN_END,
        validation_end=VALIDATION_END,
        test_start=VALIDATION_END,
        test_end="",
        event_time=True,
        description="Phase 5 time-based split: train < 2026-06-01 <= val < 2026-09-01 <= test",
    )

    X_train, y_train = _split_X_y(X_train, y_train)
    X_val, y_val = _split_X_y(X_val, y_val)
    X_test, y_test = _split_X_y(X_test, y_test)

    data = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }
    _write_cache(data)
    return data


if __name__ == "__main__":
    data = load_train_val_test(use_cache=False)
    for split in ["train", "val", "test"]:
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        print(f"{split}: {len(X)} rows, {X['timestamp'].min()} to {X['timestamp'].max()}")
