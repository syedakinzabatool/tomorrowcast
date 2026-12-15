"""ML-007 (chronological split), ML-008 (preprocessing leakage), ML-009
(target leakage), DQ-011 (target alignment), DQ-012 (latest-unlabeled-row
exclusion).

All of these exercise the real production functions directly
(`training.data._compute_boundaries`/`_split_X_y`,
`ingestion.backfill.build_targets_from_features`) -- none of them touch
Hopsworks.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer

from tests.ml.conftest import CACHE_DIR, MODELS_DIR


# ---------------------------------------------------------------------------
# ML-007: chronological split, no shuffle / no overlap
# ---------------------------------------------------------------------------

def test_boundaries_are_chronological_and_rolling():
    """training/data.py:48-56 computes (val_start, test_start) fresh every
    call from 'today', floored to a day. val must precede test, and the
    windows must be exactly VAL_WINDOW_DAYS / TEST_WINDOW_DAYS wide."""
    from training.data import TEST_WINDOW_DAYS, VAL_WINDOW_DAYS, _compute_boundaries

    val_start_str, test_start_str = _compute_boundaries()
    val_start = pd.Timestamp(val_start_str)
    test_start = pd.Timestamp(test_start_str)

    assert val_start < test_start, "val boundary must precede test boundary"
    assert (test_start - val_start).days == VAL_WINDOW_DAYS
    today = pd.Timestamp.utcnow().tz_localize(None).floor("D")
    assert (today - test_start).days == TEST_WINDOW_DAYS


def test_cached_splits_do_not_overlap_in_time(cached_data):
    """Direct evidence (not just a code read) that the three on-disk splits
    used for the last real training run are chronologically ordered with
    no overlap: train.max() <= val.min() <= val.max() <= test.min()."""
    X_train, X_val, X_test = cached_data["X_train"], cached_data["X_val"], cached_data["X_test"]

    train_max = pd.to_datetime(X_train["timestamp"]).max()
    val_min = pd.to_datetime(X_val["timestamp"]).min()
    val_max = pd.to_datetime(X_val["timestamp"]).max()
    test_min = pd.to_datetime(X_test["timestamp"]).min()

    assert train_max <= val_min, f"train leaks into val: train_max={train_max} > val_min={val_min}"
    assert val_max <= test_min, f"val leaks into test: val_max={val_max} > test_min={test_min}"


def test_cached_splits_rows_are_sorted_ascending_by_timestamp(cached_data):
    """training/data.py:65 sorts by timestamp before splitting X/y -- no
    random shuffling anywhere in the pipeline."""
    for split in ("X_train", "X_val", "X_test"):
        ts = pd.to_datetime(cached_data[split]["timestamp"])
        assert ts.is_monotonic_increasing, f"{split} is not chronologically sorted"


# ---------------------------------------------------------------------------
# DQ-012: latest unlabeled row(s) excluded
# ---------------------------------------------------------------------------

def test_split_X_y_drops_rows_without_a_matured_target():
    """training/data.py:59-68 `_split_X_y`: rows flagged
    target_available=False (the newest TARGET_HORIZON_HOURS hours, whose
    +24h actual hasn't happened yet) must be dropped, not imputed or
    silently kept with a NaN target."""
    from training.data import ALL_TARGETS, _split_X_y

    n = 10
    X = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
        "feature_a": np.arange(n, dtype=float),
    })
    y = pd.DataFrame({f"target_{m}": np.arange(n, dtype=float) + 100 for m in ALL_TARGETS})
    y["target_available"] = [True] * (n - 3) + [False] * 3  # last 3 hours not matured yet

    X_clean, y_clean = _split_X_y(X, y)

    assert len(X_clean) == n - 3
    assert len(y_clean) == n - 3
    assert "target_available" not in X_clean.columns
    assert not any(c.startswith("target_") for c in X_clean.columns), (
        "target columns must not leak into the feature frame"
    )
    # the rows that remain are exactly the ones flagged available
    assert list(X_clean["feature_a"]) == list(range(n - 3))


def test_split_X_y_rejects_all_unavailable_without_crashing_silently():
    """Degenerate case: if every row in a split were unlabeled (shouldn't
    happen for train/val in practice, but val/test near the live edge of
    the rolling window could shrink close to empty) the function should
    produce an empty, well-typed frame rather than erroring opaquely."""
    from training.data import ALL_TARGETS, _split_X_y

    n = 4
    X = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
        "feature_a": np.arange(n, dtype=float),
    })
    y = pd.DataFrame({f"target_{m}": np.arange(n, dtype=float) for m in ALL_TARGETS})
    y["target_available"] = False

    X_clean, y_clean = _split_X_y(X, y)
    assert len(X_clean) == 0
    assert len(y_clean) == 0


# ---------------------------------------------------------------------------
# ML-008: preprocessing (imputer) fitted on train only
# ---------------------------------------------------------------------------

def test_classical_imputer_was_fit_on_train_split_only():
    """training/classical.py:73-74 fits one SimpleImputer(median) on
    X_train[feat_cols] only, then reuses it (never refit) for val/test.
    Cross-check: recomputing a fresh median imputer from today's cached
    X_train should land close to the saved artifact's statistics_; doing
    the same from train+val should land far off, because val's
    distribution differs enough from train's median to move it well past
    the recompute's own natural day-to-day drift. This empirically confirms
    the artifact was fit on train alone, not train+val (which would be
    validation-into-preprocessing leakage)."""
    imputer_path = MODELS_DIR / "classical" / "imputer.joblib"
    feat_cols_path = MODELS_DIR / "classical" / "feature_columns.json"
    if not imputer_path.exists() or not feat_cols_path.exists():
        pytest.skip("artifacts/models/classical/{imputer.joblib,feature_columns.json} not present")
    X_train_path = CACHE_DIR / "X_train.parquet"
    X_val_path = CACHE_DIR / "X_val.parquet"
    if not X_train_path.exists() or not X_val_path.exists():
        pytest.skip("data/cache/{X_train,X_val}.parquet not present")

    feat_cols = json.loads(feat_cols_path.read_text())
    saved_imputer = joblib.load(imputer_path)

    X_train = pd.read_parquet(X_train_path)
    X_val = pd.read_parquet(X_val_path)

    recompute_train_only = SimpleImputer(strategy="median").fit(X_train[feat_cols])
    recompute_train_plus_val = SimpleImputer(strategy="median").fit(
        pd.concat([X_train[feat_cols], X_val[feat_cols]], ignore_index=True)
    )

    diff_train_only = np.abs(saved_imputer.statistics_ - recompute_train_only.statistics_).max()
    diff_train_plus_val = np.abs(saved_imputer.statistics_ - recompute_train_plus_val.statistics_).max()

    assert diff_train_only < diff_train_plus_val, (
        "saved imputer statistics should sit closer to a train-only median than a "
        "train+val median; got closer to train+val, which would indicate val leaked "
        "into preprocessing"
    )
    # Train-only boundary drifts by ~1 day between the artifact's training run and
    # "today" (rolling window), so allow a little slack; train+val is a qualitatively
    # different (much larger) distributional shift and must not be this close.
    assert diff_train_only < 1.0, f"train-only recompute diverges more than expected: {diff_train_only}"


# ---------------------------------------------------------------------------
# ML-009: no target-period information in input features
# ---------------------------------------------------------------------------

def test_engineered_features_use_only_trailing_windows_not_centered():
    """ingestion/backfill.py's engineer_history_features (~line 300-308)
    builds every rolling/diff feature with pandas defaults: `.diff()` (backward
    difference) and `.rolling(window=w, min_periods=1)` with `center` left at
    its default of False (trailing window ending at the current row). Centered
    or forward-looking windows would leak information from the target period
    (t+24h) into the feature at time t. This is a direct code-level check of
    the call sites rather than a duplicate of Package 1's feature-engineering
    unit tests."""
    import inspect

    from ingestion import backfill

    src = inspect.getsource(backfill.engineer_history_features)
    assert "center=True" not in src, (
        "a centered rolling window would use future observations -- target leakage"
    )
    assert ".rolling(window=window, min_periods=1).mean()" in src
    assert "shift(-" not in src, (
        "a negative shift inside feature engineering would pull target-period "
        "(future) values into a feature column"
    )


# ---------------------------------------------------------------------------
# DQ-011: target alignment -- KNOWN BUG reproduction
# ---------------------------------------------------------------------------

def test_recent_cached_test_split_has_real_timestamp_gaps():
    """Empirical evidence (not assumption) that lahore_engineered_features
    is NOT gap-free, contradicting ingestion/backfill.py:410-417's
    docstring claim ('that feature group is already gap-free'). The most
    recent ~90 days (X_test split) contain 20+ gaps, some multi-day, almost
    certainly from missed hourly ingestion runs (see the recent
    'offset scheduled-workflow cron' fix in git log). This matters for
    DQ-011 -- see test_build_targets_from_features_misaligns_across_a_gap
    below for why."""
    path = CACHE_DIR / "X_test.parquet"
    if not path.exists():
        pytest.skip("data/cache/X_test.parquet not present")
    ts = pd.to_datetime(pd.read_parquet(path)["timestamp"]).sort_values().reset_index(drop=True)
    gaps = ts.diff().dropna()
    n_gaps = int((gaps != pd.Timedelta(hours=1)).sum())
    assert n_gaps > 0, (
        "expected real production data to contain at least one non-hourly gap; "
        "if this now fails because the pipeline has become gap-free, the bug in "
        "the next test is moot and can be downgraded"
    )


def test_build_targets_from_features_handles_a_gap_by_timestamp():
    """DQ-011: ingestion/backfill.py build_targets_from_features (and build_targets) now
    compute target_<metric> via a timestamp-based reindex (_target_at_horizon), not a
    positional `.shift(-TARGET_HORIZON_HOURS)`. When the input history has a gap (confirmed
    to really happen -- see test_recent_cached_test_split_has_real_timestamp_gaps), a row
    near the gap now correctly gets its real +24h observation (or NaN if no row exists at
    that exact timestamp), instead of silently grabbing a value from the wrong hour."""
    from ingestion.backfill import TARGET_HORIZON_HOURS, build_targets_from_features

    # 30 hourly rows, but hour index 10 is missing entirely (a 2h real gap).
    all_hours = pd.date_range("2026-01-01", periods=31, freq="h")
    kept_hours = all_hours.delete(10)  # drop one row -> gap at that point
    n = len(kept_hours)
    history = pd.DataFrame({
        "timestamp": kept_hours,
        "aqi_value": np.arange(n, dtype=float),  # value == hour-index-in-kept-array
        "wind_direction_sin": np.zeros(n),
        "wind_direction_cos": np.ones(n),
    })
    for metric in ("temperature", "precipitation", "humidity", "uv_index", "wind"):
        history[f"{metric}_value"] = history["aqi_value"]

    targets = build_targets_from_features(history)

    # Row whose +24h window crosses the missing hour (kept_hours[0] = hour 0;
    # true +24h target should be hour 24's value).
    row_idx = 0
    true_target_ts = kept_hours[row_idx] + pd.Timedelta(hours=TARGET_HORIZON_HOURS)
    true_row = history.loc[history["timestamp"] == true_target_ts]
    assert not true_row.empty, "fixture setup error: expected hour-24 row to exist"
    true_value = true_row["aqi_value"].iloc[0]

    got_value = targets.loc[row_idx, "target_aqi"]

    # Fixed behavior: the timestamp-based lookup finds the real +24h observation
    # even though a row was dropped earlier in the series.
    assert got_value == true_value, (
        f"target_aqi at row {row_idx} should be the real +24h observation "
        f"({true_value}, at {true_target_ts}) but got {got_value} instead."
    )
