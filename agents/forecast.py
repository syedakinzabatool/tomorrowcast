"""Phase 6: Forecast Agent.

Loads the latest engineered features directly from the
`lahore_engineered_features` feature group (a plain `fg.read()`, same
pattern ingestion/run_ingestion.py already uses for its own rolling-window
features -- NOT the feature view / Query Service training.py uses, which
is far slower and meant for bulk historical reads, not a single live
run), asks the Model Registry for each metric's current best model
(agents/model_registry.py), and writes one row to the Forecast Ledger.

Run as a script: `.venv/Scripts/python.exe -m agents.forecast`
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from agents.logs import log_forecast
from agents.model_registry import forecast_all
from common.config import FORECAST_HORIZON_HOURS, METRICS
from common.hopsworks_client import get_feature_store

FEATURES_FG_NAME = "lahore_engineered_features"
FG_VERSION = 1


def _load_history() -> pd.DataFrame:
    fg = get_feature_store().get_feature_group(name=FEATURES_FG_NAME, version=FG_VERSION)
    history = fg.read()
    return history.sort_values("timestamp").reset_index(drop=True)


def run(history: pd.DataFrame | None = None) -> dict:
    if history is None:
        history = _load_history()

    results = forecast_all(history)

    origin_ts = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    row = {
        "timestamp": origin_ts,
        "target_timestamp": origin_ts + pd.Timedelta(hours=FORECAST_HORIZON_HOURS),
    }
    for metric in METRICS:
        row[f"{metric}_forecast"] = results[metric]["value"]
        row[f"{metric}_model_family"] = results[metric]["family"]
        row[f"{metric}_model_version"] = results[metric]["model_version"]

    log_forecast(row)

    print(f"Forecast for {row['target_timestamp']} UTC (24h ahead of {origin_ts} UTC):")
    for metric in METRICS:
        print(f"  {metric:14s} {results[metric]['value']:8.2f}  (served by {results[metric]['family']} v{results[metric]['model_version']})")

    return {
        "timestamp": origin_ts,
        "target_timestamp": row["target_timestamp"],
        "forecasts": results,
        "history": history,
    }


if __name__ == "__main__":
    run()
