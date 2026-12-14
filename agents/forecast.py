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
from ingestion.sources import fetch_precipitation_probability_at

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
    target_ts = origin_ts + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)

    # Rain probability (brief: "Precipitation (mm and rain probability)")
    # is a pass-through of Open-Meteo's own forecast for target_ts, not a
    # model we trained -- see fetch_precipitation_probability_at's
    # docstring for why. None if the call fails; never blocks the run.
    rain_prob = fetch_precipitation_probability_at(target_ts)
    results["precipitation"]["rain_probability_pct"] = rain_prob

    row = {
        "timestamp": origin_ts,
        "target_timestamp": target_ts,
    }
    for metric in METRICS:
        row[f"{metric}_forecast"] = results[metric]["value"]
        row[f"{metric}_model_family"] = results[metric]["family"]
        row[f"{metric}_model_version"] = results[metric]["model_version"]
    # Wind direction (brief: "Wind (speed and direction)") rides along as
    # its own column set -- kept out of METRICS (no alert threshold of its
    # own), but still logged here like every other forecast.
    row["wind_direction_forecast"] = results["wind_direction"]["value"]
    row["wind_direction_model_family"] = results["wind_direction"]["family"]
    row["wind_direction_model_version"] = results["wind_direction"]["model_version"]
    # NaN, not None, for the same reason as agents/logs.py's optional log
    # fields: an all-null column on a brand-new feature group can't have
    # its Arrow type inferred.
    row["precipitation_rain_probability_pct"] = rain_prob if rain_prob is not None else float("nan")

    log_forecast(row)

    print(f"Forecast for {row['target_timestamp']} UTC (24h ahead of {origin_ts} UTC):")
    for metric in METRICS:
        print(f"  {metric:14s} {results[metric]['value']:8.2f}  (served by {results[metric]['family']} v{results[metric]['model_version']})")
    print(f"  {'wind_direction':14s} {results['wind_direction']['value']:8.2f}  "
          f"(served by {results['wind_direction']['family']} v{results['wind_direction']['model_version']})")
    print(f"  precipitation rain probability: {rain_prob}% (Open-Meteo pass-through, not our own model)")

    return {
        "timestamp": origin_ts,
        "target_timestamp": row["target_timestamp"],
        "forecasts": results,
        "history": history,
    }


if __name__ == "__main__":
    run()
