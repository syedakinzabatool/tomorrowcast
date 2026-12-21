"""Phase 6: fixed hazard-threshold rules per metric for the Alert Agent.

The brief specifies these as fixed rules, not LLM-decided -- the LLM only
phrases the alert once a rule has already fired. Each threshold is a
documented, real-world reference point (not a guess), used here as a
single Lahore-appropriate cutoff rather than a city-specific calibration,
since that calibration is out of scope for this capstone:
  - aqi: US EPA AQI breakpoints (100=sensitive groups, 150=unhealthy for
    everyone, 300=hazardous).
  - temperature: WMO-style heat/cold-stress thresholds for a hot-climate
    city like Lahore.
  - precipitation: hourly mm matching WMO "heavy"/"violent" rain rate bands.
  - humidity: >85% is when heat-index risk starts compounding with heat.
  - uv_index: WHO UV index scale (8=very high, 11=extreme).
  - wind: Beaufort-scale-ish km/h bands for "strong wind" / "storm".

Each entry is ordered low->high severity; `classify_metric` returns the
highest level whose cutoff the value has crossed, or None if it's under
every cutoff (no alert).
"""
from __future__ import annotations

ALERT_THRESHOLDS: dict[str, list[tuple[str, float]]] = {
    "aqi": [("unhealthy_sensitive", 100), ("unhealthy", 150), ("hazardous", 300)],
    "temperature": [("hot", 40), ("extreme_heat", 45)],
    "precipitation": [("heavy", 10), ("extreme", 25)],  # mm in one hour
    "humidity": [("high", 85)],
    "uv_index": [("high", 8), ("extreme", 11)],
    "wind": [("strong", 50), ("storm", 75)],  # km/h
}

# Separate cold-side thresholds (same metric, opposite direction) -- kept
# apart from ALERT_THRESHOLDS since classify_metric's "highest crossed
# cutoff" logic only makes sense within one direction at a time.
COLD_THRESHOLDS: dict[str, list[tuple[str, float]]] = {
    "temperature": [("cold", 5), ("extreme_cold", 0)],
}

AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]

# Which audiences a given hazard level is actually relevant to -- e.g. a
# "high" UV reading matters a lot to outdoor workers but is background
# noise for the general public at that same level.
AUDIENCE_RELEVANCE: dict[str, list[str]] = {
    "unhealthy_sensitive": ["sensitive_groups", "outdoor_workers"],
    "unhealthy": ["general_public", "sensitive_groups", "outdoor_workers"],
    "hazardous": ["general_public", "sensitive_groups", "outdoor_workers"],
    "hot": ["general_public", "outdoor_workers"],
    "extreme_heat": ["general_public", "sensitive_groups", "outdoor_workers"],
    "cold": ["general_public", "outdoor_workers"],
    "extreme_cold": ["general_public", "sensitive_groups", "outdoor_workers"],
    "heavy": ["general_public", "outdoor_workers"],
    "extreme": ["general_public", "sensitive_groups", "outdoor_workers"],
    "high": ["sensitive_groups", "outdoor_workers"],
    "strong": ["outdoor_workers"],
    "storm": ["general_public", "sensitive_groups", "outdoor_workers"],
}


def classify_metric(metric: str, value: float) -> str | None:
    """Highest severity level `value` has crossed for `metric`, checking
    both the high-side and (for temperature) cold-side tables. None means
    no threshold crossed -- no alert for this metric this run."""
    level = None
    for name, cutoff in ALERT_THRESHOLDS.get(metric, []):
        if value >= cutoff:
            level = name
    for name, cutoff in COLD_THRESHOLDS.get(metric, []):
        if value <= cutoff:
            level = name
    return level


# --- Drift Agent ---

# scipy.stats.ks_2samp p-value below this => distributions are considered
# different enough to log as data drift (standard 0.05 significance level).
DATA_DRIFT_P_VALUE = 0.05
# How many of the most recent hours count as "live" for the data-drift
# comparison against the training distribution (one week).
DATA_DRIFT_WINDOW_HOURS = 24 * 7

# Model drift: rolling recent forecast error vs. the error recorded at
# promotion time (test_rmse in the registry model's metadata -- the
# closest stored analogue to "validation-time error" for an already-
# promoted model). Ratio > this means forecasts have gotten meaningfully
# worse than when the model was promoted.
MODEL_DRIFT_RMSE_RATIO = 1.5
MODEL_DRIFT_WINDOW_HOURS = 24 * 7
MODEL_DRIFT_MIN_SAMPLES = 24  # don't judge drift off a handful of points

# How often (hours) a bare drift *log* becomes a drift *trigger* (kicks off
# an extra training run) -- avoids re-triggering training every single
# hour drift is detected while the underlying cause hasn't been fixed yet.
DRIFT_RETRIGGER_COOLDOWN_HOURS = 24

# --- Forecast Agent ---

# How many hours old the latest `lahore_engineered_features` row can be
# before a forecast run is flagged as stale. Hourly ingestion is the
# target cadence, but GitHub's free-tier scheduled Actions are best-effort
# (documented real gaps up to several hours even after the cron-offset
# mitigation) -- 6h gives that slack room without masking a genuinely
# broken ingestion pipeline (a forecast is 24h-ahead, so once staleness
# approaches that horizon the prediction is effectively forecasting from
# the past).
STALENESS_WARNING_HOURS = 6
