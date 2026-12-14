import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class CityConfig:
    name: str = "Lahore"
    country: str = "Pakistan"
    latitude: float = 31.5204
    longitude: float = 74.3587
    timezone: str = "Asia/Karachi"


CITY = CityConfig()

# The six metrics the brief requires forecasts for.
METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind"]

# Wind direction is forecasted 24h ahead too (brief: "Wind (speed and
# direction)") but kept out of METRICS: it has no alert threshold of its
# own and isn't one of the "6 metrics" -- it's wind's second sub-component,
# trained and promoted alongside the others as its own target. Circular
# (0deg == 360deg), so every family predicts it via sin/cos decomposition
# instead of raw-degree regression -- see training/metrics.py's
# circular_score and each training script's _to_circular/_from_circular.
EXTRA_TARGETS = ["wind_direction"]

FORECAST_HORIZON_HOURS = 24


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            "Set it in your local .env file (see .env.example) or as a GitHub Actions secret."
        )
    return value


def optional_env(name: str) -> str | None:
    return os.environ.get(name)
