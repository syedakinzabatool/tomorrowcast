import { Compass, CloudRain, Droplets, Gauge, Sun, Thermometer, Wind } from "lucide-react";

// Display metadata for the 6 metrics the brief requires forecasts for.
// Order matches common/config.py's METRICS list.
export const METRICS = [
  { key: "aqi", label: "Air Quality (AQI)", unit: "", icon: Gauge },
  { key: "temperature", label: "Temperature", unit: "°C", icon: Thermometer },
  { key: "precipitation", label: "Precipitation", unit: "mm", icon: CloudRain },
  { key: "humidity", label: "Humidity", unit: "%", icon: Droplets },
  { key: "uv_index", label: "UV Index", unit: "", icon: Sun },
  { key: "wind", label: "Wind", unit: "km/h", icon: Wind },
];

// Model Performance has its own 7-entry list (METRICS + wind_direction) --
// distinct from the Overview's 6 metric cards on purpose. Wind direction's
// forecast already lives inside the "Wind" card (see MetricCard's compass
// readout), so it never gets its own Overview card; but it IS a real,
// independently promoted model (training/promote.py's ALL_METRICS), so its
// model-vs-baseline comparison still belongs in Model Performance.
export const MODEL_PERFORMANCE_METRICS = [
  ...METRICS,
  { key: "wind_direction", label: "Wind Direction", unit: "°", icon: Compass },
];

export function formatValue(metric, value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(metric === "precipitation" || metric === "uv_index" ? 2 : 1);
}

const COMPASS_POINTS = [
  "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
  "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
];

// Wind direction (brief: "Wind (speed and direction)") is forecast in
// degrees; a 16-point compass label reads far faster than a bare number.
export function compassLabel(degrees) {
  if (degrees === null || degrees === undefined || Number.isNaN(degrees)) return null;
  const idx = Math.round(((degrees % 360) + 360) % 360 / 22.5) % 16;
  return COMPASS_POINTS[idx];
}
