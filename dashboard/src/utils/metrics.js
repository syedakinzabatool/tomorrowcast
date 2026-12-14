// Display metadata for the 6 metrics the brief requires forecasts for.
// Order matches common/config.py's METRICS list.
export const METRICS = [
  { key: "aqi", label: "Air Quality (AQI)", unit: "" },
  { key: "temperature", label: "Temperature", unit: "°C" },
  { key: "precipitation", label: "Precipitation", unit: "mm" },
  { key: "humidity", label: "Humidity", unit: "%" },
  { key: "uv_index", label: "UV Index", unit: "" },
  { key: "wind", label: "Wind", unit: "km/h" },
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
