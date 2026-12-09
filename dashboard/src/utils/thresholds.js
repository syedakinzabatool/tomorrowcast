// Mirrors agents/config.py's ALERT_THRESHOLDS/COLD_THRESHOLDS exactly, so
// the dashboard's status badges agree with what the Alert Agent actually
// fired on. Keep in sync by hand if agents/config.py changes -- it's a
// small, fixed lookup table, not worth generating.
const ALERT_THRESHOLDS = {
  aqi: [["unhealthy_sensitive", 100], ["unhealthy", 150], ["hazardous", 300]],
  temperature: [["hot", 40], ["extreme_heat", 45]],
  precipitation: [["heavy", 10], ["extreme", 25]],
  humidity: [["high", 85]],
  uv_index: [["high", 8], ["extreme", 11]],
  wind: [["strong", 50], ["storm", 75]],
};

const COLD_THRESHOLDS = {
  temperature: [["cold", 5], ["extreme_cold", 0]],
};

// Severity rank: position within whichever direction's list matched --
// same "highest crossed cutoff" rule as classify_metric(), just also
// carrying a severity bucket (warning/serious/critical) for color.
const SEVERITY_BY_RANK = ["warning", "serious", "critical"];

export function classifyMetric(metric, value) {
  let level = null;
  let rank = -1;
  (ALERT_THRESHOLDS[metric] || []).forEach(([name, cutoff], i) => {
    if (value >= cutoff) {
      level = name;
      rank = i;
    }
  });
  (COLD_THRESHOLDS[metric] || []).forEach(([name, cutoff], i) => {
    if (value <= cutoff) {
      level = name;
      rank = i;
    }
  });
  if (level === null) return { level: null, status: "good" };
  return { level, status: SEVERITY_BY_RANK[Math.min(rank, SEVERITY_BY_RANK.length - 1)] };
}

export const STATUS_LABEL = {
  good: "Normal",
  warning: "Watch",
  serious: "Alert",
  critical: "Critical",
};
