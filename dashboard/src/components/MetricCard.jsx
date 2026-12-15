import { Area, AreaChart, ResponsiveContainer, Tooltip, YAxis } from "recharts";
import { motion } from "framer-motion";
import { compassLabel, formatValue } from "../utils/metrics";
import { formatDateTime } from "../utils/api";
import { classifyMetric } from "../utils/thresholds";
import { useCountUp } from "../utils/useCountUp";
import StatusBadge from "./StatusBadge";

const ITEM_VARIANTS = {
  hidden: { opacity: 0, y: 14 },
  show: { opacity: 1, y: 0, transition: { duration: 0.32, ease: [0.22, 1, 0.36, 1] } },
};

const CARD_HOVER = { y: -3, transition: { duration: 0.15, ease: "easeOut" } };

export default function MetricCard({ metric, data }) {
  const Icon = metric.icon;
  const animatedValue = useCountUp(data?.value);

  if (!data) {
    return (
      <motion.div className="card metric-card metric-card-empty" variants={ITEM_VARIANTS}>
        <div className="metric-card-head">
          <span className="metric-icon-chip"><Icon size={15} aria-hidden="true" /></span>
          <div className="metric-label">{metric.label}</div>
        </div>
        <div className="metric-empty-note">No forecast yet</div>
      </motion.div>
    );
  }

  const { family, recent, direction_degrees, rain_probability_pct } = data;
  const { status } = classifyMetric(metric.key, data.value);
  const series = recent.map((p) => ({ t: p.t, v: p.v }));
  const compass = direction_degrees != null ? compassLabel(direction_degrees) : null;
  const gradientId = `spark-${metric.key}`;

  return (
    <motion.div
      className="card metric-card"
      variants={ITEM_VARIANTS}
      whileHover={CARD_HOVER}
    >
      <div className="metric-card-head">
        <div className="metric-card-title">
          <span className="metric-icon-chip"><Icon size={15} aria-hidden="true" /></span>
          <div className="metric-label">{metric.label}</div>
        </div>
        <StatusBadge status={status} />
      </div>
      <div className="metric-hero">
        {formatValue(metric.key, animatedValue)}
        <span className="metric-unit">{metric.unit}</span>
        {compass && <span className="metric-unit metric-direction">{Math.round(direction_degrees)}&deg; {compass}</span>}
      </div>
      <div className="metric-sub">24h-ahead forecast, served by {family}</div>
      {rain_probability_pct != null && !Number.isNaN(rain_probability_pct) && (
        <div className="metric-sub">
          {Math.round(rain_probability_pct)}% chance of rain <span className="metric-sub-faint">(Open-Meteo forecast, not our own model)</span>
        </div>
      )}
      {series.length > 1 && (
        <div className="metric-sparkline" aria-hidden="true">
          <ResponsiveContainer width="100%" height={48}>
            <AreaChart data={series}>
              <defs>
                <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--series-1)" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="var(--series-1)" stopOpacity={0} />
                </linearGradient>
              </defs>
              <YAxis hide domain={["auto", "auto"]} />
              <Tooltip
                formatter={(v) => [formatValue(metric.key, v), metric.label]}
                labelFormatter={(t) => formatDateTime(t)}
                contentStyle={{
                  background: "var(--surface-1)", border: "1px solid var(--border)",
                  borderRadius: 6, fontSize: 12, color: "var(--text-primary)",
                }}
              />
              <Area
                type="monotone"
                dataKey="v"
                stroke="var(--series-1)"
                strokeWidth={2}
                fill={`url(#${gradientId})`}
                dot={false}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
      {/* Points are whatever's in the exported history, not guaranteed 1h apart
          (hourly runs are best-effort, see PLAN.md) -- label the count, not an hour span. */}
      <div className="metric-sub metric-sub-faint">last {series.length} observed readings</div>
    </motion.div>
  );
}
