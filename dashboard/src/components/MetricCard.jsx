import { LineChart, Line, ResponsiveContainer, YAxis, Tooltip } from "recharts";
import { formatValue } from "../utils/metrics";
import { formatDateTime } from "../utils/api";
import { classifyMetric } from "../utils/thresholds";
import StatusBadge from "./StatusBadge";

export default function MetricCard({ metric, data }) {
  if (!data) {
    return (
      <div className="card metric-card metric-card-empty">
        <div className="metric-label">{metric.label}</div>
        <div className="metric-empty-note">No forecast yet</div>
      </div>
    );
  }

  const { value, family, recent } = data;
  const { status } = classifyMetric(metric.key, value);
  const series = recent.map((p) => ({ t: p.t, v: p.v }));

  return (
    <div className="card metric-card">
      <div className="metric-card-head">
        <div className="metric-label">{metric.label}</div>
        <StatusBadge status={status} />
      </div>
      <div className="metric-hero">
        {formatValue(metric.key, value)}
        <span className="metric-unit">{metric.unit}</span>
      </div>
      <div className="metric-sub">24h-ahead forecast, served by {family}</div>
      {series.length > 1 && (
        <div className="metric-sparkline" aria-hidden="true">
          <ResponsiveContainer width="100%" height={40}>
            <LineChart data={series}>
              <YAxis hide domain={["auto", "auto"]} />
              <Tooltip
                formatter={(v) => [formatValue(metric.key, v), metric.label]}
                labelFormatter={(t) => formatDateTime(t)}
                contentStyle={{
                  background: "var(--surface-1)", border: "1px solid var(--border)",
                  borderRadius: 6, fontSize: 12, color: "var(--text-primary)",
                }}
              />
              <Line
                type="monotone"
                dataKey="v"
                stroke="var(--series-1)"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
      <div className="metric-sub metric-sub-faint">last {series.length}h of observed values</div>
    </div>
  );
}
