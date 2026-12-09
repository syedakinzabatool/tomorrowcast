import { useState } from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine, Cell } from "recharts";
import { METRICS } from "../utils/metrics";

// Fixed model -> color mapping, held constant across every metric's chart
// (color follows the entity, never its rank) -- categorical slots 1/2/3 in
// their validated order, baseline kept neutral since it's a reference line,
// not a competing series.
const MODEL_META = {
  baseline: { label: "Baseline", color: "var(--text-secondary)" },
  sarimax: { label: "SARIMAX", color: "var(--series-1)" },
  classical_best: { label: "Classical", color: "var(--series-2)" },
  lstm: { label: "LSTM", color: "var(--series-3)" },
};
const MODEL_ORDER = ["baseline", "sarimax", "classical_best", "lstm"];

// dashboard/export_data.py's `winner_family` comes from training/promote.py's
// family names ("classical" / "statistical" / "deep" / "baseline"), not the
// row names used in the comparison table -- map once, here, rather than
// scattering the translation across every lookup below.
const FAMILY_TO_MODEL_KEY = { classical: "classical_best", statistical: "sarimax", deep: "lstm", baseline: "baseline" };

function MetricChart({ metric, entry }) {
  const winnerKey = FAMILY_TO_MODEL_KEY[entry.winner_family] || "baseline";
  const data = MODEL_ORDER
    .filter((key) => entry.models[key]?.val)
    .map((key) => ({ key, name: MODEL_META[key].label, r2: entry.models[key].val.r2 }));

  return (
    <div className="card metric-chart-card">
      <div className="metric-chart-head">
        <strong>{metric.label}</strong>
        <span className="muted">winner: {MODEL_META[winnerKey].label}</span>
      </div>
      <BarChart width={240} height={140} data={data} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke="var(--gridline)" />
        <XAxis dataKey="name" tick={{ fill: "var(--text-secondary)", fontSize: 11 }} axisLine={{ stroke: "var(--baseline)" }} tickLine={false} />
        <YAxis tick={{ fill: "var(--text-secondary)", fontSize: 11 }} axisLine={false} tickLine={false} width={34} />
        <ReferenceLine y={0} stroke="var(--baseline)" />
        <Tooltip
          formatter={(v) => [v.toFixed(3), "val R²"]}
          contentStyle={{ background: "var(--surface-1)", border: "1px solid var(--border)", borderRadius: 6, fontSize: 12 }}
        />
        <Bar dataKey="r2" radius={[4, 4, 0, 0]} isAnimationActive={false}>
          {data.map((d) => (
            <Cell key={d.key} fill={MODEL_META[d.key].color} opacity={d.key === winnerKey ? 1 : 0.55} />
          ))}
        </Bar>
      </BarChart>
    </div>
  );
}

function MetricsTable({ metrics }) {
  return (
    <table className="drift-table">
      <thead>
        <tr>
          <th>Metric</th>
          {MODEL_ORDER.map((k) => <th key={k}>{MODEL_META[k].label}</th>)}
          <th>Winner</th>
        </tr>
      </thead>
      <tbody>
        {METRICS.map((m) => {
          const entry = metrics[m.key];
          const winnerKey = FAMILY_TO_MODEL_KEY[entry.winner_family] || "baseline";
          return (
            <tr key={m.key}>
              <td>{m.label}</td>
              {MODEL_ORDER.map((k) => (
                <td key={k}>{entry.models[k]?.val ? entry.models[k].val.r2.toFixed(3) : "—"}</td>
              ))}
              <td>{MODEL_META[winnerKey].label}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export default function ModelMetricsSection({ modelMetrics }) {
  const [asTable, setAsTable] = useState(false);
  return (
    <div className="card">
      <div className="section-head">
        <h2>Model Performance (validation R²)</h2>
        <button className="link-button" onClick={() => setAsTable((v) => !v)}>
          {asTable ? "Show as chart" : "Show as table"}
        </button>
      </div>
      {!modelMetrics ? (
        <p className="muted">No training run has completed yet.</p>
      ) : asTable ? (
        <MetricsTable metrics={modelMetrics.metrics} />
      ) : (
        <div className="metric-chart-grid">
          {METRICS.map((m) => (
            <MetricChart key={m.key} metric={m} entry={modelMetrics.metrics[m.key]} />
          ))}
        </div>
      )}
    </div>
  );
}
