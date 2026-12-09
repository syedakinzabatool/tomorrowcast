import { METRICS } from "../utils/metrics";
import { formatRelative } from "../utils/api";
import StatusBadge from "./StatusBadge";

function Cell({ check, kind }) {
  if (!check) return <span className="muted">not enough data yet</span>;
  const label = kind === "data"
    ? `p = ${check.statistic.toFixed(3)}`
    : `${check.statistic.toFixed(2)}x test RMSE`;
  return <StatusBadge status={check.triggered ? "serious" : "good"} label={label} />;
}

export default function DriftPanel({ drift }) {
  return (
    <div className="card">
      <div className="section-head">
        <h2>Drift Monitor</h2>
        {drift && <span className="muted">checked {formatRelative(drift.generated_at)}</span>}
      </div>
      {!drift ? (
        <p className="muted">No drift check has run yet.</p>
      ) : (
        <>
          <table className="drift-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Data drift (7d vs. training)</th>
                <th>Model drift (recent vs. test RMSE)</th>
              </tr>
            </thead>
            <tbody>
              {METRICS.map((m) => {
                const row = drift.metrics[m.key] || {};
                return (
                  <tr key={m.key}>
                    <td>{m.label}</td>
                    <td><Cell check={row.data_drift} kind="data" /></td>
                    <td><Cell check={row.model_drift} kind="model" /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="muted drift-note">
            Data drift compares the last 7 live days against the full, multi-season training
            distribution -- it mostly detects normal seasonality, not necessarily a real problem
            with the model. {drift.dispatched_training && "An extra training run was dispatched from this check."}
          </p>
        </>
      )}
    </div>
  );
}
