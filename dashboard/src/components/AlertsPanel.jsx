import { useState } from "react";
import { formatDateTime, formatRelative } from "../utils/api";
import StatusBadge from "./StatusBadge";

const AUDIENCE_LABEL = {
  general_public: "General public",
  sensitive_groups: "Sensitive groups",
  outdoor_workers: "Outdoor workers",
};

function AlertEntry({ entry }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="alert-entry">
      <button className="alert-entry-head" onClick={() => setOpen((v) => !v)}>
        <div>
          <strong>{formatDateTime(entry.generated_at)}</strong>
          <span className="muted"> &middot; {formatRelative(entry.generated_at)}</span>
        </div>
        <div className="alert-hazards">
          {entry.triggered.map(([metric, level]) => (
            <StatusBadge key={metric} status="serious" label={`${metric}: ${level.replace(/_/g, " ")}`} />
          ))}
        </div>
      </button>
      {open && (
        <div className="alert-entry-body">
          {Object.entries(entry.alerts).map(([audience, text]) => (
            <div key={audience} className="alert-audience">
              <div className="alert-audience-head">
                {AUDIENCE_LABEL[audience] || audience}
                <span className="muted"> &middot; {entry.providers?.[audience] === "template" ? "template fallback" : entry.providers?.[audience]}</span>
              </div>
              <p>{text}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function AlertsPanel({ alerts }) {
  return (
    <div className="card">
      <div className="section-head">
        <h2>Alert History</h2>
        <span className="muted">{alerts?.length || 0} recent</span>
      </div>
      {!alerts || alerts.length === 0 ? (
        <p className="muted">No alerts have fired yet -- every forecast has stayed under threshold.</p>
      ) : (
        <div className="alert-list">
          {alerts.map((entry, i) => (
            <AlertEntry key={entry.generated_at + i} entry={entry} />
          ))}
        </div>
      )}
    </div>
  );
}
