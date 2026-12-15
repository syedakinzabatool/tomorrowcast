import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronRight, Siren } from "lucide-react";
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
      <button className="alert-entry-head" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <div className="alert-entry-head-left">
          <motion.span
            className="chevron"
            animate={{ rotate: open ? 90 : 0 }}
            transition={{ duration: 0.18 }}
          >
            <ChevronRight size={15} aria-hidden="true" />
          </motion.span>
          <div>
            <strong>{formatDateTime(entry.generated_at)}</strong>
            <span className="muted"> &middot; {formatRelative(entry.generated_at)}</span>
          </div>
        </div>
        <div className="alert-hazards">
          {entry.triggered.map(([metric, level]) => (
            <StatusBadge key={metric} status="serious" label={`${metric}: ${level.replace(/_/g, " ")}`} />
          ))}
        </div>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            className="alert-entry-body-wrap"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
          >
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
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default function AlertsPanel({ alerts }) {
  return (
    <div className="card">
      <div className="section-head">
        <h2><Siren size={17} aria-hidden="true" className="section-head-icon" /> Alert History</h2>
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
