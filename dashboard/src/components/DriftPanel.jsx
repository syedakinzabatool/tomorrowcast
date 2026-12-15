import { useState } from "react";
import { motion } from "framer-motion";
import { Bot, GitBranch } from "lucide-react";
import { METRICS } from "../utils/metrics";
import { formatRelative } from "../utils/api";
import StatusBadge from "./StatusBadge";

const METRIC_LABEL = Object.fromEntries(METRICS.map((m) => [m.key, m.label]));
const EVENTS_PAGE_SIZE = 6;

function Cell({ check, kind }) {
  if (!check) return <span className="muted">not enough data yet</span>;
  const label = kind === "data"
    ? `p = ${check.statistic.toFixed(3)}`
    : `${check.statistic.toFixed(2)}x test RMSE`;
  return <StatusBadge status={check.triggered ? "serious" : "good"} label={label} />;
}

function EventRow({ event, index }) {
  return (
    <motion.li
      className="drift-event-row"
      initial={{ opacity: 0, x: -8 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.22, delay: Math.min(index, 8) * 0.03 }}
    >
      <StatusBadge
        status={event.action === "triggered_training" ? "critical" : "serious"}
        label={event.action === "triggered_training" ? "training dispatched" : "logged"}
      />
      <div className="drift-event-body">
        <strong>{METRIC_LABEL[event.metric] || event.metric}</strong>
        <span className="muted"> &middot; {event.drift_type} drift &middot; {formatRelative(event.generated_at)}</span>
        <div className="muted drift-event-stat">
          statistic {event.statistic?.toFixed?.(3) ?? event.statistic} (threshold {event.threshold?.toFixed?.(3) ?? event.threshold})
        </div>
      </div>
    </motion.li>
  );
}

function TeamAlertBanner({ teamAlert }) {
  if (!teamAlert) return null;
  return (
    <motion.div
      className="team-alert-banner"
      initial={{ opacity: 0, y: -6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
    >
      <Bot size={18} aria-hidden="true" />
      <div>
        <div className="team-alert-head">
          Team notified
          <span className="muted"> &middot; {teamAlert.provider === "template" ? "template fallback" : teamAlert.provider}</span>
        </div>
        <p>{teamAlert.text}</p>
      </div>
    </motion.div>
  );
}

export default function DriftPanel({ drift }) {
  const [showAllEvents, setShowAllEvents] = useState(false);
  const events = drift?.events || [];
  const visibleEvents = showAllEvents ? events : events.slice(0, EVENTS_PAGE_SIZE);

  return (
    <div className="card">
      <div className="section-head">
        <h2><GitBranch size={17} aria-hidden="true" className="section-head-icon" /> Drift Monitor</h2>
        {drift && <span className="muted">checked {formatRelative(drift.generated_at)}</span>}
      </div>
      {!drift ? (
        <p className="muted">No drift check has run yet.</p>
      ) : (
        <>
          <TeamAlertBanner teamAlert={drift.team_alert} />
          <div className="table-scroll">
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
          </div>
          <p className="muted drift-note">
            Data drift compares the last 7 live days against the full, multi-season training
            distribution -- it mostly detects normal seasonality, not necessarily a real problem
            with the model. {drift.dispatched_training && "An extra training run was dispatched from this check."}
          </p>

          {events.length > 0 && (
            <div className="drift-events">
              <div className="section-head drift-events-head">
                <h3>Drift Events</h3>
                <span className="muted">{events.length} logged</span>
              </div>
              <ul className="drift-events-list">
                {visibleEvents.map((event, i) => (
                  <EventRow key={event.generated_at + event.metric + i} event={event} index={i} />
                ))}
              </ul>
              {events.length > EVENTS_PAGE_SIZE && (
                <button className="link-button" onClick={() => setShowAllEvents((v) => !v)}>
                  {showAllEvents ? "Show fewer" : `Show all ${events.length}`}
                </button>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
