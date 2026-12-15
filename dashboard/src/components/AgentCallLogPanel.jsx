import { motion } from "framer-motion";
import { ScrollText } from "lucide-react";
import { formatDateTime, formatRelative } from "../utils/api";
import StatusBadge from "./StatusBadge";

const AGENT_LABEL = { alert: "Alert", weather_report: "Weather Report", drift: "Drift (team notice)" };

function StatusCell({ status }) {
  if (status === "success") return <StatusBadge status="good" label="answered" />;
  if (status === "template") return <StatusBadge status="serious" label="failed -> template fallback" />;
  return <StatusBadge status="warning" label={status} />;
}

// Brief: the dashboard's Agent Activity panel must show "failed agent
// calls", not just alerts/drift -- until this panel existed, a failed LLM
// call (both Groq and Gemini down, template fallback used) was only
// inferable indirectly from inside an alert's own per-audience detail.
export default function AgentCallLogPanel({ activity }) {
  const failedCount = activity?.filter((c) => c.status === "template").length || 0;

  return (
    <div className="card">
      <div className="section-head">
        <h2><ScrollText size={17} aria-hidden="true" className="section-head-icon" /> Agent Call Log</h2>
        <span className="muted">
          {activity?.length || 0} recent calls{failedCount > 0 && ` · ${failedCount} failed to template`}
        </span>
      </div>
      {!activity || activity.length === 0 ? (
        <p className="muted">No LLM calls logged yet -- Alert/Weather Report/Drift only call out when they have something to say.</p>
      ) : (
        <div className="table-scroll">
          <table className="drift-table">
            <thead>
              <tr>
                <th>When</th>
                <th>Agent</th>
                <th>Audience</th>
                <th>Provider</th>
                <th>Latency</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {activity.map((c, i) => (
                <motion.tr
                  key={c.generated_at + i}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ duration: 0.2, delay: Math.min(i, 10) * 0.025 }}
                >
                  <td title={formatDateTime(c.generated_at)}>{formatRelative(c.generated_at)}</td>
                  <td>{AGENT_LABEL[c.agent] || c.agent}</td>
                  <td>{c.audience ? c.audience.replace(/_/g, " ") : "—"}</td>
                  <td>{c.provider || "—"}</td>
                  <td>{c.latency_ms != null ? `${Math.round(c.latency_ms)}ms` : "—"}</td>
                  <td><StatusCell status={c.status} /></td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
