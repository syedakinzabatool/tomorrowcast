import { motion } from "framer-motion";
import { Newspaper } from "lucide-react";
import { formatDateTime, formatRelative } from "../utils/api";

export default function WeatherReportCard({ report }) {
  return (
    <motion.div
      className="card hero-card"
      initial={{ opacity: 0, y: -10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="section-head">
        <h2><Newspaper size={17} aria-hidden="true" className="section-head-icon" /> Weather Report</h2>
        {report && <span className="muted">updated {formatRelative(report.generated_at)}</span>}
      </div>
      {!report ? (
        <p className="muted">No report generated yet.</p>
      ) : (
        <>
          <p className="report-text">{report.text}</p>
          <div className="report-meta muted">
            For {formatDateTime(report.target_timestamp)} &middot; written by{" "}
            {report.provider === "template" ? "deterministic template (LLMs unavailable)" : report.provider}
          </div>
        </>
      )}
    </motion.div>
  );
}
