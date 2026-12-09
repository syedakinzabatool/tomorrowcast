import { formatDateTime, formatRelative } from "../utils/api";

export default function WeatherReportCard({ report }) {
  return (
    <div className="card">
      <div className="section-head">
        <h2>Weather Report</h2>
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
    </div>
  );
}
