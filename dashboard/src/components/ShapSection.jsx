import { METRICS } from "../utils/metrics";

export default function ShapSection({ notes }) {
  const base = import.meta.env.BASE_URL;
  return (
    <div className="card">
      <h2>Explainability (SHAP, Random Forest)</h2>
      <p className="muted">
        Per-metric feature importance from the Random Forest model, regardless of whether it
        was the metric's final winner -- shows what the models are actually keying off.
      </p>
      <div className="shap-grid">
        {METRICS.map((m) => (
          <figure key={m.key} className="shap-item">
            <img
              src={`${base}data/shap/${m.key}_summary.png`}
              alt={`SHAP summary for ${m.label}`}
              loading="lazy"
              onError={(e) => { e.currentTarget.style.display = "none"; }}
            />
            <figcaption>
              <strong>{m.label}</strong>
              <p>{notes?.[m.key] || "No note recorded yet."}</p>
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}
