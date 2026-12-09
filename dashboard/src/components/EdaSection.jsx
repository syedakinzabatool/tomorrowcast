const FIGURES = [
  { file: "01_distributions.png", caption: "Per-metric distributions across the full backfilled history." },
  { file: "02a_row_coverage.png", caption: "Row-level coverage: hours with vs. without a complete observation." },
  { file: "02b_field_sources.png", caption: "Field-level source: direct measurement vs. imputed/derived." },
  { file: "03a_hourly_pattern.png", caption: "Diurnal pattern per metric." },
  { file: "03b_monthly_pattern.png", caption: "Seasonal pattern per metric." },
  { file: "04_correlation.png", caption: "Cross-metric correlation heatmap." },
  { file: "05_wind_rose.png", caption: "Wind rose; naive mean vs. circular mean for wind direction." },
];

export default function EdaSection() {
  const base = import.meta.env.BASE_URL;
  return (
    <div className="card">
      <h2>Exploratory Data Analysis</h2>
      <p className="muted">From the Phase 4 notebook, run against the full ~2-year backfilled history.</p>
      <div className="shap-grid">
        {FIGURES.map((f) => (
          <figure key={f.file} className="shap-item">
            <img src={`${base}eda/${f.file}`} alt={f.caption} loading="lazy" />
            <figcaption>{f.caption}</figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}
