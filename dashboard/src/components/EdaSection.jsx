import { motion } from "framer-motion";
import { LineChart } from "lucide-react";

const FIGURES = [
  { file: "01_distributions.png", caption: "Per-metric distributions across the full backfilled history." },
  { file: "02a_row_coverage.png", caption: "Row-level coverage: hours with vs. without a complete observation." },
  { file: "02b_field_sources.png", caption: "Field-level source: direct measurement vs. imputed/derived." },
  { file: "03a_hourly_pattern.png", caption: "Diurnal pattern per metric." },
  { file: "03b_monthly_pattern.png", caption: "Seasonal pattern per metric." },
  { file: "04_correlation.png", caption: "Cross-metric correlation heatmap." },
  { file: "05_wind_rose.png", caption: "Wind rose; naive mean vs. circular mean for wind direction." },
];

const GRID_VARIANTS = { hidden: {}, show: { transition: { staggerChildren: 0.06 } } };
const ITEM_VARIANTS = { hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0, transition: { duration: 0.3 } } };

export default function EdaSection() {
  const base = import.meta.env.BASE_URL;
  return (
    <div className="card">
      <h2><LineChart size={17} aria-hidden="true" className="section-head-icon" /> Exploratory Data Analysis</h2>
      <p className="muted">From the Phase 4 notebook, run against the full ~2-year backfilled history.</p>
      {/* See ShapSection's identical note: mount-time stagger, not
          whileInView, to avoid the async-image-reflow/IntersectionObserver
          race that left a figure stuck invisible. */}
      <motion.div className="shap-grid" variants={GRID_VARIANTS} initial="hidden" animate="show">
        {FIGURES.map((f) => (
          <motion.figure key={f.file} className="shap-item" variants={ITEM_VARIANTS}>
            <img src={`${base}eda/${f.file}`} alt={f.caption} loading="lazy" />
            <figcaption>{f.caption}</figcaption>
          </motion.figure>
        ))}
      </motion.div>
    </div>
  );
}
