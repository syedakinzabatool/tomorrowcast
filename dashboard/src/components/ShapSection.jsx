import { motion } from "framer-motion";
import { Microscope } from "lucide-react";
import { METRICS } from "../utils/metrics";

const GRID_VARIANTS = { hidden: {}, show: { transition: { staggerChildren: 0.06 } } };
const ITEM_VARIANTS = { hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0, transition: { duration: 0.3 } } };

export default function ShapSection({ notes }) {
  const base = import.meta.env.BASE_URL;
  return (
    <div className="card">
      <h2><Microscope size={17} aria-hidden="true" className="section-head-icon" /> Explainability (SHAP, Random Forest)</h2>
      <p className="muted">
        Per-metric feature importance from the Random Forest model, regardless of whether it
        was the metric's final winner -- shows what the models are actually keying off.
      </p>
      {/* Reveal-on-mount, not whileInView: figures below load asynchronously
          and reflow the page as each image's natural size resolves, which
          raced the IntersectionObserver that whileInView depends on and
          left the last figure stuck invisible (opacity never left ~0). A
          mount-time stagger (same pattern as the metric/model-chart grids)
          sidesteps that whole class of bug. */}
      <motion.div className="shap-grid" variants={GRID_VARIANTS} initial="hidden" animate="show">
        {METRICS.map((m) => (
          <motion.figure key={m.key} className="shap-item" variants={ITEM_VARIANTS}>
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
          </motion.figure>
        ))}
      </motion.div>
    </div>
  );
}
