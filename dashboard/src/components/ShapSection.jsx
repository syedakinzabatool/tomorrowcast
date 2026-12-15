import { useState } from "react";
import { motion } from "framer-motion";
import { Microscope, ImageOff } from "lucide-react";
import { METRICS } from "../utils/metrics";

const GRID_VARIANTS = { hidden: {}, show: { transition: { staggerChildren: 0.06 } } };
const ITEM_VARIANTS = { hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0, transition: { duration: 0.3 } } };

function ShapFigure({ metric, note, base }) {
  const [failed, setFailed] = useState(false);
  return (
    <motion.figure className="shap-item" variants={ITEM_VARIANTS}>
      {failed ? (
        // An explicit "not available" state, not a silently-hidden broken
        // image -- wind_direction has no SHAP summary yet (Section 11 of
        // the report), and this is how that gap should actually look.
        <div className="shap-unavailable">
          <ImageOff size={20} aria-hidden="true" />
          <span>SHAP summary not available</span>
        </div>
      ) : (
        <img
          src={`${base}data/shap/${metric.key}_summary.png`}
          alt={`SHAP summary for ${metric.label}`}
          loading="lazy"
          onError={() => setFailed(true)}
        />
      )}
      <figcaption>
        <strong>{metric.label}</strong>
        <p>{note || "No note recorded yet."}</p>
      </figcaption>
    </motion.figure>
  );
}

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
          <ShapFigure key={m.key} metric={m} note={notes?.[m.key]} base={base} />
        ))}
      </motion.div>
    </div>
  );
}
