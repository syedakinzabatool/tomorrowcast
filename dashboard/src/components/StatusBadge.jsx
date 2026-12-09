import { STATUS_LABEL } from "../utils/thresholds";

// Status color never carries meaning alone -- always icon + label, per the
// dataviz skill's non-negotiables.
const ICON = { good: "●", warning: "▲", serious: "▲", critical: "■" };

export default function StatusBadge({ status, label }) {
  return (
    <span className={`status-badge status-${status}`}>
      <span aria-hidden="true">{ICON[status]}</span>
      {label || STATUS_LABEL[status]}
    </span>
  );
}
