import { AlertTriangle, CheckCircle2, OctagonAlert, TriangleAlert } from "lucide-react";
import { STATUS_LABEL } from "../utils/thresholds";

// Status color never carries meaning alone -- always icon + label, per the
// dataviz skill's non-negotiables. Icon shapes mirror the old glyphs
// (circle/triangle/triangle/square-ish) so the good/warning/serious/
// critical distinction still reads in grayscale or for a color-blind user.
const ICON = { good: CheckCircle2, warning: AlertTriangle, serious: TriangleAlert, critical: OctagonAlert };

export default function StatusBadge({ status, label }) {
  const Icon = ICON[status] || CheckCircle2;
  return (
    <span className={`status-badge status-${status}`}>
      <Icon size={13} strokeWidth={2.5} aria-hidden="true" />
      {label || STATUS_LABEL[status]}
    </span>
  );
}
