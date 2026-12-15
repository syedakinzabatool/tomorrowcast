import { motion } from "framer-motion";
import { Activity, BarChart3, CloudSun, Code2, FlaskConical, LayoutDashboard } from "lucide-react";

export const TABS = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "activity", label: "Agent Activity", icon: Activity },
  { key: "performance", label: "Model Performance", icon: BarChart3 },
  { key: "eda", label: "EDA", icon: FlaskConical },
];

export default function Sidebar({ tab, setTab }) {
  return (
    <nav className="sidebar" aria-label="Dashboard sections">
      <div className="sidebar-brand">
        <CloudSun size={22} aria-hidden="true" />
        <div>
          <div className="sidebar-brand-title">AgentWeather</div>
          <div className="sidebar-brand-sub">Lahore, Pakistan</div>
        </div>
      </div>

      <ul className="sidebar-nav">
        {TABS.map((t) => {
          const Icon = t.icon;
          const active = t.key === tab;
          return (
            <li key={t.key}>
              <button
                className={active ? "sidebar-nav-item active" : "sidebar-nav-item"}
                onClick={() => setTab(t.key)}
                aria-current={active ? "page" : undefined}
              >
                {active && (
                  <motion.span
                    layoutId="sidebar-active-pill"
                    className="sidebar-nav-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 36 }}
                  />
                )}
                <Icon size={17} aria-hidden="true" className="sidebar-nav-icon" />
                <span>{t.label}</span>
              </button>
            </li>
          );
        })}
      </ul>

      <a
        className="sidebar-footer-link"
        href="https://github.com/syedakinzabatool/tomorrowcast"
        target="_blank"
        rel="noreferrer"
      >
        <Code2 size={15} aria-hidden="true" />
        source
      </a>
    </nav>
  );
}
