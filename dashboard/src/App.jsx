import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, RadioTower } from "lucide-react";
import { loadData, formatRelative } from "./utils/api";
import { METRICS } from "./utils/metrics";
import Sidebar, { TABS } from "./components/Sidebar";
import MetricCard from "./components/MetricCard";
import WeatherReportCard from "./components/WeatherReportCard";
import AlertsPanel from "./components/AlertsPanel";
import DriftPanel from "./components/DriftPanel";
import AgentCallLogPanel from "./components/AgentCallLogPanel";
import ModelMetricsSection from "./components/ModelMetricsSection";
import ShapSection from "./components/ShapSection";
import EdaSection from "./components/EdaSection";

const GRID_VARIANTS = {
  hidden: {},
  show: { transition: { staggerChildren: 0.05 } },
};

const PANEL_TRANSITION = { duration: 0.22, ease: [0.22, 1, 0.36, 1] };

export default function App() {
  const [tab, setTab] = useState("overview");
  const [forecast, setForecast] = useState(null);
  const [report, setReport] = useState(null);
  const [alerts, setAlerts] = useState(null);
  const [drift, setDrift] = useState(null);
  const [agentActivity, setAgentActivity] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);
  const [shapNotes, setShapNotes] = useState(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    Promise.all([
      loadData("forecast"),
      loadData("report"),
      loadData("alerts"),
      loadData("drift"),
      loadData("model_metrics"),
      loadData("shap/notes"),
      loadData("agent_activity"),
    ]).then(([f, r, a, d, mm, sn, aa]) => {
      setForecast(f);
      setReport(r);
      setAlerts(a);
      setDrift(d);
      setModelMetrics(mm);
      setShapNotes(sn);
      setAgentActivity(aa);
      setLoaded(true);
    });
  }, []);

  const activeAlertCount = (drift?.triggered?.length || 0);
  const latestAlertHazards = alerts?.[0]?.triggered?.length || 0;
  const currentTab = TABS.find((t) => t.key === tab);

  return (
    <div className="shell">
      <Sidebar tab={tab} setTab={setTab} />

      <main className="shell-main">
        <header className="content-header">
          <h1>{currentTab?.label}</h1>
          <div className="status-chips">
            {forecast && (
              <span className="status-chip">
                <RadioTower size={13} aria-hidden="true" />
                last run {formatRelative(forecast.generated_at)}
              </span>
            )}
            {latestAlertHazards > 0 && (
              <span className="status-chip status-chip-warn">
                <AlertTriangle size={13} aria-hidden="true" />
                {latestAlertHazards} active hazard{latestAlertHazards > 1 ? "s" : ""}
              </span>
            )}
            {activeAlertCount > 0 && (
              <span className="status-chip status-chip-warn">
                <AlertTriangle size={13} aria-hidden="true" />
                {activeAlertCount} drift flag{activeAlertCount > 1 ? "s" : ""}
              </span>
            )}
          </div>
        </header>

        {!loaded ? (
          <p className="muted">Loading…</p>
        ) : (
          <AnimatePresence mode="wait">
            <motion.div
              key={tab}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={PANEL_TRANSITION}
            >
              {tab === "overview" && (
                <>
                  <WeatherReportCard report={report} />
                  <motion.div
                    className="metric-grid"
                    variants={GRID_VARIANTS}
                    initial="hidden"
                    animate="show"
                  >
                    {METRICS.map((m) => (
                      <MetricCard key={m.key} metric={m} data={forecast?.metrics?.[m.key]} />
                    ))}
                  </motion.div>
                </>
              )}

              {tab === "activity" && (
                <>
                  <div className="activity-grid">
                    <AlertsPanel alerts={alerts} />
                    <DriftPanel drift={drift} />
                  </div>
                  <AgentCallLogPanel activity={agentActivity} />
                </>
              )}

              {tab === "performance" && <ModelMetricsSection modelMetrics={modelMetrics} />}

              {tab === "eda" && (
                <>
                  <ShapSection notes={shapNotes} />
                  <EdaSection />
                </>
              )}
            </motion.div>
          </AnimatePresence>
        )}

        <footer className="app-footer muted">
          Data refreshes automatically each hour from a 4-agent LangGraph pipeline on Hopsworks
        </footer>
      </main>
    </div>
  );
}
