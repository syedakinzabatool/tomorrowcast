import { useEffect, useState } from "react";
import { loadData, formatRelative } from "./utils/api";
import { METRICS } from "./utils/metrics";
import MetricCard from "./components/MetricCard";
import WeatherReportCard from "./components/WeatherReportCard";
import AlertsPanel from "./components/AlertsPanel";
import DriftPanel from "./components/DriftPanel";
import AgentCallLogPanel from "./components/AgentCallLogPanel";
import ModelMetricsSection from "./components/ModelMetricsSection";
import ShapSection from "./components/ShapSection";
import EdaSection from "./components/EdaSection";

const TABS = ["Overview", "Agent Activity", "Model Performance", "EDA"];

export default function App() {
  const [tab, setTab] = useState("Overview");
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

  return (
    <>
      <header className="app-header">
        <div>
          <h1>AgentWeather</h1>
          <p className="muted">Lahore, Pakistan &middot; 24h-ahead forecast, 4-agent automated pipeline</p>
        </div>
        {forecast && <span className="muted">last run {formatRelative(forecast.generated_at)}</span>}
      </header>

      <nav className="tab-nav">
        {TABS.map((t) => (
          <button key={t} className={t === tab ? "tab active" : "tab"} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </nav>

      {!loaded ? (
        <p className="muted">Loading…</p>
      ) : (
        <>
          {tab === "Overview" && (
            <>
              <div className="metric-grid">
                {METRICS.map((m) => (
                  <MetricCard key={m.key} metric={m} data={forecast?.metrics?.[m.key]} />
                ))}
              </div>
              <WeatherReportCard report={report} />
            </>
          )}

          {tab === "Agent Activity" && (
            <>
              <AlertsPanel alerts={alerts} />
              <DriftPanel drift={drift} />
              <AgentCallLogPanel activity={agentActivity} />
            </>
          )}

          {tab === "Model Performance" && <ModelMetricsSection modelMetrics={modelMetrics} />}

          {tab === "EDA" && (
            <>
              <ShapSection notes={shapNotes} />
              <EdaSection />
            </>
          )}
        </>
      )}

      <footer className="app-footer muted">
        Data refreshes automatically each hour from a 4-agent LangGraph pipeline on Hopsworks
        &middot; <a href="https://github.com/syedakinzabatool/tomorrowcast" target="_blank" rel="noreferrer">source</a>
      </footer>
    </>
  );
}
