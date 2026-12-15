// Main DOM audit: desktop viewport, light theme (prefers-color-scheme).
// Covers UI-001, 002, 003, 004, 005, 006, 007, 008, 009, 010, 011, 012,
// 013, 014, 015, 017 at the DOM/data level. Screenshots of all 4 tabs.
const path = require("path");
const fs = require("fs");
const { launch, SITE_URL } = require("./lib/chrome");

const SHOT_DIR = path.join(__dirname, "screenshots");
fs.mkdirSync(SHOT_DIR, { recursive: true });

async function clickTab(page, label) {
  const clicked = await page.evaluate((lbl) => {
    const btns = Array.from(document.querySelectorAll(".sidebar-nav-item"));
    const btn = btns.find((b) => b.textContent.trim() === lbl);
    if (!btn) return false;
    btn.click();
    return true;
  }, label);
  // wait for framer-motion panel transition
  await new Promise((r) => setTimeout(r, 450));
  return clicked;
}

(async () => {
  const browser = await launch();
  const page = await browser.newPage();
  await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: "light" }]);
  await page.setViewport({ width: 1440, height: 900 });

  const consoleErrors = [];
  page.on("pageerror", (e) => consoleErrors.push(`pageerror: ${e.message}`));
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(`console.error: ${msg.text()}`);
  });

  const results = {};

  // --- UI-001: load ---
  const resp = await page.goto(SITE_URL, { waitUntil: "networkidle0", timeout: 30000 });
  await new Promise((r) => setTimeout(r, 600));
  results.httpStatus = resp.status();
  results.title = await page.title();
  results.shellPresent = await page.evaluate(() => !!document.querySelector(".shell"));
  results.sidebarBrand = await page.evaluate(() => ({
    title: document.querySelector(".sidebar-brand-title")?.textContent,
    sub: document.querySelector(".sidebar-brand-sub")?.textContent,
  }));
  results.consoleErrorsAfterLoad = [...consoleErrors];
  await page.screenshot({ path: path.join(SHOT_DIR, "01-overview-desktop-light.png"), fullPage: true });

  // --- UI-002/003/004: any input fields / city selector at all? ---
  results.inputFields = await page.evaluate(() =>
    Array.from(document.querySelectorAll("input, select, textarea, form")).map((el) => el.outerHTML.slice(0, 120))
  );

  // --- UI-005/007: metric cards on Overview ---
  results.metricCards = await page.evaluate(() => {
    return Array.from(document.querySelectorAll(".metric-card")).map((card) => ({
      label: card.querySelector(".metric-label")?.textContent,
      hero: card.querySelector(".metric-hero")?.textContent?.replace(/\s+/g, " ").trim(),
      unit: card.querySelector(".metric-unit")?.textContent,
      direction: card.querySelector(".metric-direction")?.textContent || null,
      statusBadgeText: card.querySelector(".status-badge")?.textContent,
      hasIconInBadge: !!card.querySelector(".status-badge svg"),
      rainProb: Array.from(card.querySelectorAll(".metric-sub")).find((n) => /chance of rain/.test(n.textContent))?.textContent || null,
      lastNText: Array.from(card.querySelectorAll(".metric-sub")).find((n) => /last \d+h/.test(n.textContent))?.textContent || null,
    }));
  });

  // --- raw forecast.json for cross-check (UI-006/007/008) ---
  results.forecastRaw = await page.evaluate(async () => {
    const r = await fetch(location.origin + location.pathname + "data/forecast.json");
    return r.ok ? r.json() : null;
  });

  // --- UI-008: freshness chip ---
  results.statusChips = await page.evaluate(() =>
    Array.from(document.querySelectorAll(".status-chip")).map((c) => c.textContent.trim())
  );

  // --- UI-009: weather report card ---
  results.weatherReport = await page.evaluate(() => {
    const card = document.querySelector(".hero-card");
    return card
      ? {
          headerUpdated: card.querySelector(".section-head .muted")?.textContent,
          text: card.querySelector(".report-text")?.textContent?.slice(0, 160),
          meta: card.querySelector(".report-meta")?.textContent,
        }
      : null;
  });

  // --- Switch to Agent Activity tab: UI-010, 011, 014, 015, 017 ---
  await clickTab(page, "Agent Activity");
  await page.screenshot({ path: path.join(SHOT_DIR, "02-activity-desktop-light.png"), fullPage: true });

  results.alertsPanel = await page.evaluate(() => {
    const cards = Array.from(document.querySelectorAll(".card"));
    const alertsCard = cards.find((c) => c.querySelector("h2")?.textContent.includes("Alert History"));
    if (!alertsCard) return null;
    const entries = Array.from(alertsCard.querySelectorAll(".alert-entry"));
    return {
      countLabel: alertsCard.querySelector(".section-head .muted")?.textContent,
      emptyMsg: alertsCard.querySelector("p.muted")?.textContent || null,
      entryCount: entries.length,
      firstEntry: entries[0]
        ? {
            when: entries[0].querySelector("strong")?.textContent,
            hazardBadges: Array.from(entries[0].querySelectorAll(".alert-hazards .status-badge")).map((b) => ({
              text: b.textContent,
              hasIcon: !!b.querySelector("svg"),
              className: b.className,
            })),
          }
        : null,
    };
  });

  // expand first alert entry to check per-audience detail
  results.firstAlertExpanded = await page.evaluate(() => {
    const btn = document.querySelector(".alert-entry-head");
    if (!btn) return null;
    btn.click();
    return true;
  });
  await new Promise((r) => setTimeout(r, 400));
  results.firstAlertBody = await page.evaluate(() => {
    const body = document.querySelector(".alert-entry-body");
    if (!body) return null;
    return Array.from(body.querySelectorAll(".alert-audience")).map((a) => ({
      head: a.querySelector(".alert-audience-head")?.textContent?.replace(/\s+/g, " ").trim(),
      textLen: a.querySelector("p")?.textContent?.length,
    }));
  });
  await page.screenshot({ path: path.join(SHOT_DIR, "03-activity-alert-expanded.png"), fullPage: true });

  results.driftPanel = await page.evaluate(() => {
    const cards = Array.from(document.querySelectorAll(".card"));
    const driftCard = cards.find((c) => c.querySelector("h2")?.textContent.includes("Drift Monitor"));
    if (!driftCard) return null;
    const rows = Array.from(driftCard.querySelectorAll(".drift-table tbody tr")).map((r) => {
      const tds = r.querySelectorAll("td");
      return {
        metric: tds[0]?.textContent,
        dataDrift: tds[1]?.textContent?.trim(),
        modelDrift: tds[2]?.textContent?.trim(),
      };
    });
    return {
      teamAlertBannerPresent: !!driftCard.querySelector(".team-alert-banner"),
      rows,
      note: driftCard.querySelector(".drift-note")?.textContent?.trim(),
      eventsSectionPresent: !!driftCard.querySelector(".drift-events"),
    };
  });

  results.agentCallLog = await page.evaluate(() => {
    const cards = Array.from(document.querySelectorAll(".card"));
    const logCard = cards.find((c) => c.querySelector("h2")?.textContent.includes("Agent Call Log"));
    if (!logCard) return null;
    const rows = Array.from(logCard.querySelectorAll("table tbody tr")).map((r) => {
      const tds = r.querySelectorAll("td");
      return Array.from(tds).map((td) => td.textContent.trim());
    });
    return {
      countLabel: logCard.querySelector(".section-head .muted")?.textContent?.trim(),
      rowCount: rows.length,
      sampleRows: rows.slice(0, 5),
      headers: Array.from(logCard.querySelectorAll("table thead th")).map((th) => th.textContent),
    };
  });

  results.agentActivityRaw = await page.evaluate(async () => {
    const r = await fetch(location.origin + location.pathname + "data/agent_activity.json");
    return r.ok ? r.json() : null;
  });
  results.driftRaw = await page.evaluate(async () => {
    const r = await fetch(location.origin + location.pathname + "data/drift.json");
    return r.ok ? r.json() : null;
  });
  results.alertsRaw = await page.evaluate(async () => {
    const r = await fetch(location.origin + location.pathname + "data/alerts.json");
    return r.ok ? r.json() : null;
  });

  // --- Model Performance tab: UI-005 (7th chart), UI-012-ish model metrics ---
  await clickTab(page, "Model Performance");
  await page.screenshot({ path: path.join(SHOT_DIR, "04-performance-desktop-light.png"), fullPage: true });
  results.modelPerformance = await page.evaluate(() => {
    const cards = Array.from(document.querySelectorAll(".metric-chart-card"));
    return {
      chartCount: cards.length,
      titles: cards.map((c) => c.querySelector("strong")?.textContent?.replace(/\s+/g, " ").trim()),
    };
  });
  // toggle to table view
  await page.evaluate(() => document.querySelector(".link-button")?.click());
  await new Promise((r) => setTimeout(r, 300));
  results.modelPerformanceTable = await page.evaluate(() => {
    const table = document.querySelector(".drift-table");
    if (!table) return null;
    return {
      headers: Array.from(table.querySelectorAll("thead th")).map((th) => th.textContent),
      rowCount: table.querySelectorAll("tbody tr").length,
      rows: Array.from(table.querySelectorAll("tbody tr")).map((r) =>
        Array.from(r.querySelectorAll("td")).map((td) => td.textContent)
      ),
    };
  });
  await page.screenshot({ path: path.join(SHOT_DIR, "05-performance-table-desktop-light.png"), fullPage: true });

  // --- EDA tab: UI-012, UI-013 ---
  await clickTab(page, "EDA");
  await new Promise((r) => setTimeout(r, 800)); // allow lazy images to settle
  await page.screenshot({ path: path.join(SHOT_DIR, "06-eda-desktop-light.png"), fullPage: true });

  results.shapSection = await page.evaluate(() => {
    const cards = Array.from(document.querySelectorAll(".card"));
    const shapCard = cards.find((c) => c.querySelector("h2")?.textContent.includes("Explainability"));
    if (!shapCard) return null;
    const figs = Array.from(shapCard.querySelectorAll("figure"));
    return {
      headerText: shapCard.querySelector("h2")?.textContent,
      mentionsLime: /lime/i.test(shapCard.textContent),
      figureCount: figs.length,
      figures: figs.map((f) => ({
        alt: f.querySelector("img")?.alt,
        src: f.querySelector("img")?.src,
        naturalWidth: f.querySelector("img")?.naturalWidth,
        caption: f.querySelector("figcaption")?.textContent?.replace(/\s+/g, " ").trim().slice(0, 140),
      })),
    };
  });

  results.edaSection = await page.evaluate(() => {
    const cards = Array.from(document.querySelectorAll(".card"));
    const edaCard = cards.find((c) => c.querySelector("h2")?.textContent.includes("Exploratory Data Analysis"));
    if (!edaCard) return null;
    const figs = Array.from(edaCard.querySelectorAll("figure"));
    return {
      figureCount: figs.length,
      figures: figs.map((f) => ({
        alt: f.querySelector("img")?.alt,
        src: f.querySelector("img")?.src,
        naturalWidth: f.querySelector("img")?.naturalWidth,
        naturalHeight: f.querySelector("img")?.naturalHeight,
        complete: f.querySelector("img")?.complete,
      })),
    };
  });

  results.consoleErrorsFinal = consoleErrors;

  fs.writeFileSync(path.join(__dirname, "audit-results.json"), JSON.stringify(results, null, 2));
  console.log("DONE. Console errors total:", consoleErrors.length);
  console.log(JSON.stringify(results, null, 2).slice(0, 2000));

  await browser.close();
})().catch((e) => {
  console.error("AUDIT FAILED:", e);
  process.exit(1);
});
