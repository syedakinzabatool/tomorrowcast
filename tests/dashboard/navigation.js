// UI-016 (refresh) + UI-019 (reload/back/forward/revisit stability).
const path = require("path");
const fs = require("fs");
const { launch, SITE_URL } = require("./lib/chrome");
const SHOT_DIR = path.join(__dirname, "screenshots");

async function clickTab(page, label) {
  await page.evaluate((lbl) => {
    document.querySelectorAll(".sidebar-nav-item").forEach((b) => {
      if (b.textContent.trim() === lbl) b.click();
    });
  }, label);
  await new Promise((r) => setTimeout(r, 500));
}

async function snapshot(page) {
  return page.evaluate(() => ({
    url: location.href,
    activeTab: document.querySelector('.sidebar-nav-item[aria-current="page"]')?.textContent.trim(),
    metricCardCount: document.querySelectorAll(".metric-card").length,
    sidebarNavItemCount: document.querySelectorAll(".sidebar-nav-item").length,
    h1: document.querySelector("h1")?.textContent,
  }));
}

(async () => {
  const browser = await launch();
  const page = await browser.newPage();
  await page.setViewport({ width: 1440, height: 900 });
  const log = [];

  await page.goto(SITE_URL, { waitUntil: "networkidle0", timeout: 30000 });
  await new Promise((r) => setTimeout(r, 600));
  log.push({ step: "initial load", ...(await snapshot(page)) });

  // --- UI-016: refresh (double reload) ---
  await page.reload({ waitUntil: "networkidle0" });
  await new Promise((r) => setTimeout(r, 600));
  log.push({ step: "after reload #1", ...(await snapshot(page)) });
  await page.reload({ waitUntil: "networkidle0" });
  await new Promise((r) => setTimeout(r, 600));
  log.push({ step: "after reload #2", ...(await snapshot(page)) });
  await page.screenshot({ path: path.join(SHOT_DIR, "nav-after-double-reload.png"), fullPage: false });

  // --- UI-019: switch tab, then browser back/forward ---
  await clickTab(page, "Agent Activity");
  log.push({ step: "clicked Agent Activity (no URL push expected -- SPA has no router)", ...(await snapshot(page)) });

  const urlBeforeBack = page.url();
  await page.goBack({ waitUntil: "networkidle0", timeout: 10000 }).catch((e) => log.push({ step: "goBack errored", error: e.message }));
  await new Promise((r) => setTimeout(r, 600));
  log.push({ step: "after browser back()", urlBefore: urlBeforeBack, ...(await snapshot(page)) });

  await page.goForward({ waitUntil: "networkidle0", timeout: 10000 }).catch((e) => log.push({ step: "goForward errored", error: e.message }));
  await new Promise((r) => setTimeout(r, 600));
  log.push({ step: "after browser forward()", ...(await snapshot(page)) });

  // --- revisit sections repeatedly ---
  for (const tab of ["Overview", "Model Performance", "EDA", "Overview"]) {
    await clickTab(page, tab);
    log.push({ step: `revisit ${tab}`, ...(await snapshot(page)) });
  }

  fs.writeFileSync(path.join(__dirname, "navigation-results.json"), JSON.stringify(log, null, 2));
  console.log(JSON.stringify(log, null, 2));
  await browser.close();
})().catch((e) => {
  console.error("NAV FAILED:", e);
  process.exit(1);
});
