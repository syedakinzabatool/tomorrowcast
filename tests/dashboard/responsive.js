// UI-018 (responsive) + dark-theme spot checks across viewports/tabs.
const path = require("path");
const fs = require("fs");
const { launch, SITE_URL } = require("./lib/chrome");

const SHOT_DIR = path.join(__dirname, "screenshots");
fs.mkdirSync(SHOT_DIR, { recursive: true });

const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "tablet", width: 834, height: 1194 },
  { name: "mobile", width: 375, height: 812 },
];
const THEMES = ["light", "dark"];
const TABS = ["Overview", "Agent Activity", "Model Performance", "EDA"];

async function clickTab(page, label) {
  await page.evaluate((lbl) => {
    const btns = Array.from(document.querySelectorAll(".sidebar-nav-item"));
    btns.find((b) => b.textContent.trim() === lbl)?.click();
  }, label);
  await new Promise((r) => setTimeout(r, 500));
}

(async () => {
  const browser = await launch();
  const page = await browser.newPage();
  const results = [];

  for (const vp of VIEWPORTS) {
    for (const theme of THEMES) {
      await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: theme }]);
      await page.setViewport({ width: vp.width, height: vp.height });
      await page.goto(SITE_URL, { waitUntil: "networkidle0", timeout: 30000 });
      await new Promise((r) => setTimeout(r, 600));

      for (const tab of TABS) {
        if (tab !== "Overview") await clickTab(page, tab);
        // let framer-motion settle + lazy images near top load
        await new Promise((r) => setTimeout(r, 500));

        const check = await page.evaluate(() => {
          const body = document.body;
          const docEl = document.documentElement;
          const horizOverflow = docEl.scrollWidth - docEl.clientWidth;
          const sidebar = document.querySelector(".sidebar");
          const sidebarStyle = sidebar ? getComputedStyle(sidebar) : null;
          const metricGrid = document.querySelector(".metric-grid");
          const surfaceBg = getComputedStyle(document.querySelector(".card") || body).backgroundColor;
          const pageBg = getComputedStyle(body).backgroundColor;
          return {
            horizOverflowPx: horizOverflow,
            sidebarFlexDirection: sidebarStyle?.flexDirection || null,
            metricGridColumns: metricGrid ? getComputedStyle(metricGrid).gridTemplateColumns.split(" ").length : null,
            cardBg: surfaceBg,
            pageBg,
            colorScheme: getComputedStyle(docEl).colorScheme,
          };
        });

        const fname = `rz-${vp.name}-${theme}-${tab.replace(/\s+/g, "")}.png`;
        await page.screenshot({ path: path.join(SHOT_DIR, fname), fullPage: true });

        results.push({ viewport: vp.name, width: vp.width, theme, tab, ...check, screenshot: fname });
      }
    }
  }

  fs.writeFileSync(path.join(__dirname, "responsive-results.json"), JSON.stringify(results, null, 2));
  console.log(JSON.stringify(results, null, 2));
  await browser.close();
})().catch((e) => {
  console.error("RESPONSIVE FAILED:", e);
  process.exit(1);
});
