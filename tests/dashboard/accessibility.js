// UI-020: keyboard nav / focus visibility / contrast / color-alone check.
const path = require("path");
const fs = require("fs");
const { launch, SITE_URL } = require("./lib/chrome");

const SHOT_DIR = path.join(__dirname, "screenshots");

function srgbToLin(c) {
  c /= 255;
  return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
function luminance([r, g, b]) {
  return 0.2126 * srgbToLin(r) + 0.7152 * srgbToLin(g) + 0.0722 * srgbToLin(b);
}
function parseRgb(str) {
  const m = str.match(/rgba?\(([^)]+)\)/);
  if (!m) return null;
  return m[1].split(",").map((n) => parseFloat(n));
}
function contrastRatio(fg, bg) {
  const L1 = luminance(fg) + 0.05;
  const L2 = luminance(bg) + 0.05;
  return L1 > L2 ? L1 / L2 : L2 / L1;
}

(async () => {
  const browser = await launch();
  const page = await browser.newPage();
  await page.setViewport({ width: 1440, height: 900 });
  const results = {};

  for (const theme of ["light", "dark"]) {
    await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: theme }]);
    await page.goto(SITE_URL, { waitUntil: "networkidle0", timeout: 30000 });
    await new Promise((r) => setTimeout(r, 600));

    // --- Keyboard tab order: Tab through first 8 focusable elements ---
    const tabSequence = [];
    await page.evaluate(() => document.activeElement?.blur());
    for (let i = 0; i < 8; i++) {
      await page.keyboard.press("Tab");
      const info = await page.evaluate(() => {
        const el = document.activeElement;
        if (!el || el === document.body) return null;
        const cs = getComputedStyle(el);
        const r = el.getBoundingClientRect();
        return {
          tag: el.tagName,
          cls: el.className?.toString().slice(0, 50),
          text: el.textContent?.trim().slice(0, 30),
          outlineStyle: cs.outlineStyle,
          outlineWidth: cs.outlineWidth,
          outlineColor: cs.outlineColor,
          boxShadow: cs.boxShadow,
          visibleRect: r.width > 0 && r.height > 0,
        };
      });
      tabSequence.push(info);
    }
    if (theme === "light") {
      await page.screenshot({ path: path.join(SHOT_DIR, "a11y-tab-focus-light.png") });
    }

    // --- aria-current on active sidebar tab ---
    const ariaCurrent = await page.evaluate(() => {
      const active = document.querySelector('.sidebar-nav-item[aria-current="page"]');
      return active ? active.textContent.trim() : null;
    });

    // --- Images alt text coverage ---
    const imgAlt = await page.evaluate(() =>
      Array.from(document.querySelectorAll("img")).map((img) => ({ hasAlt: !!img.alt && img.alt.trim().length > 0, alt: img.alt }))
    );

    // --- Color contrast samples ---
    const colorSamples = await page.evaluate(() => {
      function pick(sel) {
        const el = document.querySelector(sel);
        if (!el) return null;
        const cs = getComputedStyle(el);
        return { fg: cs.color, bg: cs.backgroundColor };
      }
      function pickWithAncestorBg(sel) {
        const el = document.querySelector(sel);
        if (!el) return null;
        const cs = getComputedStyle(el);
        let bg = cs.backgroundColor;
        let node = el;
        while ((bg === "rgba(0, 0, 0, 0)" || bg === "transparent") && node.parentElement) {
          node = node.parentElement;
          bg = getComputedStyle(node).backgroundColor;
        }
        return { fg: cs.color, bg };
      }
      return {
        bodyText: pickWithAncestorBg("h1"),
        mutedText: pickWithAncestorBg(".muted"),
        statusGoodBadge: pick(".status-good"),
        statusWarningBadge: pick(".status-warning"),
        statusSeriousBadge: pick(".status-serious"),
        statusCriticalBadge: pick(".status-critical"),
        sidebarActiveLabel: pickWithAncestorBg(".sidebar-nav-item.active"),
        reportText: pickWithAncestorBg(".report-text"),
      };
    });

    // --- Status badges: color-alone check -- icon+label present? ---
    const badgeStructure = await page.evaluate(() =>
      Array.from(document.querySelectorAll(".status-badge")).slice(0, 12).map((b) => ({
        hasSvgIcon: !!b.querySelector("svg"),
        hasTextLabel: b.textContent.trim().length > 0,
        className: b.className,
      }))
    );

    results[theme] = { tabSequence, ariaCurrent, imgAlt, colorSamples, badgeStructure };
  }

  // compute contrast ratios in node
  const contrastReport = {};
  for (const theme of ["light", "dark"]) {
    contrastReport[theme] = {};
    for (const [key, val] of Object.entries(results[theme].colorSamples)) {
      if (!val) continue;
      const fg = parseRgb(val.fg);
      const bg = parseRgb(val.bg);
      if (!fg || !bg) continue;
      contrastReport[theme][key] = {
        fg: val.fg,
        bg: val.bg,
        ratio: Number(contrastRatio(fg, bg).toFixed(2)),
      };
    }
  }

  fs.writeFileSync(path.join(__dirname, "accessibility-results.json"), JSON.stringify({ results, contrastReport }, null, 2));
  console.log(JSON.stringify({ results, contrastReport }, null, 2));
  await browser.close();
})().catch((e) => {
  console.error("A11Y FAILED:", e);
  process.exit(1);
});
