const { launch, SITE_URL } = require("./lib/chrome");

(async () => {
  const browser = await launch();
  const page = await browser.newPage();
  await page.setViewport({ width: 375, height: 812 });
  await page.goto(SITE_URL, { waitUntil: "networkidle0", timeout: 30000 });
  await new Promise((r) => setTimeout(r, 500));
  await page.evaluate(() => {
    const btns = Array.from(document.querySelectorAll(".sidebar-nav-item"));
    btns.find((b) => b.textContent.trim() === "Agent Activity")?.click();
  });
  await new Promise((r) => setTimeout(r, 600));

  const report = await page.evaluate(() => {
    const vw = document.documentElement.clientWidth;
    const offenders = [];
    document.querySelectorAll("*").forEach((el) => {
      const r = el.getBoundingClientRect();
      if (r.right > vw + 2 || r.width > vw + 2) {
        offenders.push({
          tag: el.tagName,
          cls: el.className?.toString().slice(0, 60),
          width: Math.round(r.width),
          right: Math.round(r.right),
          text: el.textContent?.slice(0, 40),
        });
      }
    });
    return { vw, offenders: offenders.slice(0, 25) };
  });
  console.log(JSON.stringify(report, null, 2));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
