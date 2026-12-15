const { launch, SITE_URL } = require("./lib/chrome");

(async () => {
  const browser = await launch();
  const page = await browser.newPage();
  const failed = [];
  const all = [];
  page.on("response", (res) => {
    all.push(`${res.status()} ${res.url()}`);
    if (res.status() >= 400) failed.push(`${res.status()} ${res.url()}`);
  });
  page.on("requestfailed", (req) => {
    failed.push(`FAILED(${req.failure()?.errorText}) ${req.url()}`);
  });

  await page.goto(SITE_URL, { waitUntil: "networkidle0", timeout: 30000 });
  await new Promise((r) => setTimeout(r, 500));

  // go to EDA tab and force scroll through whole page to trigger lazy loads
  await page.evaluate(() => {
    const btns = Array.from(document.querySelectorAll(".sidebar-nav-item"));
    btns.find((b) => b.textContent.trim() === "EDA")?.click();
  });
  await new Promise((r) => setTimeout(r, 500));
  await page.evaluate(async () => {
    const total = document.body.scrollHeight;
    for (let y = 0; y < total; y += 400) {
      window.scrollTo(0, y);
      await new Promise((r) => setTimeout(r, 80));
    }
    window.scrollTo(0, total);
  });
  await new Promise((r) => setTimeout(r, 2500));

  const imgStatus = await page.evaluate(() =>
    Array.from(document.querySelectorAll("img")).map((img) => ({
      src: img.src,
      alt: img.alt,
      naturalWidth: img.naturalWidth,
      complete: img.complete,
    }))
  );

  console.log("--- FAILED/4xx/5xx RESPONSES ---");
  console.log(failed.join("\n") || "(none)");
  console.log("\n--- IMG STATUS AFTER SCROLL+WAIT ---");
  console.log(JSON.stringify(imgStatus, null, 2));

  await browser.close();
})().catch((e) => {
  console.error("PROBE FAILED:", e);
  process.exit(1);
});
