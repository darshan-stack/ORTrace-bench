// Browser smoke test: serves the static export, drops a real report.json onto
// the page and checks KPI, timeline and layer chart render. Run after
// `npm run build`. Screenshot is saved to docs/results/web_viewer_smoke.png.
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.resolve(here, "../out");
const reportPath = path.resolve(here, "../../docs/results/web_viewer_smoke_report.json");
const screenshotPath = path.resolve(here, "../../docs/results/web_viewer_smoke.png");

const mime = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };
const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(new URL(req.url, "http://x").pathname);
  let file = path.join(outDir, urlPath === "/" ? "index.html" : urlPath);
  if (!file.startsWith(outDir)) { res.writeHead(403); res.end(); return; }
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) file = path.join(outDir, "index.html");
  res.writeHead(200, { "content-type": mime[path.extname(file)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const { port } = server.address();

const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "networkidle" });

  const reportText = fs.readFileSync(reportPath, "utf8");
  const report = JSON.parse(reportText);
  await page.evaluate((text) => {
    const dt = new DataTransfer();
    dt.items.add(new File([text], "report.json", { type: "application/json" }));
    const hint = [...document.querySelectorAll("p")].find((p) => p.textContent.includes("Drop report.json here"));
    hint.closest("div").dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
  }, reportText);

  // KPI tab: latency stat card and model name.
  await page.getByText("p50 latency", { exact: true }).waitFor();
  assert.ok(await page.getByText(`${report.benchmark.latency_ms.p50.toFixed(3)} ms`).isVisible(), "p50 KPI value missing");
  assert.ok(await page.getByText(report.model.name).first().isVisible(), "model name missing");
  const kpiText = await page.locator("main").innerText();
  assert.match(kpiText, /throughput/i);
  console.log("KPI: rendered p50=" + report.benchmark.latency_ms.p50.toFixed(3) + " ms, model=" + report.model.name);

  // Timeline tab: SVG with event rects.
  await page.getByRole("button", { name: "Timeline" }).click();
  const timelineSvg = page.locator("main svg").first();
  await timelineSvg.waitFor();
  await page.waitForFunction(() => document.querySelectorAll("main svg rect").length > 0);
  const timelineRects = await page.locator("main svg rect").count();
  assert.ok(timelineRects > 0, "timeline has no event bars");
  console.log("Timeline: rendered " + timelineRects + " event rects from " + (report.timeline?.length ?? 0) + " events");

  // Layers tab: table and SQNR bar chart SVG.
  await page.getByRole("button", { name: "Layers" }).click();
  await page.getByText("SQNR per layer (dB)").waitFor();
  const layerRows = await page.locator("main table tbody tr").count();
  const layerBars = await page.locator("main svg rect").count();
  assert.ok(layerRows >= 10, "layer table has too few rows: " + layerRows);
  assert.ok(layerBars >= 10, "layer chart has too few bars: " + layerBars);
  console.log("Layers: rendered " + layerRows + " table rows and " + layerBars + " SQNR bars");

  await page.screenshot({ path: screenshotPath, fullPage: true });
  console.log("Screenshot saved: " + screenshotPath);
} finally {
  await browser.close();
  server.close();
}
