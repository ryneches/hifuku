// A smoke test of the application page in headless Chromium, on this
// machine's GPU.  It serves a built site, opens the page, and works through
// the checks of the manual checklist: a survey runs to its end, a hover
// shows a trace, a click draws a tree, the survey downloads as JSON, a new
// gene clears the last run, and Stop stops a run.
//
//   mkdocs build -d /tmp/hifuku-site && cd web && npm run smoke -- /tmp/hifuku-site
//
// It needs Playwright's Chromium (npx playwright install chromium) and a GPU
// that Chromium's WebGPU can reach.  Add --software to allow a software
// adapter.

import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { chromium } from "playwright-core";

const site = process.argv.find((a, k) => k > 1 && !a.startsWith("--"));
if (!site) {
  console.error("usage: npm run smoke -- <built site folder> [--software]");
  process.exit(2);
}
const software = process.argv.includes("--software");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json",
                ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png" };

const server = createServer(async (req, res) => {
  let path = normalize(join(site, decodeURIComponent(new URL(req.url ?? "/", "http://x").pathname)));
  try {
    if ((await stat(path)).isDirectory()) path = join(path, "index.html");
    res.writeHead(200, { "content-type": TYPES[extname(path)] ?? "application/octet-stream" });
    res.end(await readFile(path));
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(null)));
const address = server.address();
const base = `http://127.0.0.1:${typeof address === "object" && address ? address.port : 0}`;

/** @type {string[]} */
const failures = [];
/** @param {boolean} ok @param {string} what */
function check(ok, what) {
  console.log(`${ok ? "ok  " : "FAIL"} ${what}`);
  if (!ok) failures.push(what);
}

const browser = await chromium.launch({
  args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--ignore-gpu-blocklist"],
});
try {
  const page = await browser.newPage({ acceptDownloads: true, viewport: { width: 1280, height: 1100 } });
  /** @type {string[]} */
  const errors = [];
  // Errors of the page itself and failed requests to this site.  The site's
  // theme also asks GitHub for the repository's latest release, which is not
  // the page's concern.
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400 && r.url().startsWith(base)) errors.push(`${r.status()} ${r.url()}`);
  });
  page.on("console", (m) => {
    if (m.type() === "error" && !m.text().startsWith("Failed to load resource")) errors.push(m.text());
  });

  await page.goto(`${base}/app/${software ? "?software" : ""}`);
  const status = page.locator(".hifuku-app .status");
  await page.waitForFunction(() => {
    const s = document.querySelector(".hifuku-app .status");
    return s && !s.textContent?.startsWith("Looking");
  }, null, { timeout: 120000 });
  const statusText = await status.textContent();
  console.log(`     status: ${statusText}`);
  check(/Running on/.test(statusText ?? ""), "a WebGPU device and an arithmetic variant are found");
  if (!/Running on/.test(statusText ?? "")) throw new Error("no device; nothing more to check");

  const readout = page.locator(".hifuku-app .readout");
  await readout.filter({ hasText: "Chart of" }).waitFor({ timeout: 60000 });
  await page.selectOption(".hifuku-app select >> nth=1", "geneB");
  await page.getByRole("button", { name: "Illuminate" }).click();
  await readout.filter({ hasText: /elites in|failed/ }).waitFor({ timeout: 300000 });
  const done = (await readout.textContent()) ?? "";
  console.log(`     readout: ${done}`);
  check(/halt rule stopped|whole budget/.test(done), "the synthetic gene B runs to its end");

  // Hover over the canvas until a filled niche shows a trace, then click it.
  const canvas = page.locator(".hifuku-app canvas.simplex");
  const box = await canvas.boundingBox();
  let traced = false;
  if (box) {
    for (let y = 0.1; y < 0.95 && !traced; y += 0.02) {
      for (let x = 0.1; x < 0.95 && !traced; x += 0.02) {
        await page.mouse.move(box.x + x * box.width, box.y + y * box.height);
        if (await page.locator(".hifuku-app .trace .uplot").count()) {
          traced = true;
          await page.mouse.click(box.x + x * box.width, box.y + y * box.height);
        }
      }
    }
  }
  check(traced, "hovering over a filled niche shows its trace");
  await page.waitForTimeout(500);
  check(await page.locator(".hifuku-app svg.tree line").count() > 0, "clicking a niche draws its tree");

  const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Download JSON" }).click()]);
  const text = await readFile(await download.path(), "utf8");
  const survey = JSON.parse(text);
  check(survey.gene === "geneB" && survey.elites.length > 0 && survey.elites.every(
    (/** @type {any} */ e) => typeof e.newick === "string"), "the survey downloads as JSON with its trees");

  await page.selectOption(".hifuku-app select >> nth=1", "geneA");
  check(await page.getByRole("button", { name: "Download JSON" }).isDisabled(), "a new gene disables the last run's download");
  check(await page.locator(".hifuku-app .trace .uplot").count() === 0, "a new gene clears the trace");

  await page.selectOption(".hifuku-app select >> nth=0", "ncldv_markers");
  await readout.filter({ hasText: "Chart of" }).waitFor({ timeout: 60000 });
  await page.getByRole("button", { name: "Illuminate" }).click();
  await readout.filter({ hasText: /Checkpoint 3 / }).waitFor({ timeout: 120000 });
  await page.getByRole("button", { name: "Stop" }).click();
  await readout.filter({ hasText: /Stopped\.|failed/ }).waitFor({ timeout: 120000 });
  check(/Stopped\./.test((await readout.textContent()) ?? ""), "Stop stops an NCLDV run at a checkpoint");

  check(errors.length === 0, `no page errors${errors.length ? ": " + errors.join(" | ") : ""}`);
} catch (error) {
  check(false, `the smoke test ran to its end (${error instanceof Error ? error.message.split("\n")[0] : String(error)})`);
  const pages = browser.contexts().flatMap((c) => c.pages());
  if (pages.length) {
    console.log(`     readout at the end: ${await pages[0].locator(".hifuku-app .readout").textContent()}`);
  }
} finally {
  await browser.close();
  server.close();
}
console.log(failures.length ? `${failures.length} checks failed` : "every check passed");
process.exit(failures.length ? 1 : 0);
