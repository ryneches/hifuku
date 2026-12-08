// A smoke test of the browser benchmark page in headless Chromium, on this
// machine's GPU.  It serves a built site, runs the benchmark with one timed
// survey, downloads the records, and checks that they hold every workload in
// the format of scripts/bench.py.
//
//   mkdocs build -d /tmp/hifuku-site && cd web && npm run smoke:bench -- /tmp/hifuku-site [--out records.jsonl]
//
// It needs Playwright's Chromium (npx playwright install chromium), or another
// Chromium named by HIFUKU_CHROMIUM, and a GPU that Chromium's WebGPU can reach.

import { createServer } from "node:http";
import { readFile, stat, writeFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { chromium } from "playwright-core";

const args = process.argv.slice(2);
const outAt = args.indexOf("--out");
const out = outAt >= 0 ? args[outAt + 1] : null;
const site = args.find((a, k) => !a.startsWith("--") && args[k - 1] !== "--out");
if (!site) {
  console.error("usage: npm run smoke:bench -- <built site folder> [--out records.jsonl]");
  process.exit(2);
}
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

// HIFUKU_CHROMIUM names a Chromium to use in place of Playwright's own, for a
// system that the pinned Playwright does not support yet.
const browser = await chromium.launch({
  executablePath: process.env.HIFUKU_CHROMIUM || undefined,
  args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--ignore-gpu-blocklist"],
});
try {
  const page = await browser.newPage({ acceptDownloads: true });
  /** @type {string[]} */
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400 && r.url().startsWith(base)) errors.push(`${r.status()} ${r.url()}`);
  });
  await page.goto(`${base}/benchmarks/browser/`);
  await page.waitForFunction(() => {
    const s = document.querySelector(".hifuku-bench .status");
    return s && !s.textContent?.startsWith("Looking");
  }, null, { timeout: 120000 });
  const status = await page.locator(".hifuku-bench .status").textContent();
  console.log(`     status: ${status}`);
  check(/WebGPU adapter/.test(status ?? ""), "a WebGPU device is found");

  await page.locator(".hifuku-bench select").nth(1).selectOption("1");
  await page.locator(".hifuku-bench input[type=text]").first().fill("smoke-test machine");
  const started = Date.now();
  await page.getByRole("button", { name: "Run the benchmark" }).click();
  await page.locator(".hifuku-bench .log li").filter({ hasText: /^(Done|The benchmark failed)/ })
    .waitFor({ timeout: 15 * 60000 });
  console.log(`     ran in ${((Date.now() - started) / 1000).toFixed(1)} s`);
  for (const line of await page.locator(".hifuku-bench .log li").allTextContents()) console.log(`     ${line}`);
  check((await page.locator(".hifuku-bench .log li").last().textContent())?.startsWith("Done") ?? false,
    "the benchmark runs to its end");

  const [download] = await Promise.all([page.waitForEvent("download"),
    page.getByRole("button", { name: "Download the records" }).click()]);
  const text = await readFile(/** @type {string} */ (await download.path()), "utf8");
  if (out) await writeFile(out, text);
  const records = text.trim().split("\n").map((l) => JSON.parse(l));
  const workloads = new Set(records.filter((r) => r.status === "ok").map((r) => r.workload));
  check(["copy_bandwidth", "fma_throughput", "submission", "app_survey"].every((w) => workloads.has(w)),
    `every workload has a record (${[...workloads].join(", ")})`);
  check(records.every((r) => r.machine.host === null && r.machine.runtime === "browser"),
    "no record names a host");
  check(records[0].machine.profile?.summary?.rules_met === true, "the device meets every accuracy rule");
  for (const r of records.filter((x) => x.status !== "ok")) console.log(`     ${r.workload}: ${r.status} ${r.reason}`);
  check(errors.length === 0, `no page errors${errors.length ? `: ${errors.join("; ")}` : ""}`);
} finally {
  await browser.close();
  server.close();
}
if (failures.length) {
  console.error(`${failures.length} check(s) failed`);
  process.exit(1);
}
