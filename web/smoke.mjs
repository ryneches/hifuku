// A smoke test of the application page in headless Chromium, on this
// machine's GPU.  It serves a built site, opens the page, and works through
// the checks of the manual checklist: a survey runs to its end, a hover
// shows a trace, a click draws a tree, the survey downloads as JSON, a new
// gene clears the last run, and Stop stops a run.  The Metric, Gene and
// Chart selectors are the address of a survey: a survey that the reader
// leaves is kept, and shows again at its address.  The Surveys tool lists
// the kept surveys, goes to one, and shows its elites as a layer on another
// chart.  The Memory section of the diagnostics gives the survey output and
// the device bytes of the survey shown.  A dropped ZIP of the open example's
// alignments goes to that data set with no new chart search.  A paused survey
// downloads under the name of its address.  Under the
// quartet metric, a paused survey draws its minimum spanning tree, downloads
// as schema 6, saves its elites' trees from the downloads menu, and places a
// dropped Newick file.
//
//   mkdocs build -d /tmp/hifuku-site && cd web && npm run smoke -- /tmp/hifuku-site
//
// It needs Playwright's Chromium (npx playwright install chromium) and a GPU
// that Chromium's WebGPU can reach.  Add --software to allow a software
// adapter.  It also reads the quartet framework of the NCLDV example from
// web/fixtures/frameworks/, which the export writes and the site does not
// hold.  Thus run the export (make export) before it.  make smoke does this.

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
/** The three selects of the page, in their order: Metric, Gene and Chart. */
const METRIC = ".hifuku-app select >> nth=0";
const GENE = ".hifuku-app select >> nth=1";
const CHART = ".hifuku-app select >> nth=2";
/** The least time between two progress messages of the page's announcer (announce.js, gapMs). */
const ANNOUNCE_GAP_MS = 10000;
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
  /** Each time the framework build's worker failed and the page built on its own thread. @type {string[]} */
  const workerFailures = [];
  page.on("console", (m) => { if (/framework build's worker failed/.test(m.text())) workerFailures.push(m.text()); });
  page.on("response", (r) => {
    if (r.status() >= 400 && r.url().startsWith(base)) errors.push(`${r.status()} ${r.url()}`);
  });
  page.on("console", (m) => {
    if (m.type() === "error" && !m.text().startsWith("Failed to load resource")) errors.push(m.text());
  });
  /** What the page logs of each minimum spanning tree that it finds. @type {string[]} */
  const spanningTrees = [];
  page.on("console", (m) => { if (/^minimum spanning tree/.test(m.text())) spanningTrees.push(m.text()); });
  /** What the page logs of each chart search, which builds a data set's charts for a metric. @type {string[]} */
  const chartSearches = [];
  page.on("console", (m) => { if (/^chart search: /.test(m.text())) chartSearches.push(m.text()); });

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
  const primary = page.locator(".hifuku-app .md-button--primary");
  /**
   * Wait until a run is at checkpoint n or later.  The readout states the
   * checkpoint only while a run goes on, and a fast run can pass a checkpoint
   * between two polls, so the wait reads the number rather than waits for
   * the text of one checkpoint.
   * @param {number} n
   */
  const reached = (n) => page.waitForFunction((least) => {
    const m = /^Checkpoint (\d+) of \d+:/.exec(document.querySelector(".hifuku-app .readout")?.textContent ?? "");
    return m !== null && Number(m[1]) >= least;
  }, n, { timeout: 120000 });
  /** The examples' names, which begin the readout once one is loaded. @type {Record<string, string>} */
  const EXAMPLE_NAMES = Object.fromEntries(Object.entries(JSON.parse(await readFile(
    join(site, "app/data/examples/index.json"), "utf8")).examples).map(([key, e]) => [key, e.name]));
  /** The readout once data is loaded and shown on a chart. @param {string} name */
  const loaded = (name) => `${name}: chart selection chose`;
  /**
   * The readout once an example is shown: its charts, or, when the page
   * holds its data set already, a note of that.
   * @param {string} name
   */
  const shownExample = (name) => new RegExp(`^${name.replace(/[()]/g, "\\$&")}: ` +
    "(chart selection chose|the page holds these alignments already)");
  /**
   * Wait until the controls take the reader's actions again: after a chart
   * search, the walker probe of the gene shown runs, and the readout shows
   * its steps until it ends.
   * @param {import("playwright-core").Page} p
   */
  const controlsFree = (p) => p.waitForFunction(() =>
    !(/** @type {HTMLButtonElement|null} */ (document.querySelector(".hifuku-app .md-button--primary"))?.disabled ?? true),
  null, { timeout: 300000 });
  /**
   * Wait until the preparation popup of a chart search ends, when it shows:
   * it closes by itself when the reader answered the keep choice earlier,
   * and else it asks the keep choice, which the answer given answers.
   * @param {import("playwright-core").Page} p @param {string} [answer]
   */
  const settlePopup = async (p, answer = "Don't keep") => {
    await p.waitForFunction(() => {
      const d = /** @type {HTMLDialogElement|null} */ (document.querySelector(".hifuku-app dialog.prep"));
      return !d?.open || !(/** @type {HTMLElement} */ (d.querySelector(".prep-keep")).hidden)
        || d.querySelector('.prep-step[data-status="failed"]') !== null;
    }, null, { timeout: 300000 });
    const popup = p.locator(".hifuku-app dialog.prep");
    if (await popup.locator(".prep-keep").isVisible()) await popup.getByRole("button", { name: answer, exact: true }).click();
    await popup.waitFor({ state: "hidden", timeout: 10000 });
  };
  /**
   * Open an example: from the empty state's Examples list while no data is
   * loaded, and from the menu after; then, unless asked not to, wait until
   * it is shown and its preparation popup has ended.
   * @param {import("playwright-core").Page} p @param {string} key @param {boolean} [wait]
   */
  const openExample = async (p, key, wait = true) => {
    const empty = p.locator(".hifuku-app .empty-state");
    if (await empty.isVisible()) {
      await empty.getByRole("button", { name: "Examples ▾" }).click();
      await empty.locator(`[data-example="${key}"]`).click();
    } else {
      await p.locator(".hifuku-app .more").click();
      await p.locator(`.hifuku-app .menu [data-example="${key}"]`).click();
    }
    if (wait) {
      await p.locator(".hifuku-app .readout").filter({ hasText: shownExample(EXAMPLE_NAMES[key]) })
        .waitFor({ timeout: 120000 });
      await controlsFree(p);
      await settlePopup(p);
    }
  };
  /** Whether a dialog of the page is open. @param {import("playwright-core").Page} p */
  const dialogOpen = (p) => p.evaluate(() => document.querySelector(".hifuku-app dialog[open]") !== null);
  // The page opens empty: the caption and the two ways in, in the chart area.
  await page.locator(".hifuku-app .empty-state").waitFor({ timeout: 60000 });

  // The page start opens no dialog and runs no chart search.  The empty
  // state shows the welcome's steps.
  /** The page's items in the browser's storage. */
  const storedKeys = () => page.evaluate(() => Object.keys(localStorage).filter((k) => k.startsWith("hifuku.")).sort());
  const welcomeSteps = await page.locator(".hifuku-app .empty-welcome ol li").count();
  check(!(await dialogOpen(page)) && chartSearches.length === 0 && welcomeSteps === 3
    && /Welcome/.test((await page.locator(".hifuku-app .empty-title").textContent()) ?? ""),
    "the page start opens no dialog and runs no chart search, and the empty state shows the welcome's steps");
  // A data load opens the preparation popup.  Its steps end in their order,
  // the figure draws, and the popup then asks to keep the results.  Nothing
  // is saved before the reader agrees, and Keep saves the consent and the
  // walker count that the popup's probe measured.
  const popup = page.locator(".hifuku-app dialog.prep");
  await page.evaluate(() => {
    /** @type {string[]} */
    const order = [];
    /** @type {any} */ (window).hifukuStepsDone = order;
    const box = /** @type {Element} */ (document.querySelector(".hifuku-app dialog.prep"));
    new MutationObserver((records) => {
      for (const r of records) {
        const li = /** @type {HTMLElement} */ (r.target);
        if (r.attributeName === "data-status" && li.dataset.status === "done" && !order.includes(li.dataset.step ?? "")) {
          order.push(li.dataset.step ?? "");
        }
      }
    }).observe(box, { subtree: true, attributes: true, attributeFilter: ["data-status"] });
  });
  await page.selectOption(METRIC, "branch_score");
  const examplePressed = Date.now();
  await openExample(page, "synthetic_2d", false);
  await popup.waitFor({ timeout: 60000 });
  await popup.locator(".prep-keep").waitFor({ timeout: 300000 });
  console.log(`     preparation popup: ${((Date.now() - examplePressed) / 1000).toFixed(1)} s to the keep choice`);
  const stepLines = await popup.locator(".prep-step").evaluateAll((lis) => lis.map((li) =>
    `${/** @type {HTMLElement} */ (li).dataset.step} ${/** @type {HTMLElement} */ (li).dataset.status}: `
    + (li.querySelector(".prep-result")?.textContent ?? "")));
  const doneOrder = await page.evaluate(() => /** @type {string[]} */ (/** @type {any} */ (window).hifukuStepsDone));
  const figure = await popup.locator("canvas.prep-figure").evaluate((c) => {
    const canvas = /** @type {HTMLCanvasElement} */ (c);
    const box = canvas.getBoundingClientRect();
    return { tier: canvas.dataset.tier, width: Math.round(box.width), height: Math.round(box.height),
      pixels: canvas.width * canvas.height };
  });
  console.log(`     steps: ${stepLines.join(" | ")}`);
  console.log(`     steps done in order: ${doneOrder.join(", ")}`);
  console.log(`     figure: tier ${figure.tier}, ${figure.width} x ${figure.height} CSS px`);
  const unwritten = await storedKeys();
  await popup.getByRole("button", { name: "Keep", exact: true }).click();
  const keptKeys = await storedKeys();
  check(doneOrder.join(",") === "data,trees,pairs,placement,probe" && stepLines.length === 5
    && stepLines.every((l) => / done: \S/.test(l)) && figure.tier === "labeled" && figure.height > 0
    && figure.pixels > 0,
  "a data load opens the preparation popup, whose five steps end done in their order, with the figure drawn");
  check(unwritten.length === 0 && await popup.isHidden() && keptKeys.includes("hifuku.consent")
    && keptKeys.includes("hifuku.walkerProbe"),
  "nothing is saved before the reader answers the popup's keep choice, and Keep saves the consent and the walker count");
  await page.reload();
  await page.locator(".hifuku-app .empty-state").waitFor({ timeout: 60000 });
  check(!(await dialogOpen(page)), "once the reader agrees to keep, the page start still opens no dialog");
  const emptyShown = await page.evaluate(() => {
    const app = /** @type {HTMLElement} */ (document.querySelector(".hifuku-app"));
    const b = /** @type {HTMLButtonElement} */ (document.querySelector(".hifuku-app .md-button--primary"));
    return app.classList.contains("empty") && b.disabled
      && /Drop FASTA alignments/.test(document.querySelector(".hifuku-app .empty-caption")?.textContent ?? "")
      && getComputedStyle(/** @type {Element} */ (document.querySelector(".hifuku-app .more"))).visibility === "hidden";
  });
  check(emptyShown, "the page opens empty, with the caption, Open alignments and Examples, and Illuminate off");
  check(await page.locator(METRIC).inputValue() === "quartet", "the page opens with the quartet metric selected");
  // The surveys below are on the branch score.
  await page.selectOption(METRIC, "branch_score");
  await openExample(page, "synthetic_2d");
  // The intake announces the readout of the example at once, as for a drop,
  // and the announcer then holds progress back for its interval.
  const exampleAnnounced = Date.now();
  await page.selectOption(GENE, "geneB");
  check((await primary.textContent()) === "Illuminate", "the primary button reads Illuminate before a run");

  // The help is a dialog of sections, opened from the rail.
  const helpButton = page.locator(".hifuku-app .rail .help-button");
  const helpDialog = page.locator(".hifuku-app dialog.help");
  await helpButton.click();
  const sections = await helpDialog.locator("h3").allTextContents();
  await helpDialog.getByRole("button", { name: "Close", exact: true }).click();
  check(sections.length >= 5 && sections.includes("Run a survey") && await helpDialog.isHidden(),
    "the help button opens the help, in sections with headings, and Close closes it");
  // The settings show alone in the tool column, and the tools open before
  // show again when they close; the settings are never one of the open tools.
  const settingsButton = page.locator(".hifuku-app .rail-button[aria-controls=panel-settings]");
  const toolShown = (/** @type {string} */ id) => page.locator(`.hifuku-app .tool-${id}`).isVisible();
  await settingsButton.click();
  const alone = await toolShown("settings") && !(await toolShown("trace")) && !(await toolShown("tree"));
  await settingsButton.click();
  const back = !(await toolShown("settings")) && await toolShown("trace") && await toolShown("tree");
  await settingsButton.click();
  await page.locator(".hifuku-app .tool-settings .tool-close").click();
  check(alone && back && !(await toolShown("settings")) && await toolShown("trace")
    && !(await page.evaluate(() => localStorage.getItem("hifuku.openTools") ?? "")).includes("settings"),
    "the settings show alone in the tool column, and the other tools show again when they close");
  // On a wide screen the application fits the window: the page does not scroll.
  const fits = await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1);
  check(fits, "on a wide screen the application fits the window, and the page does not scroll");
  await page.selectOption(GENE, "geneB");

  // The empty chart's frame, read from the widget's own drawing state.
  const vertexAt = () => page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    const view = m.viewOf(document.querySelector(".hifuku-app canvas.simplex"));
    return view.toCss(view.geometry.vertices[2]).map((/** @type {number} */ v) => Math.round(v));
  });
  const traceHeight = () => page.locator(".hifuku-app .tool-trace").evaluate((c) => c.getBoundingClientRect().height);
  const emptyFrame = await vertexAt();
  const emptyTrace = await traceHeight();
  // The first checkpoint is announced only after the announcer's interval
  // since the announcement of the example.
  await page.waitForTimeout(Math.max(0, exampleAnnounced + ANNOUNCE_GAP_MS - Date.now()));
  await primary.click();
  await reached(1);
  const firstFrame = await vertexAt();
  console.log(`     frame: empty ${emptyFrame}, after the first checkpoints ${firstFrame}`);
  check(JSON.stringify(firstFrame) === JSON.stringify(emptyFrame), "the chart does not move when the first cells arrive");
  // The device memory shows while the first leg runs, not only after it.
  const deviceWhileRunning = await page.waitForFunction(() => {
    const text = [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
      .find((dt) => dt.textContent === "Device (this survey)")?.nextElementSibling?.textContent ?? "";
    return /^[0-9.]+ [KMG]?i?B$/.test(text) ? text : false;
  }, null, { timeout: 10000 }).then((h) => h.jsonValue(), () => "none");
  console.log(`     device memory while the first leg runs: ${deviceWhileRunning}`);
  check(deviceWhileRunning !== "none", "the device memory shows while the first leg runs");
  const bar = await page.locator(".hifuku-app [role=progressbar]").evaluate((p) =>
    [p.getAttribute("aria-label"), Number(p.getAttribute("aria-valuenow")), Number(p.getAttribute("aria-valuemax"))]);
  const live = await page.locator(".hifuku-app [aria-live=polite]").evaluate((r) => r.textContent ?? "");
  // The checkpoints follow the walker count this device holds; the bar and
  // the announcement state the same count.
  const [announced, of] = (/Checkpoint (\d+) of (\d+)/.exec(live) ?? []).slice(1).map(Number);
  check(bar[0] === "Survey progress" && bar[1] >= 1 && announced >= 1 && of > 0 && bar[2] === of,
    "the progress bar states its progress, and a live region announces each checkpoint");
  const sheen = await primary.evaluate((b) =>
    [getComputedStyle(b).animationName, getComputedStyle(b, "::after").animationName]);
  check(sheen[0] === "none" && sheen[1] === "hifuku-sheen", "the sheen moves a layer of its own, not the button's background");
  await readout.filter({ hasText: /elites in|failed/ }).waitFor({ timeout: 300000 });
  const done = (await readout.textContent()) ?? "";
  const heights = await page.evaluate(() => {
    const h = (/** @type {string} */ s) => /** @type {Element} */ (document.querySelector(s)).getBoundingClientRect().height;
    return [h(".hifuku-app .canvas"), h(".hifuku-app .side")];
  });
  check(Math.abs(heights[0] - heights[1]) < 2, "the tool column is as tall as the canvas");
  check(Math.abs((await traceHeight()) - emptyTrace) < 2, "the trace tool keeps its height with or without a trace");
  console.log(`     readout: ${done}`);
  check(/halt rule stopped|whole budget/.test(done), "the synthetic gene B runs to its end");

  // The memory section of the diagnostics counts the survey's output and its
  // device memory once the survey has ended.
  const memoryRow = (/** @type {string} */ label) => page.evaluate((l) => [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
    .find((dt) => dt.textContent === l)?.nextElementSibling?.textContent ?? "", label);
  await page.waitForFunction(() => [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
    .find((dt) => dt.textContent === "Survey output")?.nextElementSibling?.textContent !== "none",
  null, { timeout: 10000 }).catch(() => {});
  const [memoryOutput, memoryDevice] = [await memoryRow("Survey output"), await memoryRow("Device (this survey)")];
  console.log(`     memory: survey output ${memoryOutput}, device ${memoryDevice}`);
  check(memoryOutput !== "none" && /^[0-9.]+ [KMG]?i?B$/.test(memoryDevice),
    "after the first survey the memory section gives the survey output and the device memory");

  // The minimum spanning tree of the elites: found during the run and at its
  // end, drawn on the chart by its button, and its extension factor shown in
  // the diagnostics.
  const elitesAtEnd = Number(/(\d+) elites in/.exec(done)?.[1] ?? NaN);
  await page.waitForFunction((n) => {
    const dd = [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
      .find((dt) => dt.textContent === "MST extension")?.nextElementSibling;
    return dd && new RegExp(`^[0-9.]+, ${n.toLocaleString("en-US")} elites`).test(dd.textContent ?? "");
  }, elitesAtEnd, { timeout: 60000 }).catch(() => {});
  const mst = await page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    const view = m.viewOf(document.querySelector(".hifuku-app canvas.simplex"));
    const button = [...document.querySelectorAll(".hifuku-app .simplex-layers button")]
      .find((b) => /^Minimum spanning tree/.test(b.getAttribute("title") ?? ""));
    const hidden = view.linksShown;
    button?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    const shown = view.linksShown;
    button?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    const dd = [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
      .find((dt) => dt.textContent === "MST extension")?.nextElementSibling;
    return { links: view.links.length / 4, hidden, shown, again: view.linksShown,
      diagnostics: dd?.textContent ?? "" };
  });
  console.log(`     ${spanningTrees.at(-1) ?? "no minimum spanning tree logged"} (${spanningTrees.length} found)`);
  console.log(`     diagnostics: MST extension ${mst.diagnostics}`);
  check(spanningTrees.length >= 2 && mst.links === elitesAtEnd - 1 && !mst.hidden && mst.shown && !mst.again
    && new RegExp(`^[0-9.]+, ${elitesAtEnd.toLocaleString("en-US")} elites`).test(mst.diagnostics),
  "the minimum spanning tree of the elites is found during the run and at its end, its button shows it, and the diagnostics give its extension factor");

  // The contour view: a map of the archive's log-likelihoods, which the page
  // remembers, and the cell view again.
  await page.locator(".hifuku-app .view-switch [data-mode=contour]").click();
  const contour = await page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    const view = m.viewOf(document.querySelector(".hifuku-app canvas.simplex"));
    const map = view.contourMap();
    const pixels = map ? map.getContext("2d").getImageData(0, 0, map.width, map.height).data : [];
    let painted = 0;
    for (let k = 3; k < pixels.length; k += 4) if (pixels[k] > 0) painted++;
    return { mode: view.mode, painted, stored: localStorage.getItem("hifuku.chartView") };
  });
  check(contour.mode === "contour" && contour.painted > 1000 && contour.stored === "contour",
    "the Contours switch draws a contour map of the archive, and the page remembers it");
  // A pan moves the map that was drawn until it is drawn again; the map
  // reaches past the edges, so the pan does not bring in empty space.  The
  // chart is zoomed in on its densest elite first, so that the map fills
  // the canvas, and the drawn pixels are counted on the canvas just after
  // the pan and after the map is drawn again.
  const panned = await page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    const canvas = /** @type {HTMLCanvasElement} */ (document.querySelector(".hifuku-app canvas.simplex"));
    const view = m.viewOf(canvas);
    const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
    const [cx, cy] = view.contourField().points[0];
    const [px, py] = view.frame().to([cx, cy]);
    view.zoomAt(4, px, py);
    view.draw();
    view.settleContour();
    await wait(600);
    /** The drawn pixels of the canvas's middle half, across its width. */
    const drawn = () => {
      const data = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"))
        .getImageData(0, canvas.height / 4, canvas.width, canvas.height / 2).data;
      let n = 0;
      for (let k = 3; k < data.length; k += 4) if (data[k] > 0) n++;
      return n;
    };
    view.panBy(-view.width / 4, 0);
    view.draw();
    const moving = drawn();
    view.settleContour();
    await wait(600);
    const settled = drawn();
    view.home();
    view.draw();
    view.settleContour();
    await wait(400);
    return { moving, settled };
  });
  check(panned.settled > 0 && panned.moving >= 0.97 * panned.settled,
    `a pan of the contour map brings in no empty space before it is drawn again (${panned.moving} of ${panned.settled} pixels)`);
  await page.locator(".hifuku-app .view-switch [data-mode=cells]").click();

  // Hover over the canvas until the pointer is on a filled niche (the chart
  // outlines it at once), rest there, and then the trace and tree follow it.
  const canvas = page.locator(".hifuku-app canvas.simplex");
  const box = await canvas.boundingBox();
  const onNiche = () => page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    return m.viewOf(document.querySelector(".hifuku-app canvas.simplex"))?.hover != null;
  });
  let traced = false;
  if (box) {
    for (let y = 0.1; y < 0.95 && !traced; y += 0.02) {
      for (let x = 0.1; x < 0.95 && !traced; x += 0.02) {
        await page.mouse.move(box.x + x * box.width, box.y + y * box.height);
        if (!(await onNiche())) continue;
        await page.waitForTimeout(150);
        if (await page.locator(".hifuku-app .trace-panel").getAttribute("data-shown")) {
          traced = true;
          await page.waitForTimeout(400);
          check(await page.locator(".hifuku-app svg.tree line").count() > 0, "hovering over a niche draws its tree too");
          await page.mouse.click(box.x + x * box.width, box.y + y * box.height);
        }
      }
    }
  }
  check(traced, "hovering over a filled niche shows its trace");
  await page.waitForTimeout(500);
  const pin = page.locator(".hifuku-app .side .pin").first();
  check(await page.locator(".hifuku-app svg.tree line").count() > 0 && /Niche \(/.test((await pin.textContent()) ?? ""),
    "clicking a niche selects it, and the headings name it");
  const selectedHeights = await page.evaluate(() => {
    const h = (/** @type {string} */ s) => /** @type {Element} */ (document.querySelector(s)).getBoundingClientRect().height;
    return [h(".hifuku-app .canvas"), h(".hifuku-app .side")];
  });
  check(Math.abs(selectedHeights[0] - heights[0]) < 2 && Math.abs(selectedHeights[1] - heights[1]) < 2,
    "a selected niche's tree does not make the canvas or the tools taller");
  await page.keyboard.press("Escape");
  check((await pin.textContent()) === "", "Escape clears the selection");
  // Select again, then clear by a click in the chart's card outside the chart.
  const reselect = async () => {
    for (let y = 0.1; y < 0.95; y += 0.02) {
      for (let x = 0.1; x < 0.95; x += 0.02) {
        if (!box) return false;
        await page.mouse.click(box.x + x * box.width, box.y + y * box.height);
        if ((await pin.textContent()) !== "") return { x, y };
      }
    }
    return false;
  };
  await reselect();
  await page.locator(".hifuku-app .canvas").click({ position: { x: 4, y: 4 } });
  check((await pin.textContent()) === "", "a click on the canvas outside the chart clears the selection");
  const at = await reselect();
  if (at && box) await page.mouse.click(box.x + at.x * box.width, box.y + at.y * box.height);
  check(Boolean(at) && (await pin.textContent()) === "", "a second click on the selected niche clears the selection");
  const labelCount = () => page.locator(".hifuku-app svg.tree text").count();
  const hidden = await labelCount();
  await page.getByRole("checkbox", { name: "Labels" }).check();
  check(hidden === 0 && await labelCount() > 0, "the leaf labels are off at first, and the Labels toggle shows them");
  // With consent, the labels and the walker probe's results are saved, and
  // the settings tool lists them; clearing everything removes every item.
  const saved = await storedKeys();
  await page.locator(".hifuku-app .rail-button[aria-controls=panel-settings]").click();
  const settingsTool = page.locator(".hifuku-app .tool-settings");
  const listed = await settingsTool.locator("dt").allTextContents();
  const labelsSaved = await page.evaluate(() => localStorage.getItem("hifuku.treeLabels"));
  const measuredLines = await settingsTool.locator(".settings-list li").allTextContents();
  console.log(`     measured: ${measuredLines.join(" | ")}`);
  check(saved.includes("hifuku.walkerProbe") && labelsSaved === "true" && await settingsTool.isVisible()
    && listed.includes("Tree labels") && listed.includes("Measured walker counts")
    && await settingsTool.getByRole("checkbox", { name: "Show leaf names" }).isChecked()
    && measuredLines.length === 1 && /^\S.*: \d+ walkers, measured .+, Hifuku \d/.test(measuredLines[0]),
    "with consent the labels and the walker counts are saved, and the settings tool lists the settings");
  await settingsTool.locator(".tool-close").click();
  await page.getByRole("checkbox", { name: "Labels", exact: true }).uncheck();

  const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Download JSON" }).click()]);
  const text = await readFile(await download.path(), "utf8");
  const survey = JSON.parse(text);
  check(survey.gene === "geneB" && survey.elites.length > 0 && survey.elites.every(
    (/** @type {any} */ e) => typeof e.newick === "string"), "the survey downloads as JSON with its trees");

  // After a run, Continue carries it on, and Restart begins it again.
  const secondaryRestart = page.locator(".hifuku-app .controls .md-button:not(.md-button--primary)", { hasText: "Restart" });
  check((await primary.textContent()) === "Continue" && await secondaryRestart.isVisible(),
    "after a run the primary button reads Continue, and Restart shows beside it");
  const before = survey.history.length - 1;
  await primary.click();
  await reached(before + 1);
  // Stop pauses the second leg, unless it reaches its budget first; either
  // way the survey downloads with both legs.
  await primary.click();
  await page.waitForFunction(() => ["Resume", "Continue"].includes(
    document.querySelector(".hifuku-app .md-button--primary")?.textContent ?? ""), null, { timeout: 120000 });
  const [carriedFile] = await Promise.all([page.waitForEvent("download"),
    page.getByRole("button", { name: "Download JSON" }).click()]);
  const carried = JSON.parse(await readFile(await carriedFile.path(), "utf8"));
  check(carried.legs.length === 2 && carried.legs[1].from === survey.history.at(-1)[0]
    && JSON.stringify(carried.history.slice(0, survey.history.length)) === JSON.stringify(survey.history),
    "Continue carries the run on in a second leg, its history going on from the first");

  // The run settings, behind the ▾ of the split button.
  await page.locator(".hifuku-app .run-toggle").click();
  const panel = page.locator(".hifuku-app .run-settings");
  check(await panel.isVisible() && (await panel.getByLabel("Budget (variations)").inputValue()) !== ""
    && await panel.getByLabel("Halt tau").isEnabled(),
    "the ▾ beside the primary button opens the run settings, which can change during a pause");
  // An entry is kept, with consent, and Clear in the settings tool removes
  // it.  The run is paused here, so the entry is also the paused run's
  // budget, which the check sets back before it clears, so that the runs
  // after it keep the framework's budget.
  const budgetField = panel.getByLabel("Budget (variations)");
  const frameworkBudget = await budgetField.inputValue();
  // The budget's choices: quick and full write their budgets in the field,
  // and a typed budget is custom.
  const sizes = await panel.locator(".budget-size").allTextContents();
  await panel.getByRole("radio", { name: /^Full/ }).check();
  const full = await budgetField.inputValue();
  await panel.getByRole("radio", { name: /^Quick/ }).check();
  const quick = await budgetField.inputValue();
  console.log(`     budgets: quick ${quick}, full ${full}, shown as ${sizes.map((s) => s.trim()).join(" and ")}`);
  check(quick === "60000" && full === "2000000" && sizes.map((s) => s.trim()).join(",") === "60,000,2,000,000",
    "the run settings offer a quick and a full budget, which write their budgets in the field");
  await budgetField.fill("30000");
  await budgetField.dispatchEvent("change");
  const keptRun = await page.evaluate(() => JSON.parse(localStorage.getItem("hifuku.runSettings") ?? "{}").budget);
  check(await panel.getByRole("radio", { name: /^Custom/ }).isChecked(), "a typed budget selects Custom");
  await budgetField.fill(frameworkBudget);
  await budgetField.dispatchEvent("change");
  await page.locator(".hifuku-app .run-toggle").click();
  await page.locator(".hifuku-app .rail-button[aria-controls=panel-settings]").click();
  await page.getByRole("button", { name: "Clear run settings" }).click();
  await page.locator(".hifuku-app .tool-settings .tool-close").click();
  await page.locator(".hifuku-app .run-toggle").click();
  check(keptRun === "30000" && await budgetField.inputValue() === frameworkBudget
    && await page.evaluate(() => localStorage.getItem("hifuku.runSettings")) === null,
    "the run settings are kept with consent, and Clear removes them");
  await page.locator(".hifuku-app .run-toggle").click();

  // The same gene again, paused at checkpoint 3 and resumed.
  await secondaryRestart.click();
  await reached(3);
  await primary.click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  const [pausedFile] = await Promise.all([page.waitForEvent("download"),
    page.getByRole("button", { name: "Download JSON" }).click()]);
  const pausedSurvey = JSON.parse(await readFile(await pausedFile.path(), "utf8"));
  check(pausedSurvey.stop_reason === "paused" && /Paused/.test((await readout.textContent()) ?? ""),
    "Stop pauses the run, and the survey so far downloads");
  await page.getByRole("button", { name: "Resume" }).click();
  await readout.filter({ hasText: /elites in|failed/ }).waitFor({ timeout: 300000 });
  const resumed = (await readout.textContent()) ?? "";
  console.log(`     readout: ${resumed}`);
  // The end of the run with no pause, on this device: each elite's niche and
  // log-likelihood, from the two downloads.
  const [resumedFile] = await Promise.all([page.waitForEvent("download"),
    page.getByRole("button", { name: "Download JSON" }).click()]);
  const resumedSurvey = JSON.parse(await readFile(await resumedFile.path(), "utf8"));
  const ending = (/** @type {any} */ s) => s.elites.map((/** @type {any} */ e) => `${e.i},${e.j}:${e.logL}`).sort();
  check(survey.elites.length > 0 && JSON.stringify(ending(resumedSurvey)) === JSON.stringify(ending(survey)),
    "a paused and resumed run ends with the survey of a run with no pause");

  // A double click starts a run; it does not also stop it.
  await primary.dblclick();
  await page.waitForTimeout(1500);
  check((await primary.textContent()) === "Stop", "a double click on the primary button starts a run and does not pause it");
  await primary.click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  // A double click on Restart while paused starts one run, which can pause.
  await secondaryRestart.dblclick();
  await reached(2);
  const afterRestart = await primary.textContent();
  await primary.click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  check(afterRestart === "Stop", "a double click on Restart while paused starts one run that can pause");

  // The error text has a solid color.
  const errorAlpha = await page.locator(".hifuku-app .status").evaluate((s) => {
    s.classList.add("error");
    const color = getComputedStyle(s).color;
    s.classList.remove("error");
    const parts = color.match(/[\d.]+/g) ?? [];
    return parts.length === 4 ? Number(parts[3]) : 1;
  });
  check(errorAlpha === 1, "the error text has a solid color");

  await page.selectOption(GENE, "geneA");
  // A paused run ends before the page clears its views.
  await page.waitForFunction(() => {
    const b = /** @type {HTMLButtonElement|null} */ (document.querySelector(".hifuku-app .md-button--primary"));
    return b?.textContent === "Illuminate" && !b.disabled;
  }, null, { timeout: 60000 });
  check(await page.getByRole("button", { name: "Download JSON" }).isDisabled(), "a new gene disables the last run's download");
  check(!(await page.locator(".hifuku-app .trace-panel").getAttribute("data-shown")), "a new gene clears the trace");

  // While an example loads, a run cannot start.  Its files arrive late here.
  await page.route("**/examples/ncldv_markers/**", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await route.continue();
  });
  await openExample(page, "ncldv_markers", false);
  await page.waitForTimeout(300);
  const duringLoad = await primary.isDisabled() && await page.locator(GENE).isDisabled();
  await readout.filter({ hasText: loaded(EXAMPLE_NAMES.ncldv_markers) }).waitFor({ timeout: 60000 });
  await controlsFree(page);
  await settlePopup(page);
  await page.unroute("**/examples/ncldv_markers/**");
  check(duringLoad && (await primary.textContent()) === "Illuminate" && await primary.isEnabled(),
    "the controls wait while an example loads");
  // The Chart list puts the gene's recommended chart first; another chart
  // can be chosen, and the gene stays.
  const chartList = page.locator(CHART);
  const charts = await chartList.evaluate((s) => Array.from(/** @type {HTMLSelectElement} */ (s).options,
    (o) => [o.value, o.textContent ?? ""]));
  const geneBefore = await page.locator(GENE).inputValue();
  await chartList.selectOption(charts[1][0]);
  await page.waitForFunction((label) => document.querySelector(".hifuku-app .picker-label")?.textContent?.includes(` · ${label} · `),
    charts[1][0], { timeout: 60000 });
  check(/\(recommended\)$/.test(charts[0][1]) && !/recommended/.test(charts[1][1]) && charts.length > 2
    && await page.locator(GENE).inputValue() === geneBefore && await primary.isEnabled(),
    "the Chart list starts with the gene's recommended chart, and another chart can be chosen for the gene");
  await chartList.selectOption(charts[0][0]);
  await page.waitForFunction((label) => document.querySelector(".hifuku-app .picker-label")?.textContent?.includes(` · ${label} · `),
    charts[0][0], { timeout: 60000 });
  await primary.click();
  await reached(3);
  await primary.click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  check(/Paused/.test((await readout.textContent()) ?? ""), "Stop pauses an NCLDV run at a checkpoint");
  const [ncldvFile] = await Promise.all([page.waitForEvent("download"),
    page.getByRole("button", { name: "Download JSON" }).click()]);
  const ncldvName = `ncldv_markers-branch_score-${await page.locator(GENE).inputValue()}-${charts[0][0]}-paused.json`;
  console.log(`     download name: ${ncldvFile.suggestedFilename()}`);
  check(ncldvFile.suggestedFilename() === ncldvName,
    "a paused survey downloads under its data set, metric, gene and chart, with -paused");

  // The selectors are the address of a survey.  The quartet metric is a new
  // address, whose charts the page's chart search makes once for the data
  // set; the branch score again shows the paused survey as it was left, with
  // no second chart search.
  const filledKeys = () => page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    return [...m.viewOf(document.querySelector(".hifuku-app canvas.simplex")).values.keys()].sort();
  });
  const pausedKeys = await filledKeys();
  const pausedAt = Number(/checkpoint (\d+)/.exec((await readout.textContent()) ?? "")?.[1] ?? NaN);
  // Each text of the readout from here on, in order, so that a text that
  // shows only for a moment is seen.
  await page.evaluate(() => {
    /** @type {string[]} */
    const texts = [];
    /** @type {any} */ (window).hifukuReadouts = texts;
    const r = /** @type {Element} */ (document.querySelector(".hifuku-app .readout"));
    new MutationObserver(() => texts.push(r.textContent ?? ""))
      .observe(r, { childList: true, characterData: true, subtree: true });
  });
  const readouts = () => page.evaluate(() => /** @type {string[]} */ (/** @type {any} */ (window).hifukuReadouts.splice(0)));
  const ncldvSearches = () => chartSearches.filter((l) => l.startsWith(`chart search: ${EXAMPLE_NAMES.ncldv_markers}, `));
  await page.selectOption(METRIC, "quartet");
  await readout.filter({ hasText: /chart selection chose .* with the quartet metric/ }).waitFor({ timeout: 600000 });
  await controlsFree(page);
  await settlePopup(page);
  const building = await readouts();
  const quartetAddress = { keys: await filledKeys(), primary: await primary.textContent(), enabled: await primary.isEnabled() };
  console.log(`     quartet build: ${building.filter((t) => /^Measuring|^Computing|^Choosing/.test(t)).length} progress lines`);
  check(building.some((t) => /^Measuring the anchor pairs/.test(t)) && quartetAddress.keys.length === 0
    && quartetAddress.primary === "Illuminate" && quartetAddress.enabled,
  "the Metric selector's quartet runs the chart search with its progress in the readout, then shows an empty chart and Illuminate");
  await page.selectOption(METRIC, "branch_score");
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  const returned = await filledKeys();
  console.log(`     ${ncldvSearches().join(" | ")}; paused at checkpoint ${pausedAt}, ${pausedKeys.length} niches`);
  check(pausedKeys.length > 0 && JSON.stringify(returned) === JSON.stringify(pausedKeys) && ncldvSearches().length === 2,
    "the branch score again shows the paused survey with the same filled niches and Resume, after two chart searches in all");

  // The Surveys tool lists the kept surveys.  On the quartet address, it
  // lists the paused branch-score survey.  Its Show as layer puts that
  // survey's elites on the quartet chart, and a press on its row shows it.
  const surveysButton = page.locator(".hifuku-app .rail-button[aria-controls=panel-surveys]");
  await surveysButton.click();
  const ncldvRows = page.locator(".hifuku-app .tool-surveys .surveys-group")
    .filter({ has: page.locator("h3", { hasText: EXAMPLE_NAMES.ncldv_markers }) }).locator(".survey-row");
  const pausedRow = ncldvRows.filter({ hasText: "paused" });
  const pausedLabel = (await pausedRow.locator(".survey-label").textContent()) ?? "";
  const currentBefore = await pausedRow.locator("button.survey-go[aria-current=true]").count();
  await page.selectOption(METRIC, "quartet");
  await page.waitForFunction(() => {
    const b = /** @type {HTMLButtonElement|null} */ (document.querySelector(".hifuku-app .md-button--primary"));
    return b?.textContent === "Illuminate" && !b.disabled;
  }, null, { timeout: 120000 });
  const onQuartet = { rows: await ncldvRows.count(),
    current: await pausedRow.locator("button.survey-go[aria-current=true]").count() };
  console.log(`     surveys: ${pausedLabel}; ${onQuartet.rows} NCLDV row on the quartet address`);
  check(/^Branch score · /.test(pausedLabel) && currentBefore === 1 && onQuartet.rows === 1 && onQuartet.current === 0,
    "the Surveys tool lists the paused branch-score survey, current at its address, and on the quartet address, "
    + "which has no survey, it is the data set's only row and is not current");
  await pausedRow.getByRole("button", { name: "Show as layer" }).click();
  await readout.filter({ hasText: `${pausedLabel} elites:` }).waitFor({ timeout: 10000 });
  const elitesLayer = await page.evaluate(async (id) => {
    const { viewOf } = await import("./widgets/simplex/simplex.js");
    const view = /** @type {any} */ (viewOf(document.querySelector("canvas.simplex")));
    return view.layers.find((/** @type {any} */ l) => l.id === id)?.points.length ?? 0;
  }, `${pausedLabel} elites`);
  console.log(`     layer: ${await readout.textContent()}`);
  check(elitesLayer > 0 && /elites: [\d,]+ trees?/.test((await readout.textContent()) ?? ""),
    "Show as layer puts the branch-score survey's elites on the quartet chart, with a note in the readout");
  await pausedRow.locator("button.survey-go").click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  check(JSON.stringify(await filledKeys()) === JSON.stringify(pausedKeys) && ncldvSearches().length === 2
    && await pausedRow.locator("button.survey-go[aria-current=true]").count() === 1,
    "a press on the paused survey's row shows that survey, with no chart search");
  // A press on a row of another data set shows that data set and its survey,
  // with no chart search, and keeps the survey that was left.
  const otherGroup = page.locator(".hifuku-app .tool-surveys .surveys-group")
    .filter({ hasNot: page.locator("h3", { hasText: EXAMPLE_NAMES.ncldv_markers }) })
    .filter({ has: page.locator("button.survey-go:not([disabled])") }).first();
  const otherName = (await otherGroup.locator("h3").textContent()) ?? "";
  const otherRow = otherGroup.locator(".survey-row").filter({ has: page.locator("button.survey-go:not([disabled])") }).first();
  const rowGene = ((await otherRow.locator(".survey-label").textContent()) ?? "").split(" · ")[1];
  const searchesAtRow = chartSearches.length;
  await otherRow.locator("button.survey-go").click();
  await otherRow.locator("button.survey-go[aria-current=true]").waitFor({ timeout: 120000 });
  const otherGenes = await page.locator(GENE).evaluate((s) =>
    Array.from(/** @type {HTMLSelectElement} */ (s).options, (o) => o.value));
  console.log(`     other data set: ${otherName}, gene ${rowGene}; ${await otherRow.locator(".survey-meta").textContent()}`);
  check(otherName !== "" && await page.locator(GENE).inputValue() === rowGene && !otherGenes.includes(pausedLabel.split(" · ")[1])
    && chartSearches.length === searchesAtRow && /paused/.test((await pausedRow.textContent()) ?? "")
    && await pausedRow.locator("button.survey-go[aria-current=true]").count() === 0,
    "a press on a row of another data set shows that data set's survey with no chart search, and keeps the survey left");
  await pausedRow.locator("button.survey-go").click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  check(JSON.stringify(await filledKeys()) === JSON.stringify(pausedKeys) && ncldvSearches().length === 2,
    "a press on the paused survey's row from the other data set shows it again as it was left");
  await surveysButton.click();

  // A new gene during a run saves the survey at the next checkpoint, and the
  // first gene again shows it paused there; Resume runs on from that
  // checkpoint.
  const firstGene = await page.locator(GENE).inputValue();
  const otherGene = (await page.locator(GENE).locator("option:not([disabled])").evaluateAll(
    (options) => options.map((o) => /** @type {HTMLOptionElement} */ (o).value))).find((g) => g !== firstGene);
  await page.getByRole("button", { name: "Resume" }).click();
  await reached(pausedAt + 1);
  await readouts();
  await page.selectOption(GENE, /** @type {string} */ (otherGene));
  await page.waitForFunction(() => {
    const b = /** @type {HTMLButtonElement|null} */ (document.querySelector(".hifuku-app .md-button--primary"));
    return b?.textContent === "Illuminate" && !b.disabled;
  }, null, { timeout: 120000 });
  const leaving = await readouts();
  check(leaving.includes("Saving the survey at the next checkpoint...") && (await filledKeys()).length === 0,
    "a new gene during a run saves the survey at the next checkpoint, and the new gene shows Illuminate");
  await page.selectOption(GENE, firstGene);
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  const leftAt = Number(/checkpoint (\d+)/.exec((await readout.textContent()) ?? "")?.[1] ?? NaN);
  await readouts();
  await page.getByRole("button", { name: "Resume" }).click();
  await reached(leftAt + 1);
  const nextIndex = Number((await readouts()).map((t) => /^Checkpoint (\d+) of/.exec(t)?.[1]).find(Boolean) ?? NaN);
  console.log(`     left at checkpoint ${leftAt}; the run went on at checkpoint ${nextIndex}`);
  check(leftAt > pausedAt && nextIndex === leftAt + 1,
    "the first gene again shows the survey saved at the leave, and Resume runs on from that checkpoint");
  await primary.click();
  await page.waitForFunction(() => ["Resume", "Continue"].includes(
    document.querySelector(".hifuku-app .md-button--primary")?.textContent ?? ""), null, { timeout: 120000 });
  // Clear all saved data removes every item, and nothing is saved for the
  // rest of the visit.  The next visit is the first state again: its first
  // chart search asks the keep choice, and without Keep the next visit asks
  // again.  (Last, as the runs above share the walker count it removes.)
  await page.locator(".hifuku-app .rail-button[aria-controls=panel-settings]").click();
  await settingsTool.getByRole("button", { name: "Clear all saved data" }).click();
  const cleared = await storedKeys();
  await page.locator(".hifuku-app .view-switch button[data-mode=contour]").click();
  check(cleared.length === 0 && (await storedKeys()).length === 0 && !(await dialogOpen(page))
    && /last for this visit/.test((await settingsTool.locator(".settings-status").textContent()) ?? ""),
    "clearing all saved data removes every item, and nothing more is saved in the visit");
  await page.reload();
  await page.locator(".hifuku-app .empty-state").waitFor({ timeout: 120000 });
  const quietAgain = !(await dialogOpen(page));
  // The quartet metric makes no usable chart of the three simulated genes,
  // so the page opens them under the branch score and says why.  The
  // popup's anchor-pairs step gives the note, and the steps run again for
  // the branch score in the same dialog.
  await openExample(page, "synthetic_2d", false);
  await popup.locator(".prep-keep").waitFor({ timeout: 300000 });
  const fallbackNote = (await popup.locator('[data-step="pairs"] .prep-note').textContent()) ?? "";
  const dialogCount = await page.locator(".hifuku-app dialog").count();
  console.log(`     fallback note: ${fallbackNote}`);
  await popup.getByRole("button", { name: "Don't keep", exact: true }).click();
  await controlsFree(page);
  check(await page.locator(METRIC).inputValue() === "branch_score"
    && /The quartet metric makes no usable chart of these alignments .*so the page shows them with the branch score\.$/
      .test((await readout.textContent()) ?? "")
    && /^The quartet metric makes no usable chart of these alignments/.test(fallbackNote) && dialogCount === 2,
    "an example with no usable quartet chart opens under the branch score, the readout says why, and the popup's "
    + "anchor-pairs step gives the note in the one popup");
  await page.locator(".hifuku-app .view-switch button[data-mode=contour]").click();
  const unsaved = (await storedKeys()).length === 0;
  await page.reload();
  await page.locator(".hifuku-app .empty-state").waitFor({ timeout: 120000 });
  await page.selectOption(METRIC, "branch_score");
  await openExample(page, "synthetic_2d", false);
  await popup.locator(".prep-keep").waitFor({ timeout: 300000 });
  await popup.getByRole("button", { name: "Don't keep", exact: true }).click();
  await controlsFree(page);
  check(quietAgain && unsaved && (await storedKeys()).length === 0,
    "after clearing, the next visit opens no dialog at its start, its chart search asks the keep choice, and "
    + "without Keep the next visit asks again");

  // Reduced motion: the running button does not move.
  const still = await browser.newPage({ reducedMotion: "reduce", viewport: { width: 1280, height: 1100 } });
  still.on("pageerror", (e) => errors.push(e.message));
  await still.goto(`${base}/app/${software ? "?software" : ""}`);
  await still.locator(".hifuku-app .empty-state").waitFor({ timeout: 120000 });
  await still.selectOption(METRIC, "branch_score");
  await openExample(still, "synthetic_2d");
  await still.locator(".hifuku-app .md-button--primary").click();
  await still.locator(".hifuku-app .md-button--primary.running").waitFor({ timeout: 60000 });
  const animation = await still.locator(".hifuku-app .md-button--primary").evaluate(
    (b) => [getComputedStyle(b).animationName, getComputedStyle(b, "::after").animationName,
      getComputedStyle(b, "::after").transform]);
  const barMotion = await still.locator(".hifuku-app .progress .bar").evaluate((b) => getComputedStyle(b).transitionDuration);
  check(animation[0] === "none" && animation[1] === "hifuku-pulse" && animation[2] === "none" && barMotion === "0s",
    "under reduced motion the glint pulses in place and the progress bar steps");
  await still.setViewportSize({ width: 390, height: 844 });
  await still.waitForTimeout(300);
  const sheetMotion = await still.locator(".hifuku-app").evaluate((a) =>
    [/** @type {HTMLElement} */ (a).dataset.layout, getComputedStyle(a).transitionDuration]);
  check(sheetMotion[0] === "sheet" && sheetMotion[1] === "0s",
    "under reduced motion the sheet moves at once rather than slides");
  await still.close();

  // A phone held upright: the sheet layout.  The chart fills the screen
  // above a sheet that rests at the bottom and rises to show the trace and
  // the tree together.
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true,
    deviceScaleFactor: 2 });
  phone.on("pageerror", (e) => errors.push(e.message));
  await phone.goto(`${base}/app/${software ? "?software" : ""}`);
  const phoneReadout = phone.locator(".hifuku-app .readout");
  await phone.locator(".hifuku-app .empty-state").waitFor({ timeout: 120000 });
  const app = phone.locator(".hifuku-app");
  const sheetHeight = () => app.evaluate((a) => /** @type {HTMLElement} */ (a).dataset.sheet);
  const phoneFits = await phone.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1);
  check(await app.getAttribute("data-layout") === "sheet" && phoneFits && await sheetHeight() === "rest"
    && await phone.locator(METRIC).isVisible() && await phone.locator(METRIC).isEnabled(),
    "on a phone the application fits the screen, with the sheet at rest and the Metric to choose before data is loaded");
  await phone.selectOption(METRIC, "branch_score");
  // The preparation popup fits the phone's screen, with the figure above
  // the steps at the full width of the popup's body.
  await openExample(phone, "synthetic_2d", false);
  const phonePopup = phone.locator(".hifuku-app dialog.prep");
  await phonePopup.locator(".prep-keep").waitFor({ timeout: 300000 });
  const popupFit = await phonePopup.evaluate((d) => {
    const b = d.getBoundingClientRect();
    const figure = /** @type {Element} */ (d.querySelector("canvas.prep-figure")).getBoundingClientRect();
    const steps = /** @type {Element} */ (d.querySelector(".prep-steps")).getBoundingClientRect();
    const body = /** @type {Element} */ (d.querySelector(".prep-body")).getBoundingClientRect();
    return { fits: b.left >= 0 && b.right <= window.innerWidth && b.top >= 0 && b.bottom <= window.innerHeight,
      above: figure.bottom <= steps.top, full: Math.abs(figure.width - body.width) <= 1,
      size: `${Math.round(b.width)} x ${Math.round(b.height)}`, figure: `${Math.round(figure.width)} x ${Math.round(figure.height)}` };
  });
  console.log(`     phone popup: ${popupFit.size} CSS px, figure ${popupFit.figure}`);
  await phonePopup.getByRole("button", { name: "Don't keep", exact: true }).click();
  await controlsFree(phone);
  check(popupFit.fits && popupFit.above && popupFit.full,
    "on a phone the preparation popup fits the screen, with the figure above the steps at the full width");
  // The gene and the chart are behind one picker.
  await phone.locator(".hifuku-app .picker").tap();
  const pickerOpen = await phone.locator(".hifuku-app .pickers select").first().isVisible();
  await phone.selectOption(GENE, "geneB");
  check(pickerOpen && await phone.locator(".hifuku-app .pickers").isHidden()
    && /geneB/.test((await phone.locator(".hifuku-app .picker").textContent()) ?? ""),
    "on a phone the picker shows the selects, closes on a choice, and names the gene");
  await phone.locator(".hifuku-app .md-button--primary").tap();
  await phoneReadout.filter({ hasText: /elites in|failed/ }).waitFor({ timeout: 300000 });
  // A tap on a niche raises the sheet with the niche's trace and tree
  // together, and the sheet's line names the niche beside the trace's deck.
  const tapNiche = async () => {
    const area = await phone.locator(".hifuku-app canvas.simplex").boundingBox();
    if (!area) return false;
    for (let y = 0.1; y < 0.95; y += 0.03) {
      for (let x = 0.1; x < 0.95; x += 0.03) {
        await phone.touchscreen.tap(area.x + x * area.width, area.y + y * area.height);
        if ((await phone.locator(".hifuku-app .tool-tree .pin").textContent()) !== "") return true;
      }
    }
    return false;
  };
  const tapped = await tapNiche();
  await phone.waitForTimeout(600);
  const deckButton = (/** @type {string} */ name) => phone.locator(`.hifuku-app .statusbar .trace-${name}`);
  check(tapped && await sheetHeight() === "open" && await phone.locator(".hifuku-app .tool-tree").isVisible()
    && await phone.locator(".hifuku-app .tool-trace").isVisible()
    && await phone.locator(".hifuku-app svg.tree line").count() > 0
    && /^Niche \(/.test((await phone.locator(".hifuku-app .niche-label").textContent()) ?? "")
    && await deckButton("play").isVisible() && await phoneReadout.isHidden(),
    "on a phone a tap on a niche raises the sheet with its trace and tree, and the sheet's line names it beside the deck");
  const stacked = await phone.evaluate(() => {
    const r = (/** @type {string} */ s) => /** @type {Element} */ (document.querySelector(s)).getBoundingClientRect();
    return { header: r(".md-header").bottom, chart: r(".hifuku-app canvas.simplex"), sheet: r(".hifuku-app .grip").top };
  });
  check(stacked.chart.top >= stacked.header - 1 && stacked.chart.bottom <= stacked.sheet + 1,
    "on a phone the whole chart shows between the header and the raised sheet");
  // The deck in the sheet's line sets the tree, which shows at the same time.
  const treeCaption = () => phone.locator(".hifuku-app .tree-panel .note").textContent();
  await deckButton("first").tap();
  await phone.waitForTimeout(400);
  const rewound = (await treeCaption()) ?? "";
  await deckButton("latest").tap();
  await phone.waitForTimeout(400);
  check(/^[\d,]+ variations · log-likelihood −\d+$/.test(rewound) && /^Latest · /.test((await treeCaption()) ?? ""),
    "on a phone the deck rewinds the tree to the niche's first checkpoint and fast-forwards it to the latest");
  // The grip: a tap lowers the raised sheet and raises the resting one, and a
  // swipe moves it up or down.
  const swipeGrip = (/** @type {number} */ dy) => phone.locator(".hifuku-app .grip").evaluate((g, d) => {
    const touch = (/** @type {number} */ y) => new Touch({ identifier: 1, target: g, clientX: 100, clientY: y });
    g.dispatchEvent(new TouchEvent("touchstart", { touches: [touch(400)], changedTouches: [touch(400)], bubbles: true }));
    g.dispatchEvent(new TouchEvent("touchend", { touches: [], changedTouches: [touch(400 + d)], bubbles: true }));
  }, dy);
  await phone.locator(".hifuku-app .grip").tap();
  const afterTap = await sheetHeight();
  await swipeGrip(-120);
  const afterUp = await sheetHeight();
  await swipeGrip(120);
  check(afterTap === "rest" && afterUp === "open" && await sheetHeight() === "rest",
    "on a phone a tap on the grip lowers and raises the sheet, and a swipe moves it up and down");
  // Restart and Download are in a menu, with the data, the examples, the
  // surveys, the diagnostics and the help; after a run the primary button is
  // Continue.
  await phone.locator(".hifuku-app .more").tap();
  const menuItems = await phone.locator(".hifuku-app .menu button:visible").allTextContents();
  check(JSON.stringify(menuItems) === JSON.stringify(["Restart", "Download JSON", "Open alignments…",
    EXAMPLE_NAMES.synthetic_2d, EXAMPLE_NAMES.ncldv_markers, "Surveys", "Diagnostics", "Help", "Settings"])
    && (await phone.locator(".hifuku-app .md-button--primary").textContent()) === "Continue",
    "on a phone the menu holds Restart, Download, Open alignments, the examples, the surveys, the diagnostics, "
    + "the help and the settings, after a run whose primary button is Continue");
  // The surveys open over the trace and the tree, as the diagnostics do.
  await phone.locator(".hifuku-app .menu button", { hasText: "Surveys" }).tap();
  await phone.waitForTimeout(300);
  const surveysOver = await phone.locator(".hifuku-app .tool-surveys").isVisible()
    && await phone.locator(".hifuku-app .tool-tree").isHidden()
    && await phone.locator(".hifuku-app .tool-surveys .survey-row").count() > 0;
  await phone.locator(".hifuku-app .tool-surveys .tool-close").tap();
  await phone.waitForTimeout(300);
  check(surveysOver && await phone.locator(".hifuku-app .tool-surveys").isHidden()
    && await phone.locator(".hifuku-app .tool-tree").isVisible(),
    "on a phone the surveys open from the menu over the trace and the tree, and close back to them");
  await phone.locator(".hifuku-app .more").tap();
  // The diagnostics open over the trace and the tree, and their close button
  // shows the trace and the tree again.
  await phone.locator(".hifuku-app .menu button", { hasText: "Diagnostics" }).tap();
  await phone.waitForTimeout(300);
  const over = await phone.locator(".hifuku-app .tool-diagnostics").isVisible()
    && await phone.locator(".hifuku-app .tool-tree").isHidden() && await sheetHeight() === "open";
  await phone.locator(".hifuku-app .tool-diagnostics .tool-close").tap();
  await phone.waitForTimeout(300);
  check(over && await phone.locator(".hifuku-app .tool-diagnostics").isHidden()
    && await phone.locator(".hifuku-app .tool-tree").isVisible() && await phone.locator(".hifuku-app .tool-trace").isVisible(),
    "on a phone the diagnostics open from the menu over the trace and the tree, and close back to them");
  // The drawing is the canvas's CSS size, and the buffer two device pixels
  // for each of its CSS pixels.
  const pixels = await phone.locator(".hifuku-app canvas.simplex").evaluate((c) => {
    const canvas = /** @type {HTMLCanvasElement} */ (c);
    return [canvas.width, canvas.height, canvas.clientWidth, canvas.clientHeight];
  });
  check(Math.abs(pixels[0] - 2 * pixels[2]) <= 2 && Math.abs(pixels[1] - 2 * pixels[3]) <= 2 && pixels[2] > 0,
    "on a screen of pixel ratio 2 the chart has twice the pixels");
  // On its side, the phone has the wide layout, compact: one row of
  // commands and one tool at a time beside the chart.
  await phone.setViewportSize({ width: 844, height: 390 });
  await phone.waitForTimeout(400);
  const sideways = await app.evaluate((a) => [/** @type {HTMLElement} */ (a).dataset.layout,
    /** @type {HTMLElement} */ (a).dataset.compact, document.querySelectorAll(".hifuku-app .tool:not([hidden])").length,
    Array.from(document.querySelectorAll(".hifuku-app .tool")).filter((t) => getComputedStyle(t).display !== "none").length]);
  check(sideways[0] === "wide" && sideways[1] === "true" && sideways[3] <= 1,
    "a phone on its side has the compact wide layout, with one tool at a time");
  await phone.setViewportSize({ width: 1280, height: 1000 });
  await phone.waitForTimeout(400);
  check(await app.getAttribute("data-layout") === "wide" && await app.getAttribute("data-compact") === "false",
    "a wide window has the wide layout, with the tools stacked");
  await phone.close();

  // A ZIP archive of alignments dropped on the chart is read, with its
  // genes and its recommended chart.  Its alignments are those of the
  // synthetic example, which is open, so the page goes to that data set
  // with no new chart search.
  const archives = JSON.parse(await readFile(new URL("./fixtures/archives.json", import.meta.url), "utf8"));
  const zip = archives.cases.find((/** @type {any} */ c) => c.name === "genes.zip");
  const searchesBefore = chartSearches.length;
  await page.evaluate((data) => {
    const dt = new DataTransfer();
    dt.items.add(new File([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))], "genes.zip"));
    const area = /** @type {HTMLElement} */ (document.querySelector(".hifuku-app .canvas"));
    for (const type of ["dragover", "drop"]) {
      area.dispatchEvent(new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true }));
    }
  }, zip.data);
  await readout.filter({ hasText: /README\.txt was not loaded/ }).waitFor({ timeout: 120000 });
  const built = await page.evaluate(() => {
    const [, genes, charts] = /** @type {NodeListOf<HTMLSelectElement>} */ (document.querySelectorAll(".hifuku-app select"));
    return { genes: Array.from(genes.options, (o) => o.value), chart: charts.selectedOptions[0]?.textContent };
  });
  check(built.genes.join() === "geneA,geneB,geneC" && built.chart === "geneA+geneB+geneC (recommended)"
    && (await readout.textContent())?.startsWith(`${EXAMPLE_NAMES.synthetic_2d}: `)
    && chartSearches.length === searchesBefore && await primary.isEnabled(),
    "a dropped ZIP of the open example's alignments goes to that data set with no new chart search, and names what it skipped");
  await primary.click();
  await reached(2);
  await primary.click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  check(await page.getByRole("button", { name: "Resume" }).isVisible(),
    "a survey runs on the data set of the ZIP, past its second checkpoint, and pauses");

  // Open alignments, in the menu once data is loaded, reads the files the
  // reader chooses; a file that is not an alignment shows in the Gene list,
  // greyed, with the reason, and the others make the framework.
  const chooser = page.waitForEvent("filechooser");
  await page.locator(".hifuku-app .more").click();
  await page.locator(".hifuku-app .menu").getByRole("menuitem", { name: "Open alignments…" }).click();
  await (await chooser).setFiles([
    ...Object.entries(archives.texts).map(([path, text]) => ({ name: path.replace(/^.*\//, ""),
      mimeType: "text/plain", buffer: Buffer.from(/** @type {string} */ (text)) })),
    { name: "geneD.fasta", mimeType: "text/plain", buffer: Buffer.from(">T01\nAC\n>T02\nAC\n") }]);
  await readout.filter({ hasText: loaded("Your alignments (3 genes, 8 taxa)") }).waitFor({ timeout: 120000 });
  await controlsFree(page);
  await settlePopup(page);
  const opened = await page.locator(GENE).evaluate((s) =>
    Array.from(/** @type {HTMLSelectElement} */ (s).options, (o) => [o.textContent, o.disabled]));
  check(opened.length === 4 && opened[3][1] === true && /^geneD \(not usable: /.test(String(opened[3][0]))
    && /1 file was not usable/.test((await readout.textContent()) ?? ""),
    "Open alignments reads the chosen files, and a file it cannot use shows greyed in the Gene list with why");

  // A file of Newick trees dropped on the chart is a layer of pins: a tree
  // with an unknown taxon has no place and the readout says why, a click on
  // a pin shows its tree under its name, and the layer's button cycles its
  // mode.  Last, so that the pins are not under any niche an earlier check
  // clicks.  The example shows the survey paused above, so a gene with no
  // survey gives an empty chart.
  await openExample(page, "synthetic_2d");
  await page.selectOption(GENE, "geneC");
  await page.waitForFunction(() => {
    const b = /** @type {HTMLButtonElement|null} */ (document.querySelector(".hifuku-app .md-button--primary"));
    return b?.textContent === "Illuminate" && !b.disabled;
  }, null, { timeout: 60000 });
  const trees = "(((T01:0.1,T02:0.1):0.05,(T03:0.1,T04:0.1):0.05):0.02,((T05:0.1,T06:0.1):0.05,(T07:0.1,T08:0.1):0.05):0.02);\n"
    + "((T01:0.1,X99:0.1):0.05,T02:0.1,T03:0.1);\n"
    + "(((T01:0.1,T03:0.1):0.05,(T02:0.1,T04:0.1):0.05):0.02,((T05:0.1,T07:0.1):0.05,(T06:0.1,T08:0.1):0.05):0.02);\n";
  await page.evaluate((text) => {
    const dt = new DataTransfer();
    dt.items.add(new File([text], "runs.nwk"));
    const area = /** @type {HTMLElement} */ (document.querySelector(".hifuku-app .canvas"));
    for (const type of ["dragover", "drop"]) {
      area.dispatchEvent(new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true }));
    }
  }, trees);
  await readout.filter({ hasText: "runs.nwk" }).waitFor({ timeout: 10000 });
  check(/3 trees, of which 1 has no place.*X99/.test((await readout.textContent()) ?? ""),
    "a dropped Newick file is a layer, and the readout names a tree with no place and why");
  const pinAt = await page.evaluate(async () => {
    const { viewOf } = await import("./widgets/simplex/simplex.js");
    const canvas = /** @type {HTMLCanvasElement} */ (document.querySelector("canvas.simplex"));
    const view = /** @type {any} */ (viewOf(canvas));
    const layer = view.layers[0];
    const [x, y] = view.toCss(view.geometry.point(layer.points[4], layer.points[5]));
    const r = canvas.getBoundingClientRect();
    return [r.left + canvas.clientLeft + x, r.top + canvas.clientTop + y];
  });
  await page.mouse.click(pinAt[0], pinAt[1]);
  await page.locator(".hifuku-app p.note", { hasText: "runs.nwk, tree 3 of 3" }).waitFor({ timeout: 10000 });
  check(await page.locator(".hifuku-app p.note", { hasText: "runs.nwk, tree 3 of 3" }).count() === 1,
    "a click on a pin shows its tree, named by its file and its rank");
  const layerButton = page.locator(".simplex-layers button[title^='runs.nwk']");
  await layerButton.click();
  check((await layerButton.getAttribute("title")) === "runs.nwk, shown with labels",
    "a click on a layer's button gives the layer its next mode");

  // The anchor frame: a click on an anchor shows its neighbor-joining tree,
  // and its button cycles the frame's modes.
  const anchorAt = await page.evaluate(async () => {
    const { viewOf } = await import("./widgets/simplex/simplex.js");
    const canvas = /** @type {HTMLCanvasElement} */ (document.querySelector("canvas.simplex"));
    const view = /** @type {any} */ (viewOf(canvas));
    const [x, y] = view.toCss(view.geometry.vertices[0]);
    const r = canvas.getBoundingClientRect();
    return { at: [r.left + canvas.clientLeft + x, r.top + canvas.clientTop + y], name: view.labels[0] };
  });
  await page.mouse.click(anchorAt.at[0], anchorAt.at[1]);
  const anchorNote = page.locator(".hifuku-app p.note", { hasText: `Anchor ${anchorAt.name}, its neighbor-joining tree` });
  await anchorNote.waitFor({ timeout: 10000 }).catch(() => {});
  const anchorLines = await page.locator(".hifuku-app svg.tree line").count();
  console.log(`     anchor: ${anchorAt.name}, ${anchorLines} lines in its tree`);
  const frameButton = page.locator(".simplex-layers button[title^='Anchors']");
  const frameTitles = [];
  for (let k = 0; k < 4; k++) {
    await frameButton.click();
    frameTitles.push(await frameButton.getAttribute("title"));
  }
  check(await anchorNote.count() === 1 && anchorLines > 0
    && JSON.stringify(frameTitles) === JSON.stringify(["Anchors, hidden", "Anchors, shown",
      "Anchors, shown with names", "Anchors, shown with names and the triangle"]),
  "a click on an anchor shows its neighbor-joining tree, and the anchors' button cycles the frame");

  // The NCLDV example under the quartet metric, whose charts the page's
  // chart search makes.  A survey that pauses gets the minimum spanning tree
  // of its elites' quartet distances, which the GPU finds; the download is
  // schema 6 with the metric; and a dropped tree is placed with the
  // placement of the gene shown.
  /** What the page logs of the quartet columns and pair distances. @type {string[]} */
  const quartetLogs = [];
  page.on("console", (m) => { if (/^quartet (columns|pair distances):/.test(m.text())) quartetLogs.push(m.text()); });
  await openExample(page, "ncldv_markers");
  await page.selectOption(METRIC, "quartet");
  await readout.filter({ hasText: /chart selection chose .* with the quartet metric/ }).waitFor({ timeout: 600000 });
  await controlsFree(page);
  await settlePopup(page);
  // The chart that Python chose first, in the quartet framework that the
  // export writes from the same alignments, for its first gene.
  const exportedChart = JSON.parse(await readFile(new URL("./fixtures/frameworks/ncldv_markers_quartet.json",
    import.meta.url), "utf8")).chart;
  if (await page.locator(GENE).inputValue() !== exportedChart.genes[0]) {
    await page.selectOption(GENE, exportedChart.genes[0]);
    await page.waitForFunction((g) => document.querySelector(".hifuku-app .picker-label")?.textContent?.startsWith(`${g} · `),
      exportedChart.genes[0], { timeout: 60000 });
  }
  const quartetShown = await page.evaluate(() => {
    const [, genes, charts] = /** @type {NodeListOf<HTMLSelectElement>} */ (document.querySelectorAll(".hifuku-app select"));
    return { genes: genes.options.length, charts: Array.from(charts.options, (o) => o.textContent) };
  });
  console.log(`     quartet charts: ${quartetShown.genes} genes, ${quartetShown.charts.length} charts, first ${quartetShown.charts[0]}`);
  check(quartetShown.genes === 10 && quartetShown.charts[0] === `${exportedChart.label} (recommended)`,
  "the NCLDV example under the quartet metric has its genes, and first the chart that Python chose for the gene");
  await primary.click();
  await reached(2);
  await primary.click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 300000 });
  const quartetMst = await page.waitForFunction(() => {
    const dd = [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
      .find((dt) => dt.textContent === "MST extension")?.nextElementSibling;
    const text = dd?.firstElementChild?.textContent ?? "";
    return /^[0-9.]+, [\d,]+ elites/.test(text) || /^none: (?!the tree was stopped)/.test(text) ? text : null;
  }, null, { timeout: 600000 }).then((h) => h.jsonValue()).catch(() => "no tree in time");
  const quartetLinks = await page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    return m.viewOf(document.querySelector(".hifuku-app canvas.simplex")).links.length / 4;
  });
  for (const line of quartetLogs) console.log(`     ${line}`);
  console.log(`     diagnostics: MST extension ${quartetMst}; ${quartetLinks} links`);
  const quartetElites = Number(/, ([\d,]+) elites/.exec(String(quartetMst))?.[1].replace(/,/g, "") ?? NaN);
  check(Number.isFinite(Number.parseFloat(String(quartetMst))) && quartetElites >= 2 && quartetLinks === quartetElites - 1,
    "at a pause, the quartet survey's minimum spanning tree draws, with a finite extension factor");
  const [quartetFile] = await Promise.all([page.waitForEvent("download"),
    page.getByRole("button", { name: "Download JSON" }).click()]);
  const quartetSurvey = JSON.parse(await readFile(await quartetFile.path(), "utf8"));
  console.log(`     quartet download: schema ${quartetSurvey.schema_version}, metric ${quartetSurvey.metric}, ` +
              `gene ${quartetSurvey.gene}, quartet_n ${quartetSurvey.quartet_n}, ${quartetSurvey.elites.length} elites`);
  check(quartetSurvey.schema_version === 6 && quartetSurvey.metric === "quartet" && Number.isInteger(quartetSurvey.quartet_n)
    && /^[0-9a-f]{64}$/.test(quartetSurvey.dataset_id)
    && quartetSurvey.placement_anchors?.dist.length === 3 && quartetSurvey.elites.length > 0,
  "the quartet survey downloads as schema 6 JSON with the metric, the data set id and the placement");
  // The downloads menu saves the quartet survey's elites' trees, one on each line.
  await page.getByRole("button", { name: "Downloads", exact: true }).click();
  const quartetEntry = page.getByRole("menu", { name: "Downloads" })
    .getByRole("group", { name: new RegExp(` · Quartet · ${quartetSurvey.gene} · `) });
  const [treesFile] = await Promise.all([page.waitForEvent("download"),
    quartetEntry.getByRole("menuitem", { name: "Trees (Newick)" }).click()]);
  const treeLines = (await readFile(await treesFile.path(), "utf8")).split("\n").filter((l) => l !== "");
  const withTree = quartetSurvey.elites.filter((/** @type {any} */ e) => e.newick).length;
  console.log(`     trees download: ${treesFile.suggestedFilename()}, ${treeLines.length} trees of ${withTree} elites with a tree`);
  check(treeLines.length === withTree && withTree > 0 && treesFile.suggestedFilename().endsWith("-paused.nwk"),
    "Trees (Newick) in the downloads menu saves a line for each of the quartet survey's elites that has a tree");
  const quartetTrees = `${quartetSurvey.elites[0].newick}\n((Q1:0.1,Q2:0.1):0.1,(Q3:0.1,Q4:0.1):0.1);\n`;
  await page.evaluate((text) => {
    const dt = new DataTransfer();
    dt.items.add(new File([text], "quartet.nwk"));
    const area = /** @type {HTMLElement} */ (document.querySelector(".hifuku-app .canvas"));
    for (const type of ["dragover", "drop"]) {
      area.dispatchEvent(new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true }));
    }
  }, quartetTrees);
  await readout.filter({ hasText: "quartet.nwk" }).waitFor({ timeout: 10000 });
  const quartetPlaced = await page.evaluate(async () => {
    const { viewOf } = await import("./widgets/simplex/simplex.js");
    const view = /** @type {any} */ (viewOf(document.querySelector("canvas.simplex")));
    const layer = view.layers.find((/** @type {any} */ l) => l.id === "quartet.nwk");
    return layer ? Array.from(layer.points) : [];
  });
  const quartetReadout = (await readout.textContent()) ?? "";
  console.log(`     quartet layer: ${JSON.stringify(quartetPlaced)}; ${quartetReadout}`);
  check(quartetPlaced.length === 4 && Number.isFinite(quartetPlaced[0]) && Number.isFinite(quartetPlaced[1])
    && Number.isNaN(quartetPlaced[2]) && /2 trees, of which 1 has no place.*lacks/.test(quartetReadout),
  "a dropped Newick file gets places on the quartet chart, and a tree that lacks placement taxa has none, with why");

  // A return to the paused quartet survey shows its kept minimum spanning
  // tree, and does not find the pair distances again.
  const linksNow = async () => page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    return m.viewOf(document.querySelector(".hifuku-app canvas.simplex")).links.length / 4;
  });
  /** The text of the tree's line in the diagnostics. */
  const mstLine = () => page.evaluate(() => [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
    .find((dt) => dt.textContent === "MST extension")?.nextElementSibling?.firstElementChild?.textContent ?? "");
  const quartetGene = await page.locator(GENE).inputValue();
  const pairLines = quartetLogs.filter((l) => l.startsWith("quartet pair distances:")).length;
  const keptMst = await mstLine();
  const awayGene = (await page.locator(GENE).locator("option:not([disabled])").evaluateAll(
    (options) => options.map((o) => /** @type {HTMLOptionElement} */ (o).value))).find((g) => g !== quartetGene);
  await page.selectOption(GENE, /** @type {string} */ (awayGene));
  await page.waitForFunction(() => {
    const b = /** @type {HTMLButtonElement|null} */ (document.querySelector(".hifuku-app .md-button--primary"));
    return b?.textContent === "Illuminate" && !b.disabled;
  }, null, { timeout: 120000 });
  await page.selectOption(GENE, quartetGene);
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 120000 });
  await page.waitForTimeout(1500);
  const returnedLinks = await linksNow();
  const returnedMst = await mstLine();
  console.log(`     quartet return: ${returnedLinks} links, MST ${returnedMst}`);
  check(quartetLogs.filter((l) => l.startsWith("quartet pair distances:")).length === pairLines
    && returnedLinks === quartetLinks && returnedMst === keptMst,
  "a return to the paused quartet survey shows its kept minimum spanning tree, with no new pair distances");

  // Resume clears the tree of the pause.  At the next pause, the Stop of the
  // tree's line stops the fill, and the survey stays paused.
  /** The text of the tree's line, and whether its Stop shows. */
  const mstState = () => page.evaluate(() => {
    const dd = [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
      .find((dt) => dt.textContent === "MST extension")?.nextElementSibling;
    const stop = /** @type {HTMLButtonElement|null|undefined} */ (dd?.querySelector("button"));
    return { text: dd?.firstElementChild?.textContent ?? "", stop: Boolean(stop && !stop.hidden) };
  });
  // The survey was kept at the return above, so Resume opens its backend
  // from the saved state before the run goes on.
  await primary.click();
  await page.waitForFunction(() => /next pause/.test([...document.querySelectorAll(".hifuku-app .diagnostics dt")]
    .find((dt) => dt.textContent === "MST extension")?.nextElementSibling?.firstElementChild?.textContent ?? ""),
  null, { timeout: 120000 }).catch(() => {});
  const quartetResumed = await mstState();
  const resumedLinks = await page.evaluate(async () => {
    const m = await import("./widgets/simplex/simplex.js");
    return m.viewOf(document.querySelector(".hifuku-app canvas.simplex")).links.length;
  });
  console.log(`     after Resume: ${quartetResumed.text}; ${resumedLinks} links`);
  check(/next pause/.test(quartetResumed.text) && !quartetResumed.stop && resumedLinks === 0,
    "Resume clears the quartet tree of the pause and says that the next pause finds it");
  await reached(3);
  // The watch for the Stop starts before the pause, because the fill of a
  // few elites ends in a fraction of a second.
  const stopPressed = page.waitForFunction(() => {
    const dd = [...document.querySelectorAll(".hifuku-app .diagnostics dt")]
      .find((dt) => dt.textContent === "MST extension")?.nextElementSibling;
    const stop = /** @type {HTMLButtonElement|null|undefined} */ (dd?.querySelector("button"));
    if (stop && !stop.hidden) {
      stop.click();
      return true;
    }
    return /^[0-9.]+, /.test(dd?.firstElementChild?.textContent ?? "") ? "drawn first" : false;
  }, null, { timeout: 300000, polling: 10 }).then((h) => h.jsonValue()).catch(() => "no Stop in time");
  await primary.click();
  await page.getByRole("button", { name: "Resume" }).waitFor({ timeout: 300000 });
  const pressed = await stopPressed;
  const stoppedState = await mstState();
  console.log(`     Stop of the fill: ${pressed}; ${stoppedState.text}; primary ${await primary.textContent()}`);
  check(pressed === true && /the tree was stopped/.test(stoppedState.text) && !stoppedState.stop
    && (await primary.textContent()) === "Resume",
  "the Stop beside the quartet distances' progress stops the fill, hides itself, and leaves the survey paused");

  check(workerFailures.length === 0,
    `every framework was built in the worker${workerFailures.length ? ": " + workerFailures.join(" | ") : ""}`);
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
