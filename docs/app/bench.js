// The browser benchmark page (docs/benchmarks/browser.md): the device
// profile, the calibration workloads and the app's survey, timed in this
// browser on its GPU, and written as records of scripts/bench.py.  Nothing
// is sent anywhere: the person who runs it downloads the records.

import { Backend } from "./backend.js";
import { createPause, runSurvey } from "./driver.js";
import { loadFramework } from "./format.js";
import { hostInfo, jsonLines, machineOf, recordsOf, usefulRenderer } from "./host.js";
import { copyBandwidth, fmaThroughput, submission } from "./gpu/calibrate.js";
import { GpuUnavailable, openDevice } from "./gpu/device.js";
import { Kernels } from "./gpu/kernels.js";
import { runProfile } from "./gpu/profile.js";

const data = (/** @type {string} */ path) => new URL(`./data/${path}`, import.meta.url).href;

/** Timed repeats of each calibration workload, as bench.py's default. */
const CALIBRATION_REPEATS = 5;

/**
 * @param {string} tag
 * @param {Record<string, string>} [attrs]
 * @param {(Node|string)[]} [children]
 */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

/** @param {string} path */
async function json(path) {
  const response = await fetch(data(path));
  if (!response.ok) {
    throw new Error("this copy of the site was built without the page's data. " +
      "Run python scripts/web_export.py, then build the site again");
  }
  return response.json();
}

/**
 * The app's survey, timed as bench.py's app_survey: one warm-up and repeats
 * timed surveys of gene B of the synthetic example.
 * @param {GPUDevice} device
 * @param {any} arithmetic
 * @param {any} bench
 * @param {number} repeats
 * @param {(text: string) => void} say
 */
async function appSurvey(device, arithmetic, bench, repeats, say) {
  const { example, gene } = bench.app_survey;
  const framework = await loadFramework(data(`examples/${example}/framework.json`));
  const kernels = await Kernels.load(data(`examples/${example}/kernels-${arithmetic.name}.json`));
  const task = framework.tasks.find((/** @type {any} */ t) => t.gene === gene);
  /** @type {{open: number, wall: number, checkpoints: number[], variations: number, niches: number}[]} */
  const runs = [];
  for (let r = 0; r <= repeats; r++) {
    say(r === 0 ? "The survey: the warm-up" : `The survey: ${r} of ${repeats}`);
    const started = performance.now();
    const backend = await Backend.open(device, kernels, arithmetic, framework, task);
    const open = (performance.now() - started) / 1000;
    try {
      const result = await runSurvey(backend, framework, task, { pause: createPause() });
      if (result.stopReason === "device-lost") throw new Error(`the GPU was lost: ${result.lostMessage}`);
      runs.push({ open, wall: result.wallSeconds, checkpoints: result.checkpointSeconds,
        variations: result.history.at(-1)?.[0] ?? 0, niches: result.elites.length });
    } finally {
      backend.release();
    }
  }
  const variations = runs[0].variations;
  const params = { example, gene, seed: 0, variations, limits: "webgpu-default" };
  /** @param {(r: typeof runs[number]) => number} read */
  const series = (read) => ({ warmup: runs.slice(0, 1).map(read), values: runs.slice(1).map(read) });
  const mean = (/** @type {number[]} */ xs) => xs.reduce((a, b) => a + b, 0) / Math.max(xs.length, 1);
  return [
    { params, metric: "seconds_per_variation", unit: "s", timing: "wall",
      ...series((r) => (r.open + r.wall) / variations) },
    { params, metric: "illumination_seconds_per_variation", unit: "s", timing: "wall",
      ...series((r) => r.wall / variations) },
    { params, metric: "setup_seconds", unit: "s", timing: "wall", ...series((r) => r.open) },
    { params, metric: "seconds_per_checkpoint", unit: "s", timing: "wall",
      ...series((r) => mean(r.checkpoints)) },
    { params, metric: "niches", unit: "count", timing: null, ...series((r) => r.niches) },
  ];
}

/** @param {number[]} xs */
const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN;
};

/** @param {number} x */
const sig = (x) => (Number.isFinite(x) ? Number(x.toPrecision(3)).toLocaleString() : "");

async function main() {
  const root = /** @type {HTMLElement} */ (document.getElementById("bench"));
  const status = el("p", { class: "status" }, ["Looking for a WebGPU device..."]);
  root.append(status);
  /** @type {Awaited<ReturnType<typeof openDevice>>} */
  let opened;
  /** @type {[any, any, any]} */
  let files;
  try {
    opened = await openDevice({ allowSoftware: true });
    files = /** @type {[any, any, any]} */ (await Promise.all(
      ["probe.json", "profile.json", "bench.json"].map(json)));
  } catch (error) {
    status.textContent = error instanceof GpuUnavailable ? error.message
      : `The page could not start: ${error instanceof Error ? error.message : String(error)}`;
    status.classList.add("error");
    return;
  }
  const [probe, probes, bench] = files;
  const host = await hostInfo();
  const info = /** @type {any} */ (opened.adapterInfo);
  const named = [info.vendor, info.architecture, info.device].filter(Boolean).join(" ");
  status.textContent = `WebGPU adapter: ${named || "not named by this browser"}` +
    (info.isFallbackAdapter ? " (a software adapter, on the CPU)" : "") + ".";

  /** @param {string} label @param {HTMLElement} input @param {string} note */
  const field = (label, input, note) => el("label", { class: "field" },
    [el("span", {}, [label]), input, el("small", {}, [note])]);
  const model = /** @type {HTMLInputElement} */ (el("input", { type: "text",
    value: host.hints?.model || "", placeholder: "for example Pixel 8, iPhone 15, ThinkPad T14" }));
  const gpu = /** @type {HTMLInputElement} */ (el("input", { type: "text",
    value: usefulRenderer(host.webgl.renderer) || info.device || "",
    placeholder: "for example Adreno 740, Mali-G715, Apple A17 Pro" }));
  const power = /** @type {HTMLSelectElement} */ (el("select", {}, ["unknown", "charging", "on battery"]
    .map((v) => el("option", { value: v }, [v]))));
  const notes = /** @type {HTMLInputElement} */ (el("input", { type: "text",
    placeholder: "anything else worth knowing: a power mode, a browser flag" }));
  const repeats = /** @type {HTMLSelectElement} */ (el("select", {}, [
    el("option", { value: "3" }, ["3 timed surveys"]),
    el("option", { value: "1" }, ["1 timed survey (quicker)"])]));
  const awake = /** @type {HTMLInputElement} */ (el("input", { type: "checkbox", checked: "" }));
  const go = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button md-button--primary", type: "button" }, ["Run the benchmark"]));
  const save = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", disabled: "" }, ["Download the records"]));
  const copy = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", disabled: "" }, ["Copy the records"]));
  const log = el("ol", { class: "log" });
  const results = el("div", { class: "results" });
  root.append(
    el("div", { class: "form" }, [
      field("Device", model, host.hints?.model ? "from the browser's client hints; correct it if it is wrong"
        : "this browser does not say; please enter it"),
      field("GPU", gpu, gpu.value ? "from the browser; correct it if it is wrong"
        : "this browser does not say; enter it if you know it"),
      field("Power", power, "recorded with the run"),
      field("Notes", notes, "optional"),
      field("Length", repeats, "each survey is the one the app runs"),
      el("label", { class: "toggle" }, [awake, " Keep the screen on while it runs"])]),
    el("div", { class: "controls" }, [go, save, copy]), log, results);

  /** @type {string} */
  let lines = "";
  /** @param {string} text */
  const say = (text) => { log.append(el("li", {}, [text])); };

  go.addEventListener("click", async () => {
    go.disabled = true;
    save.disabled = true;
    copy.disabled = true;
    log.replaceChildren();
    results.replaceChildren();
    /** @type {any} */
    let lock = null;
    try {
      if (awake.checked) lock = await (/** @type {any} */ (navigator)).wakeLock?.request("screen");
    } catch { say("The screen may turn off during the run; this browser refused to keep it on."); }
    /** @type {{level: string, workload: string, status?: string, reason?: string, body?: any}[]} */
    const measured = [];
    try {
      say("The device profile");
      const profile = await runProfile(opened.device, opened.adapter, probes, probe);
      const arithmetic = profile.chosen ? { name: profile.chosen,
        needsRuntime: probe.variants.find((/** @type {any} */ v) => v.name === profile.chosen).needs_runtime,
        runtimeGroup: probe.runtime_group } : null;
      for (const [workload, run] of /** @type {[string, Function][]} */ ([["copy_bandwidth", copyBandwidth],
        ["fma_throughput", fmaThroughput], ["submission", submission]])) {
        say(`Calibration: ${workload.replace("_", " ")}`);
        try {
          for (const body of await run(opened.device, bench, CALIBRATION_REPEATS)) {
            measured.push({ level: "calibration", workload, body });
          }
        } catch (error) {
          measured.push({ level: "calibration", workload, status: "error",
            reason: error instanceof Error ? error.message : String(error) });
        }
      }
      if (arithmetic) {
        try {
          for (const body of await appSurvey(opened.device, arithmetic, bench, Number(repeats.value), say)) {
            measured.push({ level: "survey", workload: "app_survey", body });
          }
        } catch (error) {
          measured.push({ level: "survey", workload: "app_survey", status: "error",
            reason: error instanceof Error ? error.message : String(error) });
        }
      } else {
        measured.push({ level: "survey", workload: "app_survey", status: "skipped",
          reason: "no float-float variant is supported on this device" });
      }
      const user = { device: model.value.trim(), gpu: gpu.value.trim(), power: power.value,
        notes: notes.value.trim() };
      const machine = machineOf({ host, adapterInfo: info, limits: opened.adapter.limits,
        profile, user, bench });
      const records = recordsOf(machine, bench.size, measured);
      lines = jsonLines(records);
      showResults(results, profile, records);
      say("Done. Download the records, and send the file as the page above says.");
      save.disabled = false;
      copy.disabled = false;
    } catch (error) {
      say(`The benchmark failed: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      await lock?.release?.();
      go.disabled = false;
    }
  });

  save.addEventListener("click", () => {
    const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
    const link = el("a", { href: URL.createObjectURL(new Blob([lines], { type: "application/x-ndjson" })),
      download: `bench-browser-${stamp}.jsonl` });
    link.click();
    setTimeout(() => URL.revokeObjectURL(/** @type {HTMLAnchorElement} */ (link).href), 1000);
  });
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(lines);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copying was refused; download instead";
    }
  });
}

/**
 * The run's results in a few tables.
 * @param {HTMLElement} box
 * @param {any} profile
 * @param {any[]} records
 */
function showResults(box, profile, records) {
  const b = profile.behavior;
  /** @param {[string, string][]} rows */
  const table = (rows) => el("table", {}, rows.map(([k, v]) => el("tr", {}, [el("th", {}, [k]), el("td", {}, [v])])));
  const broken = Object.entries(profile.rules).filter(([, r]) => /** @type {any} */ (r).violations)
    .map(([k]) => k);
  /** @param {string} workload @param {string} metric */
  const value = (workload, metric) => {
    const r = records.find((x) => x.workload === workload && x.metric === metric && x.status === "ok");
    return r ? median(r.values) : NaN;
  };
  box.append(
    el("h3", {}, ["The device"]),
    table([["Rounding", `add ${b.rounding_add}, multiply ${b.rounding_multiply}`],
      ["fma", `${profile.summary.fma} (expression ${b.fma_expression}, function ${b.fma_function}, ` +
        `from memory ${b.fma_from_memory})`],
      ["Subnormal values", profile.summary.subnormals],
      ["Signed zero", b.signed_zero], ["Reassociation", b.reassociation],
      ["Accuracy rules", broken.length ? `outside the specification: ${broken.join(", ")}` : "all met"],
      ...Object.entries(profile.variants).map(([k, v]) => /** @type {[string, string]} */ ([k, String(v)]))]),
    el("h3", {}, ["The timings (medians)"]),
    table([["Copy bandwidth", `${sig(value("copy_bandwidth", "bandwidth"))} GB/s`],
      ["fma throughput", `${sig(value("fma_throughput", "fma_throughput"))} GFLOP/s`],
      ["One submission", `${sig(1e6 * value("submission", "seconds"))} µs`],
      ["The app's survey", `${sig(1e6 * value("app_survey", "seconds_per_variation"))} µs per variation`],
      ["Its setup", `${sig(value("app_survey", "setup_seconds"))} s`]]));
}

main();
