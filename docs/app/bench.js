// The browser benchmark page (docs/benchmarks/browser.md): the device
// profile, the calibration workloads and the app's survey, timed in this
// browser on its GPU, and written as records of scripts/bench.py.  Nothing
// is sent anywhere: the person who runs it downloads the records.

import { Backend } from "./backend.js";
import { buildFramework } from "./build.js";
import { createExampleReader, fetchReader } from "./examples.js";
import { createPause, runSurvey } from "./driver.js";
import { loadFramework } from "./format.js";
import { makeTask } from "./inputs.js";
import { browserOf, hostInfo, issueUrl, machineOf, osOf, pack, recordsOf, usefulRenderer } from "./host.js";
import { calibrationTarget, copyBandwidth, fmaThroughput, submission } from "./gpu/calibrate.js";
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
 * timed surveys of gene B of the synthetic example.  The framework is built
 * from the files of the example, and its build is not timed.
 * @param {GPUDevice} device
 * @param {any} arithmetic
 * @param {any} bench
 * @param {number} repeats
 * @param {(text: string) => void} say
 */
async function appSurvey(device, arithmetic, bench, repeats, say) {
  const { example, gene } = bench.app_survey;
  /** @type {<T>(path: string, load: (url: string) => Promise<T>) => Promise<T>} */
  const fetched = async (path, load) => {
    try {
      return await load(data(path));
    } catch (error) {
      throw new Error(`${path}: ${error instanceof Error ? error.message : String(error)}`);
    }
  };
  // The page builds the framework from the files of the example, as the
  // app does, under the branch score.
  const files = await createExampleReader(fetchReader(data("examples/"))).example(example).then((e) => e.files,
    (error) => { throw new Error(`examples/${example}: ${error instanceof Error ? error.message : String(error)}`); });
  const defaults = await fetched("defaults.json", loadFramework);
  say("Survey: building the framework");
  const framework = await buildFramework(files, defaults, { metric: "branch_score" });
  const kernels = await fetched(`kernels-${arithmetic.name}.json`, Kernels.load);
  const task = await makeTask(framework, gene);
  /** @type {{open: number, wall: number, checkpoints: number[], variations: number, niches: number, walkers: number}[]} */
  const runs = [];
  for (let r = 0; r <= repeats; r++) {
    say(r === 0 ? "Survey: warm-up" : `Survey: ${r} of ${repeats}`);
    const started = performance.now();
    const backend = await Backend.open(device, kernels, arithmetic, framework, task);
    const open = (performance.now() - started) / 1000;
    try {
      const result = await runSurvey(backend, framework, { pause: createPause() });
      if (result.stopReason === "device-lost") throw new Error(`the GPU was lost: ${result.lostMessage}`);
      runs.push({ open, wall: result.wallSeconds, checkpoints: result.checkpointSeconds,
        variations: result.history.at(-1)?.[0] ?? 0, niches: result.elites.length,
        walkers: backend.task.M });
    } finally {
      backend.release();
    }
  }
  const variations = runs[0].variations;
  const params = { example, gene, seed: 0, variations, limits: "adapter",
                   walkers: runs.length ? runs[0].walkers : null };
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
    { class: "md-button md-button--primary", type: "button" }, ["Run benchmark"]));
  const save = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", disabled: "" }, ["Download records"]));
  const submit = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", disabled: "" }, ["Submit on GitHub"]));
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
      el("label", { class: "toggle" }, [awake, " Keep screen on during run"])]),
    el("div", { class: "controls" }, [go, save, submit]), log, results);

  /** The packed run, as JSON. @type {string} */
  let packed = "";
  /** The fields the issue form is opened with. @type {Parameters<typeof issueUrl>[0]} */
  let fields = {};
  /** @param {string} text */
  const say = (text) => { log.append(el("li", {}, [text])); };

  go.addEventListener("click", async () => {
    go.disabled = true;
    save.disabled = true;
    submit.disabled = true;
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
      say("Device profile");
      const profile = await runProfile(opened.device, opened.adapter, probes, probe);
      const arithmetic = profile.chosen ? { name: profile.chosen,
        needsRuntime: probe.variants.find((/** @type {any} */ v) => v.name === profile.chosen).needs_runtime,
        runtimeGroup: probe.runtime_group } : null;
      // The empty submission comes first: its time sets the target of the
      // other two (calibrationTarget).
      /** @type {number} */
      let floor = 0;
      for (const [workload, run] of /** @type {[string, Function][]} */ ([["submission", submission],
        ["copy_bandwidth", copyBandwidth], ["fma_throughput", fmaThroughput]])) {
        say(`Calibration: ${workload.replace("_", " ")}`);
        try {
          const target = calibrationTarget(bench.target_seconds, floor);
          for (const body of await run(opened.device, { ...bench, target_seconds: target },
            CALIBRATION_REPEATS)) {
            measured.push({ level: "calibration", workload, body });
            if (workload === "submission") floor = median(body.values);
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
      packed = JSON.stringify(pack(records));
      const browser = browserOf(host.ua, host.hints?.fullVersionList ?? null);
      fields = { device: user.device, gpu: user.gpu, browser: `${browser.name} ${browser.version}`.trim(),
        os: osOf(host.ua, host.hints), notes: [user.power !== "unknown" ? user.power : "", user.notes]
          .filter(Boolean).join("; ") };
      showResults(results, profile, records);
      say("Done. Submit on GitHub copies the results and opens an issue; paste them into its Records field.");
      save.disabled = false;
      submit.disabled = false;
    } catch (error) {
      say(`The benchmark failed: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      await lock?.release?.();
      go.disabled = false;
    }
  });

  save.addEventListener("click", () => {
    const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
    const link = el("a", { href: URL.createObjectURL(new Blob([packed], { type: "application/json" })),
      download: `bench-browser-${stamp}.json` });
    link.click();
    setTimeout(() => URL.revokeObjectURL(/** @type {HTMLAnchorElement} */ (link).href), 1000);
  });
  // The results go through the clipboard: a few kilobytes, too long for the
  // link that opens the issue form.  The copy comes first, while the click
  // still allows it, then the form opens in a new tab.
  submit.addEventListener("click", async () => {
    const url = issueUrl(fields);
    const kilobytes = (packed.length / 1024).toFixed(1);
    try {
      await navigator.clipboard.writeText(packed);
      say(`Copied the results (${kilobytes} KB). Paste them into the issue's Records field.`);
      window.open(url, "_blank", "noopener");
    } catch {
      // No clipboard: the text is shown, selected, to copy by hand.
      const box = /** @type {HTMLTextAreaElement} */ (el("textarea",
        { class: "manual-copy", readonly: "", rows: "6" }));
      box.value = packed;
      results.prepend(el("p", {}, ["This browser refused to copy. Copy the text below, then ",
        el("a", { href: url, target: "_blank", rel: "noopener" }, ["open the issue form"]),
        " and paste it into the Records field."]), box);
      box.focus();
      box.select();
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
  /**
   * The median of a workload's metric, scaled and with its unit, or why the
   * workload has none.
   * @param {string} workload @param {string} metric @param {number} scale @param {string} unit
   */
  const value = (workload, metric, scale, unit) => {
    const r = records.find((x) => x.workload === workload && x.metric === metric && x.status === "ok");
    if (r) return `${sig(scale * median(r.values))} ${unit}`;
    const failed = records.find((x) => x.workload === workload && x.status !== "ok");
    return failed ? `${failed.status}: ${failed.reason}` : "not measured";
  };
  box.append(
    el("h3", {}, ["Device"]),
    table([["Rounding", `add ${b.rounding_add}, multiply ${b.rounding_multiply}`],
      ["fma", `${profile.summary.fma} (expression ${b.fma_expression}, function ${b.fma_function}, ` +
        `from memory ${b.fma_from_memory})`],
      ["Subnormal values", profile.summary.subnormals],
      ["Signed zero", b.signed_zero], ["Reassociation", b.reassociation],
      ["Accuracy rules", broken.length ? `outside the specification: ${broken.join(", ")}` : "all met"],
      ...Object.entries(profile.variants).map(([k, v]) => /** @type {[string, string]} */ ([k, String(v)]))]),
    el("h3", {}, ["Timings (medians)"]),
    table([["Copy bandwidth", value("copy_bandwidth", "bandwidth", 1, "GB/s")],
      ["fma throughput", value("fma_throughput", "fma_throughput", 1, "GFLOP/s")],
      ["Empty submission", value("submission", "seconds", 1e6, "µs")],
      ["App survey", value("app_survey", "seconds_per_variation", 1e6, "µs per variation")],
      ["Survey setup", value("app_survey", "setup_seconds", 1, "s")]]));
}

main();
