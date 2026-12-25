// The flag of a chart search with no usable chart, from the build worker
// (docs/app/build-worker.js) to the page (buildAside, loading.js).  The
// worker posts noChart beside the message of the error, and buildAside
// rejects with a NoUsableChartError when the flag is set.
import { afterEach, describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { NoUsableChartError } from "../../docs/app/charts.js";
import { buildAside } from "../../docs/app/loading.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const DEFAULTS = read("../../docs/app/data/defaults.json");
const EXAMPLES = new URL("../../docs/app/data/examples/", import.meta.url);
/** The files of the synthetic example, which make no usable quartet chart. */
const SYNTHETIC = read("../../docs/app/data/examples/index.json").examples.synthetic_2d.files.map(
  (/** @type {string} */ name) => ({ name, bytes: new Uint8Array(readFileSync(new URL(`synthetic_2d/${name}`, EXAMPLES))) }));

/** @type {any} */
const scope = globalThis;

describe("the flag of no usable chart", () => {
  afterEach(() => {
    delete scope.Worker;
    delete scope.postMessage;
    delete scope.onmessage;
  });

  test("the build worker posts noChart when the quartet metric makes no usable chart", async () => {
    /** @type {any[]} */
    const posted = [];
    scope.postMessage = (/** @type {any} */ message) => { posted.push(message); };
    await import("../../docs/app/build-worker.js");
    await scope.onmessage({ data: { files: SYNTHETIC, defaults: DEFAULTS, metric: "quartet" } });
    const last = posted.at(-1);
    expect(last.noChart).toBe(true);
    expect(last.error).toMatch(/^no triple of these anchors makes a usable chart: /);
  });

  test("buildAside rejects with a NoUsableChartError when the worker posts noChart, and else with an Error", async () => {
    /** The reply of the stub worker to each build. @type {any} */
    let reply = null;
    scope.Worker = class {
      /** @type {((event: {data: any}) => void)|null} */
      onmessage = null;
      postMessage() { setTimeout(() => this.onmessage?.({ data: reply }), 0); }
      terminate() {}
    };
    reply = { error: "a message that names no chart", noChart: true };
    const flagged = await buildAside([], DEFAULTS, () => {}, "quartet").catch((error) => error);
    expect(flagged).toBeInstanceOf(NoUsableChartError);
    expect(flagged.message).toBe("a message that names no chart");
    reply = { error: "no triple of these anchors makes a usable chart: as text only", noChart: false };
    const plain = await buildAside([], DEFAULTS, () => {}, "quartet").catch((error) => error);
    expect(plain).toBeInstanceOf(Error);
    expect(plain).not.toBeInstanceOf(NoUsableChartError);
  });

  test("a branch-score build on the page's thread rejects with a NoUsableChartError", async () => {
    // No Worker: the build runs on this thread.  A gate that no pair passes
    // leaves no usable chart.
    const strict = { ...DEFAULTS, constants: { ...DEFAULTS.constants, b_frac_threshold: 2 } };
    const error = await buildAside(SYNTHETIC, strict, () => {}, "branch_score").catch((e) => e);
    expect(error).toBeInstanceOf(NoUsableChartError);
  });
});
