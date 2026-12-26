// The workers' bundles (docs/app/bundles/): each current with its sources.
// Run as a worker runs it, the framework build's bundle builds the
// framework that hifuku charts and framework build make, and the minimum
// spanning tree's bundle answers as docs/app/mst.js does.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { OUT, WORKERS, outOf, workerBundle } from "../bundle.mjs";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

for (const name of WORKERS) {
  test(`the committed bundle of ${name} is what web/bundle.mjs writes (make bundle)`, async () => {
    expect(readFileSync(outOf(name), "utf8")).toBe(await workerBundle(name));
  });

  test(`the bundle of ${name} names no package, so a worker can load it without an import map`, () => {
    expect(readFileSync(outOf(name), "utf8")).not.toMatch(/from\s+["']@hifuku\//);
  });
}

test("posted the NCLDV example's files, the bundle posts its progress and Python's framework", { timeout: 600000 }, async () => {
  /** @type {any[]} */
  const posted = [];
  const scope = /** @type {any} */ (globalThis);
  const before = { onmessage: scope.onmessage, postMessage: scope.postMessage };
  scope.postMessage = (/** @type {any} */ m) => posted.push(m);
  try {
    await import(`${pathToFileURL(OUT).href}?test`);
    const example = read("../fixtures/frameworks/ncldv_markers.json");
    const encoder = new TextEncoder();
    const files = Object.entries(example.alignments).map(([label, text]) =>
      ({ name: `${label}.fasta`, bytes: encoder.encode(/** @type {string} */ (text)) }));
    await scope.onmessage({ data: { files, defaults: read("../../docs/app/data/defaults.json") } });
  } finally {
    scope.onmessage = before.onmessage;
    scope.postMessage = before.postMessage;
  }
  const last = posted.at(-1);
  expect(posted.slice(0, -1).every((m) => typeof m.progress === "string" || typeof m.step?.kind === "string")).toBe(true);
  expect(last.error).toBeUndefined();
  const want = read("../fixtures/host_math.json").datasets.ncldv_markers.built;
  expect(last.framework.framework_digest).toBe(want.framework_digest);
  expect(last.framework.charts.map((/** @type {any} */ c) => c.anchors)).toEqual(want.charts.map((/** @type {any} */ c) => c.anchors));
});

test("posted elites, the minimum spanning tree's bundle posts what mst.js computes", async () => {
  const F = read("../../packages/phylo/conformance/treespace.json");
  const c = F.cases.find((/** @type {any} */ c) => c.w === 0.5 && c.trees.length > 10);
  const elites = c.trees.map((/** @type {string} */ newick, /** @type {number} */ k) =>
    ({ key: `${k},0`, newick, place: [c.xy[2 * k], c.xy[2 * k + 1]] }));
  const vertices = [[1, 0], [0, 1], [0, 0]];
  /** @type {any[]} */
  const posted = [];
  const scope = /** @type {any} */ (globalThis);
  const before = { onmessage: scope.onmessage, postMessage: scope.postMessage };
  scope.postMessage = (/** @type {any} */ m) => posted.push(m);
  try {
    await import(`${pathToFileURL(outOf("mst-worker.js")).href}?test`);
    scope.onmessage({ data: { id: 7, elites, w: c.w, vertices } });
  } finally {
    scope.onmessage = before.onmessage;
    scope.postMessage = before.postMessage;
  }
  const { elitesTree } = await import("../../docs/app/mst.js");
  const want = elitesTree(elites, c.w, vertices);
  expect(posted).toHaveLength(1);
  expect(posted[0].id).toBe(7);
  expect(posted[0].error).toBeUndefined();
  expect(Array.from(posted[0].links)).toEqual(Array.from(want.links));
  expect(posted[0].extension).toBe(want.extension);
  expect(posted[0].elites).toBe(c.trees.length);
});

test("posted elites and the quartet fields, the minimum spanning tree's bundle posts the inputs of the device", async () => {
  const Q = read("../fixtures/quartet_pairs.json");
  const fw = read("../fixtures/frameworks/ncldv_markers_quartet.json");
  const { prepareFramework } = await import("../../docs/app/inputs.js");
  const { globalIndex } = prepareFramework(fw);
  const elites = Q.newick.map((/** @type {string} */ newick, /** @type {number} */ k) =>
    ({ key: `${k},0`, newick, place: [k / 64, 0.5 - k / 64] }));
  const vertices = [[2, 1], [-1, 3], [0.5, -2]];
  /** @type {any[]} */
  const posted = [];
  const scope = /** @type {any} */ (globalThis);
  const before = { onmessage: scope.onmessage, postMessage: scope.postMessage };
  scope.postMessage = (/** @type {any} */ m) => posted.push(m);
  try {
    // A query of its own, so that the bundle runs again and sets onmessage.
    await import(`${pathToFileURL(outOf("mst-worker.js")).href}?quartet`);
    scope.onmessage({ data: { id: 3, elites, quartet: fw.quartet, globalIndex, vertices } });
  } finally {
    scope.onmessage = before.onmessage;
    scope.postMessage = before.postMessage;
  }
  const { quartetTreeInputs } = await import("../../docs/app/mst.js");
  const want = quartetTreeInputs(elites, fw.quartet, globalIndex, vertices);
  expect(posted).toHaveLength(1);
  expect(posted[0].id).toBe(3);
  expect(posted[0].error).toBeUndefined();
  const got = posted[0].inputs;
  expect(got.elites.map((/** @type {any} */ e) => e.key)).toEqual(want.elites.map((e) => e.key));
  expect(got.columns.top).toEqual(want.columns.top);
  expect(got.columns.central).toEqual(want.columns.central);
  expect(got.columns.s).toEqual(want.columns.s);
  expect(got.xy).toEqual(want.xy);
  expect(got.leftOut).toBe(0);
});
