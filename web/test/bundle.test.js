// The framework build's worker bundle (docs/app/bundles/build-worker.js):
// current with its sources, and, run as a worker runs it, it builds the
// framework that hifuku charts and framework build make.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { OUT, workerBundle } from "../bundle.mjs";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

test("the committed bundle is what web/bundle.mjs writes (make bundle)", async () => {
  expect(readFileSync(OUT, "utf8")).toBe(await workerBundle());
});

test("the bundle names no package, so a worker can load it without an import map", () => {
  expect(readFileSync(OUT, "utf8")).not.toMatch(/from\s+["']@hifuku\//);
});

test("posted the NCLDV example's files, the bundle posts its progress and Python's framework", { timeout: 600000 }, async () => {
  /** @type {any[]} */
  const posted = [];
  const scope = /** @type {any} */ (globalThis);
  const before = { onmessage: scope.onmessage, postMessage: scope.postMessage };
  scope.postMessage = (/** @type {any} */ m) => posted.push(m);
  try {
    await import(`${pathToFileURL(OUT).href}?test`);
    const example = read("../../docs/app/data/examples/ncldv_markers/framework.json");
    const encoder = new TextEncoder();
    const files = Object.entries(example.alignments).map(([label, text]) =>
      ({ name: `${label}.fasta`, bytes: encoder.encode(/** @type {string} */ (text)) }));
    await scope.onmessage({ data: { files, defaults: read("../../docs/app/data/defaults.json") } });
  } finally {
    scope.onmessage = before.onmessage;
    scope.postMessage = before.postMessage;
  }
  const last = posted.at(-1);
  expect(posted.slice(0, -1).every((m) => typeof m.progress === "string")).toBe(true);
  expect(last.error).toBeUndefined();
  const want = read("../fixtures/host_math.json").datasets.ncldv_markers.built;
  expect(last.framework.framework_digest).toBe(want.framework_digest);
  expect(last.framework.charts.map((/** @type {any} */ c) => c.anchors)).toEqual(want.charts.map((/** @type {any} */ c) => c.anchors));
});
