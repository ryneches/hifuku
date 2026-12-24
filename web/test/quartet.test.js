// The page on a framework of the quartet metric against Python: the task of
// each gene, the anchor distances on its placement sample, the setup,
// the kernels, and one pass of the walkers on the device.  What Python made
// is the fixture quartet.json, which web_export.py writes beside the export
// of the quartet example.
import { describe, expect, test } from "vitest";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { Backend } from "../../docs/app/backend.js";
import { kernelConstants } from "../../docs/app/gpu/constants.js";
import { chooseArithmetic, openDevice } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { buildSetup, kernelSource } from "../../docs/app/gpu/setup.js";
import { completeTask, makeTask, makeTasks, parseTask, placementOfGene, prepareFramework } from "../../docs/app/inputs.js";
import { layerFromText, placeLayer } from "../../docs/app/layers.js";
import { toBase64Words } from "../../docs/app/numeric.js";
import { BUILD_NOTE, metricSupport } from "../../docs/app/support.js";
import { writeNewick } from "@hifuku/phylo/newick.js";
import { pyCompare } from "@hifuku/phylo/nj.js";
import { storedChartChoices, storedGenes } from "../../docs/app/build.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** @param {string} text */
const sha = (text) => createHash("sha256").update(text).digest("hex");

const EXAMPLE = "ncldv_markers_quartet";
const F = read("../fixtures/quartet.json");
const RECORDED = F.setup[EXAMPLE];
/** @type {any} */
const fw = read(`../../docs/app/data/examples/${EXAMPLE}/framework.json`);
const VARIANTS = ["fast-fma", "fast-split", "int-split"];
/** The role whose constants follow the anchor distances on the placement taxa. */
const TRIANGLE_ROLE = "stage.quartet_placement";

/**
 * An op of a built setup in the form web_export.py records: data as base64.
 * @param {any} op
 */
function recordedForm(op) {
  /** @param {any} data */
  const text = (data) => (data instanceof Uint32Array ? toBase64Words(data) : data);
  if (op.op === "write") return { ...op, data: text(op.data) };
  if (op.op === "run") {
    return { ...op, steps: op.steps.map((/** @type {any} */ s) => ({ ...s,
      bindings: s.bindings.map((/** @type {any} */ b) =>
        (typeof b === "string" ? b : { data: text(b.data) })) })) };
  }
  return op;
}

test("the example holds the quartet metric's constants and the sample size of each gene", () => {
  expect(fw.metric).toBe("quartet");
  expect(typeof fw.quartet.salt).toBe("string");
  expect(BigInt(fw.quartet.salt)).toBeGreaterThan(BigInt(Number.MAX_SAFE_INTEGER));
  expect(Object.keys(fw.quartet_n).sort()).toEqual(Object.keys(fw.alignments).sort());
  for (const [gene, made] of Object.entries(RECORDED)) {
    expect(fw.quartet_n[gene]).toBe(/** @type {any} */ (made).triangle.n);
  }
});

test("the chart's anchor distances are within the bound of two float64 readings of Python's", () => {
  const { chart } = prepareFramework(fw);
  const got = [chart.dist[0][1], chart.dist[0][2], chart.dist[1][2]];
  got.forEach((d, k) => expect(Math.abs(d - F.chart.dist[k]), `distance ${k}`).toBeLessThanOrEqual(F.chart.bound[k]));
  // The page does not compute the quality of a quartet pair.
  expect(Number.isNaN(chart.qual[0][1])).toBe(true);
});

describe("every tool is on for a quartet framework, and the page says that it builds with the branch score only", () => {
  const branch = read("../../docs/app/data/examples/ncldv_markers/framework.json");
  const anchorText = (/** @type {any} */ framework) => writeNewick(prepareFramework(framework).anchors[0]);

  test("the minimum spanning tree, the survey download and the dropped trees", () => {
    expect(metricSupport(fw)).toEqual({ mst: true, download: true, layers: true, note: BUILD_NOTE });
  });

  test("a dropped tree is placed with the placement of the gene shown, and a branch-score chart has none", () => {
    const layer = layerFromText("anchor.nwk", anchorText(fw), new Set());
    const placement = placementOfGene(fw, "primase");
    expect(placement).toBe(parseTask(fw, { gene: "primase", inputs: { requested: fw.requested } }).quartet);
    const q = placeLayer(layer, { ...prepareFramework(fw), quartet: placement ?? undefined });
    expect(q.missing.size).toBe(0);
    expect(Number.isFinite(q.points[0]) && Number.isFinite(q.points[1])).toBe(true);
    expect(placementOfGene(branch, branch.chart.anchors[0])).toBe(null);
  });

  test("the quartet example opens as its file holds it: every gene, and its one chart", () => {
    expect(storedGenes(fw)).toEqual(Object.keys(fw.alignments).sort(pyCompare));
    const recommended = fw.chart.genes[0];
    expect(storedChartChoices(fw, recommended))
      .toEqual([{ anchors: fw.chart.anchors, label: fw.chart.label, recommended: true }]);
    const other = storedGenes(fw).find((g) => !fw.chart.genes.includes(g));
    expect(other).toBeDefined();
    expect(storedChartChoices(fw, /** @type {string} */ (other)))
      .toEqual([{ anchors: fw.chart.anchors, label: fw.chart.label, recommended: false }]);
  });

  test("the branch score keeps every tool, with no note", () => {
    expect(metricSupport(branch)).toEqual({ mst: true, download: true, layers: true, note: null });
    expect(metricSupport(null).note).toBe(null);
  });

  test("a dropped tree has no place on a quartet chart until a gene's placement is given, and a place on a branch-score chart", () => {
    const quartetLayer = layerFromText("anchor.nwk", anchorText(fw), new Set());
    const q = placeLayer(quartetLayer, prepareFramework(fw));
    expect(q.missing.get(0)).toMatch(/no placement/);
    expect(Number.isNaN(q.points[0])).toBe(true);
    const branchLayer = layerFromText("anchor.nwk", anchorText(branch), new Set());
    const b = placeLayer(branchLayer, prepareFramework(branch));
    expect(b.missing.size).toBe(0);
    expect(Number.isFinite(b.points[0])).toBe(true);
  });
});

test("a task for every gene, in the order of the alignments", async () => {
  const tasks = await makeTasks(fw);
  expect(tasks.map((t) => t.gene)).toEqual(Object.keys(RECORDED));
});

for (const [gene, made] of Object.entries(RECORDED)) {
  describe(gene, () => {
    const M = /** @type {any} */ (made);
    const limits = fw.constants.export_limits;

    test("the page makes the task as Python made it, its digest included", async () => {
      /** @type {Record<string, any>} */
      const got = await makeTask(fw, gene);
      expect(Object.keys(got).sort()).toEqual(Object.keys(M.task).sort());
      for (const field of Object.keys(M.task)) expect(got[field], field).toEqual(M.task[field]);
    });

    test("the anchor distances on the placement taxa are within the bound of two float64 readings of Python's", () => {
      const parsed = parseTask(fw, { gene, inputs: { requested: fw.requested } });
      const q = /** @type {NonNullable<typeof parsed.quartet>} */ (parsed.quartet);
      // The three anchors share one placement sample.
      expect(M.triangle.n_quartets).toEqual([q.rows.length, q.rows.length, q.rows.length]);
      q.dist.forEach((d, k) => {
        expect(Math.abs(d - M.triangle.dist[k]), `distance ${k}`).toBeLessThanOrEqual(M.triangle.bound[k]);
      });
      console.log(`${gene}: the triangle differs from Python's by at most ` +
        `${Math.max(...q.dist.map((d, k) => Math.abs(d - M.triangle.dist[k])))}`);
    });

    test("the built setup is the recorded setup", async () => {
      const task = await makeTask(fw, gene);
      const built = buildSetup(fw, task, { M: M.M, limits });
      expect(built.params).toEqual(M.params);
      expect(built.ops.length).toBe(M.setup.length);
      built.ops.forEach((op, i) => expect(recordedForm(op), `op ${i}`).toEqual(M.setup[i]));
    });

    test("every kernel, from the one template and the page's constants, is Python's", async () => {
      // The page reads the anchor distances on the placement taxa with exp
      // and log of its own.
      // Where its vertices are Python's bit for bit, the page's own constants
      // of the quartet placement must be Python's.  Elsewhere the distances
      // between the page's vertices are within the bound of two float64
      // readings of Python's distances, and the constants are compared as
      // they follow from Python's triangle.  Every other kernel follows from
      // the page's own constants.
      const task = await makeTask(fw, gene);
      const built = buildSetup(fw, task, { M: M.M, limits });
      const constants = kernelConstants(fw, built);
      const inputs = built.task.inputs;
      const fromPython = kernelConstants(fw, { ...built, task: { ...built.task,
        inputs: { ...inputs, quartet: { ...inputs.quartet, vertices: M.triangle.vertices } } } });
      expect(fromPython(TRIANGLE_ROLE)).toEqual(M.constants);
      const V = inputs.quartet.vertices;
      const equal = JSON.stringify(V) === JSON.stringify(M.triangle.vertices);
      if (equal) {
        expect(constants(TRIANGLE_ROLE)).toEqual(M.constants);
      } else {
        const sides = [[0, 1], [0, 2], [1, 2]].map(([i, j]) => Math.hypot(V[j][0] - V[i][0], V[j][1] - V[i][1]));
        sides.forEach((d, k) => expect(Math.abs(d - M.triangle.dist[k]), `side ${k}`).toBeLessThanOrEqual(M.triangle.bound[k]));
        console.log(`${gene}: the page's triangle is not Python's bit for bit; its sides are within the bound`);
      }
      for (const variant of VARIANTS) {
        const k = read(`../../docs/app/data/kernels-${variant}.json`);
        for (const [role, digest] of Object.entries(M.kernels[variant])) {
          const values = role === TRIANGLE_ROLE && !equal ? fromPython(role) : constants(role);
          const source = kernelSource(k.sources[k.templates[role]], values);
          expect(sha(source), `${variant} ${role}`).toBe(digest);
        }
      }
    });
  });
}

test("the page completes a quartet task with the quartet tables and the anchor distances on the placement taxa", async () => {
  const task = completeTask(fw, await makeTask(fw, F.pass.gene));
  const made = RECORDED[F.pass.gene];
  expect(task.inputs.quartet.n_quartets).toBe(made.triangle.n_quartets[0]);
  expect(task.inputs.quartet.vertices).toEqual(made.triangle.vertices);
  expect(Object.keys(task.inputs.layouts.place)).toEqual(["leaves", "anchor_top", "anchor_x"]);
  expect(task.inputs.walk_buffers.map((/** @type {any[]} */ b) => b[0])).toContain("walk_quartet_cols");
  expect(task.inputs.walk_buffers.map((/** @type {any[]} */ b) => b[0])).not.toContain("walk_place_scratch");
});

test("one pass on the device places each candidate within the float32 bound of Python's place", async () => {
  const P = F.pass;
  const task = await makeTask(fw, P.gene);
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  const b = await Backend.open(device, kernels, arithmetic, fw, task, { M: P.M });
  const { resident: r, archive, walk } = b;
  // The seed: one start tree, at Python's niche and fitness.
  expect(await archive.occupiedSlots()).toBe(P.seed.niches.length);
  expect(Array.from(await archive.readPool("niche", 0, 1))).toEqual(P.seed.niches);
  expect(Array.from(await archive.readPool("fitness", 0, 1))).toEqual(P.seed.fits);
  await r.run(walk.passSteps(Int32Array.from(P.slots), Int32Array.from(P.parent_niches),
    -Infinity, -Infinity, Infinity));
  const got = await walk.candidates();
  expect(got.niche.length).toBe(P.niche.length);
  expect(Array.from(got.flag)).toEqual(P.flag);
  let worst = 0;
  P.lam.forEach((/** @type {number[]} */ lam, /** @type {number} */ k) => {
    for (let a = 0; a < 2; a++) {
      const diff = Math.abs(got.lam[2 * k + a] - lam[a]);
      expect(diff, `candidate ${k}, lambda${a + 1}`).toBeLessThanOrEqual(P.bound[k]);
      worst = Math.max(worst, diff / P.bound[k]);
    }
  });
  // A niche can differ only where two readings of the place, each within
  // the bound, can fall in two bins: Python's place lies within the bound of
  // a bin edge origin + i cell.  Every other niche is equal.
  const { cell, origin } = b.task.params;
  const nearEdge = (/** @type {number} */ x, /** @type {number} */ bound) => {
    const edge = origin + Math.round((x - origin) / cell) * cell;
    return Math.abs(x - edge) <= bound;
  };
  let near = 0;
  let same = 0;
  got.niche.forEach((n, k) => {
    const edge = nearEdge(P.lam[k][0], P.bound[k]) || nearEdge(P.lam[k][1], P.bound[k]);
    if (edge) near++;
    if (n === P.niche[k]) same++;
    else expect(edge, `candidate ${k}: niche ${n}, Python's ${P.niche[k]}`).toBe(true);
  });
  console.log(`quartet pass: ${same} of ${got.niche.length} niches equal to Python's, ` +
              `${near} places within the bound of a bin edge; ` +
              `the largest difference of a place is ${worst.toFixed(4)} of its bound`);
  r.release();
  device.destroy();
});
