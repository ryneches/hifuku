// A framework built in the page from alignment files (docs/app/build.js)
// against the one that `hifuku charts` and `hifuku framework build` make
// from the same files with their default settings.  Python's framework is
// in host_math.json ("built"), made from each example's alignments, each a
// file named by its label.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { readNewick } from "@hifuku/phylo/newick.js";
import { sampleRows } from "@hifuku/phylo/quartet.js";
import { buildFramework, chartChoices, formatG4, stemOf, withChart } from "../../docs/app/build.js";
import { frameworkTaxa, genePlacement, geneTree, makeTask } from "../../docs/app/inputs.js";
import { optional } from "./optional.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const F = read("../fixtures/host_math.json");
const DEFAULTS = read("../../docs/app/data/defaults.json");
const UTF8 = new TextEncoder();

/** The example's alignments as the files a reader would drop. @param {any} fw */
const filesOf = (fw) => Object.entries(fw.alignments).map(([label, text]) =>
  ({ name: `${label}.fasta`, bytes: UTF8.encode(/** @type {string} */ (text)) }));

/**
 * A build made at the first call and shared by the later calls.  A describe
 * body runs when vitest collects the file, so a build started there is paid
 * for even when every test that reads it skips.
 * @param {() => Promise<any>} build
 * @returns {() => Promise<any>}
 */
function once(build) {
  /** @type {Promise<any> | undefined} */
  let made;
  return () => (made ??= build());
}

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  const want = F.datasets[dataset].built;
  const example = read(`../fixtures/frameworks/${dataset}.json`);

  describe(`${dataset}: the page builds the framework that hifuku charts and framework build make`,
    { timeout: 600000 }, () => {
      const built = once(() => buildFramework(filesOf(example), DEFAULTS));

      test("the settings are hifuku charts's defaults", () => {
        expect(DEFAULTS.settings).toEqual(want.settings);
        expect(DEFAULTS.requested).toEqual(want.requested);
      });

      test("the taxa, the model and the charts with their genes", async () => {
        const fw = await built();
        expect(frameworkTaxa(fw)).toEqual(want.taxa);
        expect(fw.model).toBe(want.model);
        expect(fw.charts.map((/** @type {any} */ c) => ({ anchors: c.anchors, label: c.label, genes: c.genes })))
          .toEqual(want.charts);
        expect(fw.chart).toBe(fw.charts[0]);
      });

      test("the framework digest, which is also the example's", async () => {
        expect((await built()).framework_digest).toBe(want.framework_digest);
        // The example is built from the same files with the same settings, so
        // a reader who drops them gets the example's framework.
        expect((await built()).framework_digest).toBe(example.framework_digest);
      });

      test("each gene's chart list starts with the chart it is assigned, then goes by misfit", async () => {
        const fw = await built();
        for (const chart of want.charts) {
          for (const gene of chart.genes) {
            const choices = chartChoices(fw, gene);
            expect(choices[0].anchors, gene).toEqual(chart.anchors);
            expect(choices[0].recommended).toBe(true);
            expect(choices.filter((c) => c.recommended).length).toBe(1);
            const rest = choices.slice(1).map((c) => c.misfit);
            expect(rest).toEqual([...rest].sort((x, y) => x - y));
          }
        }
      });

      test("a chart the selection chose is shown as it is", async () => {
        const fw = await built();
        for (const chart of fw.charts) {
          const shown = await withChart(fw, [...chart.anchors].reverse());
          expect(shown.chart).toBe(chart);
          expect(shown.framework_digest).toBe(fw.framework_digest);
        }
      });

      if (want.extra) {
        test("another chart is added after the chosen ones, as a recipe that names it adds it", async () => {
          const fw = await built();
          const shown = await withChart(fw, want.extra.anchors);
          expect(shown.chart.anchors).toEqual(want.extra.anchors);
          expect(shown.chart.index).toBe(fw.charts.length);
          expect(shown.framework_digest).toBe(want.extra.framework_digest);
          const task = await makeTask(shown, want.extra.task.gene);
          expect(task.task_digest).toBe(want.extra.task.task_digest);
          // One more chart at most: a second extra replaces the first.
          const again = await withChart(shown, want.extra.anchors);
          expect(again).toBe(shown);
        });
      }

      test("the digest of every task, on every chart", async () => {
        const fw = await built();
        for (const t of want.tasks) {
          const task = await makeTask({ ...fw, chart: fw.charts[t.chart] }, t.gene);
          expect(task.task_digest, `chart ${t.chart}, ${t.gene}`).toBe(t.task_digest);
        }
      });
    });
}

// The quartet framework that the page builds from the ncldv_markers
// alignments, against `hifuku charts --metric quartet` on the same files:
// the framework fixture ncldv_markers_quartet, and the chart search that
// the fixture quartet_build.json records with its bounds.
describe("ncldv_markers: the page builds the quartet framework that hifuku charts --metric quartet makes",
  { timeout: 600000 }, () => {
    const Q = read("../fixtures/quartet_build.json");
    const example = read("../fixtures/frameworks/ncldv_markers.json");
    const exported = read("../fixtures/frameworks/ncldv_markers_quartet.json");
    /** @type {string[]} */
    const lines = [];
    const built = once(() => buildFramework(filesOf(example), DEFAULTS,
                                            { metric: "quartet", progress: (text) => lines.push(text) }));

    test("the charts and the gene assignment are Python's", async () => {
      const fw = await built();
      expect(fw.metric).toBe("quartet");
      expect(fw.charts.map((/** @type {any} */ c) => c.anchors)).toEqual(Q.triples.anchors);
      expect(fw.charts.map((/** @type {any} */ c) => c.genes)).toEqual(Q.triples.genes);
      expect(fw.chart).toBe(fw.charts[0]);
      expect({ anchors: fw.chart.anchors, label: fw.chart.label, genes: fw.chart.genes })
        .toEqual({ anchors: exported.chart.anchors, label: exported.chart.label, genes: exported.chart.genes });
      expect(fw.pool.failed).toEqual([]);
    });

    test("k is Python's k_F within its bound, and the other quartet constants are the exported ones", async () => {
      const fw = await built();
      expect(Math.abs(fw.quartet.k - Q.k.value)).toBeLessThanOrEqual(Q.k.k_bound * Q.k.value);
      const { k: _k, ...rest } = fw.quartet;
      const { k: _want, ...wanted } = exported.quartet;
      expect(rest).toEqual(wanted);
      expect(fw.quartet_n).toBeUndefined();
    });

    test("the digest covers the quartet fields and differs from the branch-score build's", async () => {
      const fw = await built();
      expect(fw.framework_digest).toMatch(/^[0-9a-f]{64}$/);
      // The page's branch-score build gives the example's digest (the test of
      // the framework digest above), so this line compares with it as well.
      expect(fw.framework_digest).not.toBe(example.framework_digest);
    });

    test("the build reports its progress over the anchor pairs and the misfits", async () => {
      await built();
      const n = Object.keys(example.alignments).length;
      const pairs = (n * (n - 1)) / 2;
      const triples = (n * (n - 1) * (n - 2)) / 6;
      expect(lines).toContain(`Measuring the anchor pairs (${pairs} of ${pairs})...`);
      expect(lines).toContain(`Measuring the genes on the charts (${triples} of ${triples})...`);
    });

    test("each gene's placement on its chart has the fixture's N_g", async () => {
      const fw = await built();
      const { salt } = fw.quartet;
      for (const chart of fw.charts) {
        const shown = await withChart(fw, chart.anchors);
        const anchors = chart.anchors.map((/** @type {string} */ a) => geneTree(fw, a));
        for (const gene of chart.genes) {
          const placed = genePlacement(shown, gene, geneTree(fw, gene), anchors);
          expect(placed.n, gene).toBe(Q.quartet_n[gene].n);
          expect(placed.rows).toEqual(sampleRows(placed.taxa, placed.n, BigInt(salt)));
        }
      }
    });

    test("each gene's chart list starts with its chart, and every chart passes the floor of each pair", async () => {
      const fw = await built();
      const { table } = fw.pool;
      const index = (/** @type {string} */ label) => table.labels.indexOf(label);
      for (const chart of fw.charts) {
        for (const gene of chart.genes) {
          const choices = chartChoices(fw, gene);
          expect(choices[0].anchors, gene).toEqual(chart.anchors);
          expect(choices[0].recommended).toBe(true);
          for (const c of choices) {
            const [a, b, x] = c.anchors.map(index);
            for (const [i, j] of [[a, b], [a, x], [b, x]]) expect(table.B[i][j]).toBeGreaterThan(table.floor[i][j]);
          }
        }
      }
    });

    test("a gene that needs more than the cap of quartets is named with Python's warning", async () => {
      const fw = await built();
      const cap = fw.quartet.n;
      const label = (/** @type {string} */ gene) =>
        /** @type {any} */ (fw.charts.find((/** @type {any} */ c) => c.genes.includes(gene))).label;
      const want = Object.entries(Q.quartet_n)
        .filter(([, s]) => Math.max(s.cell_n, s.floor_n) > cap)
        .map(([gene, s]) => `gene '${gene}' on chart '${label(gene)}' needs a quartet sample of ` +
          `N = ${Math.max(s.cell_n, s.floor_n)} quartets to match the cell ${formatG4(fw.quartet.auto_cell)}, ` +
          `which is more than the cap of ${cap}.  The survey uses ${cap} quartets`);
      expect(want.length).toBeGreaterThan(0);
      expect(fw.pool.warnings).toEqual(want);
    });

    // A second NCLDV quartet build.  The test of the charts above shows that
    // no gene of the example fails, and the chart table test of
    // quartet-build.test.js shows the drop of a gene below the floor.
    test.skipIf(!optional("quartet_full"))(
      "a gene that no chosen chart places is left out with its reason, and the rest make the framework",
      async () => {
        // A copy of tf2s that shares fewer than QUARTET_MIN_TAXA taxa with
        // any other gene: every sequence after the first few takes a name
        // that no other alignment holds.
        const keep = DEFAULTS.constants.quartet_min_taxa - 5;
        let k = 0;
        const sparse = example.alignments.tf2s.replace(/^>.*$/gm, (/** @type {string} */ head) =>
          (k++ < keep ? head : `>sparse_taxon_${k}`));
        const withSparse = await buildFramework([...filesOf(example), { name: "sparse.fasta", bytes: UTF8.encode(sparse) }],
                                                DEFAULTS, { metric: "quartet" });
        expect(withSparse.pool.failed).toEqual([{ label: "sparse", reason: "it does not fit any of the chosen charts" }]);
        expect(Object.keys(withSparse.alignments)).not.toContain("sparse");
        expect(withSparse.framework_digest).toBe((await built()).framework_digest);
      });
  });

test("Python's format(x, '.4g')", () => {
  expect(formatG4(0.02)).toBe("0.02");
  expect(formatG4(0.0123456)).toBe("0.01235");
  expect(formatG4(1e-5)).toBe("1e-05");
  expect(formatG4(12346)).toBe("1.235e+04");
  expect(formatG4(1234)).toBe("1234");
  expect(formatG4(0.5)).toBe("0.5");
});

test("a file's stem is Python's Path.stem", () => {
  expect(stemOf("a/b/gene1.fasta")).toBe("gene1");
  expect(stemOf("gene.aln.fa")).toBe("gene.aln");
  expect(stemOf("plain")).toBe("plain");
  expect(stemOf(".hidden")).toBe(".hidden");
  expect(stemOf("C:\\data\\x.faa")).toBe("x");
});

test("too few usable files, or two files of one label, are refused with the reason", async () => {
  const fw = read("../fixtures/frameworks/synthetic_2d.json");
  const files = filesOf(fw);
  await expect(buildFramework(files.slice(0, 2), DEFAULTS)).rejects.toThrow(/at least 3/);
  await expect(buildFramework([...files, { ...files[0], name: `x/${files[0].name}` }], DEFAULTS))
    .rejects.toThrow(/both be labeled geneA/);
  await expect(buildFramework([...files.slice(0, 2), { name: "bad.fasta", bytes: Uint8Array.of(0xff, 0xfe, 0x3e) }],
    DEFAULTS)).rejects.toThrow(/bad: it is not UTF-8/);
});

test("a file that cannot be used is left out with its reason, and the rest make the framework", async () => {
  const fw = read("../fixtures/frameworks/ncldv_markers.json");
  const files = filesOf(fw);
  const full = await buildFramework(files.filter((f) => f.name !== "tf2s.fasta"), DEFAULTS);
  const withBad = await buildFramework([...files.filter((f) => f.name !== "tf2s.fasta"),
    { name: "tf2s.fasta", bytes: UTF8.encode(">a\nAC\n>b\nAC\n") }], DEFAULTS);
  expect(withBad.pool.failed.map((/** @type {any} */ f) => f.label)).toEqual(["tf2s"]);
  expect(withBad.pool.failed[0].reason).toMatch(/at least 3|taxa/);
  expect(Object.keys(withBad.alignments)).not.toContain("tf2s");
  expect(withBad.framework_digest).toBe(full.framework_digest);
});

test("the build reports each tree, each pair, each triple and the chosen charts", async () => {
  const fw = read("../fixtures/frameworks/synthetic_2d.json");
  const files = filesOf(fw);
  /** @type {any[]} */
  const events = [];
  /** @type {string[]} */
  const lines = [];
  const built = await buildFramework(files, DEFAULTS, { progress: (text) => lines.push(text), onStep: (e) => events.push(e) });
  const n = built.pool.labels.length;

  // The data event comes first, and the pool event before any pair.
  expect(events[0]).toEqual({ kind: "data", genes: n, files: files.length });
  expect(events.filter((e) => e.kind === "data").length).toBe(1);
  const pool = events.filter((e) => e.kind === "pool");
  expect(pool).toEqual([{ kind: "pool", labels: built.pool.labels, taxa: built.pool.taxa.length }]);
  expect(events.indexOf(pool[0])).toBeLessThan(events.findIndex((e) => e.kind === "pair"));

  const trees = events.filter((e) => e.kind === "tree");
  expect(trees.map((e) => e.label)).toEqual(built.pool.labels);
  expect(trees.map((e) => e.index)).toEqual(built.pool.labels.map((/** @type {string} */ _l, /** @type {number} */ k) => k));
  for (const e of trees) expect(readNewick(e.newick).tree.nLeaves).toBeGreaterThan(2);

  const pairs = events.filter((e) => e.kind === "pair");
  expect(pairs.length).toBe((n * (n - 1)) / 2);
  for (const e of pairs) {
    expect(e.i).toBeGreaterThanOrEqual(0);
    expect(e.i).toBeLessThan(e.j);
    expect(e.j).toBeLessThan(n);
    expect(typeof e.quality).toBe("number");
    expect(e.quality).toBeCloseTo(built.pool.table.B[e.i][e.j], 12);
  }

  const triples = events.filter((e) => e.kind === "triple");
  expect(triples.map((e) => e.anchors)).toEqual(built.pool.table.triples);
  expect(triples.map((e) => e.column)).toEqual(built.pool.table.triples.map((/** @type {number[]} */ _t, /** @type {number} */ k) => k));
  triples.forEach((e) => expect(Object.is(e.quality, built.pool.table.Q[e.column])).toBe(true));

  const chosen = events.filter((e) => e.kind === "chosen");
  expect(chosen.length).toBe(1);
  for (const c of chosen[0].columns) {
    expect(Number.isInteger(c)).toBe(true);
    expect(c).toBeGreaterThanOrEqual(0);
    expect(c).toBeLessThan(built.pool.table.triples.length);
  }
  expect(chosen[0].columns.map((/** @type {number} */ c) => built.pool.table.triples[c].map((/** @type {number} */ i) => built.pool.labels[i])))
    .toEqual(built.charts.map((/** @type {any} */ c) => c.anchors));
  expect(events.at(-1)).toBe(chosen[0]);

  // The text lines are the ones the build gave before, step events or not.
  /** @type {string[]} */
  const plain = [];
  await buildFramework(files, DEFAULTS, { progress: (text) => plain.push(text) });
  expect(lines).toEqual(plain);
});

test("a gene that fails to build leaves the tree and pair indices in agreement on labels", async () => {
  const files = [{ name: "aaa.fasta", bytes: UTF8.encode(">a\nAC\n>b\nAC\n") },
                 ...filesOf(read("../fixtures/frameworks/synthetic_2d.json"))];
  /** @type {any[]} */
  const events = [];
  const built = await buildFramework(files, DEFAULTS, { onStep: (e) => events.push(e) });
  expect(built.pool.failed.map((/** @type {any} */ f) => f.label)).toEqual(["aaa"]);
  // The failed gene sorts first and counts as a candidate gene.
  expect(events[0]).toEqual({ kind: "data", genes: files.length, files: files.length });
  const trees = events.filter((e) => e.kind === "tree");
  const pool = events.find((e) => e.kind === "pool");
  expect(trees.map((e) => e.index)).toEqual(trees.map((_e, k) => k));
  expect(pool.labels).toEqual(trees.map((e) => e.label));
  expect(pool.labels).not.toContain("aaa");
  const pairs = events.filter((e) => e.kind === "pair");
  expect(pairs.length).toBe((pool.labels.length * (pool.labels.length - 1)) / 2);
  for (const e of pairs) {
    expect(e.j).toBeLessThan(pool.labels.length);
    expect(e.quality).toBeCloseTo(built.pool.table.B[e.i][e.j], 12);
    expect(trees.find((t) => t.index === e.i).label).toBe(built.pool.labels[e.i]);
  }
});
