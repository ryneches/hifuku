// A framework built in the page from alignment files (docs/app/build.js)
// against the one that `hifuku charts` and `hifuku framework build` make
// from the same files with their default settings.  Python's framework is
// in host_math.json ("built"), made from each example's alignments, each a
// file named by its label.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { buildFramework, chartChoices, stemOf, withChart } from "../../docs/app/build.js";
import { frameworkTaxa, makeTask } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const F = read("../fixtures/host_math.json");
const DEFAULTS = read("../../docs/app/data/defaults.json");
const UTF8 = new TextEncoder();

/** The example's alignments as the files a reader would drop. @param {any} fw */
const filesOf = (fw) => Object.entries(fw.alignments).map(([label, text]) =>
  ({ name: `${label}.fasta`, bytes: UTF8.encode(/** @type {string} */ (text)) }));

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  const want = F.datasets[dataset].built;
  const example = read(`../../docs/app/data/examples/${dataset}/framework.json`);

  describe(`${dataset}: the page builds the framework that hifuku charts and framework build make`,
    { timeout: 600000 }, () => {
      /** @type {Promise<any>} */
      const built = buildFramework(filesOf(example), DEFAULTS);

      test("the settings are hifuku charts's defaults", () => {
        expect(DEFAULTS.settings).toEqual(want.settings);
        expect(DEFAULTS.requested).toEqual(want.requested);
      });

      test("the taxa, the model and the charts with their genes", async () => {
        const fw = await built;
        expect(frameworkTaxa(fw)).toEqual(want.taxa);
        expect(fw.model).toBe(want.model);
        expect(fw.charts.map((/** @type {any} */ c) => ({ anchors: c.anchors, label: c.label, genes: c.genes })))
          .toEqual(want.charts);
        expect(fw.chart).toBe(fw.charts[0]);
      });

      test("the framework digest, which is also the example's", async () => {
        expect((await built).framework_digest).toBe(want.framework_digest);
        // The example is built from the same files with the same settings, so
        // a reader who drops them gets the example's framework.
        expect((await built).framework_digest).toBe(example.framework_digest);
      });

      test("each gene's chart list starts with the chart it is assigned, then goes by misfit", async () => {
        const fw = await built;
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
        const fw = await built;
        for (const chart of fw.charts) {
          const shown = await withChart(fw, [...chart.anchors].reverse());
          expect(shown.chart).toBe(chart);
          expect(shown.framework_digest).toBe(fw.framework_digest);
        }
      });

      if (want.extra) {
        test("another chart is added after the chosen ones, as a recipe that names it adds it", async () => {
          const fw = await built;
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
        const fw = await built;
        for (const t of want.tasks) {
          const task = await makeTask({ ...fw, chart: fw.charts[t.chart] }, t.gene);
          expect(task.task_digest, `chart ${t.chart}, ${t.gene}`).toBe(t.task_digest);
        }
      });
    });
}

test("a file's stem is Python's Path.stem", () => {
  expect(stemOf("a/b/gene1.fasta")).toBe("gene1");
  expect(stemOf("gene.aln.fa")).toBe("gene.aln");
  expect(stemOf("plain")).toBe("plain");
  expect(stemOf(".hidden")).toBe(".hidden");
  expect(stemOf("C:\\data\\x.faa")).toBe("x");
});

test("too few usable files, or two files of one label, are refused with the reason", async () => {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const files = filesOf(fw);
  await expect(buildFramework(files.slice(0, 2), DEFAULTS)).rejects.toThrow(/at least 3/);
  await expect(buildFramework([...files, { ...files[0], name: `x/${files[0].name}` }], DEFAULTS))
    .rejects.toThrow(/both be labeled geneA/);
  await expect(buildFramework([...files.slice(0, 2), { name: "bad.fasta", bytes: Uint8Array.of(0xff, 0xfe, 0x3e) }],
    DEFAULTS)).rejects.toThrow(/bad: it is not UTF-8/);
});

test("a file that cannot be used is left out with its reason, and the rest make the framework", async () => {
  const fw = read("../../docs/app/data/examples/ncldv_markers/framework.json");
  const files = filesOf(fw);
  const full = await buildFramework(files.filter((f) => f.name !== "tf2s.fasta"), DEFAULTS);
  const withBad = await buildFramework([...files.filter((f) => f.name !== "tf2s.fasta"),
    { name: "tf2s.fasta", bytes: UTF8.encode(">a\nAC\n>b\nAC\n") }], DEFAULTS);
  expect(withBad.pool.failed.map((/** @type {any} */ f) => f.label)).toEqual(["tf2s"]);
  expect(withBad.pool.failed[0].reason).toMatch(/at least 3|taxa/);
  expect(Object.keys(withBad.alignments)).not.toContain("tf2s");
  expect(withBad.framework_digest).toBe(full.framework_digest);
});
