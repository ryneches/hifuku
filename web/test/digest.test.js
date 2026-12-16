// The framework and task digests made in the page (docs/app/digest.js)
// against those of hifuku.digest.  The page builds every part from the
// FASTA texts: the alignments' SHA-256, the neighbor-joining trees as
// as_newick writes them and each chart's geometry.  Python's parts are in
// host_math.json, and its digests in framework.json.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { writeNewick } from "@hifuku/phylo/newick.js";
import { chartGeometry } from "../../docs/app/chart.js";
import { frameworkDigest, pyJson, sha256Hex, taskDigest } from "../../docs/app/digest.js";
import { geneTree, prepareFramework } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const F = read("../fixtures/host_math.json");
const UTF8 = new TextEncoder();

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  /** @type {any} */
  const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);
  const want = F.datasets[dataset].digest;
  const c = fw.constants;
  const labels = Object.keys(fw.alignments);
  /** @type {Record<string, string>} */
  const sha = {};

  describe(`${dataset}: the digests are hifuku.digest's`, () => {
    test("each alignment's SHA-256 and neighbor-joining tree", async () => {
      for (const label of labels) {
        sha[label] = await sha256Hex(UTF8.encode(fw.alignments[label]));
        expect(sha[label], label).toBe(want.alignment_sha256[label]);
        expect(writeNewick(geneTree(fw, label)), label).toBe(want.nj_newick[label]);
      }
    });

    test("the framework digest", async () => {
      const { taxa, metric } = prepareFramework(fw);
      const charts = want.charts.map((/** @type {string[]} */ anchors) => {
        const g = chartGeometry(anchors.map((a) => geneTree(fw, a)),
          { ...metric, bFracMin: c.b_frac_threshold, qMin: c.anchor_q_min, maxSweeps: c.jacobi_max_sweeps });
        return /** @type {[string[], number[][], number[][], number[][]]} */ ([anchors, g.vertices, g.dist, g.qual]);
      });
      const alignments = await Promise.all(labels.map(async (label) => /** @type {[string, string, string]} */ (
        [label, await sha256Hex(UTF8.encode(fw.alignments[label])), writeNewick(geneTree(fw, label))])));
      const digest = await frameworkDigest({ scheme: c.digest_scheme, taxa, alignments, charts,
                                             model: fw.model, w: fw.metric_w });
      expect(digest).toBe(want.framework);
      expect(digest).toBe(fw.framework_digest);
    });

    test("each task's digest", async () => {
      const hash = async (/** @type {string} */ label) => /** @type {[string, string]} */ (
        [label, await sha256Hex(UTF8.encode(fw.alignments[label]))]);
      const anchors = await Promise.all(fw.chart.anchors.map(hash));
      for (const [gene, made] of Object.entries(read("../fixtures/setup.json")[dataset])) {
        const digest = await taskDigest({ scheme: c.digest_scheme, framework: fw.framework_digest, anchors,
          gene: await hash(gene), model: fw.model, w: fw.metric_w, params: fw.requested,
          kinds: c.digested_params });
        expect(digest, gene).toBe(/** @type {any} */ (made).task.task_digest);
      }
    });
  });
}

test("pyJson writes as json.dumps(sort_keys=True, separators=(',', ':')) does", () => {
  const kind = (/** @type {string[]} */ path) => (path[0] === "f" ? "float" : "int");
  expect(pyJson({ z: 1, f: [5, 1e-5, -0, 1e16], s: "é\"\n\u0001😀", n: null, b: false }, kind))
    .toBe('{"b":false,"f":[5.0,1e-05,-0.0,1e+16],"n":null,"s":"\\u00e9\\"\\n\\u0001\\ud83d\\ude00","z":1}');
});
