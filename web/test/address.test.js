// The address of a survey made whole on a base framework, the readout of a
// data set or metric that opens, and the checkpoints of a kept survey
// (docs/app/address.js).
import { expect, test } from "vitest";
import { checkpointsOf, openedText, wholeAddress } from "../../docs/app/address.js";

/** A base framework with the fields these functions read, and the charts of each gene. */
const base = {
  pool: { labels: ["g1", "g2"], failed: [{ label: "g3", reason: "it has too few taxa" }], warnings: [] },
  chart: { genes: ["g2", "g1"] },
  charts: [{}, {}],
};
/** @type {Record<string, {anchors: string[], recommended: boolean}[]>} */
const CHARTS = {
  g1: [{ anchors: ["a", "b", "c"], recommended: true }, { anchors: ["a", "b", "d"], recommended: false }],
  g2: [{ anchors: ["b", "c", "d"], recommended: true }],
};
/** @param {any} _base @param {string} gene */
const choicesOf = (_base, gene) => CHARTS[gene] ?? [];
/** @param {Partial<import("../../docs/app/store.js").Address>} a @returns {import("../../docs/app/store.js").Address} */
const at = (a) => ({ dataset: "d", metric: "quartet", gene: "", chart: "", ...a });

test("an address keeps a usable gene and a chart of that gene", () => {
  expect(wholeAddress(at({ gene: "g1", chart: "a+b+d" }), base, choicesOf))
    .toEqual({ address: at({ gene: "g1", chart: "a+b+d" }), replaced: null });
});

test("a chart that is not the gene's, or no chart, gives the gene's recommended chart", () => {
  expect(wholeAddress(at({ gene: "g1", chart: "x+y+z" }), base, choicesOf).address.chart).toBe("a+b+c");
  expect(wholeAddress(at({ gene: "g2" }), base, choicesOf).address.chart).toBe("b+c+d");
});

test("no gene gives the first gene of the first chart, and an unusable gene the first usable gene, named as replaced", () => {
  expect(wholeAddress(at({}), base, choicesOf)).toEqual({ address: at({ gene: "g2", chart: "b+c+d" }), replaced: null });
  expect(wholeAddress(at({ gene: "g3", chart: "a+b+c" }), base, choicesOf))
    .toEqual({ address: at({ gene: "g1", chart: "a+b+c" }), replaced: "g3" });
});

test("the readout of an opened data set names its charts, the metric, the chart shown, the unusable files and the warnings", () => {
  const warned = { ...base, pool: { ...base.pool, warnings: ["g1 needs more quartets"] } };
  expect(openedText("Data", warned, at({ gene: "g1", chart: "a+b+c" }), choicesOf)).toBe(
    "Data: chart selection chose 2 charts with the quartet metric. This is a+b+c, recommended for g1. " +
    "1 file was not usable; the Gene list says why. Warning: g1 needs more quartets.");
  const one = { ...base, charts: [{}], pool: { ...base.pool, failed: [] } };
  expect(openedText("Data", one, at({ metric: "branch_score", gene: "g1", chart: "a+b+d" }), choicesOf)).toBe(
    "Data: chart selection chose 1 chart with the branch score. This is a+b+d, for g1.");
});

test("a kept survey's checkpoint and the checkpoints of its budget", () => {
  const result = { history: [[0], [640], [1280], [1920]] };
  expect(checkpointsOf(result, 6400)).toEqual({ index: 3, of: 10 });
  expect(checkpointsOf({ history: [[0]] }, 6400)).toEqual({ index: 0, of: 1 });
});
