// The address of a survey on the page, made whole on the base framework of
// its data set and metric, and the text that the page shows for it.  This
// module has no DOM and no GPU code.
import { chartChoices } from "./build.js";

/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").Metric} Metric */
/** @typedef {(base: any, gene: string) => {anchors: string[], recommended: boolean}[]} ChoicesOf */

/** Each metric as the readout names it. @type {Record<Metric, string>} */
export const METRIC_PHRASES = { branch_score: "the branch score", quartet: "the quartet metric" };

/**
 * An address made whole on the base framework of its data set and metric.
 * A gene that the framework cannot use gives the first gene that it can.
 * No gene gives the first gene of the framework's first chart.  A chart
 * that is not among the gene's charts, or no chart, gives the gene's
 * recommended chart.  replaced is the gene that was not usable, or null.
 * @param {Address} address
 * @param {any} base
 * @param {ChoicesOf} [choicesOf]  the charts of a gene, best first (chartChoices)
 * @returns {{address: Address, replaced: string|null}}
 */
export function wholeAddress(address, base, choicesOf = chartChoices) {
  /** @type {string[]} */
  const usable = base.pool.labels;
  const usableGene = usable.includes(address.gene);
  const g = usableGene ? address.gene : address.gene === "" ? base.chart.genes[0] ?? usable[0] : usable[0];
  const choices = choicesOf(base, g);
  if (!choices.length) throw new Error(`the gene ${g} has no chart`);
  const chart = choices.some((c) => c.anchors.join("+") === address.chart) ? address.chart
    : choices[0].anchors.join("+");
  return { address: { ...address, gene: g, chart }, replaced: usableGene || address.gene === "" ? null : address.gene };
}

/**
 * The readout when a data set or a metric opens.  It gives the charts that
 * the chart selection chose, the chart shown, the files that could not be
 * used, and the warnings of a quartet build.
 * @param {string} name  the name of the data set
 * @param {any} base
 * @param {Address} a
 * @param {ChoicesOf} [choicesOf]
 */
export function openedText(name, base, a, choicesOf = chartChoices) {
  const n = base.charts.length;
  const failed = base.pool.failed.length;
  const first = choicesOf(base, a.gene)[0];
  const recommended = first?.recommended && first.anchors.join("+") === a.chart;
  return `${name}: chart selection chose ${n === 1 ? "1 chart" : `${n} charts`} with ${METRIC_PHRASES[a.metric]}. ` +
    `This is ${a.chart}, ${recommended ? "recommended " : ""}for ${a.gene}.` +
    (failed ? ` ${failed === 1 ? "1 file was" : `${failed} files were`} not usable; the Gene list says why.` : "") +
    // A warning of a quartet build: a gene that needs more quartets than
    // the cap on its chart.
    (base.pool.warnings ?? []).map((/** @type {string} */ w) => ` Warning: ${w}.`).join("");
}

/**
 * The checkpoint at which a survey stopped, and the checkpoints of a
 * budget at the survey's variations for each checkpoint.
 * @param {{history: number[][]}} result
 * @param {number} budget  the variations of the budget
 */
export function checkpointsOf(result, budget) {
  const index = result.history.length - 1;
  const iters = result.history.at(-1)?.[0] ?? 0;
  const per = index > 0 && iters > 0 ? iters / index : budget;
  return { index, of: Math.max(1, Math.floor(budget / per)) };
}
