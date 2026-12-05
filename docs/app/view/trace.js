// The trace of one niche: its elite's log-likelihood at each checkpoint.

import uPlotModule from "../../../widgets/trace/vendor/uPlot.esm.js";

/** The vendored module is not type-checked, so its constructor is typed here. */
const uPlot = /** @type {new (options: object, data: unknown[], target: HTMLElement) => {destroy(): void}} */ (
  /** @type {unknown} */ (uPlotModule));

export class Trace {
  /** @param {HTMLElement} el */
  constructor(el) {
    this.el = el;
    /** @type {{destroy(): void}|null} */
    this.plot = null;
  }

  /**
   * Show a niche's series, or clear the plot for null.
   * @param {{title: string, iters: number[], logl: (number|null)[]}|null} series
   */
  show(series) {
    if (this.plot) {
      this.plot.destroy();
      this.plot = null;
    }
    if (!series) return;
    const width = Math.max(240, this.el.clientWidth);
    this.plot = new uPlot({
      title: series.title, width, height: 180,
      scales: { x: { time: false } },
      axes: [{ label: "variations" }, { label: "log-likelihood", size: 70 }],
      series: [{}, { label: "logL", stroke: "#3a6ea5", width: 1.5 }],
      legend: { show: false },
    }, [series.iters, series.logl], this.el);
  }
}
