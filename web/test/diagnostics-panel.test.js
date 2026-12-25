// @vitest-environment happy-dom
// The diagnostics panel's line of the minimum spanning tree: its text, and
// the Stop button that shows only while the GPU finds the quartet distances.
import { expect, it } from "vitest";
import { MST_NEXT_PAUSE, MST_STOPPED, createDiagnostics, formatBytes } from "../../docs/app/diagnostics.js";

/** The line of the tree, and its Stop button. @param {HTMLElement} panel */
const mstLine = (panel) => {
  const dd = /** @type {HTMLElement} */ (Array.from(panel.querySelectorAll("dt"))
    .find((dt) => dt.textContent === "MST extension")?.nextElementSibling);
  return { dd, stop: /** @type {HTMLButtonElement} */ (dd.querySelector("button")) };
};

it("shows a Stop button beside the progress only while a stop is offered, and a press calls it", () => {
  const d = createDiagnostics();
  const { dd, stop } = mstLine(d.element);
  expect(stop.hidden).toBe(true);
  expect(stop.classList.contains("md-button")).toBe(true);
  let pressed = 0;
  d.setMstNote("finding the quartet distances: 0 of 10 pairs");
  d.offerMstStop(() => { pressed += 1; });
  expect(stop.hidden).toBe(false);
  d.setMstNote("finding the quartet distances: 5 of 10 pairs");
  expect(stop.hidden).toBe(false);
  expect(dd.textContent).toMatch(/^finding the quartet distances: 5 of 10 pairs/);
  stop.click();
  expect(pressed).toBe(1);
  d.offerMstStop(null);
  expect(stop.hidden).toBe(true);
  d.setMst(1.5, 12, 300);
  expect(dd.firstElementChild?.textContent).toBe("1.50, 12 elites at 300 variations");
});

/** The text of the row that has a label. @param {HTMLElement} panel @param {string} label */
const rowText = (panel, label) => Array.from(panel.querySelectorAll("dt"))
  .find((dt) => dt.textContent === label)?.nextElementSibling?.textContent;

it("the Memory section shows each figure, the files that did not report, and a heap that is not reported", () => {
  const d = createDiagnostics();
  expect(rowText(d.element, "Device (this survey)")).toBe("none");
  expect(d.element.textContent).toContain("The page's own accounting of the data it holds. " +
    "The browser heap is the browser's own figure.");
  const page = { scripts: 1024, kernels: 0, data: 0, other: 0, total: 1024, unreported: 0 };
  d.setMemory({ page, input: 2048, output: 3 * 1024 ** 2, device: 5 * 1024 ** 2,
    heap: { bytes: 7 * 1024 ** 2, source: "performance.memory" } });
  expect(rowText(d.element, "Page and code")).toBe("1.00 KiB");
  expect(rowText(d.element, "Input data")).toBe("2.00 KiB");
  expect(rowText(d.element, "Survey output")).toBe("3.00 MiB");
  expect(rowText(d.element, "Total")).toBe(formatBytes(2048 + 3 * 1024 ** 2));
  expect(rowText(d.element, "Device (this survey)")).toBe("5.00 MiB");
  expect(rowText(d.element, "Browser heap")).toBe("7.00 MiB (performance.memory)");
  d.setMemory({ page: { ...page, unreported: 3 }, input: 0, output: 0, device: null, heap: null });
  expect(rowText(d.element, "Page and code")).toBe("1.00 KiB, 3 files did not report their size");
  expect(rowText(d.element, "Input data")).toBe("none");
  expect(rowText(d.element, "Survey output")).toBe("none");
  expect(rowText(d.element, "Total")).toBe("none");
  // No backend is open for a null figure; an open backend with 0 bytes reads none.
  expect(rowText(d.element, "Device (this survey)")).toBe("not open on the device");
  expect(rowText(d.element, "Browser heap")).toBe("not reported by this browser");
  d.setMemory({ page, input: 0, output: 0, device: 0, heap: null });
  expect(rowText(d.element, "Device (this survey)")).toBe("none");
  d.setMemory({ page: { ...page, unreported: 1 }, input: 1, output: 1, device: 0, heap: null });
  expect(rowText(d.element, "Page and code")).toBe("1.00 KiB, 1 file did not report its size");
});

it("names a stopped tree and the tree that the next pause finds", () => {
  expect(MST_STOPPED).toMatch(/stopped/);
  expect(MST_NEXT_PAUSE).toMatch(/next pause/);
});
