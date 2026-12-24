// @vitest-environment happy-dom
// The diagnostics panel's line of the minimum spanning tree: its text, and
// the Stop button that shows only while the GPU finds the quartet distances.
import { expect, it } from "vitest";
import { MST_NEXT_PAUSE, MST_STOPPED, createDiagnostics } from "../../docs/app/diagnostics.js";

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

it("names a stopped tree and the tree that the next pause finds", () => {
  expect(MST_STOPPED).toMatch(/stopped/);
  expect(MST_NEXT_PAUSE).toMatch(/next pause/);
});
