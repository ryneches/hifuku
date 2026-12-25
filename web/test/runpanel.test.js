// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { createRunPanel, RUN_KEY } from "../../docs/app/runpanel.js";

/** A settings store held in a Map. */
function memorySettings() {
  /** @type {Map<string, string>} */
  const items = new Map();
  return {
    items,
    get: (/** @type {string} */ k) => items.get(k) ?? null,
    set: (/** @type {string} */ k, /** @type {string} */ v) => { items.set(k, v); },
  };
}

/** A framework with the run parameters and constants that the panel reads. */
const FRAMEWORK = {
  requested: { n_iters: 50000, qd_tau: 0.3, checkpoint_every: "auto", seed: 7 },
  constants: { budget_quick: 2000 },
};

function panel() {
  const root = document.createElement("div");
  document.body.append(root);
  const settings = memorySettings();
  let running = false;
  const run = createRunPanel({ root, settings, running: () => running, seed: () => null, onOpen: () => {} },
    () => FRAMEWORK);
  root.append(run.toggle, run.element);
  /** @param {string} value */
  const choose = (value) => {
    const choice = /** @type {HTMLInputElement} */ (run.element.querySelector(`input[name=hifuku-budget][value=${value}]`));
    choice.checked = true;
    choice.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const tau = /** @type {HTMLInputElement} */ (run.element.querySelector("input[step='0.01']"));
  return { run, settings, choose, tau, setRunning: (/** @type {boolean} */ r) => { running = r; } };
}

describe("the run panel", () => {
  it("the run settings give the requested budget, tau and halt, and lock while a run is live", () => {
    const { run, settings, choose, tau, setRunning } = panel();
    // The quick budget is the choice at the start.
    expect(run.budgetMode()).toBe("quick");
    expect(run.requestedNow().n_iters).toBe(2000);
    expect(run.requestedNow().qd_tau).toBe(0.3);
    // A choice of the full budget gives the framework's budget, and is the
    // next leg's.
    choose("full");
    expect(run.budgetMode()).toBe("full");
    expect(run.requestedNow().n_iters).toBe(50000);
    expect(run.settings.budget).toBe(50000);
    // A tau in its range is the next leg's and the next survey's.
    tau.value = "0.25";
    tau.dispatchEvent(new Event("change", { bubbles: true }));
    expect(run.requestedNow().qd_tau).toBe(0.25);
    expect(run.settings.tau).toBe(0.25);
    expect(JSON.parse(/** @type {string} */ (settings.get(RUN_KEY)))).toMatchObject({ budgetMode: "full", tau: "0.25" });
    // A task fills the settings of the leg, with its halt.
    run.fill({ params: { n_iters: 2000, qd_tau: 0.4 }, asks_for_a_halt: false });
    expect(run.settings).toEqual({ budget: 2000, tau: 0.4, halt: false });
    // While a survey is live, the fields show the settings of its leg, not
    // the stored form.
    const budget = /** @type {HTMLInputElement} */ (run.element.querySelector("input[aria-label='Budget (variations)']"));
    setRunning(true);
    run.draw();
    expect(budget.value).toBe("2000");
    expect(run.budgetMode()).toBe("quick");
    expect(tau.value).toBe("0.4");
    // With no live survey, the tau field shows the stored form again.
    setRunning(false);
    run.draw();
    expect(tau.value).toBe("0.25");
    // A budget that is the full budget selects the full choice.
    run.select(50000);
    expect(run.budgetMode()).toBe("full");
    // The fields lock while a run is live, and unlock after.
    const fields = Array.from(run.element.querySelectorAll("input"));
    run.lock(true);
    expect(fields.every((f) => f.disabled)).toBe(true);
    run.lock(false);
    expect(fields.some((f) => f.disabled)).toBe(false);
  });
});
