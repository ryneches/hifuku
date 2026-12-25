// The run settings of the application page, behind the ▾ of the split
// button.  The budget and tau set how long a survey runs, and can change
// during a pause.  The checkpoint size and the seed make the task, and take
// effect when a survey starts.  The panel keeps what the reader entered as
// a setting, and holds the settings of the leg that runs.  It holds no
// lifecycle state: the page tells it when a run is live (lock).

/** The setting that holds what the reader entered in the run settings. */
export const RUN_KEY = "hifuku.runSettings";

/**
 * What the reader entered: the budget's choice, the budget, tau and
 * checkpoint size as typed, the seed's mode and the reader's own seed.
 * @typedef {{budgetMode?: string, budget?: string, tau?: string, cadence?: string, seed?: string,
 *   ownSeed?: string}} RunForm
 */
/**
 * What the panel uses.  root is the page, which the panel marks while it
 * shows.  settings keeps the form for the next visit.  running tells
 * whether a survey opens, runs, saves or can go on, so that the fields
 * show its settings.  seed gives the seed of the survey shown.  onOpen
 * hears a press of the panel's toggle.
 * @typedef {{root: HTMLElement, settings: {get(key: string): string|null, set(key: string, value: string): void},
 *   running(): boolean, seed(): number|null, onOpen(): void}} RunPanelParts
 */

/**
 * Make an element.
 * @param {string} tag
 * @param {Record<string, string>} [attrs]
 * @param {(Node|string)[]} [children]
 */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

/**
 * Make the run settings: the panel, its toggle, and the settings of the leg
 * that runs (driver.js, RunSettings).  A field the reader left empty takes
 * the value of the framework that defaults gives.
 * @param {RunPanelParts} panel
 * @param {() => any} defaults  the framework shown, or null
 */
export function createRunPanel(panel, defaults) {
  const { root, settings } = panel;
  const toggle = /** @type {HTMLButtonElement} */ (el("button", { class: "md-button run-toggle", type: "button",
    "aria-label": "Run settings", title: "Run settings", "aria-haspopup": "dialog", "aria-expanded": "false",
    "aria-controls": "hifuku-run-settings" }, ["▾"]));
  /** @param {Record<string, string>} attrs */
  const input = (attrs) => /** @type {HTMLInputElement} */ (el("input", attrs));
  const budgetInput = input({ type: "number", min: "1", step: "1", inputmode: "numeric",
    "aria-label": "Budget (variations)" });
  // The budget's choices: quick, the default, for a first look; full, the
  // cap of hifuku run, at which most surveys end at their halt; and the
  // reader's own.  Each choice's size shows once a framework is loaded.
  const budgetSize = { quick: el("span", { class: "budget-size" }), full: el("span", { class: "budget-size" }) };
  /** @param {"quick"|"full"|"custom"} value @param {string} text @param {(Node|string)[]} [after] */
  const budgetChoice = (value, text, after = []) => el("label", { class: "seed-choice" },
    [el("input", { type: "radio", name: "hifuku-budget", value }), ` ${text}`, ...after]);
  const tauInput = input({ type: "number", min: "0.01", max: "0.99", step: "0.01", inputmode: "decimal" });
  const cadenceInput = input({ type: "text", placeholder: "auto", inputmode: "numeric", pattern: "auto|[0-9]+" });
  /** @param {string} value @param {string} text */
  const seedChoice = (value, text) => el("label", { class: "seed-choice" },
    [el("input", { type: "radio", name: "hifuku-seed", value }), ` ${text}`]);
  const seedOwn = input({ type: "number", min: "0", step: "1", inputmode: "numeric", "aria-label": "Your seed" });
  const seedUsedText = el("span", { class: "seed-used" });
  const element = el("div", { class: "run-settings", id: "hifuku-run-settings", role: "dialog",
    "aria-label": "Run settings" }, [
    el("fieldset", { class: "budget" }, [el("legend", {}, ["Budget (variations)"]),
      budgetChoice("quick", "Quick", [budgetSize.quick]), budgetChoice("full", "Full", [budgetSize.full]),
      budgetChoice("custom", "Custom", [budgetInput])]),
    el("label", {}, ["Halt tau ", tauInput]),
    el("label", {}, ["Checkpoint size (variations) ", cadenceInput]),
    el("fieldset", {}, [el("legend", {}, ["Seed"]), seedChoice("default", "Default"), seedChoice("random", "Random"),
      el("label", { class: "seed-choice" }, [el("input", { type: "radio", name: "hifuku-seed", value: "own" }), " Your own ",
        seedOwn]), seedUsedText]),
    el("p", { class: "run-note" }, ["The budget and tau can change during a pause, and the survey records each " +
      "change as a new leg. The checkpoint size and the seed take effect when a survey starts."]),
  ]);
  /** The settings of the leg that runs, which the run settings edit (driver.js, RunSettings). */
  const runSettings = { budget: 0, tau: 0, halt: true };

  /** @type {RunForm} */
  let runForm = (() => {
    try {
      const saved = JSON.parse(settings.get(RUN_KEY) ?? "{}");
      return saved && typeof saved === "object" ? saved : {};
    } catch {
      return {};
    }
  })();
  /** Fill the run settings' fields from the form. */
  const fillRunForm = () => {
    // A form saved before the budget had choices holds a budget alone: the
    // reader's own.
    const budgetMode = ["quick", "full", "custom"].includes(runForm.budgetMode ?? "") ? runForm.budgetMode
      : runForm.budget ? "custom" : "quick";
    /** @type {HTMLInputElement} */ (element.querySelector(`input[name=hifuku-budget][value=${budgetMode}]`)).checked = true;
    cadenceInput.value = runForm.cadence ?? "";
    seedOwn.value = runForm.ownSeed ?? "";
    const mode = ["default", "random", "own"].includes(runForm.seed ?? "") ? runForm.seed : "default";
    /** @type {HTMLInputElement} */ (element.querySelector(`input[value=${mode}]`)).checked = true;
  };
  fillRunForm();
  // Each change of a field is kept.
  element.addEventListener("change", () => {
    const budgetMode = budgetModeOf();
    runForm = { budgetMode, budget: budgetMode === "custom" ? budgetInput.value : "", tau: tauInput.value,
                cadence: cadenceInput.value.trim(), seed: seedMode(), ownSeed: seedOwn.value };
    settings.set(RUN_KEY, JSON.stringify(runForm));
  });

  /** The seed mode chosen in the run settings. */
  const seedMode = () => /** @type {HTMLInputElement|null} */ (element.querySelector("input[name=hifuku-seed]:checked"))
    ?.value ?? "default";
  /** A whole number from a field, or null when it holds none. @param {HTMLInputElement} f */
  const wholeOf = (f) => (/^\d+$/.test(f.value.trim()) ? Number(f.value.trim()) : null);
  /** The budget's choice in the run settings. @returns {"quick"|"full"|"custom"} */
  function budgetModeOf() {
    const value = /** @type {HTMLInputElement|null} */ (element.querySelector("input[name=hifuku-budget]:checked"))?.value;
    return value === "full" || value === "custom" ? value : "quick";
  }
  /**
   * The budget of a choice: the quick budget of the framework's constants,
   * the full budget of its run parameters, or the reader's own; null when
   * it is not known.
   * @param {"quick"|"full"|"custom"} mode
   */
  function budgetOf(mode) {
    if (mode === "custom") return wholeOf(budgetInput);
    const framework = defaults();
    if (!framework) return null;
    return mode === "quick" ? framework.constants.budget_quick ?? null : framework.requested.n_iters;
  }
  /**
   * Select the budget's choice that a budget is: quick or full when it is
   * theirs, else custom.
   * @param {number} budget
   */
  function selectBudget(budget) {
    const mode = budget === budgetOf("quick") ? "quick" : budget === budgetOf("full") ? "full" : "custom";
    /** @type {HTMLInputElement} */ (element.querySelector(`input[name=hifuku-budget][value=${mode}]`)).checked = true;
  }
  /**
   * The run parameters for a new survey: the framework's, with the budget,
   * tau, checkpoint size and seed of the run settings.  A field that holds
   * no valid value keeps the framework's.
   */
  function requestedNow() {
    const r = { ...defaults().requested };
    const budget = budgetOf(budgetModeOf());
    if (budget !== null && budget > 0) r.n_iters = budget;
    const tau = Number(tauInput.value);
    if (tauInput.value !== "" && tau > 0 && tau < 1) r.qd_tau = tau;
    const cadence = cadenceInput.value.trim();
    if (cadence === "" || cadence === "auto") r.checkpoint_every = "auto";
    else if (/^\d+$/.test(cadence) && Number(cadence) > 0) r.checkpoint_every = Number(cadence);
    const mode = seedMode();
    if (mode === "random") r.seed = crypto.getRandomValues(new Uint32Array(1))[0];
    else if (mode === "own" && wholeOf(seedOwn) !== null && Number.isSafeInteger(wholeOf(seedOwn))) r.seed = wholeOf(seedOwn);
    return r;
  }
  /** Show the run settings: those of the run, or else the framework's. */
  function draw() {
    const framework = defaults();
    const r = framework?.requested;
    // A survey that opens, runs, saves, or can go on shows its own settings.
    // With none, the field shows the reader's entries, or else the
    // framework's.
    const running = panel.running();
    budgetSize.quick.textContent = framework ? ` ${Number(budgetOf("quick")).toLocaleString("en-US")}` : "";
    budgetSize.full.textContent = framework ? ` ${Number(budgetOf("full")).toLocaleString("en-US")}` : "";
    // The field holds the budget that the next leg or survey takes: the
    // run's, or else that of the choice.
    if (document.activeElement !== budgetInput) {
      if (running && runSettings.budget) {
        budgetInput.value = String(runSettings.budget);
        selectBudget(runSettings.budget);
      } else {
        const mode = budgetModeOf();
        budgetInput.value = mode === "custom" ? runForm.budget || String(r?.n_iters ?? "")
          : String(budgetOf(mode) ?? "");
      }
    }
    if (document.activeElement !== tauInput) {
      tauInput.value = String(running && runSettings.tau ? runSettings.tau : runForm.tau || (r?.qd_tau ?? ""));
    }
    const seedUsed = panel.seed();
    seedUsedText.textContent = seedUsed === null ? "" : `This survey's seed is ${seedUsed}.`;
  }
  // A budget or tau chosen while a survey can go on is the next leg's.  A
  // budget typed in the field is the reader's own; a choice of quick or full
  // writes its budget in the field.  The panel's listener above keeps the
  // form, and it runs after these, as it is on the panel.
  budgetInput.addEventListener("input", () => {
    /** @type {HTMLInputElement} */ (element.querySelector("input[name=hifuku-budget][value=custom]")).checked = true;
  });
  budgetInput.addEventListener("change", () => {
    const budget = wholeOf(budgetInput);
    if (budget === null || budget <= 0) return;
    selectBudget(budget);
    runSettings.budget = budget;
  });
  for (const choice of Array.from(element.querySelectorAll("input[name=hifuku-budget]"))) {
    choice.addEventListener("change", () => {
      const budget = budgetOf(budgetModeOf());
      if (budget === null || budget <= 0) return;
      budgetInput.value = String(budget);
      runSettings.budget = budget;
    });
  }
  tauInput.addEventListener("change", () => {
    const tau = Number(tauInput.value);
    if (tau > 0 && tau < 1) runSettings.tau = tau;
  });
  /** Show or hide the run settings. @param {boolean} show */
  const showPanel = (show) => {
    root.classList.toggle("run-open", show);
    toggle.setAttribute("aria-expanded", String(show));
    if (show) draw();
  };
  toggle.addEventListener("click", (e) => {
    e.stopPropagation();
    panel.onOpen();
    showPanel(!root.classList.contains("run-open"));
  });
  element.addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => showPanel(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") showPanel(false); });

  return {
    element, toggle,
    /** The settings of the leg that runs. */
    settings: runSettings,
    /**
     * Take the run settings of a task that opened from the seed: its budget,
     * its tau and its halt.  Then show them.
     * @param {any} task
     */
    fill(task) {
      Object.assign(runSettings, { budget: task.params.n_iters, tau: task.params.qd_tau, halt: task.asks_for_a_halt });
      draw();
    },
    budgetMode: budgetModeOf,
    requestedNow,
    select: selectBudget,
    show: showPanel,
    draw,
    /**
     * Lock the fields while a run is live, and unlock them after.
     * @param {boolean} live
     */
    lock(live) {
      for (const f of Array.from(element.querySelectorAll("input"))) f.disabled = live;
    },
    /**
     * Read the stored form again.  When the setting was cleared, the fields
     * return to the values of the framework.
     */
    reread() {
      if (settings.get(RUN_KEY) === null && Object.keys(runForm).length) {
        runForm = {};
        fillRunForm();
        budgetInput.value = tauInput.value = "";
      }
    },
    /** The stored form as text, for the settings tool. */
    describe() {
      const seedText = { default: "default seed", random: "random seed",
        own: `seed ${runForm.ownSeed || "(none)"}` }[runForm.seed ?? "default"] ?? "default seed";
      return settings.get(RUN_KEY) === null ? "the framework's"
        : [runForm.budgetMode === "full" ? "full budget"
          : runForm.budgetMode === "custom" || (!runForm.budgetMode && runForm.budget) ? `budget ${runForm.budget || "the framework's"}`
            : "quick budget",
        `tau ${runForm.tau || "the framework's"}`,
          `checkpoint ${runForm.cadence || "auto"}`, seedText].join(", ");
    },
  };
}
