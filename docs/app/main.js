// The Hifuku application page: open alignments or an example, choose a
// metric, a gene and a chart, illuminate it live on the chart, pause and
// resume it, and download the survey.  The metric, the gene and the chart
// are the address of a survey on the data set shown: a survey that the
// reader leaves is kept, and shows again at its address.

import { adapterIdentity, Backend, restoreRefusal, SAVED_STATE_FORMAT, SAVED_STATE_VERSION,
  SavedStateRefused } from "./backend.js";
import { createAnnouncer } from "./announce.js";
import { continueSettings, nextState, openKept } from "./controls.js";
import { controlsOf, runState } from "./lifecycle.js";
import { createPage } from "./page.js";
import { browserHeap, createDiagnostics, MST_NEXT_PAUSE, MST_STOPPED, pageBytes, pairProgressText, probeMessage }
  from "./diagnostics.js";
import { createTools, icon, ICONS } from "./tools.js";
import { createPause, runSurvey } from "./driver.js";
import { downloadName, downloadStem, elitesNewick, loadFramework, surveyJson } from "./format.js";
import { makeTask, parseTask, placementOfGene, prepareFramework } from "./inputs.js";
import { DeviceLost, pairSquaredDistances } from "./gpu/pairs.js";
import { buildFramework, chartChoices, stemOf, withChart } from "./build.js";
import { alignmentFiles } from "./files.js";
import { layerFromText, looksLikeNewick, pinKey, pinOfKey, placeLayer } from "./layers.js";
/** @typedef {import("./layers.js").LayerSource} LayerSource */
import { readCheckpoint, Session } from "./session.js";
import { createSettings, describeMeasurements, ITEMS } from "./settings.js";
import { addressKey, attachRefusal, datasetId, datasetKeyOf, METRIC_LABELS, newSurveyEntry, SurveyStore }
  from "./store.js";
import { addressLabel, createDownloadsMenu, createSurveysTool, downloadsView, isRefused, SurveySizes, surveysView }
  from "./surveys.js";
import { checkpointsOf, METRIC_PHRASES, openedText, wholeAddress } from "./address.js";
/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").Metric} Metric */
import { chooseArithmetic, GpuUnavailable, openDevice } from "./gpu/device.js";
import { Kernels } from "./gpu/kernels.js";
import { createModel, mount } from "./widgets/host.js";
import { channel } from "./widgets/link.js";
import simplex, { FRAME_PIN } from "./widgets/simplex/simplex.js";
import { writeNewick } from "@hifuku/phylo/newick.js";
import trace from "./widgets/trace/trace.js";
import tree from "./widgets/tree/tree.js";

const EXAMPLES = {
  synthetic_2d: "Three simulated genes (8 taxa)",
  ncldv_markers: "Ten Nucleocytoviricota marker genes (49 taxa)",
};
/** The name of the reader's alignments until their first chart search counts their genes and taxa. */
const READER_NAME = "Your alignments";
/** Why the page refuses a quartet chart search when it cannot start a worker. */
const QUARTET_NEEDS_WORKER = "The quartet chart search needs a Web Worker, which this browser could not start.";
const data = (/** @type {string} */ path) => new URL(`./data/${path}`, import.meta.url).href;
/**
 * What the readout says when the page does not take an action of the
 * reader, because a survey opens or saves, or the page loads data or goes
 * to an address.
 */
const BUSY_NOTICES = {
  OPEN_DATA: "The page is busy. Open the files again when the survey has opened or saved.",
  SELECT: "The page is busy. Choose again when the survey has opened or saved.",
  PRIMARY: "The page is busy. Press the button again when the survey has opened or saved.",
  RESTART: "The page is busy. Press Restart again when the survey has opened or saved.",
};
/** The value of the Chart list's last entry, which shows every chart. */
const MORE_CHARTS = "more";

/** The size of a log-likelihood from which the page shows it as a whole number. */
const LOGL_WHOLE = 100;

/**
 * A log-likelihood as text, with a true minus sign: a whole number when its
 * size is LOGL_WHOLE or more, where the decimals tell a reader little, else
 * to two decimals.
 * @param {number} v
 */
export const loglText = (v) =>
  (Math.abs(v) >= LOGL_WHOLE ? Math.round(v).toFixed(0) : v.toFixed(2)).replace("-", "−");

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
 * The text and the title of one of the page's notes (the welcome, or the
 * help), taken out of the note for a dialog; the note itself is removed.
 * Null when the page has none.
 * @param {string} selector
 * @returns {{title: string, body: HTMLElement}|null}
 */
function takeNote(selector) {
  const note = document.querySelector(selector);
  if (!note) return null;
  const title = note.querySelector(".admonition-title")?.textContent?.trim() ?? "";
  const body = el("div", { class: "dialog-text" });
  body.append(...Array.from(note.children).filter((c) => !c.classList.contains("admonition-title")));
  // The theme's permalinks of the headings point into the page, not the dialog.
  for (const link of Array.from(body.querySelectorAll("a.headerlink"))) link.remove();
  note.remove();
  return { title, body };
}

/**
 * A modal dialog of the page: a heading, a body, and buttons, on the
 * browser's dialog element, which keeps the focus in it and closes on
 * Escape.  The dialog is in root, so that the page's styles reach it.
 * @param {HTMLElement} root
 * @param {string} cls
 * @param {string} title
 * @param {Node[]} body
 * @param {Node[]} actions
 */
function dialog(root, cls, title, body, actions) {
  const id = `hifuku-${cls}-title`;
  const box = /** @type {HTMLDialogElement} */ (el("dialog", { class: `hifuku-dialog ${cls}`, "aria-labelledby": id }, [
    el("h2", { id }, [title]), el("div", { class: "dialog-body" }, body), el("div", { class: "dialog-actions" }, actions)]));
  root.append(box);
  return box;
}

async function main() {
  const root = /** @type {HTMLElement} */ (document.getElementById("app"));
  const status = el("p", { class: "status" }, ["Looking for a WebGPU device..."]);
  root.append(status);

  /** @type {Awaited<ReturnType<typeof openDevice>>} */
  let opened;
  /** @type {Awaited<ReturnType<typeof chooseArithmetic>>} */
  let arithmetic;
  try {
    opened = await openDevice({ allowSoftware: new URLSearchParams(location.search).has("software") });
    const probe = await fetch(data("probe.json"));
    if (!probe.ok) {
      throw new Error("this copy of the site was built without the page's data. " +
        "Run python scripts/web_export.py, then build the site again");
    }
    arithmetic = await chooseArithmetic(opened.device, await probe.json());
  } catch (error) {
    status.textContent = error instanceof GpuUnavailable ? error.message
      : `The page could not start: ${error instanceof Error ? error.message : String(error)}`;
    status.classList.add("error");
    // The help note, hidden while the page starts, tells a reader what the
    // page would do.
    document.querySelector(".hifuku-help")?.classList.add("hifuku-shown");
    return;
  }
  const adapter = [opened.adapterInfo.vendor, opened.adapterInfo.device || opened.adapterInfo.description]
    .filter(Boolean).join(" ");
  status.textContent = `Running on ${adapter || "this GPU"}, float-float arithmetic ${arithmetic.name}.`;
  status.remove();

  /** The tree metric of the charts and the surveys, the first part of a survey's address. */
  const metricSelect = /** @type {HTMLSelectElement} */ (el("select", {},
    Object.entries(METRIC_LABELS).map(([value, label]) => el("option", { value }, [label]))));
  const gene = /** @type {HTMLSelectElement} */ (el("select"));
  /** The charts for the gene, best first (build.js, chartChoices). */
  const chartSelect = /** @type {HTMLSelectElement} */ (el("select"));
  // Alignments come from files the reader opens or drops, or from an example.
  const fileInput = /** @type {HTMLInputElement} */ (el("input", { type: "file", multiple: "", hidden: "",
    accept: ".fasta,.fas,.fa,.faa,.fna,.ffn,.aln,.afa,.zip,.tar,.gz,.tgz,.txt" }));
  /** A button for each example, in a list. @param {string} cls */
  const exampleButtons = (cls) => Object.entries(EXAMPLES).map(([key, name]) =>
    /** @type {HTMLButtonElement} */ (el("button", { type: "button", role: "menuitem", class: cls, "data-example": key },
      [name])));
  // Not md-button--primary, which marks the page's one primary button.
  const emptyOpen = el("button", { type: "button", class: "md-button empty-open" },
    ["Open alignments…"]);
  const emptyExamplesList = el("div", { class: "empty-examples", role: "menu", id: "hifuku-empty-examples" },
    exampleButtons("empty-example"));
  const emptyExamples = el("button", { type: "button", class: "md-button", "aria-haspopup": "menu",
    "aria-expanded": "false", "aria-controls": "hifuku-empty-examples" }, ["Examples ▾"]);
  /** What the chart area shows while no data is loaded. */
  const emptyState = el("div", { class: "empty-state" }, [
    el("p", { class: "empty-caption" }, ["Drop FASTA alignments, or a ZIP or TAR archive of them, anywhere on the page"]),
    el("div", { class: "empty-actions" }, [emptyOpen, el("div", { class: "empty-menu" }, [emptyExamples, emptyExamplesList])]),
  ]);
  const go = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button md-button--primary", type: "button" }, ["Illuminate"]));
  // The run settings, behind the ▾ of the split button.  The budget and tau
  // set how long a survey runs, and can change during a pause; the
  // checkpoint size and the seed make the task, and take effect when a
  // survey starts.
  const runToggle = /** @type {HTMLButtonElement} */ (el("button", { class: "md-button run-toggle", type: "button",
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
  const runPanel = el("div", { class: "run-settings", id: "hifuku-run-settings", role: "dialog",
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
  const restart = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", hidden: "" }, ["Restart"]));
  const save = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", disabled: "" }, ["Download JSON"]));
  // The ▾ of the download split button opens the menu of every survey that
  // the store keeps, each with its JSON and its elites' trees.
  const downloads = createDownloadsMenu({ view: () => downloadsView(store),
    onDownload: (address, kind) => downloadKept(address, kind) });
  const readout = el("p", { class: "readout" }, ["Open alignments, or choose an example."]);
  const bar = el("div", { class: "bar" });
  const progress = el("div", { class: "progress", role: "progressbar", "aria-label": "Survey progress",
    "aria-valuemin": "0", "aria-valuemax": "1", "aria-valuenow": "0" }, [bar]);
  // What a screen reader hears: progress at most once in ten seconds of
  // wall-clock time, and a pause, an end or an error at once.
  const spoken = el("p", { class: "visually-hidden", "aria-live": "polite", "aria-atomic": "true" });
  const announce = createAnnouncer(spoken);
  const chartBox = el("div", { class: "chart" });
  const traceBox = el("div", { class: "trace-panel" });
  const treeBox = el("div", { class: "tree-panel" });
  const labelsBox = /** @type {HTMLInputElement} */ (el("input", { type: "checkbox" }));
  const labelsToggle = el("label", { class: "toggle" }, [labelsBox, " Labels"]);
  /** The gene on the chart, in the corner of the canvas. */
  const genePin = el("span", { class: "gene-pin" });
  const diagnostics = createDiagnostics();
  diagnostics.setDevice(opened.adapterInfo, arithmetic.name, opened.limits);
  // The settings the page saves for the next visit, with the reader's
  // consent, which the welcome asks for.  Until the reader agrees, settings
  // last for the visit.
  /** Set by the settings tool below, once it exists. */
  let showSettings = () => {};
  const settings = createSettings((() => { try { return globalThis.localStorage ?? null; } catch { return null; } })(), {
    onChange: () => showSettings(),
  });
  // What the reader entered in the run settings, kept as a setting: the
  // budget, tau and checkpoint size as typed, the seed's mode and the
  // reader's own seed.  A field the reader left empty takes the framework's.
  const RUN_KEY = "hifuku.runSettings";
  /** @type {{budgetMode?: string, budget?: string, tau?: string, cadence?: string, seed?: string, ownSeed?: string}} */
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
    /** @type {HTMLInputElement} */ (runPanel.querySelector(`input[name=hifuku-budget][value=${budgetMode}]`)).checked = true;
    cadenceInput.value = runForm.cadence ?? "";
    seedOwn.value = runForm.ownSeed ?? "";
    const mode = ["default", "random", "own"].includes(runForm.seed ?? "") ? runForm.seed : "default";
    /** @type {HTMLInputElement} */ (runPanel.querySelector(`input[value=${mode}]`)).checked = true;
  };
  fillRunForm();
  // Each change of a field is kept.
  runPanel.addEventListener("change", () => {
    const budgetMode = budgetModeOf();
    runForm = { budgetMode, budget: budgetMode === "custom" ? budgetInput.value : "", tau: tauInput.value,
                cadence: cadenceInput.value.trim(), seed: seedMode(), ownSeed: seedOwn.value };
    settings.set(RUN_KEY, JSON.stringify(runForm));
  });
  // The welcome: a few steps, and the request to save settings.  It shows at
  // each visit until the reader agrees to save.  Not md-button--primary,
  // which marks the page's one primary button.
  const welcomeNote = takeNote(".hifuku-welcome");
  const welcomeSave = el("button", { type: "button", class: "md-button dialog-primary" }, ["Save settings and start"]);
  const welcomeStart = el("button", { type: "button", class: "md-button" }, ["Start without saving"]);
  const welcome = dialog(root, "welcome", welcomeNote?.title ?? "Welcome to Hifuku", [
    ...(welcomeNote ? [welcomeNote.body] : []),
    el("p", { class: "dialog-note" }, ["The page can save its settings and this GPU's measurements in this "
      + "browser, so that they are here next time. It saves nothing unless you agree."])],
  [welcomeSave, welcomeStart]);
  welcomeSave.addEventListener("click", () => { settings.grant(); welcome.close(); });
  welcomeStart.addEventListener("click", () => welcome.close());
  // Escape, or the dialog closed any other way without Save, starts without
  // saving.
  welcome.addEventListener("close", () => { if (settings.consent() !== "granted") settings.decline(); });
  // The help: the page's help note, in sections, opened from the rail or the
  // menu.
  const helpNote = takeNote(".hifuku-help");
  const helpClose = el("button", { type: "button", class: "md-button" }, ["Close"]);
  const helpDialog = dialog(root, "help", helpNote?.title ?? "Help", helpNote ? [helpNote.body] : [], [helpClose]);
  helpClose.addEventListener("click", () => helpDialog.close());
  // The page as an application, in one of two layouts (app.css).  Wide: the
  // commands along the top, the chart as the canvas, the tools in a column
  // at its right with the rail that opens them, and the readout along the
  // bottom.  Sheet, for a phone held upright: compact commands, the chart,
  // and below it a sheet with a grip, a line, and the trace and the tree.
  // The chart's view: the filled cells, or a contour map of their
  // log-likelihoods.  The page remembers the choice.
  const VIEW_KEY = "hifuku.chartView";
  const viewButtons = ["cells", "contour"].map((mode) => /** @type {HTMLButtonElement} */ (el("button",
    { type: "button", "data-mode": mode, "aria-pressed": "false" }, [mode === "cells" ? "Cells" : "Contours"])));
  const viewSwitch = el("div", { class: "view-switch", role: "group", "aria-label": "Chart view" }, viewButtons);
  const canvasArea = el("div", { class: "canvas" }, [genePin, viewSwitch, chartBox, emptyState, fileInput]);
  const side = el("div", { class: "side", role: "region", "aria-label": "Tools" });
  const rail = el("nav", { class: "rail", "aria-label": "Tools" });
  const grip = el("button", { class: "grip", type: "button", "aria-label": "Show more of the tools" },
    [el("span", { class: "grip-bar" })]);
  // In the sheet layout the three selects are behind one button, and Restart
  // and Download behind a menu.  The Metric shows while no data is loaded,
  // as a new data set opens under it.
  const pickers = el("div", { class: "pickers", id: "hifuku-pickers" }, [
    el("label", { class: "metric-picker" }, ["Metric ", metricSelect]), el("label", {}, ["Gene ", gene]),
    el("label", {}, ["Chart ", chartSelect])]);
  const pickerLabel = el("span", { class: "picker-label" });
  const picker = el("button", { class: "picker", type: "button", "aria-expanded": "false",
    "aria-controls": "hifuku-pickers" }, [pickerLabel]);
  const menuRestart = /** @type {HTMLButtonElement} */ (el("button", { type: "button", role: "menuitem", class: "menu-run" },
    ["Restart"]));
  const menuSave = /** @type {HTMLButtonElement} */ (el("button", { type: "button", role: "menuitem", class: "menu-run" },
    ["Download JSON"]));
  // In every layout, once data is loaded: open other alignments, or an example.
  const menuOpen = el("button", { type: "button", role: "menuitem", class: "menu-data" }, ["Open alignments…"]);
  const menuExamples = exampleButtons("menu-data");
  // In the sheet layout, the surveys, the diagnostics, the help and the
  // settings are in the menu.  The surveys, the diagnostics and the settings
  // open over the trace and the tree.  The help opens its dialog.
  const menuSurveys = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Surveys"]);
  const menuDiagnostics = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Diagnostics"]);
  const menuHelp = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Help"]);
  const menuSettings = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Settings"]);
  const menu = el("div", { class: "menu", role: "menu", id: "hifuku-menu" },
    [menuRestart, menuSave, menuOpen, ...menuExamples, menuSurveys, menuDiagnostics, menuHelp, menuSettings]);
  /** In the sheet layout, the niche shown, in the line at the top of the sheet. */
  const nicheLabel = el("span", { class: "niche-label" });
  const more = el("button", { class: "more", type: "button", "aria-label": "More actions", "aria-haspopup": "menu",
    "aria-expanded": "false", "aria-controls": "hifuku-menu" }, ["⋮"]);
  root.append(
    el("div", { class: "controls" }, [picker, pickers, el("div", { class: "actions" },
      [el("div", { class: "split" }, [go, runToggle]), runPanel, restart,
        el("div", { class: "split downloads" }, [save, downloads.toggle]), downloads.menu, more, menu])]),
    progress,
    el("div", { class: "workspace" }, [canvasArea, grip, side, rail]),
    el("div", { class: "statusbar" }, [nicheLabel, readout, status]),
    spoken);
  root.classList.add("started");
  /** Show or hide the selects behind the picker, and the menu. @param {boolean} show */
  const showPickers = (show) => {
    root.classList.toggle("picking", show);
    picker.setAttribute("aria-expanded", String(show));
  };
  /** @param {boolean} show */
  const showMenu = (show) => {
    root.classList.toggle("menu-open", show);
    more.setAttribute("aria-expanded", String(show));
    if (show) {
      // Restart shows in the menu while the run can be restarted from it;
      // after a run the primary button is Restart itself.
      menuRestart.hidden = restart.hidden;
      menuRestart.disabled = restart.disabled;
      menuSave.disabled = save.disabled;
    }
  };
  picker.addEventListener("click", (e) => {
    e.stopPropagation();
    showMenu(false);
    downloads.close();
    showPickers(!root.classList.contains("picking"));
  });
  more.addEventListener("click", (e) => {
    e.stopPropagation();
    showPickers(false);
    downloads.close();
    showMenu(!root.classList.contains("menu-open"));
  });
  pickers.addEventListener("click", (e) => e.stopPropagation());
  for (const select of [metricSelect, gene, chartSelect]) select.addEventListener("change", () => showPickers(false));
  /** Show or hide the empty state's list of examples. @param {boolean} show */
  const showEmptyExamples = (show) => {
    emptyState.classList.toggle("listing", show);
    emptyExamples.setAttribute("aria-expanded", String(show));
  };
  emptyExamples.addEventListener("click", (e) => { e.stopPropagation(); showEmptyExamples(!emptyState.classList.contains("listing")); });
  document.addEventListener("click", () => showEmptyExamples(false));
  for (const open of [emptyOpen, menuOpen]) open.addEventListener("click", () => { showMenu(false); fileInput.click(); });
  menuRestart.addEventListener("click", () => { showMenu(false); restart.click(); });
  menuSave.addEventListener("click", () => { showMenu(false); save.click(); });
  document.addEventListener("click", () => { showPickers(false); showMenu(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { showPickers(false); showMenu(false); } });
  // On a wide screen the readout is one line, cut short when it is long; its
  // title holds the whole text.
  new MutationObserver(() => { readout.title = readout.textContent ?? ""; })
    .observe(readout, { childList: true, characterData: true, subtree: true });
  // The sheet layout is for a screen narrower than Material's breakpoint for
  // its sidebars (60em) held upright; a phone on its side has the width
  // for the wide layout and too little height for a sheet.
  const wide = window.matchMedia("(min-width: 60em), (orientation: landscape) and (min-width: 36em)");
  const sheetLayout = () => !wide.matches;
  // A window narrower than that breakpoint, or short, is compact in either
  // layout: the commands take one row, and the tools show one at a time.
  const compactQuery = window.matchMedia("(max-width: 59.9375em), (max-height: 30em)");
  const compact = () => compactQuery.matches;
  const settingsBox = el("div", { class: "settings" });
  /** Set by the sheet below, once it exists. */
  let onRail = (/** @type {string} */ _id) => false;
  let onTools = (/** @type {Set<string>} */ _open) => {};
  let onAlone = (/** @type {string|null} */ _id) => {};
  // The Surveys tool lists the surveys that the store keeps (surveys.js).
  // A press on a row goes to its survey, as the selectors do.
  const surveysTool = createSurveysTool({
    onGo: (address) => {
      if (!shown || addressKey(address) !== addressKey(shown)) page.dispatch({ type: "SELECT", address });
    },
    onDownload: (address, kind) => downloadKept(address, kind),
    onLayer: (address) => layerOfKept(address),
  });
  // The open tools are a setting, saved through the settings store.  The
  // settings tool is never one of them: it shows alone, over the others
  // (setOverlay).
  const tools = createTools(rail, side, [
    { id: "trace", title: "Trace", icon: ICONS.trace, body: traceBox },
    { id: "tree", title: "Tree", icon: ICONS.tree, body: treeBox, extra: [labelsToggle], grow: true },
    { id: "surveys", title: "Surveys", icon: ICONS.surveys, body: surveysTool.element },
    { id: "diagnostics", title: "Diagnostics", icon: ICONS.diagnostics, body: diagnostics.element },
    { id: "settings", title: "Settings", icon: ICONS.settings, body: settingsBox },
  ], { defaults: ["trace", "tree"], storage: settings.storage,
       onPress: (id) => onRail(id), onChange: (open) => onTools(open), onAlone: (id) => onAlone(id) });
  const surveysPanel = /** @type {HTMLElement} */ (side.querySelector("#panel-surveys"));
  const diagnosticsPanel = /** @type {HTMLElement} */ (side.querySelector("#panel-diagnostics"));
  // The help is a dialog, opened by a button at the end of the rail.
  const helpButton = el("button", { class: "rail-button help-button", type: "button", title: "Help",
    "aria-label": "Help", "aria-haspopup": "dialog" }, [icon(ICONS.help)]);
  rail.append(helpButton);
  helpButton.addEventListener("click", () => helpDialog.showModal());

  // The application fills the window below the site's header, and the page
  // does not scroll.  The chart fills its area, and its drawing takes the
  // area's shape, so that a pan or a zoom shows the chart to the area's edges.
  const fitWindow = () => {
    root.style.setProperty("--app-top", `${Math.round(root.getBoundingClientRect().top + window.scrollY)}px`);
  };
  fitWindow();
  window.addEventListener("resize", fitWindow);
  const fitChart = () => {
    const canvas = /** @type {HTMLCanvasElement|null} */ (chartBox.querySelector("canvas.simplex"));
    if (!canvas) return;
    const { width, height } = canvasArea.getBoundingClientRect();
    const style = getComputedStyle(canvasArea);
    const w = width - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const h = height - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
    canvas.style.maxWidth = "none";
    canvas.style.width = `${Math.max(80, Math.floor(w))}px`;
    canvas.style.height = `${Math.max(80, Math.floor(h))}px`;
  };
  new ResizeObserver(fitChart).observe(canvasArea);

  // The three widgets share one group, so a hover or a click on the chart
  // reaches the trace and the tree in the page.  This code feeds their models.
  const GROUP = "hifuku-app";
  const chartModel = createModel({ geometry: null, cells: new Int32Array(0),
    values: new Float32Array(0), places: new Float32Array(0), selected: null, scale: "log-likelihood",
    mark: null, links: new Int32Array(0), links_label: "Minimum spanning tree", links_shown: false,
    group: GROUP });
  // The tree's labels and the length of its transitions are settings.
  const LABELS_KEY = "hifuku.treeLabels", DURATION_KEY = "hifuku.treeDuration";
  const savedDuration = Number(settings.get(DURATION_KEY));
  const treeModel = createModel({ trees: {}, requested: null, labels: settings.get(LABELS_KEY) === "true",
    ...(Number.isFinite(savedDuration) && savedDuration > 0 ? { duration: savedDuration } : {}), group: GROUP });
  labelsBox.checked = treeModel.get("labels");
  // A replay on the trace steps as fast as the tree moves from one tree to
  // the next.
  const traceModel = createModel({ series: {}, fallback: null, compact: true, playhead: null,
    step: treeModel.get("duration") ?? 600, labels: { x: "variations", y: "log-likelihood" },
    empty: "Hover over a niche to see how its best log-likelihood rose.", group: GROUP });
  // A drag on the tree changes the length at each move; the setting is
  // saved once the drag has been still for SAVE_DELAY_MS.
  const SAVE_DELAY_MS = 500;
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let durationSave;
  treeModel.on("change:duration", () => {
    traceModel.set("step", treeModel.get("duration"));
    clearTimeout(durationSave);
    durationSave = setTimeout(() => settings.set(DURATION_KEY, String(treeModel.get("duration"))), SAVE_DELAY_MS);
  });
  /** The niche of the last playhead, whose tree returns to the latest when the playhead goes. */
  let playKey = /** @type {string|null} */ (null);
  await mount(simplex, chartBox, chartModel);
  fitChart();
  /**
   * Show a chart view, and save it when the reader chose it.
   * @param {string} mode @param {boolean} [chosenByReader]
   */
  const setView = (mode, chosenByReader = false) => {
    const chosen = mode === "contour" ? "contour" : "cells";
    chartModel.set("mode", chosen);
    for (const b of viewButtons) b.setAttribute("aria-pressed", String(b.dataset.mode === chosen));
    if (chosenByReader) settings.set(VIEW_KEY, chosen);
  };
  setView(settings.get(VIEW_KEY) ?? "cells");
  for (const b of viewButtons) {
    b.addEventListener("click", (e) => { e.stopPropagation(); setView(b.dataset.mode ?? "cells", true); });
  }
  await mount(trace, traceBox, traceModel);
  // The trace's deck, which the layout puts where it covers none of the
  // plot: in the trace's heading, or in the sheet's line.
  const deck = traceBox.querySelector(".trace-deck");
  await mount(tree, treeBox, treeModel);
  labelsBox.addEventListener("change", () => {
    treeModel.set("labels", labelsBox.checked);
    settings.set(LABELS_KEY, String(labelsBox.checked));
  });

  // The settings tool: whether settings are saved, each setting with its
  // value, a control to change it and a button to clear it, and a button
  // that clears all saved data, which returns the page to its first state:
  // the next visit asks again.  It is made once and updated, so that a
  // change does not replace a control in use.
  const saveNow = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "md-button" },
    ["Save in this browser"]));
  saveNow.addEventListener("click", () => settings.grant());
  const savedState = el("span");
  const viewChoice = /** @type {HTMLSelectElement} */ (el("select", { "aria-label": "Chart view" }, [
    el("option", { value: "cells" }, ["Cells"]), el("option", { value: "contour" }, ["Contours"])]));
  viewChoice.addEventListener("change", () => setView(viewChoice.value, true));
  const labelsChoice = /** @type {HTMLInputElement} */ (el("input", { type: "checkbox" }));
  labelsChoice.addEventListener("change", () => {
    labelsBox.checked = labelsChoice.checked;
    labelsBox.dispatchEvent(new Event("change"));
  });
  const durationChoice = /** @type {HTMLInputElement} */ (el("input", { type: "range", min: "100", max: "6000",
    step: "50", "aria-label": "Tree transition length" }));
  const durationText = el("span");
  durationChoice.addEventListener("input", () => treeModel.set("duration", Number(durationChoice.value)));
  const toolsText = el("span");
  const runText = el("span");
  const probeList = el("ul", { class: "settings-list" });
  /** @type {Map<string, HTMLButtonElement>} */
  const clears = new Map();
  /** A row of the settings: its name, its control, and its Clear button. @param {string} key @param {Node} control */
  const row = (key, control) => {
    const clear = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "settings-clear",
      "aria-label": `Clear ${ITEMS[/** @type {keyof typeof ITEMS} */ (key)].toLowerCase()}` }, ["Clear"]));
    clear.addEventListener("click", () => settings.clear(key));
    clears.set(key, clear);
    return [el("dt", {}, [ITEMS[/** @type {keyof typeof ITEMS} */ (key)]]), el("dd", {}, [control, clear])];
  };
  const clearAll = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "md-button" },
    ["Clear all saved data"]));
  clearAll.addEventListener("click", () => settings.clearAll());
  settingsBox.append(
    el("p", { class: "settings-status" }, [savedState, " ", saveNow]),
    el("dl", {}, [
      ...row(VIEW_KEY, viewChoice),
      ...row(LABELS_KEY, el("label", { class: "settings-check" }, [labelsChoice, " Show leaf names"])),
      ...row(DURATION_KEY, el("span", {}, [durationChoice, " ", durationText])),
      ...row("hifuku.openTools", toolsText),
      ...row(RUN_KEY, runText),
      ...row("hifuku.walkerProbe", probeList)]),
    el("p", {}, [clearAll]),
    el("p", {}, ["Clearing returns the page to its first state: it asks again before it saves anything."]));
  // The settings tool is drawn at start and at each change of a setting; a
  // failure to draw it is reported in the console and stops nothing else.
  const drawSettings = () => {
    const consent = settings.consent();
    savedState.textContent = consent === "granted" ? "Settings are saved in this browser."
      : "Settings last for this visit; nothing is saved in this browser.";
    saveNow.hidden = consent === "granted";
    viewChoice.value = chartModel.get("mode") === "contour" ? "contour" : "cells";
    labelsChoice.checked = labelsBox.checked;
    const length = Number(treeModel.get("duration") ?? 600);
    if (document.activeElement !== durationChoice) durationChoice.value = String(length);
    durationText.textContent = `${(length / 1000).toFixed(2)} s`;
    toolsText.textContent = [...tools.openIds()].map((id) => id[0].toUpperCase() + id.slice(1)).join(", ") || "none";
    // Cleared run settings return the fields to the framework's values.
    if (settings.get(RUN_KEY) === null && Object.keys(runForm).length) {
      runForm = {};
      fillRunForm();
      budgetInput.value = tauInput.value = "";
    }
    const seedText = { default: "default seed", random: "random seed",
      own: `seed ${runForm.ownSeed || "(none)"}` }[runForm.seed ?? "default"] ?? "default seed";
    runText.textContent = settings.get(RUN_KEY) === null ? "the framework's"
      : [runForm.budgetMode === "full" ? "full budget"
        : runForm.budgetMode === "custom" || (!runForm.budgetMode && runForm.budget) ? `budget ${runForm.budget || "the framework's"}`
          : "quick budget",
      `tau ${runForm.tau || "the framework's"}`,
        `checkpoint ${runForm.cadence || "auto"}`, seedText].join(", ");
    const lines = describeMeasurements(settings.get("hifuku.walkerProbe"));
    probeList.replaceChildren(...(lines.length ? lines : ["None yet"]).map((line) => el("li", {}, [line])));
    const kept = new Map(settings.items().map(([key, , saved]) => [key, saved]));
    for (const [key, clear] of clears) {
      clear.disabled = !kept.has(key);
      clear.title = !kept.has(key) ? "Not set" : kept.get(key) ? "Saved in this browser" : "Set for this visit";
    }
    clearAll.disabled = consent !== "granted" && kept.size === 0;
  };
  showSettings = () => {
    try {
      drawSettings();
    } catch (error) {
      console.error("The settings tool could not be drawn:", error);
    }
  };
  treeModel.on("change:duration", showSettings);
  chartModel.on("change:mode", showSettings);
  showSettings();

  // A hover shows a niche's trace and tree; a click selects the niche, and
  // the trace and tree follow it until the selection is cleared.
  const link = channel(GROUP);
  /** The labels beside the trace and tree headings that name the selected niche. */
  const pins = [tools.pin("trace"), tools.pin("tree")];

  // The sheet of the sheet layout rests at the bottom showing its grip and
  // one line: the run's readout, or, while a niche is shown, the niche's
  // name and the trace's deck.  Raised, it shows the trace and the tree of
  // the niche together, so that the playhead and the tree it sets are in
  // view at once.  The diagnostics and the help are in the menu, and each
  // opens over the trace and the tree until its close button.  The chart
  // takes the height that the sheet leaves.
  /** @type {readonly ["rest", "open"]} */
  const HEIGHTS = ["rest", "open"];
  /** Light the tab of the showing tool, in a compact wide layout. */
  const markTabs = () => {
    const shown = !root.classList.contains("tools-hidden");
    for (const button of Array.from(rail.querySelectorAll(".rail-button"))) {
      const id = button.getAttribute("aria-controls")?.replace("panel-", "") ?? "";
      button.setAttribute("aria-pressed", String(shown && tools.active() === id));
    }
  };
  /** Make some tool the active one, if none is. */
  const someActive = () => {
    if (tools.active() === null) tools.setActive([...tools.openIds()][0] ?? "trace");
  };
  /** @param {"rest"|"open"} height */
  const setSheet = (height) => {
    root.dataset.sheet = height;
    grip.setAttribute("aria-label", height === "rest" ? "Show the trace and the tree" : "Hide the trace and the tree");
  };
  /** Show the tools' column, or hide it, in a compact wide layout. @param {boolean} show */
  const showColumn = (show) => {
    root.classList.toggle("tools-hidden", !show);
    if (show) someActive();
    markTabs();
  };
  /** Move the sheet one height up (+1) or down (-1). @param {number} step */
  const stepSheet = (step) => {
    const at = HEIGHTS.indexOf(/** @type {any} */ (root.dataset.sheet ?? "rest"));
    setSheet(HEIGHTS[Math.min(HEIGHTS.length - 1, Math.max(0, at + step))]);
  };
  /**
   * Show one tool alone, over the others, which keep their state and show
   * again when it closes: the settings in either layout, as the settings
   * are visited and not kept beside the data, and on a phone the
   * diagnostics, over the trace and the tree.  In the sheet layout it
   * raises the sheet.  null shows the other tools again.
   * @param {string|null} id
   */
  const setOverlay = (id) => {
    tools.showAlone(id);
    if (id !== null && sheetLayout()) setSheet("open");
    else if (id !== null && compact()) showColumn(true);
  };
  const settingsButton = rail.querySelector(".rail-button[aria-controls=panel-settings]");
  // The tool shown alone, set here or ended by its close button, marks the
  // page for the layouts' styles.
  onAlone = (id) => {
    if (id === null) delete root.dataset.overlay;
    else root.dataset.overlay = id;
    settingsButton?.setAttribute("aria-expanded", String(id === "settings"));
  };
  menuSurveys.addEventListener("click", () => { showMenu(false); setOverlay("surveys"); });
  menuDiagnostics.addEventListener("click", () => { showMenu(false); setOverlay("diagnostics"); });
  menuHelp.addEventListener("click", () => { showMenu(false); helpDialog.showModal(); });
  menuHelp.hidden = !helpNote;
  helpButton.hidden = !helpNote;
  menuSettings.addEventListener("click", () => { showMenu(false); setOverlay("settings"); });
  const statusbar = /** @type {HTMLElement} */ (root.querySelector(".statusbar"));
  const applyLayout = () => {
    root.dataset.layout = sheetLayout() ? "sheet" : "wide";
    root.dataset.compact = String(compact());
    showPickers(false);
    showMenu(false);
    // The trace's deck: in the sheet's line in the sheet layout, else in the
    // trace's heading.
    if (deck) {
      if (sheetLayout()) statusbar.insertBefore(deck, readout);
      else tools.pin("trace").after(deck);
    }
    // The sheet always shows the trace and the tree, whichever tools the
    // wide layout keeps open.
    tools.showAlways(sheetLayout() ? ["trace", "tree"] : []);
    if (sheetLayout()) {
      setSheet(root.dataset.sheet === "open" ? "open" : "rest");
    } else {
      // The surveys and the diagnostics show alone only on a phone.  The
      // settings show alone in either layout.
      if (root.dataset.overlay && root.dataset.overlay !== "settings") setOverlay(null);
      if (compact()) {
        showColumn(!root.classList.contains("tools-hidden"));
      } else {
        root.classList.remove("tools-hidden");
        tools.refresh();
      }
    }
    fitWindow();
  };
  // The settings button shows the settings alone in the column, and a second
  // press, like the settings' close button, shows the other tools again.  A
  // press of another tool's button while the settings show closes them
  // first.  In a compact wide layout, a press of a tab shows its tool, and a
  // press of the tab that is showing hides the column.  The sheet layout has
  // no tabs.
  onRail = (id) => {
    if (sheetLayout()) return true;
    if (id === "settings") {
      setOverlay(root.dataset.overlay === "settings" ? null : "settings");
      return true;
    }
    if (root.dataset.overlay === "settings") setOverlay(null);
    if (compact()) {
      if (!root.classList.contains("tools-hidden") && tools.active() === id) {
        showColumn(false);
      } else {
        tools.setActive(id);
        tools.open(id);
        showColumn(true);
      }
      return true;
    }
    return false;
  };
  // In a compact wide layout, the close button of the showing tool hides the
  // column.  (A tool shown alone, in either layout, ends with its close
  // button, which the tools module handles.)
  onTools = (open) => {
    if (sheetLayout()) return;
    const active = tools.active();
    if (!compact() || active === null || open.has(active)) return;
    tools.open(active);
    showColumn(false);
  };
  // A tap on the grip raises the resting sheet, and lowers a raised one.  A
  // drag on the grip or on the sheet's line moves it up or down.
  grip.addEventListener("click", () => setSheet(root.dataset.sheet === "rest" ? "open" : "rest"));
  let dragFrom = /** @type {number|null} */ (null);
  for (const handle of [grip, statusbar]) {
    handle?.addEventListener("touchstart", (e) => { dragFrom = /** @type {TouchEvent} */ (e).touches[0].clientY; },
      { passive: true });
    handle?.addEventListener("touchend", (e) => {
      if (dragFrom === null) return;
      const moved = /** @type {TouchEvent} */ (e).changedTouches[0].clientY - dragFrom;
      dragFrom = null;
      if (Math.abs(moved) > 40 && sheetLayout()) stepSheet(moved < 0 ? 1 : -1);
    });
  }
  wide.addEventListener("change", applyLayout);
  compactQuery.addEventListener("change", applyLayout);
  applyLayout();
  // The welcome, at each visit until the reader agrees to save settings.
  if (settings.consent() !== "granted") welcome.showModal();

  /** @type {string|null} */
  let selectedKey = null;
  const clearSelection = () => { if (selectedKey !== null) link.publish({ kind: "select", key: null }); };

  // The layers of trees that the reader drops on the chart (layers.js), in
  // the order they came, each placed on the chart of the framework shown.
  // On a quartet chart, the trees are placed with the placement of the gene
  // shown, as its walkers are.
  /** @type {LayerSource[]} */
  let layers = [];
  /** The reason each tree of a layer has no place, by the layer's id. @type {Map<string, Map<number, string>>} */
  const unplaced = new Map();
  /** Place every layer on the framework's chart, and give the layers to the chart. */
  const showLayers = () => {
    const prepared = framework
      ? { ...prepareFramework(framework),
          quartet: (framework.metric === "quartet" ? placementOfGene(framework, gene.value) : null) ?? undefined }
      : null;
    unplaced.clear();
    chartModel.set("layers", layers.map((layer) => {
      const { points, missing } = prepared ? placeLayer(layer, prepared)
        : { points: new Float64Array(2 * layer.trees.length).fill(NaN), missing: new Map() };
      unplaced.set(layer.id, missing);
      return { id: layer.id, label: layer.label, color: layer.color, mode: layer.mode, points };
    }));
  };
  // A layer's button in the chart cycles its mode; the layers keep it.
  chartModel.on("change:layers", () => {
    const modes = new Map(/** @type {any[]} */ (chartModel.get("layers")).map((l) => [l.id, l.mode]));
    for (const layer of layers) layer.mode = modes.get(layer.id) ?? layer.mode;
  });
  /**
   * The name of a pin: its layer and its rank in the layer's file.
   * @param {string} id @param {number} index
   */
  const pinName = (id, index) => {
    if (id === FRAME_PIN) {
      const name = framework?.chart.anchors[index];
      return name ? `Anchor ${name}, its neighbor-joining tree` : "An anchor of no chart";
    }
    const layer = layers.find((l) => l.id === id);
    return layer ? `${layer.label}, tree ${index + 1} of ${layer.trees.length}` : id;
  };
  /**
   * The tree widget's entry for a pin: the tree's Newick text, and a caption
   * of its name and, for a tree with no place on this chart, the reason.
   * @param {string} id @param {number} index
   * @returns {{newick: string, caption: string}}
   */
  const pinEntry = (id, index) => {
    if (id === FRAME_PIN) {
      const anchor = framework ? prepareFramework(framework).anchors[index] : undefined;
      return { newick: anchor ? writeNewick(anchor) : "", caption: pinName(id, index) };
    }
    const tree = layers.find((l) => l.id === id)?.trees[index];
    if (!tree) return { newick: "", caption: `${pinName(id, index)} is no longer loaded.` };
    const why = unplaced.get(id)?.get(index);
    return { newick: tree.tree ? tree.text : "",
      caption: why ? `${pinName(id, index)}: no place on this chart, as ${why}.` : pinName(id, index) };
  };
  // A click on a pin selects its tree, which the tree tool then shows.
  chartModel.on("change:pin", () => {
    const pin = chartModel.get("pin");
    if (pin) link.publish({ kind: "select", key: pinKey(pin.layer, pin.index) });
    else if (pinOfKey(selectedKey)) clearSelection();
  });
  /** The name of a selection: a niche, or a pin. @param {string} key */
  const selectionName = (key) => {
    const pin = pinOfKey(key);
    return pin ? pinName(pin.layer, pin.index) : `Niche (${key.replace(",", ", ")})`;
  };
  link.subscribe((event) => {
    if (event.kind !== "select") return;
    selectedKey = event.key;
    // A selection of anything but a pin clears the chart's pin.
    if (!pinOfKey(event.key) && chartModel.get("pin")) chartModel.set("pin", null);
    for (const pin of pins) pin.textContent = event.key === null ? "" : selectionName(event.key);
    // A selected niche raises the sheet, showing its trace and its tree.  In
    // a compact wide layout it keeps the tool that is showing; with none
    // chosen yet, it shows the niche's tree.
    if (event.key !== null && sheetLayout()) {
      setOverlay(null);
      setSheet("open");
    } else if (event.key !== null && compact()) {
      if (tools.active() === null) tools.setActive("tree");
      showColumn(true);
    }
  });
  // In the sheet layout, the sheet's line names the niche whose trace shows,
  // in place of the readout, beside the trace's deck.
  new MutationObserver(() => {
    const shown = traceBox.dataset.shown ?? "";
    nicheLabel.textContent = shown ? `Niche (${shown.replace(",", ", ")})` : "";
    if (shown) statusbar.dataset.niche = shown;
    else delete statusbar.dataset.niche;
  }).observe(traceBox, { attributes: true, attributeFilter: ["data-shown"] });
  // Escape clears the selection anywhere on the page but in a text field.
  document.addEventListener("keydown", (e) => {
    const target = /** @type {HTMLElement} */ (e.target);
    if (e.key === "Escape" && !["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) clearSelection();
  });
  // A click on the canvas area, outside the chart, also clears the selection.
  canvasArea.addEventListener("click", (e) => { if (e.target !== root.querySelector("canvas.simplex")) clearSelection(); });

  // Files dropped anywhere on the application, or opened with the button:
  // alignments make the framework, or add genes to the one loaded; Newick
  // files become layers of pins.
  root.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    root.classList.add("dropping");
  });
  root.addEventListener("dragleave", (e) => {
    if (!root.contains(/** @type {Node|null} */ (e.relatedTarget))) root.classList.remove("dropping");
  });
  root.addEventListener("drop", (e) => {
    root.classList.remove("dropping");
    const files = Array.from(e.dataTransfer?.files ?? []);
    if (!files.length) return;
    e.preventDefault();
    void openFiles(files);
  });
  fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files ?? []);
    fileInput.value = "";
    if (files.length) void openFiles(files);
  });

  /**
   * Read the files that a reader gave, and send them to the page as a load
   * of data files.  A file that cannot be read gives the error in the
   * readout.
   * @param {File[]} files
   */
  async function openFiles(files) {
    try {
      const read = await Promise.all(files.map(async (file) =>
        ({ name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) })));
      page.dispatch({ type: "OPEN_DATA", files: read, key: null });
    } catch (error) {
      readout.textContent = `The page could not do that: ${error instanceof Error ? error.message : String(error)}`;
    }
  }

  /**
   * Take the files a reader gave.  Alignments, in the files and in any
   * archive among them, make a data set with the genes already loaded, a
   * file of a gene's name taking the place of the old one.  The data set
   * that was shown stays in the store.
   * @param {{name: string, bytes: Uint8Array}[]} files
   */
  async function takeFiles(files) {
    const notes = [];
    /** @type {{name: string, bytes: Uint8Array}[]} */
    const rest = [];
    /** @type {{name: string, text: string}[]} */
    const newicks = [];
    for (const { name, bytes } of files) {
      const text = new TextDecoder().decode(bytes.subarray(0, 4096));
      if (looksLikeNewick(text)) newicks.push({ name, text: new TextDecoder().decode(bytes) });
      else rest.push({ name, bytes });
    }
    if (rest.length) {
      const { alignments, skipped } = await alignmentFiles(rest);
      for (const s of skipped) notes.push(`${s.name} was not loaded, as ${s.reason}.`);
      if (alignments.length) {
        // The genes loaded, then the new files, each gene once.
        const byLabel = new Map((dataset?.files ?? []).map((f) => [stemOf(f.name), f]));
        for (const f of alignments) byLabel.set(stemOf(f.name), f);
        await loadFiles([...byLabel.values()], null);
        notes.unshift(readout.textContent ?? "");
      }
    }
    for (const { name, text } of newicks) notes.push(addLayer(name, text));
    readout.textContent = notes.join(" ");
    announce.urgent(readout.textContent);
  }

  /**
   * Add a layer of the Newick trees in a text, placed on the chart shown.
   * It gives the readout's note of the layer: its count of trees, and the
   * first tree with no place on this chart and why.
   * @param {string} name  the layer's name
   * @param {string} text  one or more Newick trees
   * @returns {string}
   */
  function addLayer(name, text) {
    const layer = layerFromText(name, text, new Set(layers.map((l) => l.id)));
    layers = [...layers, layer];
    showLayers();
    const missing = unplaced.get(layer.id) ?? new Map();
    const n = layer.trees.length;
    const [first] = missing;
    return `${layer.label}: ${n === 1 ? "1 tree" : `${n.toLocaleString()} trees`}` + (first
      ? `, of which ${missing.size.toLocaleString()} ${missing.size === 1 ? "has" : "have"} no place on this ` +
        `chart (tree ${first[0] + 1}, as ${first[1]}${missing.size > 1 ? ", and others" : ""}).` : ".");
  }

  /**
   * Open alignment files as a data set: an example's, named by its key, or
   * the reader's (null).  The data set shown, opened again, does not
   * change.  When the store holds another data set already, the
   * page goes to it with no chart search, under the selected metric if its
   * charts are built and else under a metric whose charts are.  Otherwise
   * the data set goes in the store, and the page goes to it under the
   * selected metric.
   * @param {{name: string, bytes: Uint8Array}[]} files @param {string|null} key
   */
  async function loadFiles(files, key) {
    readout.textContent = "Loading...";
    const id = await datasetId(files);
    const metric = /** @type {Metric} */ (metricSelect.value);
    const held = store.dataset(id);
    // The data set shown, opened again, stays as it is, and a run goes on.
    if (held && id === dataset?.id) {
      readout.textContent = `${held.name}: the page holds these alignments already, and they are open.`;
      return;
    }
    const builtFor = /** @type {Metric[]} */ (Object.keys(METRIC_LABELS)).filter((m) => store.hasFramework(id, m));
    if (held && builtFor.length) {
      const last = lastShown.get(id);
      await openedAt({ dataset: id, metric: builtFor.includes(metric) ? metric : builtFor[0],
                       gene: last?.gene ?? "", chart: last?.chart ?? "" });
      if (shown?.dataset === id) {
        readout.textContent = `${held.name}: the page holds these alignments already, and shows them with no ` +
          `new chart search. ${readout.textContent}`;
      }
      return;
    }
    store.addDataset({ id, key: key ?? "",
                       name: key ? EXAMPLES[/** @type {keyof typeof EXAMPLES} */ (key)] : READER_NAME, files });
    void showMemory();
    await openedAt({ dataset: id, metric, gene: "", chart: "" });
  }

  /**
   * Tell the page that the load of data files goes to an address, and wait
   * until the go that the page starts for it ends.
   * @param {Address} address
   */
  async function openedAt(address) {
    page.dispatch({ type: "DATA_OPENED", address });
    await going;
  }

  /**
   * Build a framework in a Web Worker (build-worker.js, bundled by make
   * bundle), so that the page goes on drawing and answering while the trees
   * and the charts are made.  Where a worker cannot start or its script
   * cannot load, a branch-score framework is built on this thread, and a
   * quartet framework is refused, as its chart search would stop the page
   * for many seconds.
   * @param {{name: string, bytes: Uint8Array}[]} files @param {any} defaults
   * @param {(text: string) => void} progress
   * @param {Metric} metric
   * @returns {Promise<any>}
   */
  function buildAside(files, defaults, progress, metric) {
    const here = () => (metric === "quartet" ? Promise.reject(new Error(QUARTET_NEEDS_WORKER))
      : buildFramework(files, defaults, { progress, metric }));
    /** @type {Worker} */
    let worker;
    try {
      worker = new Worker(new URL("./bundles/build-worker.js", import.meta.url), { type: "module" });
    } catch {
      return here();
    }
    return new Promise((resolve, reject) => {
      worker.onmessage = ({ data }) => {
        if (data.progress !== undefined) {
          progress(data.progress);
          return;
        }
        worker.terminate();
        if (data.error !== undefined) reject(new Error(data.error));
        else resolve(data.framework);
      };
      // The worker's script did not load or run: build here instead, or
      // refuse a quartet build.
      worker.onerror = (event) => {
        event.preventDefault();
        worker.terminate();
        console.warn(metric === "quartet" ? "The framework build's worker failed; the quartet chart search needs it:"
          : "The framework build's worker failed; building on the page's thread:", event.message);
        here().then(resolve, reject);
      };
      worker.postMessage({ files, defaults, metric });
    });
  }

  /** The number of charts the Chart list shows before "More…". */
  const CHART_LIST = 20;
  /**
   * Fill the Gene list and the Chart list from a base framework, and select
   * the gene and the chart of an address.  Each gene that the framework
   * could not use shows greyed, with why.
   * @param {any} base @param {Address} address
   */
  function fillSelectors(base, address) {
    gene.replaceChildren(
      ...base.pool.labels.map((/** @type {string} */ g) => el("option", { value: g }, [g])),
      ...base.pool.failed.map((/** @type {any} */ f) =>
        el("option", { value: "", disabled: "", title: f.reason }, [`${f.label} (not usable: ${f.reason})`])));
    gene.value = address.gene;
    metricSelect.value = address.metric;
    fillCharts(base, false, address.chart);
  }
  /**
   * The Chart list for the gene: the best CHART_LIST charts, then "More…",
   * or every chart.  The chosen chart is selected, and the list holds every
   * chart when the chosen chart is not among the best; with no chosen chart,
   * the first, the recommended chart, is selected.
   * @param {any} base @param {boolean} all @param {string|null} chosen  anchors joined with "+"
   */
  function fillCharts(base, all, chosen) {
    const choices = chartChoices(base, gene.value);
    const at = choices.findIndex((c) => c.anchors.join("+") === chosen);
    const listed = all || at >= CHART_LIST ? choices : choices.slice(0, CHART_LIST);
    chartSelect.replaceChildren(...listed.map((c) => el("option", { value: c.anchors.join("+") },
      [c.recommended ? `${c.label} (recommended)` : c.label])));
    if (listed.length < choices.length) {
      chartSelect.append(el("option", { value: MORE_CHARTS }, [`More… (${choices.length - listed.length} more)`]));
    }
    chartSelect.value = at >= 0 ? /** @type {string} */ (chosen) : listed[0].anchors.join("+");
  }
  /**
   * The address that the selectors and the data set shown name, or null
   * while no data set is shown.  While the Chart list shows "More…", the
   * chart is the one shown.
   * @returns {Address|null}
   */
  function currentAddress() {
    if (!dataset) return null;
    return { dataset: dataset.id, metric: /** @type {Metric} */ (metricSelect.value), gene: gene.value,
             chart: chartSelect.value === MORE_CHARTS ? shown?.chart ?? "" : chartSelect.value };
  }

  /** @type {any} */
  let framework = null;
  /** The settings of the leg that runs, which the run settings edit (driver.js, RunSettings). */
  const runSettings = { budget: 0, tau: 0, halt: true };
  /** The raise of the budget at the next Continue after the budget (continueSettings). */
  let raise = 0;
  /** The finished survey that Continue carries on, or null. @type {import("./driver.js").SurveyResult|null} */
  let lastResult = null;
  /** The seed of the survey that runs, or of the last one. @type {number|null} */
  let seedUsed = null;
  /** The seed mode chosen in the run settings. */
  const seedMode = () => /** @type {HTMLInputElement|null} */ (runPanel.querySelector("input[name=hifuku-seed]:checked"))
    ?.value ?? "default";
  /** A whole number from a field, or null when it holds none. @param {HTMLInputElement} f */
  const wholeOf = (f) => (/^\d+$/.test(f.value.trim()) ? Number(f.value.trim()) : null);
  /** The budget's choice in the run settings. @returns {"quick"|"full"|"custom"} */
  function budgetModeOf() {
    const value = /** @type {HTMLInputElement|null} */ (runPanel.querySelector("input[name=hifuku-budget]:checked"))?.value;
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
    /** @type {HTMLInputElement} */ (runPanel.querySelector(`input[name=hifuku-budget][value=${mode}]`)).checked = true;
  }
  /**
   * The run parameters for a new survey: the framework's, with the budget,
   * tau, checkpoint size and seed of the run settings.  A field that holds
   * no valid value keeps the framework's.
   */
  function requestedNow() {
    const r = { ...framework.requested };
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
  function showRunSettings() {
    const r = framework?.requested;
    const running = lastResult !== null || state === "paused" || state === "running" || state === "stopping" ||
      state === "saving";
    // A run shows its own settings; with none, the reader's entries, or
    // else the framework's.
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
    seedUsedText.textContent = seedUsed === null ? "" : `This survey's seed is ${seedUsed}.`;
  }
  // A budget or tau chosen while a survey can go on is the next leg's.  A
  // budget typed in the field is the reader's own; a choice of quick or full
  // writes its budget in the field.  The panel's listener above keeps the
  // form, and it runs after these, as it is on the panel.
  budgetInput.addEventListener("input", () => {
    /** @type {HTMLInputElement} */ (runPanel.querySelector("input[name=hifuku-budget][value=custom]")).checked = true;
  });
  budgetInput.addEventListener("change", () => {
    const budget = wholeOf(budgetInput);
    if (budget === null || budget <= 0) return;
    selectBudget(budget);
    runSettings.budget = budget;
  });
  for (const choice of Array.from(runPanel.querySelectorAll("input[name=hifuku-budget]"))) {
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
  const showRunPanel = (show) => {
    root.classList.toggle("run-open", show);
    runToggle.setAttribute("aria-expanded", String(show));
    if (show) showRunSettings();
  };
  runToggle.addEventListener("click", (e) => {
    e.stopPropagation();
    downloads.close();
    showRunPanel(!root.classList.contains("run-open"));
  });
  runPanel.addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => showRunPanel(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") showRunPanel(false); });
  /** The data sets of the session, their charts for each metric, and the surveys made on them. */
  const store = new SurveyStore();
  /** The data set shown, or null. @type {import("./store.js").Dataset|null} */
  let dataset = null;
  /** The address shown, or null. @type {Address|null} */
  let shown = null;
  /** The last address shown on each data set, by its id. @type {Map<string, Address>} */
  const lastShown = new Map();
  /** The base framework of the data set and metric shown, with every chart it offers. @type {any} */
  let built = null;
  /** defaults.json, read when the reader first gives alignments. @type {Promise<any>|null} */
  let defaults = null;
  const defaultsFile = () => (defaults ??= loadFramework(data("defaults.json")));
  /** @type {Kernels|null} */
  let kernels = null;
  /** @type {Backend|null} */
  let backend = null;
  /** What the page keeps of the survey shown.  A new address gets a new one. */
  let session = new Session();
  /** The task of framework.json (makeTask) that the survey shown was made from, or null. @type {any} */
  let exportedTask = null;
  /**
   * The kept survey shown, when its backend is released: its result and its
   * saved device state, from which Resume or Continue opens it again.
   * @type {{result: import("./driver.js").SurveyResult, saved: import("./backend.js").SavedState}|null}
   */
  let kept = null;
  /** The entry of the store whose survey shows, until a leg starts on it or another survey shows. @type {import("./store.js").SurveyEntry|null} */
  let shownEntry = null;
  /** The line of the minimum spanning tree in the diagnostics, as the chart view keeps it. @type {import("./store.js").MstLine} */
  let mstShown = { note: "none" };
  /**
   * The walker fit of the survey shown, as diagnostics.setFit takes it, or null.
   * @type {{fit: any, grid: {n_side: number}, cell: number}|null}
   */
  let fitShown = null;
  /**
   * The result that the leg on the page kept at its pause or its end, or
   * null while it runs or when it failed.
   * @type {import("./driver.js").SurveyResult|null}
   */
  let legResult = null;

  /** The sizes of the surveys, kept between draws of the Surveys tool. */
  const surveySizes = new SurveySizes();
  /** Whether the store or the run changed while the Surveys tool was hidden. */
  let surveysStale = true;

  /**
   * Draw the Surveys tool from the store, with the survey shown as the
   * active row.  While a leg runs on the survey shown, the store keeps it
   * as running (startOnKept), and its row gives the page's state with the
   * result of the leg.  A hidden tool is not drawn: it is drawn when it
   * shows again (the observer of its panel below).
   */
  function showSurveys() {
    if (surveysPanel.getClientRects().length === 0) {
      surveysStale = true;
      return;
    }
    surveysStale = false;
    // A row cannot go to its survey while the page state takes no
    // selection.
    surveysTool.render(surveysView(store, shown, { state, result: legResult }, surveySizes,
      busy || !controlsOf(page.state).selectors));
  }
  // A panel that shows changes size from none, in any layout, so the tool
  // is drawn when it opens.
  new ResizeObserver(() => { if (surveysStale) showSurveys(); }).observe(surveysPanel);

  /**
   * Fill the memory section of the Diagnostics tool: the page's files, the
   * input and the output of the store (from the sizes kept for the Surveys
   * tool), the device memory of the survey that has a backend, and the
   * browser's own figure.  It runs when a data set loads, at each change of
   * address, when a survey opens on the device, at a pause and at the end
   * of a run, and when the tool opens.  It does not run at a checkpoint.
   */
  async function showMemory() {
    memoryCalls += 1;
    const call = memoryCalls;
    // The browser's figure can take seconds.  The other figures are read
    // after it, and only the latest call writes, so an earlier call never
    // overwrites the figures of a later one.
    const heap = await browserHeap();
    if (call !== memoryCalls) return;
    const entry = shown ? store.get(shown) : null;
    const { input, output } = surveySizes.split(store, entry?.state === "running" ? entry : null);
    diagnostics.setMemory({
      page: pageBytes(/** @type {PerformanceResourceTiming[]} */ (performance.getEntriesByType("resource"))),
      input, output, device: backend?.deviceBytes() ?? null, heap });
  }
  /** The count of calls of showMemory, so that only the latest writes. */
  let memoryCalls = 0;
  new ResizeObserver(() => {
    if (diagnosticsPanel.getClientRects().length > 0) void showMemory();
  }).observe(diagnosticsPanel);

  /**
   * The parts of the names of an address's downloads: the key of its data
   * set (datasetKeyOf), its metric, its gene and its chart.
   * @param {Address} address
   */
  function nameParts(address) {
    const d = /** @type {import("./store.js").Dataset} */ (store.dataset(address.dataset));
    return { dataset: datasetKeyOf(d), metric: address.metric, gene: address.gene, chart: address.chart };
  }

  /**
   * Save text as a file.
   * @param {string} text @param {string} type  the media type @param {string} name  the file name
   */
  function saveFile(text, type, name) {
    const href = URL.createObjectURL(new Blob([text], { type }));
    el("a", { href, download: name }).click();
    // Safari reads the file after the click returns, so the link outlives it.
    setTimeout(() => URL.revokeObjectURL(href), 60000);
  }

  /**
   * Save the download of a survey at its address: its JSON, or the trees of
   * its elites as a Newick file with one tree on each line.  The name of a
   * paused survey ends with -paused.  The survey shown is paused when the
   * page is paused.  A kept survey is paused when the store keeps it so.
   * A survey with no download, or with no tree for the Newick file, saves
   * nothing.
   * @param {Address} address  the address of the survey
   * @param {"json"|"newick"} kind
   */
  function downloadKept(address, kind) {
    const entry = store.get(address);
    const output = /** @type {{elites: {newick: string|null}[]}|null|undefined} */ (entry?.session.output);
    if (!entry || !output) return;
    const here = shown !== null && addressKey(address) === addressKey(shown);
    if (kind === "newick" && isRefused(store, entry)) return;
    const paused = here ? state === "paused" || state === "saving" : entry.state === "paused";
    if (kind === "json") {
      saveFile(JSON.stringify(output), "application/json", downloadName(nameParts(address), "json", paused));
      return;
    }
    const text = elitesNewick(output.elites);
    if (text) saveFile(text, "text/plain", downloadName(nameParts(address), "nwk", paused));
  }

  /**
   * Add the trees of the elites of the survey kept at an address as a layer
   * on the chart shown.  The readout gives the layer's note, which names a
   * tree with no place on this chart and why.
   * @param {Address} address
   */
  function layerOfKept(address) {
    const entry = store.get(address);
    const output = /** @type {{elites: {newick: string|null}[]}|null|undefined} */ (entry?.session.output);
    if (!entry || !output || isRefused(store, entry)) return;
    readout.textContent = addLayer(`${addressLabel(address)} elites`, elitesNewick(output.elites));
    announce.urgent(readout.textContent);
  }

  /** @type {AbortController|null} */
  let control = null;
  let pause = createPause();
  /**
   * A survey as its run left it: its task and its result, and, when the run
   * was left at a checkpoint boundary, its saved device state (null when the
   * survey cannot go on).
   * @typedef {{task: any, result: import("./driver.js").SurveyResult,
   *   saved?: import("./backend.js").SavedState|null}} RunOutcome
   */
  /**
   * A survey that the reader left for another gene or chart, with its saved
   * device state (null when the survey cannot go on).
   * @typedef {{task: any, result: import("./driver.js").SurveyResult,
   *   saved: import("./backend.js").SavedState|null}} LeftSurvey
   */
  /**
   * The run that is going or paused, until it is discarded or left.  It
   * gives the outcome of the run, or nothing when the run failed or was
   * discarded.
   * @type {Promise<RunOutcome|undefined>|null}
   */
  let current = null;
  let deviceLost = false;
  /** Advanced by each new gene or run, so a late result can tell it is stale. */
  let generation = 0;
  /** Restart the throughput clock of the run that goes on after a pause. */
  let restartClock = () => {};

  // The minimum spanning tree of the elites by their tree distances, found
  // in a worker (mst-worker.js) at each checkpoint and at a pause or the end,
  // and drawn on the chart as its links.  A request made while the worker is
  // busy waits, and a newer one replaces it, so the tree shown is at most
  // one request behind the run.
  //
  // On a quartet chart, the tree is of the elites' quartet distances on the
  // cloud sample.  A second worker reads the elites' quartet columns (mst.js,
  // quartetTreeInputs), the GPU finds the distance of every pair from them
  // (gpu/pairs.js), and the first worker finds the tree.  The GPU runs the
  // survey, so the page finds this tree at a pause and at the end of a run,
  // not at each checkpoint.  The diagnostics show the pairs done, with a
  // Stop button that leaves the survey paused.  The Stop, or a control that
  // goes on with the run or begins another (Resume, Continue, Restart, a new
  // gene, chart or data), stops the columns at once and the pair distances
  // at their next submit, and no tree is drawn from them.  Resume and
  // Continue also clear the tree of the pause, and a tree of those elites
  // that the worker gives later does not draw (treeEpoch).
  /** @type {Worker|null} */
  let mstWorker = null;
  let mstBusy = false;
  /** The request that waits for the worker. @type {any} */
  let mstWaiting = null;
  /** The generation and the variation count of each request, by its id. */
  const mstAsked = new Map();
  let mstId = 0;
  /** Stops the quartet pair distances that the GPU finds, if any. @type {AbortController|null} */
  let pairsControl = null;
  /**
   * Advanced when a quartet survey goes on (Resume, Continue), so that a
   * tree of the elites before it does not draw.
   */
  let treeEpoch = 0;
  /** The place (l1, l2) of each filled niche's elite at the last checkpoint. @type {Map<string, number[]>} */
  let lastPlaces = new Map();

  /**
   * Show the extension factor of the minimum spanning tree in the
   * diagnostics, and keep the line for the chart view (viewNow).
   * @param {number} factor @param {number} elites @param {number} iters @param {number} [leftOut]
   */
  function setMst(factor, elites, iters, leftOut = 0) {
    mstShown = { factor, elites, iters, leftOut };
    diagnostics.setMst(factor, elites, iters, leftOut);
  }

  /**
   * Show a note in place of the extension factor, and keep the line for the
   * chart view (viewNow).
   * @param {string} note
   */
  function setMstNote(note) {
    mstShown = { note };
    diagnostics.setMstNote(note);
  }

  /** @param {any} request */
  function postMst(request) {
    if (mstBusy) {
      if (mstWaiting) mstAsked.delete(mstWaiting.id);
      mstWaiting = request;
      return;
    }
    mstBusy = true;
    mstWorker ??= startMstWorker();
    mstWorker.postMessage(request, request.d2 ? [request.d2.buffer, request.xy.buffer] : []);
  }

  function startMstWorker() {
    const worker = new Worker(new URL("./bundles/mst-worker.js", import.meta.url), { type: "module" });
    worker.onmessage = (event) => {
      mstBusy = false;
      const { id, links, extension, elites, error } = event.data;
      const asked = mstAsked.get(id);
      mstAsked.delete(id);
      if (asked && asked.generation === generation && asked.epoch === treeEpoch) {
        if (error) {
          console.warn(`minimum spanning tree: ${error}`);
          chartModel.set("links", new Int32Array(0));
          setMstNote(`none: ${error}`);
        } else {
          chartModel.set("links", links);
          setMst(extension, elites, asked.iters, asked.leftOut);
          console.log(`minimum spanning tree: ${elites} elites at ${asked.iters} variations, extension ${extension}`);
        }
        page.dispatch({ type: "TREE", leg: page.state.leg });
      }
      if (mstWaiting) {
        const next = mstWaiting;
        mstWaiting = null;
        postMst(next);
      }
    };
    worker.onerror = (event) => {
      console.warn(`minimum spanning tree worker: ${event.message}`);
      mstBusy = false;
      mstWorker = null;
      worker.terminate();
      chartModel.set("links", new Int32Array(0));
      setMstNote(`none: the worker of the minimum spanning tree failed (${event.message})`);
    };
    return worker;
  }

  /**
   * Ask for the minimum spanning tree of the elites at their last places.
   * @param {number} iters  the variation count of the elites
   * @param {(key: string) => string|undefined} treeOf  the tree of a niche's elite
   * @param {boolean} [running]  whether the run goes on (a checkpoint)
   */
  function requestMst(iters, treeOf, running = false) {
    const elites = [...lastPlaces].map(([key, place]) => ({ key, place, newick: treeOf(key) }))
      .filter((e) => e.newick);
    if (elites.length < 2 || !framework) return;
    if (framework.metric === "quartet") {
      if (!running) requestQuartetMst(iters, /** @type {any} */ (elites));
      return;
    }
    const id = ++mstId;
    mstAsked.set(id, { generation, iters, epoch: treeEpoch });
    postMst({ id, elites, w: framework.metric_w, vertices: chartModel.get("geometry").vertices });
  }

  /**
   * Find the quartet distances of the elites' pairs on the GPU, then ask the
   * worker for their minimum spanning tree.  The elites are placed on the
   * plane of the anchor distances on the gene's placement taxa.  Elites that
   * share too few taxa for the quartet distance get the reason in place of
   * the tree.
   * @param {number} iters
   * @param {import("./mst.js").Elite[]} elites
   */
  async function requestQuartetMst(iters, elites) {
    stopPairs();
    const asked = generation;
    const control = new AbortController();
    pairsControl = control;
    // While the columns and the pair distances run, the tree's line offers
    // a Stop, which leaves the survey paused.
    diagnostics.offerMstStop(stopPairs);
    try {
      const placement = /** @type {import("./inputs.js").GenePlacement} */ (placementOfGene(framework, gene.value));
      setMstNote(`reading the quartet columns of ${elites.length.toLocaleString("en-US")} elites`);
      const read = performance.now();
      const inputs = await columnsAside({ elites, quartet: framework.quartet,
        globalIndex: prepareFramework(framework).globalIndex, vertices: placement.vertices }, control.signal);
      if (asked !== generation || control.signal.aborted) return;
      const n = inputs.elites.length;
      setMstNote(pairProgressText(0, (n * (n - 1)) / 2));
      const started = performance.now();
      console.log(`quartet columns: ${n} elites in ${((started - read) / 1000).toFixed(2)} s`);
      const d2 = await pairSquaredDistances(opened.device, /** @type {Kernels} */ (kernels), inputs.columns,
        framework.quartet, { signal: control.signal, progress: (done, total) => {
          if (asked === generation && !control.signal.aborted) setMstNote(pairProgressText(done, total));
        } });
      // A stop that comes after the last submit leaves a full result, which
      // is no longer the result of the elites shown.
      if (asked !== generation || control.signal.aborted) return;
      console.log(`quartet pair distances: ${d2.length} pairs of ${n} elites on ` +
                  `${inputs.columns.top.length / Math.max(n, 1)} quartets in ` +
                  `${((performance.now() - started) / 1000).toFixed(2)} s`);
      const id = ++mstId;
      mstAsked.set(id, { generation, iters, epoch: treeEpoch, leftOut: inputs.leftOut });
      postMst({ id, elites: inputs.elites.map((e) => ({ key: e.key })), d2, xy: inputs.xy });
    } catch (error) {
      // A stop has said so (stopPairs), and a new gene or run has cleared the tree.
      if (asked !== generation || control.signal.aborted) return;
      const message = error instanceof Error ? error.message : String(error);
      console.warn(`minimum spanning tree: ${message}`);
      chartModel.set("links", new Int32Array(0));
      setMstNote(`none: ${message}`);
      if (error instanceof DeviceLost) {
        readout.textContent = `${message}. The survey is kept, and Download JSON saves it. ` +
          "Reload the page to start again.";
        announce.urgent(readout.textContent);
      }
    } finally {
      // A newer request offers its own Stop.
      if (pairsControl === control || pairsControl === null) diagnostics.offerMstStop(null);
      if (pairsControl === control) pairsControl = null;
    }
  }

  /**
   * The inputs of the quartet pair distances (mst.js, quartetTreeInputs),
   * read in a worker of their own (mst-worker.js).  A stop ends the worker,
   * and the call rejects with an AbortError.
   * @param {any} request  the elites, the quartet fields, the global index and the vertices
   * @param {AbortSignal} signal
   * @returns {Promise<ReturnType<typeof import("./mst.js").quartetTreeInputs>>}
   */
  function columnsAside(request, signal) {
    return new Promise((resolve, reject) => {
      const worker = new Worker(new URL("./bundles/mst-worker.js", import.meta.url), { type: "module" });
      const stop = () => {
        worker.terminate();
        reject(new DOMException("the quartet columns of the elites stopped", "AbortError"));
      };
      signal.addEventListener("abort", stop, { once: true });
      worker.onmessage = ({ data }) => {
        signal.removeEventListener("abort", stop);
        worker.terminate();
        if (data.error !== undefined) reject(new Error(data.error));
        else resolve(data.inputs);
      };
      worker.onerror = (event) => {
        signal.removeEventListener("abort", stop);
        worker.terminate();
        reject(new Error(`the worker of the quartet columns failed: ${event.message}`));
      };
      worker.postMessage({ id: 0, ...request });
    });
  }

  /**
   * Stop the quartet columns at once and the pair distances that the GPU
   * finds at their next submit.
   */
  function stopPairs() {
    if (!pairsControl) return;
    pairsControl.abort();
    pairsControl = null;
    diagnostics.offerMstStop(null);
    setMstNote(MST_STOPPED);
  }

  /**
   * A quartet survey goes on (Resume, Continue): stop the tree of its last
   * pause, clear it, and keep a tree of those elites from drawing later.
   * The next pause finds the tree again.
   */
  function goOnWithTree() {
    stopPairs();
    if (framework?.metric !== "quartet") return;
    treeEpoch += 1;
    chartModel.set("links", new Int32Array(0));
    setMstNote(MST_NEXT_PAUSE);
  }

  /** Forget the tree of the last run. */
  function clearMst() {
    stopPairs();
    lastPlaces = new Map();
    chartModel.set("links", new Int32Array(0));
    setMst(NaN, 0, 0);
  }
  /** @type {import("./controls.js").RunState} */
  let state = "ready";
  /** True while an action is under way: a discard, a load, or a start. */
  let busy = false;
  /** When the primary button was last pressed, so that a double click is one press. */
  let pressedAt = -Infinity;
  /** A press of the primary button this soon after the last one is ignored. */
  const SETTLE_MS = 500;

  /**
   * Draw the controls of the page state, and the Surveys tool.  While an
   * action is under way, no control is enabled.
   */
  function apply() {
    showSurveys();
    const c = controlsOf(page.state);
    go.textContent = c.primary.label;
    go.disabled = !c.primary.enabled || busy;
    go.classList.toggle("running", c.primary.animated);
    progress.classList.toggle("running", c.primary.animated);
    restart.hidden = !c.restart;
    restart.disabled = !c.restartEnabled || busy;
    save.disabled = !c.download || !session.output || busy;
    // The downloads menu opens while a survey in the store has a download.
    downloads.toggle.disabled = busy || !store.entries().some((e) => e.session.output);
    if (downloads.toggle.disabled) downloads.close();
    gene.disabled = chartSelect.disabled = !c.selectors || busy || !framework;
    // The metric can be chosen before data is loaded, for the data set that opens next.
    metricSelect.disabled = !c.selectors || busy;
    // Nothing runs until there is data.
    if (!framework) go.disabled = true;
    // The run settings show at any time, and change while no run is going.
    runToggle.disabled = !framework;
    // The run settings change only while no leg runs, opens or saves, and
    // the page loads no data and goes to no address.
    const run = runState(page.state);
    const live = run === "opening" || run === "running" || run === "stopping" || run === "saving" ||
      page.state.data === "building" || page.state.target !== null;
    for (const f of Array.from(runPanel.querySelectorAll("input"))) f.disabled = live;
    showRunSettings();
  }
  /** @param {import("./controls.js").RunEvent} event */
  function move(event) {
    state = nextState(state, event);
    apply();
  }

  /**
   * Do one action of the user, with every control disabled until it ends.
   * An action that comes while an action is under way is ignored, and an
   * error goes to the readout.  The action ends after each action that
   * started in it (perform).
   * @param {() => Promise<void>|void} action
   */
  async function act(action) {
    if (busy) return;
    busy = true;
    apply();
    try {
      await action();
      // The actions that the action started through the page end in it.
      while (within.length > 0) await within.shift();
    } catch (error) {
      readout.textContent = `The page could not do that: ${error instanceof Error ? error.message : String(error)}`;
    } finally {
      within.length = 0;
      busy = false;
      apply();
    }
  }
  /** The actions that started while another action was under way, which that action waits for. @type {Promise<void>[]} */
  const within = [];
  /**
   * Do the action of an effect.  While another action is under way, the
   * action runs in it, and that action waits until it ends.  Otherwise it
   * is a new action (act).
   * @param {() => Promise<void>|void} action
   * @returns {Promise<void>}
   */
  function perform(action) {
    if (!busy) return act(action);
    const done = (async () => action())();
    // act gives the error in the readout.
    done.catch(() => {});
    within.push(done);
    return done;
  }

  /** The go to an address that is under way (goTo), or null. @type {Promise<void>|null} */
  let going = null;
  /**
   * Start a go to an address for an effect of the page.  The go that is
   * under way does each step of a go, so another effect of the same go
   * starts nothing.  When the go ends and the page state still goes to an
   * address, the page state gets the failure of the go.
   * @param {Address} address
   */
  function goVia(address) {
    if (going !== null) return;
    going = perform(async () => {
      try {
        await goTo(address);
      } finally {
        going = null;
        const { target, survey } = page.state;
        if (target !== null && survey !== "leaving" && survey !== "saving") goFailed();
      }
    });
    going.catch(() => {});
  }
  /** Tell the page state that a go failed in its build or in its show. */
  const goFailed = () => page.dispatch(page.state.data === "building" ? { type: "BUILD_FAILED" }
    : { type: "SHOW_FAILED" });

  /** The carry of the kept paused survey that opens again, from which its run goes on. @type {any} */
  let keptCarry = null;

  /**
   * The runners of the effects of the page state.  Each runner does its
   * work with the functions of this page.  The functions send the result
   * events.  A runner of an effect that a function does as part of a
   * larger action does nothing.
   * @type {import("./page.js").Runners}
   */
  const runners = {
    // launch and reopenKept send OPENED, and the run of the leg follows from
    // it.  An open that throws before it sends a result fails.
    open: (effect) => void perform(async () => {
      try {
        if (effect.from === "seed") {
          await start(state === "ready" || state === "ended" ? "primary" : "restart");
        } else {
          keptCarry = kept?.result.carry ?? null;
          await reopenKept();
        }
      } catch (error) {
        // After a refusal the phase is readonly (OPEN_REFUSED), so a later
        // throw sends nothing.
        if (page.state.survey === "opening" && page.state.leg === effect.leg) {
          page.dispatch({ type: "OPEN_FAILED", leg: effect.leg });
        }
        throw error;
      }
    }),
    // launch runs the first leg from the seed when the backend opens.
    run: (effect) => {
      if (effect.from === "carry") void perform(state === "paused" ? resumeKept : carryOn);
    },
    askPause: () => void perform(() => {
      pause.request();
      move("primary");
    }),
    resume: () => void perform(resumeLive),
    leave: () => goVia(/** @type {Address} */ (page.state.target)),
    saveAndRelease: () => goVia(/** @type {Address} */ (page.state.target)),
    build: (effect) => goVia(effect.address),
    show: (effect) => goVia(effect.address),
    loadData: (effect) => void perform(async () => {
      try {
        if (effect.key !== null) await loadExample(effect.key);
        else await takeFiles(effect.files);
      } finally {
        // A load that goes to no address ends here.
        page.dispatch({ type: "DATA_OPENED", address: null });
      }
    }),
    // stopPairs is also part of each action that stops the tree.
    stopTree: () => stopPairs(),
    notice: (effect) => {
      readout.textContent = BUSY_NOTICES[effect.event];
      announce.urgent(readout.textContent);
    },
    // goTo, leaveRun, settle, start, reopenKept and the spanning tree do
    // these.
    release: () => {}, keep: () => {}, keepFailed: () => {}, keepReadonly: () => {}, goLive: () => {},
    restore: () => {}, askTree: () => {},
  };
  const page = createPage(runners, () => apply());
  opened.lost.then(() => {
    deviceLost = true;
    page.dispatch({ type: "DEVICE_LOST" });
  });

  /**
   * The tree's caption: when the tree is from, and its log-likelihood.  The
   * headings of the trace and the tree name the niche.
   * @param {string} when  "Latest", or the variations of a checkpoint
   * @param {number|undefined} logl
   */
  function caption(when, logl) {
    return logl === undefined ? when : `${when} · log-likelihood ${loglText(logl)}`;
  }

  /**
   * Keep a survey (at a pause or at the end): its download, the traces with
   * titles, and the elites' trees.
   * @param {any} task
   * @param {import("./driver.js").SurveyResult} result
   */
  function keep(task, result) {
    legResult = result;
    keepOutput(task, result);
    showTraces(result.elites);
    // The elites as the run left them, at the places of the last checkpoint.
    requestMst(result.history.at(-1)?.[0] ?? 0, (key) => session.trees.get(key));
  }

  /**
   * Keep a survey's download and its elites' trees in the session.  A
   * quartet survey's JSON holds the placement of its gene.  The JSON holds
   * the id of the data set of the address shown, where the survey was made.
   * @param {any} task
   * @param {import("./driver.js").SurveyResult} result
   */
  function keepOutput(task, result) {
    session.finish(result.elites, surveyJson(framework, task, result,
      { engine: "wgsl-browser", adapter, arithmetic: arithmetic.name },
      framework.metric === "quartet" ? placementOfGene(framework, task.gene) : null, shown?.dataset ?? null));
  }

  /**
   * Show the traces of the session and the trees of a survey's elites.
   * @param {import("./driver.js").SurveyResult["elites"]} elites
   */
  function showTraces(elites) {
    traceModel.set("series", Object.fromEntries([...session.traces].map(([key, t]) =>
      [key, { x: t.iters, y: t.logl, title: `Niche (${key.replace(",", ", ")})` }])));
    treeModel.set("trees", Object.fromEntries(elites.filter((e) => e.newick).map((e) =>
      [`${e.i},${e.j}`, { newick: /** @type {string} */ (e.newick), caption: caption("Latest", e.logl) }])));
  }

  /**
   * Load an example: the files of its alignments, opened as a reader's are.
   * @param {string} key
   */
  async function loadExample(key) {
    readout.textContent = "Loading...";
    const example = await loadFramework(data(`examples/${key}/framework.json`));
    const encoder = new TextEncoder();
    await loadFiles(Object.entries(example.alignments).map(([label, text]) =>
      ({ name: `${label}.fasta`, bytes: encoder.encode(/** @type {string} */ (text)) })), key);
  }

  /**
   * Show a framework on one of its charts.
   * @param {any} shown
   */
  async function showFramework(shown) {
    framework = shown;
    // A gene's task is made when its survey starts (launch); the chart needs
    // only the gene's niche side (selectGene).
    // One set of kernels serves every framework.
    kernels ??= await Kernels.load(data(`kernels-${arithmetic.name}.json`));
    chartModel.set("support", framework.constants.wendland_support_factor);
    // The layers' trees have their places on this framework's chart.
    showLayers();
    selectGene();
  }

  function selectGene() {
    // The gene with the framework's run parameters: what the chart's grid
    // follows (parseTask), before its task is made.
    const task = { gene: gene.value, inputs: { requested: framework.requested } };
    genePin.textContent = task.gene;
    // A tree saved from the tree tool is named by the data set, the metric,
    // the gene, the chart and the niche.
    if (shown) treeModel.set("download", downloadStem(nameParts(shown)));
    pickerLabel.textContent = `${shown ? METRIC_LABELS[shown.metric] : ""} · ${task.gene} · ${framework.chart.label}`;
    // A new address or run starts a new survey: nothing of the last survey's
    // traces, trees or download may be shown or saved as this one's.  The
    // last survey's session stays with its entry in the store.
    generation += 1;
    backend?.release();
    backend = null;
    session = new Session();
    exportedTask = null;
    kept = null;
    shownEntry = null;
    fitShown = null;
    diagnostics.clearFit();
    clearSelection();
    bar.style.width = "0";
    // The run's checkpoints follow the walker count this device holds, which
    // is known once the backend is open (start).
    progress.setAttribute("aria-valuemax", "1");
    progress.setAttribute("aria-valuenow", "0");
    // The niche side, settled from the chart and the gene when the task asks
    // for it (parseTask), so the chart is drawn on the survey's grid.
    chartModel.set("geometry", { vertices: prepareFramework(framework).chart.vertices,
      origin: task.inputs.requested.origin, cell: parseTask(framework, task).cell,
      labels: framework.chart.anchors });
    chartModel.set("places", new Float32Array(0));
    chartModel.set("cells", new Int32Array(0));
    chartModel.set("values", new Float32Array(0));
    clearMst();
    playKey = null;
    traceModel.set("playhead", null);
    traceModel.set("series", {});
    treeModel.set("trees", {});
    treeModel.set("requested", null);
    apply();
  }

  /**
   * End a run that is going or paused, and wait until it has ended, so that
   * its backend can be released.  Its result is then ignored.
   */
  async function discard() {
    stopPairs();
    lastResult = null;
    if (!current) return;
    generation += 1;
    control?.abort();
    pause.resume();
    await current.catch(() => {});
    current = null;
  }

  /**
   * Whether a survey can go on from its result: it has a carry, and it
   * stopped at a checkpoint boundary, at its halt or at its budget.
   * @param {import("./driver.js").SurveyResult} result
   */
  const resumable = (result) => result.carry !== null &&
    (result.stopReason === "paused" || result.stopReason === "halted" || result.stopReason === "budget");

  /**
   * Save the device state of a survey that can go on, and release its
   * backend.  The saved state is null when the survey cannot go on.  The
   * page state gets SAVED, or SAVE_FAILED when the save fails.
   * @param {any} task
   * @param {import("./driver.js").SurveyResult} result
   * @returns {Promise<LeftSurvey>}
   */
  async function settle(task, result) {
    const b = backend;
    backend = null;
    /** @type {LeftSurvey} */
    let left;
    try {
      left = { task, result, saved: b && resumable(result) ? await b.saveState() : null };
    } catch (error) {
      page.dispatch({ type: "SAVE_FAILED", leg: page.state.leg });
      throw error;
    } finally {
      b?.release();
    }
    page.dispatch({ type: "SAVED", leg: page.state.leg, saved: left.saved !== null });
    return left;
  }

  /**
   * Leave the survey for another address.  A run that is going or
   * paused ends at its next checkpoint boundary, and the page then saves
   * its device state.  A finished survey is saved at once.  An ended
   * survey has no saved state.  It gives null when there is no survey, or
   * when its run failed.
   * @returns {Promise<LeftSurvey|null>}
   */
  async function leaveRun() {
    stopPairs();
    lastResult = null;
    if (!current) return null;
    if (state === "running" || state === "stopping" || state === "paused") {
      // A leave during a pause ends the wait at once, and the save follows.
      pause.leave();
      move("leave");
      readout.textContent = "Saving the survey at the next checkpoint...";
    }
    const outcome = await current.catch(() => undefined);
    current = null;
    if (!outcome) return null;
    // A run left at a boundary was saved when it ended (launch).
    if (outcome.saved !== undefined) return { ...outcome, saved: outcome.saved };
    // A save that fails is shown as a failed run is, with no saved state,
    // and the new selection follows.
    try {
      return await settle(outcome.task, outcome.result);
    } catch (error) {
      showFailure(error);
      return null;
    }
  }

  /**
   * Go to an address.  The survey shown is left (leaveRun) and kept at its
   * address.  The base framework of the address's data set and metric is
   * built when the store does not hold it, and the address is made whole on
   * it (wholeAddress).  The Gene and Chart lists are filled from the base
   * framework.  The survey kept at the address shows as it was left; a new
   * address shows an empty chart and Illuminate.  When the chart search
   * fails, the address shown before stays shown, the readout gives the
   * failure, and the Metric selector returns to that address's metric.
   * The page state gets BUILT and SHOWN, or the failure of the build or
   * of the show.
   * @param {Address} address
   * @returns {Promise<void>}
   */
  async function goTo(address) {
    const before = shown;
    const left = await leaveRun();
    if (left && before) {
      keepLeft(before, left);
    } else if (before && store.get(before)?.state === "running") {
      // A leg failed: the survey is kept as it failed, with its chart and
      // traces and no trees or download.
      const live = /** @type {import("./store.js").SurveyEntry} */ (store.get(before));
      store.put({ ...live, session, view: viewNow(), result: null, saved: null, state: "ended" });
    }
    move("select");
    // The survey left is kept and its device memory is released.
    void showMemory();
    const target = /** @type {import("./store.js").Dataset} */ (store.dataset(address.dataset));
    const metric = address.metric;
    const build = async () => {
      console.log(`chart search: ${target.name}, ${metric}`);
      readout.textContent = `Choosing the charts of ${target.name} with ${METRIC_PHRASES[metric]}...`;
      return buildAside(target.files, await defaultsFile(), (text) => { readout.textContent = text; }, metric);
    };
    /** @type {any} */
    let base;
    /** @type {ReturnType<typeof wholeAddress>} */
    let whole;
    /** @type {Awaited<ReturnType<SurveyStore["visit"]>>} */
    let visited;
    /**
     * Show the address shown before again, and give a failure in the readout.
     * @param {string} text @param {unknown} error
     */
    const stay = async (text, error) => {
      metricSelect.value = before?.metric ?? metricSelect.value;
      if (before) {
        fillSelectors(built, before);
        const entry = store.get(before);
        if (entry) await showKept(entry);
      }
      readout.textContent = `${text}: ${error instanceof Error ? error.message : String(error)}` +
        (left ? " The survey was saved and paused. Resume goes on with it." : "");
      announce.urgent(readout.textContent);
    };
    try {
      base = await store.frameworkOf(target.id, metric, build);
    } catch (error) {
      await stay("The chart search failed", error);
      goFailed();
      return;
    }
    // The page state takes BUILT only while it builds the data of the address.
    page.dispatch({ type: "BUILT", address });
    try {
      whole = wholeAddress(address, base);
      visited = await store.visit(whole.address, { build, chart: withChart });
    } catch (error) {
      await stay("The page could not show that chart", error);
      page.dispatch({ type: "SHOW_FAILED" });
      return;
    }
    const fresh = before?.dataset !== target.id || before?.metric !== metric;
    dataset = target;
    built = base;
    shown = whole.address;
    lastShown.set(target.id, shown);
    // The reader's alignments are named by their genes and taxa once the
    // first chart search has counted them.
    if (!target.key && target.name === READER_NAME) {
      target.name = `${READER_NAME} (${base.pool.labels.length} genes, ${base.pool.taxa.length} taxa)`;
    }
    root.classList.remove("empty");
    fillSelectors(base, shown);
    // A kept survey shows only under its own data set, metric and base
    // framework.  In its place the address shows as new, on a chart made
    // again.
    const refused = visited.entry ? attachRefusal(visited.entry, { dataset: target.id, metric,
      baseDigest: visited.base.framework_digest }) : null;
    if (visited.entry && refused === null) {
      await showKept(visited.entry);
    } else if (refused !== null) {
      await showFramework(await withChart(base, shown.chart.split("+")));
      readout.textContent = `${refused} The page shows this address with no survey. Illuminate starts one.`;
    } else {
      await showFramework(visited.framework);
      readout.textContent = fresh ? openedText(target.name, base, shown) : `${addressLabel(shown)}: no survey yet. ` +
        "Illuminate starts one.";
    }
    if (whole.replaced !== null) {
      readout.textContent += ` ${whole.replaced} is not usable with ${METRIC_PHRASES[metric]}, so the page ` +
        `shows ${shown.gene}.`;
    }
    void showMemory();
    page.dispatch({ type: "SHOWN", address: shown, phase: SHOWN_PHASE[state] ?? "none" });
  }

  /**
   * The phase of the page state for the run state of the survey that a go
   * shows: none for a new address, else the phase of the kept survey.
   * @type {Partial<Record<import("./controls.js").RunState, import("./lifecycle.js").ShownPhase>>}
   */
  const SHOWN_PHASE = { ready: "none", paused: "keptPaused", finished: "keptFinished", readonly: "readonly",
    ended: "ended" };

  /**
   * The chart view now: the filled cells, their values and places, the
   * places of the last checkpoint, and the minimum spanning tree drawn with
   * its line in the diagnostics.
   * @returns {NonNullable<import("./store.js").SurveyEntry["view"]>}
   */
  const viewNow = () => ({ cells: chartModel.get("cells"), values: chartModel.get("values"),
    places: chartModel.get("places"), lastPlaces, links: chartModel.get("links"), mst: mstShown });

  /**
   * Keep a survey that the reader left at the address where it was made:
   * its framework, its task, its result, its session and its chart view,
   * its saved device state, its run settings and its walker fit.  A survey
   * with a saved state is kept paused or finished, by why it stopped; one
   * without is kept ended.
   * @param {Address} address
   * @param {LeftSurvey} left
   */
  function keepLeft(address, left) {
    // A run left at a checkpoint ends with no pause, so its download is made here.
    keepOutput(left.task, left.result);
    /** @type {"paused"|"finished"|"ended"} */
    const state = left.saved === null ? "ended" : left.result.stopReason === "paused" ? "paused" : "finished";
    store.put({ address, frameworkDigest: framework.framework_digest, framework, task: exportedTask,
      result: left.result, session, view: viewNow(),
      saved: left.saved, state, readOnly: null, runSettings: { ...runSettings }, raise, seedUsed, fit: fitShown });
  }

  /**
   * Start a leg on the kept survey shown (Resume, Continue or Restart).
   * The survey shown goes on in a copy of the kept session, or in the new
   * session of a Restart, so that the store's session is never changed in
   * place.  The entry in the store is then live: running, with no saved
   * state, and, for a Restart, with no result.  A Restart of a read-only
   * survey makes a new survey on this device, so the entry is no longer
   * read-only.  A leg that is left is kept
   * in its place (keepLeft); a leg that fails is kept ended (goTo).
   * @param {boolean} restart
   */
  function startOnKept(restart) {
    const entry = shownEntry;
    shownEntry = null;
    if (!entry) return;
    if (!restart) session = session.copy();
    store.put({ ...entry, session, saved: null, state: "running", readOnly: null,
      ...(restart ? { result: null, view: null } : {}) });
  }

  /**
   * Keep the new survey that starts at the address shown, before its first
   * leg runs: live, as startOnKept keeps a leg on a kept survey.  It has
   * the framework shown and the page's session, and no task, result, view
   * or saved state yet.  A leg that is left is kept in its place
   * (keepLeft), and a leg that fails is kept ended (goTo).
   */
  function keepNew() {
    if (shown) store.put(newSurveyEntry({ address: shown, framework, session, runSettings, raise }));
  }

  /**
   * Show a kept survey as it was left: its framework, its session, its
   * chart view with its minimum spanning tree, its traces, the trees of its
   * elites and its walker fit, in its kept state.  The return computes
   * nothing again: its device state stays on the host until Resume or
   * Continue, and its tree is the one kept.  A survey whose leg failed has
   * no result, and shows its chart and traces only.  A survey whose saved
   * state this device cannot restore (restoreRefusal) opens read-only, and
   * the store keeps it read-only with the reason.
   * @param {import("./store.js").SurveyEntry} entry
   */
  async function showKept(entry) {
    await showFramework(entry.framework);
    if (entry.saved && entry.readOnly === null) {
      const reason = restoreRefusal(entry.saved.header, headerHere(entry, entry.saved));
      if (reason !== null) {
        entry = { ...entry, state: "readonly", readOnly: reason };
        store.put(entry);
      }
    }
    const result = entry.result;
    shownEntry = entry;
    session = entry.session;
    exportedTask = entry.task;
    kept = entry.saved && result && entry.readOnly === null ? { result, saved: entry.saved } : null;
    fitShown = entry.fit;
    Object.assign(runSettings, entry.runSettings);
    raise = entry.raise;
    seedUsed = entry.seedUsed;
    if (entry.view) {
      chartModel.set("places", entry.view.places);
      chartModel.set("cells", entry.view.cells);
      chartModel.set("values", entry.view.values);
      chartModel.set("links", entry.view.links);
      lastPlaces = entry.view.lastPlaces;
      const mst = entry.view.mst;
      if ("note" in mst) setMstNote(mst.note);
      else setMst(mst.factor, mst.elites, mst.iters, mst.leftOut);
    }
    if (fitShown) diagnostics.setFit(fitShown.fit, fitShown.grid, fitShown.cell);
    /** @type {"paused"|"finished"|"ended"|"readonly"} */
    const kind = entry.readOnly !== null ? "readonly"
      : entry.state === "paused" || entry.state === "finished" ? entry.state : "ended";
    state = openKept(state, kind);
    lastResult = kind === "finished" ? result : null;
    showTraces(result?.elites ?? []);
    if (!result) {
      apply();
      diagnostics.setState("failed");
      readout.textContent = "This survey failed and cannot go on. Its chart and traces show as it last ran. " +
        "Restart begins it again.";
      return;
    }
    const { index, of } = checkpointsOf(result, runSettings.budget);
    bar.style.width = `${Math.min(100, (100 * index) / of)}%`;
    progress.setAttribute("aria-valuemax", String(of));
    progress.setAttribute("aria-valuenow", String(index));
    apply();
    const elites = `${result.elites.length} elites`;
    if (kind === "readonly") {
      diagnostics.setState("read-only");
      readout.textContent = `Read-only at checkpoint ${index} of ${of}, ${elites}. ${entry.readOnly} ` +
        "Restart begins it again on this device.";
      announce.urgent(readout.textContent);
    } else if (kind === "paused") {
      diagnostics.setState("paused");
      readout.textContent = `Paused at checkpoint ${index} of ${of}, ${elites}. Resume goes on with the survey, ` +
        "with the budget and tau of the run settings; Restart begins it again.";
    } else if (kind === "finished") {
      diagnostics.setState(result.stopReason === "halted" ? "the halt rule stopped the survey" : "budget used");
      readout.textContent = `${result.stopReason === "halted" ? "The halt rule stopped the survey"
        : "The survey used its whole budget"} at checkpoint ${index}, ${elites}. Continue runs it on.`;
    } else {
      diagnostics.setState("ended");
      readout.textContent = `This survey ended at checkpoint ${index} (${result.stopReason}), ${elites}, ` +
        "and cannot go on. Restart begins it again.";
    }
  }

  /**
   * Open the kept survey shown on the device again, with its saved device
   * state, so that Resume or Continue carries it on.  The leg then starts
   * on the kept survey (startOnKept), and it gives true.  A backend that
   * opens with another walker count or pool capacity, as when the pool is
   * halved for lack of memory, refuses the saved state (SavedStateRefused).
   * The survey then shows read-only with the reason, and it gives false.
   * Another failure leaves the kept survey as it was.  The page state gets
   * OPENED or OPEN_REFUSED.  The runner of the open sends OPEN_FAILED.
   * @returns {Promise<boolean>}
   */
  async function reopenKept() {
    const { saved } = /** @type {NonNullable<typeof kept>} */ (kept);
    diagnostics.setState("opening the survey");
    readout.textContent = "Opening the survey...";
    try {
      backend = await Backend.reopen(opened.device, /** @type {Kernels} */ (kernels), arithmetic, framework,
        exportedTask, saved, { adapterInfo: opened.adapterInfo, storage: settings.storage });
    } catch (error) {
      if (!(error instanceof SavedStateRefused) || !shownEntry) throw error;
      const entry = { ...shownEntry, state: /** @type {const} */ ("readonly"), readOnly: error.reason };
      store.put(entry);
      move("select");
      await showKept(entry);
      page.dispatch({ type: "OPEN_REFUSED", leg: page.state.leg, reason: error.reason });
      return false;
    }
    kept = null;
    startOnKept(false);
    void showMemory();
    page.dispatch({ type: "OPENED", leg: page.state.leg });
    return true;
  }

  /**
   * The header of a saved state that this device makes for a kept survey.
   * The walker count and the pool's capacity are those of the saved state:
   * they are known only when a backend opens, and reopen compares them then.
   * @param {import("./store.js").SurveyEntry} entry
   * @param {import("./backend.js").SavedState} saved
   * @returns {import("./backend.js").SavedStateHeader}
   */
  function headerHere(entry, saved) {
    return { format: SAVED_STATE_FORMAT, version: SAVED_STATE_VERSION,
      adapter: adapterIdentity(opened.device, opened.adapterInfo), arithmetic: arithmetic.name,
      walkers: saved.header.walkers, capacity: saved.header.capacity,
      taskDigest: entry.task?.task_digest, frameworkDigest: entry.framework.framework_digest };
  }

  /**
   * Show that the survey failed.
   * @param {unknown} error
   */
  function showFailure(error) {
    readout.textContent = `The survey failed: ${error instanceof Error ? error.message : String(error)}`;
    diagnostics.setState("failed");
    announce.urgent(readout.textContent);
    lastResult = null;
    legResult = null;
  }

  /**
   * Start a new run of the selected gene from its seed.  It returns when the
   * run has started; current holds the run until it ends.
   * @param {"primary"|"restart"} event
   */
  async function start(event) {
    const onKept = shownEntry;
    await discard();
    selectGene();
    // A new run at the address of a kept survey replaces it.  A new run at
    // another address is kept there, so that the Surveys tool lists it.
    shownEntry = onKept;
    if (onKept) startOnKept(true);
    else keepNew();
    move(event);
    lastResult = null;
    await launch(null);
  }

  /** Carry a finished run on: the next leg, by why the run stopped (continueSettings). */
  async function carryOn() {
    const result = /** @type {import("./driver.js").SurveyResult} */ (lastResult);
    const task = /** @type {Backend} */ (backend).task;
    const done = result.history.at(-1)?.[0] ?? 0;
    const next = continueSettings(result.stopReason, done, runSettings, task.per_checkpoint, raise);
    Object.assign(runSettings, next.settings);
    raise = next.raise;
    showRunSettings();
    // The trees and the survey kept at the end are not those of the run that
    // goes on.
    session.trees = new Map();
    session.output = null;
    goOnWithTree();
    move("primary");
    await launch(result.carry);
  }

  /**
   * Run a leg: a new survey from its seed (from null), or the finished one
   * carried on.  It returns when the leg has started; current holds it until
   * it ends.  The page state gets the events of the leg: OPENED or
   * OPEN_FAILED for a leg from the seed, then CHECKPOINT, PAUSED, LEG_ENDED
   * or LEG_FAILED.
   * @param {any} from  the carry of the finished survey, or null
   */
  async function launch(from) {
    const asked = generation;
    legResult = null;
    pause = createPause();
    control = new AbortController();
    const signal = control.signal;
    const thisPause = pause;
    current = (async () => {
      /** The step of the leg that a failure ends, for the event that the page state gets. */
      let step = /** @type {"open"|"run"|"save"} */ (from ? "run" : "open");
      try {
        if (!from) {
          const asked0 = requestedNow();
          const exported = await makeTask(framework, gene.value, asked0);
          if (asked !== generation) return;
          exportedTask = exported;
          diagnostics.clearFit();
          mstShown = { note: "none" };
          diagnostics.setState("opening the survey");
          readout.textContent = "Opening the survey...";
          backend = await Backend.open(opened.device, /** @type {Kernels} */ (kernels), arithmetic, framework,
            exported, { adapterInfo: opened.adapterInfo, storage: settings.storage, report: (event) => {
              const message = probeMessage(event);
              if (message === null || asked !== generation) return;
              readout.textContent = message;
              diagnostics.setState(message);
            } });
          const t = backend.task;
          Object.assign(runSettings, { budget: t.params.n_iters, tau: t.params.qd_tau, halt: t.asks_for_a_halt });
          raise = t.params.n_iters;
          seedUsed = asked0.seed;
          showRunSettings();
          step = "run";
          page.dispatch({ type: "OPENED", leg: page.state.leg });
        }
        // The task sized to the walker count this device holds.
        const task = /** @type {Backend} */ (backend).task;
        /** The checkpoints of the budget, which a pause or Continue can change. */
        const ofBudget = () => Math.max(1, Math.floor(runSettings.budget / task.per_checkpoint));
        progress.setAttribute("aria-valuemax", String(ofBudget()));
        if (!from && backend?.fit) {
          fitShown = { fit: backend.fit, grid: task.grid, cell: task.inputs.requested.cell };
          diagnostics.setFit(fitShown.fit, fitShown.grid, fitShown.cell);
        }
        // The backend now holds the device memory of this survey.
        if (!from) void showMemory();
        diagnostics.setState("running");
        // The throughput counts the time between checkpoints while the run
        // goes on; a pause restarts the clock.
        let clock = performance.now();
        let lastIters = 0;
        let runSeconds = 0;
        restartClock = () => { clock = performance.now(); diagnostics.setState("running"); };
        const result = await runSurvey(/** @type {Backend} */ (backend), framework, {
          signal, lost: opened.lost, pause: thisPause, settings: runSettings, from,
          onCheckpoint: async (cp) => {
            if (asked !== generation) return;
            // Each elite's place, for the contour view: read before the next
            // submission, which the driver holds until this returns.
            const places = cp.map ? await /** @type {Backend} */ (backend).readPlaces() : null;
            if (asked !== generation) return;
            // The filled niches, and the trees of the niches whose elite
            // changed, for the trace's playhead, read at the same point.
            const mapped = cp.map ? await readCheckpoint(session, cp.map, task.grid.n_off,
              (keys) => /** @type {Backend} */ (backend).readTrees(keys)) : null;
            if (asked !== generation) return;
            const now = performance.now();
            const seconds = (now - clock) / 1000;
            clock = now;
            runSeconds += seconds;
            diagnostics.setThroughput((cp.iters - lastIters) / seconds, cp.iters / runSeconds, cp.nFilled);
            lastIters = cp.iters;
            if (mapped) {
              const { cells, values, byKey } = mapped;
              // The place of each cell's elite, in the order of the cells.
              const placed = new Float32Array(cells.length).fill(NaN);
              lastPlaces = new Map();
              for (let k = 0; k < cells.length / 2; k++) {
                const key = `${cells[2 * k]},${cells[2 * k + 1]}`;
                const lam = places?.get(key);
                if (lam) {
                  placed[2 * k] = lam[0]; placed[2 * k + 1] = lam[1];
                  lastPlaces.set(key, [lam[0], lam[1]]);
                }
              }
              chartModel.set("places", placed);
              chartModel.set("cells", cells);
              chartModel.set("values", values);
              session.recordRead(cp.iters, mapped);
              requestMst(cp.iters, (key) => session.history.get(key)?.newick.at(-1), true);
              traceModel.receive({ kind: "extend",
                points: [...byKey].map(([key, v]) => [key, cp.iters, v]) });
              // The survey's row gives its elite count at this checkpoint.
              showSurveys();
              // A tree read during the run is the elite of an earlier
              // checkpoint, so the tree widget asks again for the one it shows.
              treeModel.set("trees", {});
            }
            const of = ofBudget();
            bar.style.width = `${Math.min(100, (100 * cp.index) / of)}%`;
            progress.setAttribute("aria-valuemax", String(of));
            progress.setAttribute("aria-valuenow", String(cp.index));
            // A run that waits for its leave keeps the message of the save.
            if (!thisPause.leaving) {
              readout.textContent = `Checkpoint ${cp.index} of ${of}: ` +
                `${cp.iters.toLocaleString()} variations, ${cp.nFilled} niches, ` +
                `best log-likelihood ${loglText(cp.best)}` +
                (cp.beta === null ? "" : `, growth exponent ${cp.beta.toFixed(3)}`) + ".";
            }
            announce.progress(`Checkpoint ${cp.index} of ${of}, ${cp.nFilled} niches, ` +
              `best log-likelihood ${loglText(cp.best)}.`);
            if (mapped) page.dispatch({ type: "CHECKPOINT", leg: page.state.leg });
          },
          onPause: (r) => {
            // A leave ends the run with no pause; the state is "saving".
            if (asked !== generation || thisPause.leaving) return;
            keep(task, r);
            void showMemory();
            diagnostics.setState("paused");
            readout.textContent = `Paused at checkpoint ${r.history.length - 1} of ${ofBudget()}. ` +
              "Resume goes on with the survey, with the budget and tau of the run settings; " +
              "Restart begins it again.";
            announce.urgent(readout.textContent);
            move("paused");
            // The run has paused, so the next press is a new one, however
            // soon it comes: it resumes the run.
            pressedAt = -Infinity;
            page.dispatch({ type: "PAUSED", leg: page.state.leg });
          },
        });
        if (asked !== generation) return;
        // A left survey that can go on is saved, and the selection that
        // left it is shown next.  settle sends the result of the save.
        if (thisPause.leaving && resumable(result)) {
          page.dispatch(legEnd(result));
          step = "save";
          return await settle(task, result);
        }
        const reason = { halted: "The halt rule stopped the survey.", budget: "The survey used its whole budget.",
          stopped: "Stopped.", paused: "Paused.",
          "device-lost": `The GPU was lost (${result.lostMessage}). Reload the page to start again.`,
          "no-keys": "The seed tree did not land on the chart." }[result.stopReason];
        // A survey that stopped at its halt or its budget can be carried on.
        const carried = result.carry !== null && (result.stopReason === "halted" || result.stopReason === "budget");
        const next = !carried ? ""
          : result.stopReason === "halted" ? " Continue runs it on to its budget, with the halt off."
            : " Continue raises its budget and runs on.";
        readout.textContent += ` ${reason} ${result.elites.length} elites in ${result.wallSeconds.toFixed(1)} s.${next}`;
        diagnostics.setState(reason.replace(/\.$/, "").toLowerCase());
        announce.urgent(`${reason} ${result.elites.length} elites.`);
        keep(task, result);
        void showMemory();
        lastResult = carried ? result : null;
        move(carried ? "finished" : "ended");
        page.dispatch(legEnd(result));
        return { task, result };
      } catch (error) {
        if (asked !== generation) return;
        showFailure(error);
        move("ended");
        // A failed save has sent SAVE_FAILED (settle).
        if (step === "open") page.dispatch({ type: "OPEN_FAILED", leg: page.state.leg });
        else if (step === "run") page.dispatch({ type: "LEG_FAILED", leg: page.state.leg });
      }
    })();
  }

  /**
   * The event of the end of the live leg, from its result.
   * @param {import("./driver.js").SurveyResult} result
   * @returns {import("./lifecycle.js").PageEvent}
   */
  function legEnd(result) {
    const why = result.stopReason;
    return { type: "LEG_ENDED", leg: page.state.leg,
      carried: result.carry !== null && (why === "halted" || why === "budget"), resumable: resumable(result),
      why: why === "paused" || why === "halted" || why === "budget" ? why : "other" };
  }

  // The tree widget asks for a tree that it does not have.  A finished or
  // paused run keeps its elites' trees; during a run, the tree is read from
  // the GPU.
  /**
   * The tree widget's entry for a niche: its tree at the trace's playhead
   * when the playhead is on the niche, else its latest tree.  The latest
   * tree is the finished run's, else the one kept at the last checkpoint,
   * else one read from the GPU.
   * @param {string} key
   * @returns {Promise<{newick: string, caption: string}>}
   */
  async function entryFor(key) {
    const pin = pinOfKey(key);
    if (pin) return pinEntry(pin.layer, pin.index);
    const [i, j] = key.split(",").map(Number);
    const trace = session.traceOf(key);
    const head = traceModel.get("playhead");
    if (head && head.key === key) {
      const newick = session.treeAt(key, head.x);
      const k = trace?.iters.indexOf(head.x) ?? -1;
      const logl = k >= 0 ? trace?.logl[k] : undefined;
      return newick ? { newick, caption: caption(`${head.x.toLocaleString()} variations`, logl) }
        : { newick: "", caption: `The tree of niche (${i}, ${j}) at ${head.x.toLocaleString()} variations is not available.` };
    }
    const logl = trace?.logl.at(-1);
    try {
      const newick = session.treeOf(key) ?? session.history.get(key)?.newick.at(-1)
        ?? (backend && !deviceLost ? await backend.readTree(i, j) : null);
      return newick ? { newick, caption: caption("Latest", logl) }
        : { newick: "", caption: `The tree of niche (${i}, ${j}) is not available.` };
    } catch (error) {
      return { newick: "", caption: `The tree of niche (${i}, ${j}) could not be read: ` +
        `${error instanceof Error ? error.message : String(error)}` };
    }
  }

  treeModel.on("change:requested", async () => {
    const key = treeModel.get("requested");
    if (key === null) return;
    const asked = generation;
    const entry = await entryFor(key);
    // A read that ends after the gene or the run changed is the last run's.
    if (asked !== generation) return;
    treeModel.set("trees", { ...treeModel.get("trees"), [key]: entry });
    // A cleared request lets the widget ask for the same key again.
    treeModel.set("requested", null);
  });

  // The trace's playhead sets the tree: the tree of the playhead's niche at
  // its checkpoint, and the latest tree again when the playhead returns to
  // the latest point.
  traceModel.on("change:playhead", async () => {
    const head = traceModel.get("playhead");
    const key = head?.key ?? playKey;
    playKey = head?.key ?? null;
    // The chart's color scale marks the niche's value at the playhead.
    const trace = head ? session.traceOf(head.key) : undefined;
    const at = head && trace ? trace.iters.indexOf(head.x) : -1;
    chartModel.set("mark", head && trace && at >= 0 ? { key: head.key, value: trace.logl[at] } : null);
    if (key === null || key === undefined) return;
    const asked = generation;
    const entry = await entryFor(key);
    if (asked !== generation) return;
    treeModel.receive({ kind: "tree", key, entry });
  });

  go.addEventListener("click", () => {
    // The second click of a double click is not a second press.
    const now = performance.now();
    if (now - pressedAt < SETTLE_MS) return;
    pressedAt = now;
    page.dispatch({ type: "PRIMARY" });
  });

  /**
   * Resume the paused survey whose backend the page holds.  The trees and
   * the survey kept at the pause are not those of the run that goes on.
   */
  function resumeLive() {
    session.trees = new Map();
    session.output = null;
    goOnWithTree();
    move("primary");
    readout.textContent = "Resuming...";
    restartClock();
    pause.resume();
  }

  /**
   * Resume the kept paused survey that opened again (reopenKept): its run
   * goes on from the checkpoint at which the page saved it.
   */
  async function resumeKept() {
    session.trees = new Map();
    session.output = null;
    goOnWithTree();
    move("primary");
    readout.textContent = "Resuming...";
    await launch(keptCarry);
  }

  restart.addEventListener("click", () => page.dispatch({ type: "RESTART" }));
  // The page fetches the files of an example when the load runs.
  for (const button of [...Array.from(emptyExamplesList.querySelectorAll("button")), ...menuExamples]) {
    button.addEventListener("click", () => {
      showMenu(false);
      showEmptyExamples(false);
      page.dispatch({ type: "OPEN_DATA", files: [], key: /** @type {string} */ (button.getAttribute("data-example")) });
    });
  }
  // The selectors are the address of a survey (goTo).  A new metric keeps
  // the gene and the chart where it can; a new gene shows its recommended
  // chart; a new chart keeps the gene.  A run that goes on is saved at its
  // next checkpoint before the change.  With no data, a new metric is the
  // one that the next data set opens under.
  metricSelect.addEventListener("change", () => {
    const address = currentAddress();
    if (address) page.dispatch({ type: "SELECT", address });
  });
  gene.addEventListener("change", () => {
    const address = currentAddress();
    if (address) page.dispatch({ type: "SELECT", address: { ...address, chart: "" } });
  });
  chartSelect.addEventListener("change", () => {
    if (chartSelect.value === MORE_CHARTS) {
      fillCharts(built, true, shown?.chart ?? null);
      return;
    }
    const address = currentAddress();
    if (address) page.dispatch({ type: "SELECT", address });
  });
  save.addEventListener("click", () => {
    if (session.output && shown) {
      saveFile(JSON.stringify(session.output), "application/json",
        downloadName(nameParts(shown), "json", state === "paused"));
    }
  });
  // The page opens empty: the reader opens alignments or chooses an example.
  root.classList.add("empty");
  apply();
}

main();
