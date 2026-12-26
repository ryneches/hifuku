// The layout of the application page, in one of two layouts (app.css).
// Wide: the commands along the top, the chart as the canvas, the tools in a
// column at its right with the rail that opens them, and the readout along
// the bottom.  Sheet, for a phone held upright: compact commands, the chart,
// and below it a sheet with a grip, a line, and the trace and the tree.  The
// layout also holds the chart's view (cells or contours), the menus, and the
// page's dialogs.  It keeps its own small state in the page's classes and
// data attributes, and holds no state of the survey.
import { icon, ICONS } from "./tools.js";

/** The setting that holds the chart's view. */
export const VIEW_KEY = "hifuku.chartView";
/**
 * The screens of the wide layout: as wide as Material's breakpoint for its
 * sidebars (60em), or on their side with the width for it.  The breakpoints
 * agree with those of app.css.
 */
export const WIDE_QUERY = "(min-width: 60em), (orientation: landscape) and (min-width: 36em)";
/** The screens that show the commands in one row and one tool at a time: narrow or short. */
export const COMPACT_QUERY = "(max-width: 59.9375em), (max-height: 30em)";

/** @typedef {ReturnType<typeof import("./tools.js").createTools>} Tools */
/** A settings store. @typedef {{get(key: string): string|null, set(key: string, value: string): void}} SettingsStore */
/** A media query as the layout reads it. @typedef {{matches: boolean, addEventListener(type: "change", listener: () => void): void}} Query */
/**
 * The parts of the page that the layout puts in place.  rail and side hold
 * the tools' buttons and panels.  wide matches a screen with the width for
 * the wide layout, and compact a screen that shows one tool at a time.
 * metric, gene and chart are the selectors of the address.  go and
 * runToggle are the split primary button, and runPanel the run settings.
 * restart, save and downloads are the other commands.  progress, readout,
 * status and spoken are the page's lines.  genePin and chartBox go on the
 * canvas, and canvas holds the other nodes of the canvas.  menuData holds
 * the menu's items that open data.  traceBox holds the trace widget.  help
 * is the help dialog, or null when the page has no help.
 * @typedef {{rail: HTMLElement, side: HTMLElement, wide: Query, compact: Query,
 *   metric: HTMLSelectElement, gene: HTMLSelectElement, chart: HTMLSelectElement,
 *   go: HTMLElement, runToggle: HTMLElement, runPanel: HTMLElement,
 *   restart: HTMLButtonElement, save: HTMLButtonElement,
 *   downloads: {toggle: HTMLElement, menu: HTMLElement, close(): void},
 *   progress: HTMLElement, readout: HTMLElement, status: HTMLElement, spoken: HTMLElement,
 *   genePin: HTMLElement, chartBox: HTMLElement, canvas: Node[], menuData: HTMLElement[], traceBox: HTMLElement,
 *   help: HTMLDialogElement|null}} LayoutParts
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
 * The text and the title of one of the page's notes (the welcome, or the
 * help), taken out of the note; the note itself is removed.  Null when the
 * page has none.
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
export function dialog(root, cls, title, body, actions) {
  const id = `hifuku-${cls}-title`;
  const box = /** @type {HTMLDialogElement} */ (el("dialog", { class: `hifuku-dialog ${cls}`, "aria-labelledby": id }, [
    el("h2", { id }, [title]), el("div", { class: "dialog-body" }, body), el("div", { class: "dialog-actions" }, actions)]));
  root.append(box);
  return box;
}

/**
 * Make the page's help dialog from its help note, and take the text of its
 * welcome note.  help is null when the page has no help note.  welcome is
 * the welcome's title and text, which the empty state shows, or null when
 * the page has no welcome note.  Nothing opens at load: the page asks to
 * keep results in the preparation popup (prepare.js).
 * @param {HTMLElement} root
 */
export function createDialogs(root) {
  const welcome = takeNote(".hifuku-welcome");
  // The help: the page's help note, in sections, opened from the rail or the
  // menu.
  const helpNote = takeNote(".hifuku-help");
  const helpClose = el("button", { type: "button", class: "md-button" }, ["Close"]);
  const helpDialog = dialog(root, "help", helpNote?.title ?? "Help", helpNote ? [helpNote.body] : [], [helpClose]);
  helpClose.addEventListener("click", () => helpDialog.close());
  return { help: helpNote ? helpDialog : null, welcome };
}

/**
 * Put the parts of the page in place, and lay them out for the screen.
 * The tools must send their presses, changes and the tool shown alone to
 * onRail, onTools and onAlone.  The page calls applyLayout once, after it
 * mounts its widgets.
 * @param {HTMLElement} root
 * @param {Tools} tools
 * @param {{chart: {get(name: string): any, set(name: string, value: any): void}, settings: SettingsStore}} models
 * @param {LayoutParts} parts
 */
export function createLayout(root, tools, models, parts) {
  const { rail, side, readout, restart, save, downloads, wide, compact: compactQuery } = parts;
  // The chart's view: the filled cells, or a contour map of their
  // log-likelihoods.  The page remembers the choice.
  const viewButtons = ["cells", "contour"].map((mode) => /** @type {HTMLButtonElement} */ (el("button",
    { type: "button", "data-mode": mode, "aria-pressed": "false" }, [mode === "cells" ? "Cells" : "Contours"])));
  const viewSwitch = el("div", { class: "view-switch", role: "group", "aria-label": "Chart view" }, viewButtons);
  const canvasArea = el("div", { class: "canvas" }, [parts.genePin, viewSwitch, parts.chartBox, ...parts.canvas]);
  const grip = el("button", { class: "grip", type: "button", "aria-label": "Show more of the tools" },
    [el("span", { class: "grip-bar" })]);
  // In the sheet layout the three selects are behind one button, and Restart
  // and Download behind a menu.  The Metric shows while no data is loaded,
  // as a new data set opens under it.
  const pickers = el("div", { class: "pickers", id: "hifuku-pickers" }, [
    el("label", { class: "metric-picker" }, ["Metric ", parts.metric]), el("label", {}, ["Gene ", parts.gene]),
    el("label", {}, ["Chart ", parts.chart])]);
  const pickerLabel = el("span", { class: "picker-label" });
  const picker = el("button", { class: "picker", type: "button", "aria-expanded": "false",
    "aria-controls": "hifuku-pickers" }, [pickerLabel]);
  const menuRestart = /** @type {HTMLButtonElement} */ (el("button", { type: "button", role: "menuitem", class: "menu-run" },
    ["Restart"]));
  const menuSave = /** @type {HTMLButtonElement} */ (el("button", { type: "button", role: "menuitem", class: "menu-run" },
    ["Download JSON"]));
  // In the sheet layout, the surveys, the diagnostics, the help and the
  // settings are in the menu.  The surveys, the diagnostics and the settings
  // open over the trace and the tree.  The help opens its dialog.
  const menuSurveys = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Surveys"]);
  const menuDiagnostics = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Diagnostics"]);
  const menuHelp = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Help"]);
  const menuSettings = el("button", { type: "button", role: "menuitem", class: "menu-tool" }, ["Settings"]);
  const menu = el("div", { class: "menu", role: "menu", id: "hifuku-menu" },
    [menuRestart, menuSave, ...parts.menuData, menuSurveys, menuDiagnostics, menuHelp, menuSettings]);
  /** In the sheet layout, the niche shown, in the line at the top of the sheet. */
  const nicheLabel = el("span", { class: "niche-label" });
  const more = el("button", { class: "more", type: "button", "aria-label": "More actions", "aria-haspopup": "menu",
    "aria-expanded": "false", "aria-controls": "hifuku-menu" }, ["⋮"]);
  const actions = el("div", { class: "actions" },
    [el("div", { class: "split" }, [parts.go, parts.runToggle]), parts.runPanel, restart,
      el("div", { class: "split downloads" }, [save, downloads.toggle]), downloads.menu, more, menu]);
  const controls = el("div", { class: "controls" }, [picker, pickers, actions]);
  root.append(
    controls,
    parts.progress,
    el("div", { class: "workspace" }, [canvasArea, grip, side, rail]),
    el("div", { class: "statusbar" }, [nicheLabel, readout, parts.status]),
    parts.spoken);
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
  for (const select of [parts.metric, parts.gene, parts.chart]) select.addEventListener("change", () => showPickers(false));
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
  const sheetLayout = () => !wide.matches;
  // A window narrower than that breakpoint, or short, is compact in either
  // layout: the commands take one row, and the tools show one at a time.
  const compact = () => compactQuery.matches;
  // The help is a dialog, opened by a button at the end of the rail.
  const helpButton = el("button", { class: "rail-button help-button", type: "button", title: "Help",
    "aria-label": "Help", "aria-haspopup": "dialog" }, [icon(ICONS.help)]);
  rail.append(helpButton);
  helpButton.addEventListener("click", () => parts.help?.showModal());

  // The application fills the window below the site's header, and the page
  // does not scroll.  The chart fills its area, and its drawing takes the
  // area's shape, so that a pan or a zoom shows the chart to the area's edges.
  const fitWindow = () => {
    root.style.setProperty("--app-top", `${Math.round(root.getBoundingClientRect().top + window.scrollY)}px`);
  };
  fitWindow();
  window.addEventListener("resize", fitWindow);
  const fitChart = () => {
    const canvas = /** @type {HTMLCanvasElement|null} */ (parts.chartBox.querySelector("canvas.simplex"));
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
  /**
   * Show a chart view, and save it when the reader chose it.
   * @param {string} mode @param {boolean} [chosenByReader]
   */
  const setView = (mode, chosenByReader = false) => {
    const chosen = mode === "contour" ? "contour" : "cells";
    models.chart.set("mode", chosen);
    for (const b of viewButtons) b.setAttribute("aria-pressed", String(b.dataset.mode === chosen));
    if (chosenByReader) models.settings.set(VIEW_KEY, chosen);
  };
  for (const b of viewButtons) {
    b.addEventListener("click", (e) => { e.stopPropagation(); setView(b.dataset.mode ?? "cells", true); });
  }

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
  menuSurveys.addEventListener("click", () => { showMenu(false); setOverlay("surveys"); });
  menuDiagnostics.addEventListener("click", () => { showMenu(false); setOverlay("diagnostics"); });
  menuHelp.addEventListener("click", () => { showMenu(false); parts.help?.showModal(); });
  menuHelp.hidden = !parts.help;
  helpButton.hidden = !parts.help;
  menuSettings.addEventListener("click", () => { showMenu(false); setOverlay("settings"); });
  const statusbar = /** @type {HTMLElement} */ (root.querySelector(".statusbar"));
  /**
   * Fold the selects into the picker when they do not fit one row with the
   * actions, and always in a compact window.  The test lays the selects out
   * unfolded first, so that its answer does not depend on the state that it
   * sets.  The row wraps when an item starts below the bottom of the first.
   * The chart's select is narrower than its longest name, so its title holds
   * the name chosen.
   */
  const fitControls = () => {
    parts.chart.title = parts.chart.selectedOptions[0]?.textContent ?? "";
    if (compact()) {
      root.classList.add("folded");
      return;
    }
    root.classList.remove("folded");
    const boxes = [...Array.from(pickers.children), actions].map((e) => e.getBoundingClientRect()).filter((b) => b.width > 0);
    const firstBottom = Math.min(...boxes.map((b) => b.bottom));
    root.classList.toggle("folded", boxes.some((b) => b.top >= firstBottom - 1));
  };
  let fitPending = false;
  /** Fit the commands in the next frame. */
  const scheduleFit = () => {
    if (fitPending) return;
    fitPending = true;
    requestAnimationFrame(() => {
      fitPending = false;
      fitControls();
    });
  };
  // The row changes with the window's width, the selects' options (a new
  // data set or gene), the buttons shown (Restart and Download after a run)
  // and their labels.
  if (typeof ResizeObserver === "function") new ResizeObserver(scheduleFit).observe(root);
  new MutationObserver(scheduleFit).observe(controls,
    { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["hidden"] });
  parts.chart.addEventListener("change", scheduleFit);
  // The trace's deck, which the layout puts where it covers none of the
  // plot: in the trace's heading, or in the sheet's line.  It exists once
  // the trace widget is mounted, and the layout then moves it.
  /** @type {Element|null} */
  let traceDeck = null;
  const deck = () => (traceDeck ??= parts.traceBox.querySelector(".trace-deck"));
  const applyLayout = () => {
    root.dataset.layout = sheetLayout() ? "sheet" : "wide";
    root.dataset.compact = String(compact());
    showPickers(false);
    showMenu(false);
    fitControls();
    // The trace's deck: in the sheet's line in the sheet layout, else in the
    // trace's heading.
    const shownDeck = deck();
    if (shownDeck) {
      if (sheetLayout()) statusbar.insertBefore(shownDeck, readout);
      else tools.pin("trace").after(shownDeck);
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
  // In the sheet layout, the sheet's line names the niche whose trace shows,
  // in place of the readout, beside the trace's deck.
  new MutationObserver(() => {
    const shown = parts.traceBox.dataset.shown ?? "";
    nicheLabel.textContent = shown ? `Niche (${shown.replace(",", ", ")})` : "";
    if (shown) statusbar.dataset.niche = shown;
    else delete statusbar.dataset.niche;
  }).observe(parts.traceBox, { attributes: true, attributeFilter: ["data-shown"] });

  return {
    applyLayout, setView, showMenu, showColumn, setSheet, fitChart, setOverlay,
    /** The canvas area, which holds the chart. */
    canvasArea,
    /** The label of the picker, which names the address shown. */
    pickerLabel,
    /**
     * Show a selected niche or pin.  In the sheet layout it raises the
     * sheet, which shows its trace and its tree.  In a compact wide layout
     * it keeps the tool that is showing.  With no tool chosen yet, it shows
     * the tree.
     */
    reveal() {
      if (sheetLayout()) {
        setOverlay(null);
        setSheet("open");
      } else if (compact()) {
        if (tools.active() === null) tools.setActive("tree");
        showColumn(true);
      }
    },
    /**
     * Hear a press of a rail button, and give true when the layout handles
     * it.  The settings button shows the settings alone in the column, and a
     * second press, like the settings' close button, shows the other tools
     * again.  A press of another tool's button while the settings show
     * closes them first.  In a compact wide layout, a press of a tab shows
     * its tool, and a press of the tab that is showing hides the column.
     * The sheet layout has no tabs.
     * @param {string} id
     */
    onRail(id) {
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
    },
    /**
     * Hear a change of the open tools.  In a compact wide layout, the close
     * button of the showing tool hides the column.  A tool shown alone, in
     * either layout, ends with its close button, which the tools module
     * handles.
     * @param {Set<string>} open
     */
    onTools(open) {
      if (sheetLayout()) return;
      const active = tools.active();
      if (!compact() || active === null || open.has(active)) return;
      tools.open(active);
      showColumn(false);
    },
    /**
     * Hear the tool shown alone, set by the layout or ended by its close
     * button.  It marks the page for the layouts' styles.
     * @param {string|null} id
     */
    onAlone(id) {
      if (id === null) delete root.dataset.overlay;
      else root.dataset.overlay = id;
      settingsButton?.setAttribute("aria-expanded", String(id === "settings"));
    },
  };
}
