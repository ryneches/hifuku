// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { createLayout } from "../../docs/app/layout.js";
import { createTools, ICONS } from "../../docs/app/tools.js";

/**
 * A media query whose match the test sets.  set changes the match and
 * calls the change listeners, as a resize or a rotation of the window does.
 * @param {boolean} matches
 */
function query(matches) {
  /** @type {(() => void)[]} */
  const listeners = [];
  const q = {
    matches,
    /** @param {"change"} _type @param {() => void} listener */
    addEventListener(_type, listener) { listeners.push(listener); },
    /** @param {boolean} now */
    set(now) {
      q.matches = now;
      for (const listener of listeners) listener();
    },
  };
  return q;
}

/** @param {string} tag @param {string} [cls] */
const make = (tag, cls) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  return node;
};

const select = () => /** @type {HTMLSelectElement} */ (make("select"));

/** A model of a widget, held in a Map. */
function model() {
  /** @type {Map<string, any>} */
  const values = new Map();
  return { get: (/** @type {string} */ k) => values.get(k), set: (/** @type {string} */ k, /** @type {any} */ v) => { values.set(k, v); } };
}

/**
 * A page in a layout.  wide and compact are the matches of the layout's
 * media queries.
 * @param {boolean} wide @param {boolean} compact
 */
function page(wide, compact) {
  document.body.replaceChildren();
  const root = make("div", "hifuku-app");
  document.body.append(root);
  const rail = make("nav", "rail");
  const side = make("div", "side");
  /** @type {ReturnType<typeof createLayout>} */
  let layout;
  const tools = createTools(rail, side, ["trace", "tree", "surveys", "settings"].map((id) => ({
    id, title: id, icon: ICONS.help, body: document.createTextNode(id) })), {
    defaults: ["trace", "tree"], storage: null,
    onPress: (id) => layout.onRail(id), onChange: (open) => layout.onTools(open), onAlone: (id) => layout.onAlone(id) });
  /** @type {Map<string, string>} */
  const stored = new Map();
  const downloads = { toggle: make("button"), menu: make("div"), close() {} };
  const queries = { wide: query(wide), compact: query(compact) };
  layout = createLayout(root, tools, { chart: model(), settings: { get: (k) => stored.get(k) ?? null,
    set: (k, v) => { stored.set(k, v); } } }, {
    rail, side, wide: queries.wide, compact: queries.compact,
    metric: select(), gene: select(), chart: select(),
    go: make("button"), runToggle: make("button"), runPanel: make("div"),
    restart: /** @type {HTMLButtonElement} */ (make("button")), save: /** @type {HTMLButtonElement} */ (make("button")),
    downloads, progress: make("div"), readout: make("p", "readout"), status: make("p"), spoken: make("p"),
    genePin: make("span"), chartBox: make("div", "chart"), canvas: [], menuData: [], traceBox: make("div"),
    help: null });
  layout.applyLayout();
  const grip = /** @type {HTMLElement} */ (root.querySelector(".grip"));
  /** @param {string} id */
  const press = (id) => /** @type {HTMLElement} */ (rail.querySelector(`[aria-controls="panel-${id}"]`)).click();
  return { root, tools, side, grip, press, queries };
}

/**
 * A drag on a handle by a distance in pixels, upward when negative.
 * @param {HTMLElement} handle @param {number} by
 */
function drag(handle, by) {
  const start = new Event("touchstart");
  Object.defineProperty(start, "touches", { value: [{ clientY: 300 }] });
  const end = new Event("touchend");
  Object.defineProperty(end, "changedTouches", { value: [{ clientY: 300 + by }] });
  handle.dispatchEvent(start);
  handle.dispatchEvent(end);
}

describe("the layout", () => {
  it("the sheet steps between its heights and the rail opens one tool at a time", () => {
    // The sheet layout: the sheet rests, a tap raises and lowers it, and a
    // drag moves it one height, up to the top and down to the rest.
    const sheet = page(false, true);
    expect(sheet.root.dataset.layout).toBe("sheet");
    expect(sheet.root.dataset.sheet).toBe("rest");
    sheet.grip.click();
    expect(sheet.root.dataset.sheet).toBe("open");
    sheet.grip.click();
    expect(sheet.root.dataset.sheet).toBe("rest");
    drag(sheet.grip, -100);
    expect(sheet.root.dataset.sheet).toBe("open");
    drag(sheet.grip, -100);
    expect(sheet.root.dataset.sheet).toBe("open");
    drag(sheet.grip, 100);
    expect(sheet.root.dataset.sheet).toBe("rest");
    // A short drag does not move the sheet.
    drag(sheet.grip, -20);
    expect(sheet.root.dataset.sheet).toBe("rest");

    // A compact wide layout: a press of a tab shows its tool alone in the
    // column, and a press of the tab that shows hides the column.
    const wide = page(true, true);
    expect(wide.root.dataset.layout).toBe("wide");
    const active = () => Array.from(wide.side.querySelectorAll(".tool.active")).map((p) => p.id);
    wide.press("surveys");
    expect(wide.tools.active()).toBe("surveys");
    expect(active()).toEqual(["panel-surveys"]);
    expect(wide.root.classList.contains("tools-hidden")).toBe(false);
    wide.press("tree");
    expect(active()).toEqual(["panel-tree"]);
    wide.press("tree");
    expect(wide.root.classList.contains("tools-hidden")).toBe(true);
    // The settings show alone, and a second press shows the other tools again.
    wide.press("settings");
    expect(wide.tools.alone()).toBe("settings");
    expect(wide.root.dataset.overlay).toBe("settings");
    wide.press("settings");
    expect(wide.tools.alone()).toBe(null);
    expect(wide.root.dataset.overlay).toBeUndefined();
  });

  it("a change of the window lays the page out again", () => {
    // A wide window that is not compact shows every open tool.
    const { root, tools, queries } = page(true, false);
    expect(root.dataset.layout).toBe("wide");
    expect(root.dataset.compact).toBe("false");
    // The window turns upright and narrow: the sheet rests, with the trace
    // and the tree.
    queries.compact.set(true);
    queries.wide.set(false);
    expect(root.dataset.layout).toBe("sheet");
    expect(root.dataset.compact).toBe("true");
    expect(root.dataset.sheet).toBe("rest");
    // The window turns on its side: the wide layout shows the column of one
    // tool.
    queries.wide.set(true);
    expect(root.dataset.layout).toBe("wide");
    expect(root.classList.contains("tools-hidden")).toBe(false);
    expect(tools.active()).not.toBe(null);
  });
});
