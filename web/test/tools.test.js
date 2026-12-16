// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { ICONS, OPEN_TOOLS_KEY, createTools, openAtStart } from "../../docs/app/tools.js";

/** A Storage held in a Map. */
function memory() {
  /** @type {Map<string, string>} */
  const items = new Map();
  return /** @type {Storage} */ (/** @type {unknown} */ ({
    getItem: (/** @type {string} */ k) => items.get(k) ?? null,
    setItem: (/** @type {string} */ k, /** @type {string} */ v) => { items.set(k, v); },
  }));
}

const IDS = ["trace", "tree", "help"];

/** @param {Storage} storage @param {(id: string) => boolean} [onPress] */
function dock(storage, onPress) {
  const rail = document.createElement("nav");
  const column = document.createElement("div");
  /** @type {Set<string>[]} */
  const changes = [];
  const tools = createTools(rail, column, IDS.map((id) => ({
    id, title: id[0].toUpperCase() + id.slice(1), icon: ICONS.help, body: document.createTextNode(id) })),
  { defaults: ["trace", "tree"], storage, onChange: (open) => changes.push(new Set(open)), onPress });
  const button = (/** @type {string} */ id) => /** @type {HTMLButtonElement} */ (
    rail.querySelector(`[aria-controls="panel-${id}"]`));
  const panel = (/** @type {string} */ id) => /** @type {HTMLElement} */ (column.querySelector(`#panel-${id}`));
  return { tools, rail, column, changes, button, panel };
}

describe("the tools at the start", () => {
  it("are the defaults until the page has stored a list", () => {
    expect(openAtStart(memory(), IDS, ["trace"])).toEqual(new Set(["trace"]));
    const stored = memory();
    stored.setItem(OPEN_TOOLS_KEY, JSON.stringify(["help", "gone"]));
    expect(openAtStart(stored, IDS, ["trace"])).toEqual(new Set(["help"]));
    stored.setItem(OPEN_TOOLS_KEY, "not json");
    expect(openAtStart(stored, IDS, ["trace"])).toEqual(new Set(["trace"]));
    expect(openAtStart(null, IDS, ["tree"])).toEqual(new Set(["tree"]));
  });
});

describe("the tool dock", () => {
  it("shows the open tools, lights their buttons, and remembers a change", () => {
    const storage = memory();
    const { button, panel, changes, column } = dock(storage);
    expect(panel("trace").hidden).toBe(false);
    expect(panel("help").hidden).toBe(true);
    expect(button("trace").getAttribute("aria-pressed")).toBe("true");
    expect(button("help").getAttribute("aria-pressed")).toBe("false");
    button("help").click();
    expect(panel("help").hidden).toBe(false);
    expect(JSON.parse(/** @type {string} */ (storage.getItem(OPEN_TOOLS_KEY)))).toEqual(["trace", "tree", "help"]);
    /** @type {HTMLButtonElement} */ (panel("trace").querySelector(".tool-close")).click();
    expect(panel("trace").hidden).toBe(true);
    expect(changes.map((c) => [...c].sort())).toEqual([["help", "trace", "tree"], ["help", "tree"]]);
    button("tree").click();
    button("help").click();
    expect(column.classList.contains("empty")).toBe(true);
  });

  it("lets the page handle a press of the rail first", () => {
    /** @type {string[]} */
    const pressed = [];
    const { button, panel } = dock(memory(), (id) => { pressed.push(id); return id === "trace"; });
    button("trace").click();
    expect(panel("trace").hidden).toBe(false);
    button("help").click();
    expect(panel("help").hidden).toBe(false);
    expect(pressed).toEqual(["trace", "help"]);
  });

  it("shows one tool alone without changing the open tools, and its close button ends that", () => {
    const storage = memory();
    const { tools, column, changes, button, panel } = dock(storage);
    tools.showAlone("help");
    expect([panel("trace").hidden, panel("tree").hidden, panel("help").hidden]).toEqual([true, true, false]);
    expect(button("help").getAttribute("aria-pressed")).toBe("true");
    expect(button("trace").getAttribute("aria-pressed")).toBe("false");
    expect(column.classList.contains("empty")).toBe(false);
    expect(tools.openIds()).toEqual(new Set(["trace", "tree"]));
    // The close button of the tool shown alone ends that, and closes nothing.
    /** @type {HTMLButtonElement} */ (panel("help").querySelector(".tool-close")).click();
    expect(tools.alone()).toBeNull();
    expect([panel("trace").hidden, panel("tree").hidden, panel("help").hidden]).toEqual([false, false, true]);
    expect(changes).toEqual([]);
    expect(storage.getItem(OPEN_TOOLS_KEY)).toBeNull();
  });

  it("shows the tools a layout always shows, without changing the open tools", () => {
    const storage = memory();
    const { tools, changes, panel } = dock(storage);
    tools.close("tree");
    changes.length = 0;
    tools.showAlways(["trace", "tree"]);
    expect([panel("trace").hidden, panel("tree").hidden, panel("help").hidden]).toEqual([false, false, true]);
    expect(tools.openIds()).toEqual(new Set(["trace"]));
    expect(changes).toEqual([]);
    // A tool shown alone still hides them; without the layout, the closed tree hides again.
    tools.showAlone("help");
    expect(panel("tree").hidden).toBe(true);
    tools.showAlone(null);
    tools.showAlways([]);
    expect([panel("trace").hidden, panel("tree").hidden]).toEqual([false, true]);
  });

  it("gives each tool a heading that labels its panel, and a label beside it", () => {
    const { tools, panel } = dock(memory());
    expect(panel("tree").getAttribute("aria-labelledby")).toBe("tool-tree");
    tools.pin("tree").textContent = "Niche (1, 2)";
    expect(panel("tree").querySelector(".tool-head")?.textContent).toContain("Niche (1, 2)");
  });
});
