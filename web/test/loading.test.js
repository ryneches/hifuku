// @vitest-environment happy-dom
// The file intake of the application page (docs/app/loading.js), with a fake
// page, a fake chart model and no data set.
import { describe, expect, test } from "vitest";
import { createLoading } from "../../docs/app/loading.js";
import { SurveyStore } from "../../docs/app/store.js";

/**
 * A page intake whose page records each event that it gets.  welcome is the
 * page's welcome note, when it has one.
 * @param {{title: string, body: HTMLElement}|null} [welcome]
 */
function setup(welcome = null) {
  /** @type {any[]} */
  const events = [];
  /** @type {Record<string, any>} */
  const model = { layers: [] };
  const readout = document.createElement("div");
  const loading = createLoading({
    root: document.createElement("div"),
    page: () => ({ dispatch: (event) => { events.push(event); } }),
    nav: () => ({ dataset: null, loadFiles: async () => {} }),
    readout, announce: { urgent: () => {} },
    chart: { get: (name) => model[name], set: (name, value) => { model[name] = value; }, on: () => {} },
    framework: () => null, gene: document.createElement("select"), showMenu: () => {}, store: new SurveyStore(),
    welcome,
  });
  return { loading, events, model, readout };
}

describe("the file intake", () => {
  test("a drop of tree files adds their layers with no load of data, so a busy page takes it", async () => {
    const { loading, events, model, readout } = setup();
    await loading.openFiles([new File(["((a,b),c);\n((a,c),b);\n"], "trees.nwk")]);
    expect(events).toEqual([]);
    expect(model.layers.map((/** @type {any} */ l) => l.label)).toEqual(["trees.nwk"]);
    expect(readout.textContent).toMatch(/^trees\.nwk: 2 trees/);
  });

  test("the empty state shows the welcome's title and steps above its caption, and no welcome without a note", () => {
    const body = document.createElement("div");
    body.innerHTML = "<ol><li>Open your alignments.</li><li>Press Illuminate.</li></ol>";
    const { loading } = setup({ title: "Welcome to Hifuku", body });
    expect(Array.from(loading.emptyState.children, (c) => c.className)).toEqual(["empty-title", "empty-welcome",
      "empty-caption", "empty-actions"]);
    expect(loading.emptyState.querySelector(".empty-title")?.textContent).toBe("Welcome to Hifuku");
    expect(loading.emptyState.querySelectorAll(".empty-welcome li").length).toBe(2);
    expect(setup().loading.emptyState.querySelector(".empty-title")).toBeNull();
  });

  test("a drop that holds data files is a load of data", async () => {
    const { loading, events, model } = setup();
    await loading.openFiles([new File([">a\nAC\n"], "g1.fasta"), new File(["((a,b),c);"], "trees.nwk")]);
    expect(events.map((e) => [e.type, e.files.map((/** @type {any} */ f) => f.name)]))
      .toEqual([["OPEN_DATA", ["g1.fasta", "trees.nwk"]]]);
    expect(model.layers).toEqual([]);
  });

  test("the Examples button shows when the examples arrive, and each example button loads its example", () => {
    const { loading, events } = setup();
    const menu = document.createElement("div");
    menu.append(...loading.menuItems);
    const examplesMenu = /** @type {HTMLElement} */ (loading.emptyState.querySelector(".empty-menu"));
    expect(examplesMenu.hidden).toBe(true);
    loading.setExamples([]);
    expect(examplesMenu.hidden).toBe(true);
    const list = [{ key: "synthetic_2d", name: "Synthetic" }, { key: "ncldv_markers", name: "NCLDV" }];
    loading.setExamples(list);
    expect(examplesMenu.hidden).toBe(false);
    const names = (/** @type {Element} */ box) => Array.from(box.querySelectorAll("button"), (b) => b.textContent);
    expect(names(/** @type {Element} */ (loading.emptyState.querySelector(".empty-examples"))))
      .toEqual(["Synthetic", "NCLDV"]);
    expect(names(menu)).toEqual(["Open alignments…", "Synthetic", "NCLDV"]);
    // The examples given again take the place of the buttons, not join them.
    loading.setExamples(list);
    expect(names(menu)).toEqual(["Open alignments…", "Synthetic", "NCLDV"]);
    /** @type {HTMLButtonElement} */ (menu.querySelector('[data-example="ncldv_markers"]')).click();
    expect(events).toEqual([{ type: "OPEN_DATA", files: [], key: "ncldv_markers" }]);
  });
});
