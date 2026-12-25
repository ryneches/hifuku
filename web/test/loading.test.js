// @vitest-environment happy-dom
// The file intake of the application page (docs/app/loading.js), with a fake
// page, a fake chart model and no data set.
import { describe, expect, test } from "vitest";
import { createLoading } from "../../docs/app/loading.js";
import { SurveyStore } from "../../docs/app/store.js";

/** A page intake whose page records each event that it gets. */
function setup() {
  /** @type {any[]} */
  const events = [];
  /** @type {Record<string, any>} */
  const model = { layers: [] };
  const readout = document.createElement("div");
  const loading = createLoading({
    root: document.createElement("div"), examples: [],
    page: () => ({ dispatch: (event) => { events.push(event); } }),
    nav: () => ({ dataset: null, loadFiles: async () => {} }),
    readout, announce: { urgent: () => {} },
    chart: { get: (name) => model[name], set: (name, value) => { model[name] = value; }, on: () => {} },
    framework: () => null, gene: document.createElement("select"), showMenu: () => {}, store: new SurveyStore(),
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

  test("a drop that holds data files is a load of data", async () => {
    const { loading, events, model } = setup();
    await loading.openFiles([new File([">a\nAC\n"], "g1.fasta"), new File(["((a,b),c);"], "trees.nwk")]);
    expect(events.map((e) => [e.type, e.files.map((/** @type {any} */ f) => f.name)]))
      .toEqual([["OPEN_DATA", ["g1.fasta", "trees.nwk"]]]);
    expect(model.layers).toEqual([]);
  });
});
