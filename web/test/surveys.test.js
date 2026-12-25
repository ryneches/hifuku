// @vitest-environment happy-dom
// The Surveys tool (docs/app/surveys.js): the rows of the kept surveys by
// data set, and the buttons of each row; and the menu of the downloads.
import { expect, test } from "vitest";
import { SurveySizes, createDownloadsMenu, createSurveysTool, downloadsView, stateLabel, surveysView }
  from "../../docs/app/surveys.js";
import { SurveyStore, datasetBytes, entryBytes, sizeOf, storeBytes } from "../../docs/app/store.js";
import { formatBytes } from "../../docs/app/diagnostics.js";
import { Session } from "../../docs/app/session.js";

/** @typedef {import("../../docs/app/store.js").Address} Address */
/** @typedef {import("../../docs/app/store.js").SurveyEntry} SurveyEntry */

/** @param {string} id @param {string} name */
const dataset = (id, name) => ({ id, key: id, name, files: [{ name: `${id}.fa`, bytes: new Uint8Array(4) }] });

/** The base framework of each data set and metric, as the store builds it. */
const BASES = { A: { framework_digest: "base-A", big: new Float64Array(100) }, B: { framework_digest: "base-B" } };

/**
 * A kept survey.  Its chart framework holds the base framework of its data
 * set, as withChart makes it.  The session has one trace for each niche of
 * filled.
 * @param {Address} address @param {string[]} filled @param {Partial<SurveyEntry>} [extra]
 * @returns {SurveyEntry}
 */
function entry(address, filled, extra = {}) {
  const session = new Session();
  session.recordCheckpoint(10, new Map(filled.map((key) => [key, -5])));
  const base = BASES[/** @type {"A"|"B"} */ (address.dataset)];
  return {
    address, frameworkDigest: "chart", framework: { framework_digest: "chart", base, extra: "abc" }, task: null,
    result: null, session, view: null, saved: null, state: "paused", readOnly: null,
    runSettings: { budget: 1, tau: 0, halt: false }, raise: 0, seedUsed: null, fit: null, leg: 1, ...extra,
  };
}

/** @param {string} dataset @param {"branch_score"|"quartet"} metric @param {string} gene @returns {Address} */
const at = (dataset, metric, gene) => ({ dataset, metric, gene, chart: "p+q+r" });

/** @param {any} stopReason */
const result = (stopReason) => /** @type {any} */ ({ stopReason });

/** The survey output of a session, with the trees of its elites. @param {(string|null)[]} trees */
const output = (trees) => ({ elites: trees.map((newick) => ({ newick })) });

/** A store of two data sets: A has two surveys and B has one. */
async function twoDatasets() {
  const store = new SurveyStore();
  store.addDataset(dataset("A", "Alpha"));
  store.addDataset(dataset("B", "Beta"));
  await store.frameworkOf("A", "branch_score", async () => BASES.A);
  await store.frameworkOf("B", "branch_score", async () => BASES.B);
  const paused = entry(at("A", "branch_score", "g1"), ["0,0", "0,1"]);
  paused.session.output = output(["(a,(b,c));", null]);
  const halted = entry(at("A", "branch_score", "g2"), ["1,1"], { state: "finished", result: result("halted") });
  halted.session.output = output(["(a,(b,c));"]);
  const lost = entry(at("B", "branch_score", "g1"), ["0,0", "1,0", "1,1"],
    { state: "ended", result: result("device-lost") });
  lost.session.output = output([null, null, null]);
  for (const e of [paused, halted, lost]) store.put(e);
  return { store, paused, halted, lost };
}

test("surveysView groups the store by data set with each row's label, elite count, state and size", async () => {
  const { store, paused, halted, lost } = await twoDatasets();
  const view = surveysView(store, paused.address);
  expect(view.groups.map((g) => [g.id, g.name])).toEqual([["A", "Alpha"], ["B", "Beta"]]);
  const rows = view.groups.flatMap((g) => g.rows);
  expect(rows.map((r) => [r.label, r.elites, r.state, r.active])).toEqual([
    ["Branch score · g1 · p+q+r", 2, "paused", true],
    ["Branch score · g2 · p+q+r", 1, "ended: halted", false],
    ["Branch score · g1 · p+q+r", 3, "ended: device lost", false],
  ]);
  expect(rows[0].address).toBe(paused.address);
  // A row's size leaves out the base framework of its data set, which the
  // chart framework holds.
  const seen = new Set();
  datasetBytes(/** @type {any} */ (store.dataset("A")), store, seen);
  expect(rows[0].bytes).toBe(entryBytes(paused, seen).total);
  expect(rows[0].bytes).toBeLessThan(entryBytes(paused).total - BASES.A.big.byteLength + 1);
  expect(view.totalBytes).toBe(storeBytes(store).total);
  expect([halted, lost].every((e) => store.get(e.address) === e)).toBe(true);
});

test("stateLabel names each state, and an ended survey by why it stopped", () => {
  const a = at("A", "branch_score", "g1");
  /** @param {Partial<SurveyEntry>} extra */
  const label = (extra) => stateLabel(entry(a, [], extra));
  expect(["running", "saving", "paused"].map((state) => label({ state: /** @type {any} */ (state) })))
    .toEqual(["running", "saving", "paused"]);
  expect(label({ state: "readonly", readOnly: "Another adapter." })).toBe("read-only");
  expect(label({ state: "finished", result: result("budget") })).toBe("ended: budget");
  expect(label({ state: "ended", result: result("no-keys") })).toBe("ended: no keys");
  // A survey whose leg failed has no result.
  expect(label({ state: "ended", result: null })).toBe("ended: failed");
});

test("a row's press goes to its address, and its buttons call the download and the layer", async () => {
  const { store, paused } = await twoDatasets();
  /** @type {any[][]} */
  const calls = [];
  const tool = createSurveysTool({
    onGo: (address) => calls.push(["go", address]),
    onDownload: (address, kind) => calls.push(["download", address, kind]),
    onLayer: (address) => calls.push(["layer", address]),
  });
  tool.render(surveysView(store, paused.address));
  const rows = Array.from(tool.element.querySelectorAll(".survey-row"));
  expect(rows).toHaveLength(3);
  const go = /** @type {HTMLButtonElement} */ (rows[0].querySelector("button.survey-go"));
  expect(go.getAttribute("aria-current")).toBe("true");
  expect(rows[1].querySelector("button.survey-go")?.hasAttribute("aria-current")).toBe(false);
  expect(go.textContent).toContain("Branch score · g1 · p+q+r");
  expect(go.textContent).toContain("2 elites");
  expect(go.textContent).toContain("paused");
  const [json, trees, layer] = Array.from(rows[0].querySelectorAll("button:not(.survey-go)"));
  expect([json.textContent, trees.textContent, layer.textContent]).toEqual(["JSON", "Trees", "Show as layer"]);
  go.click();
  /** @type {HTMLButtonElement} */ (json).click();
  /** @type {HTMLButtonElement} */ (trees).click();
  /** @type {HTMLButtonElement} */ (layer).click();
  expect(calls).toEqual([["go", paused.address], ["download", paused.address, "json"],
    ["download", paused.address, "newick"], ["layer", paused.address]]);
});

test("a button pressed after a second render acts on the row that the second render drew", async () => {
  const { store, paused } = await twoDatasets();
  /** @type {any[][]} */
  const calls = [];
  const tool = createSurveysTool({
    onGo: (address) => calls.push(["go", address]),
    onDownload: (address, kind) => calls.push(["download", address, kind]),
    onLayer: (address) => calls.push(["layer", address]),
  });
  tool.render(surveysView(store, paused.address));
  const json = /** @type {HTMLButtonElement} */ (tool.element.querySelector(".survey-row button:not(.survey-go)"));
  // The row at the same address is replaced by a survey of another size.
  const replaced = { ...paused, session: Object.assign(Object.create(Object.getPrototypeOf(paused.session)),
    paused.session) };
  store.put(replaced);
  const view = surveysView(store, paused.address);
  tool.render(view);
  json.click();
  expect(calls).toEqual([["download", replaced.address, "json"]]);
  expect(tool.element.querySelector(".survey-row button:not(.survey-go)")).toBe(json);
});

test("while an action is under way, the rows offer no go and no layer", async () => {
  const { store, paused } = await twoDatasets();
  const idle = surveysView(store, paused.address).groups[0].rows[0];
  expect(idle.canGo).toBe(true);
  expect(idle.canLayer).toBe(true);
  const busy = surveysView(store, paused.address, null, new SurveySizes(), true).groups[0].rows[0];
  expect([busy.canGo, busy.canLayer, busy.canDownload, busy.canTrees]).toEqual([false, false, true, true]);
  const tool = createSurveysTool({ onGo() {}, onDownload() {}, onLayer() {} });
  tool.render(surveysView(store, paused.address, null, new SurveySizes(), true));
  const row = /** @type {HTMLElement} */ (tool.element.querySelector(".survey-row"));
  const [go, , , layer] = Array.from(row.querySelectorAll("button"));
  expect([go.disabled, layer.disabled]).toEqual([true, true]);
  tool.render(surveysView(store, paused.address));
  expect([go.disabled, layer.disabled]).toEqual([false, false]);
});

test("a survey with no output offers no download, and a survey with no trees offers no layer", async () => {
  const { store, lost } = await twoDatasets();
  const running = entry(at("B", "quartet", "g2"), ["0,0"], { state: "running" });
  store.put(running);
  const rows = surveysView(store, null).groups[1].rows;
  expect(rows.map((r) => [r.state, r.canDownload, r.canTrees, r.canLayer])).toEqual([
    ["ended: device lost", true, false, false],
    ["running", false, false, false],
  ]);
  expect(rows[0].address).toBe(lost.address);
  const tool = createSurveysTool({ onGo: () => {}, onDownload: () => {}, onLayer: () => {} });
  tool.render(surveysView(store, null));
  const buttons = (/** @type {number} */ k) => Array.from(tool.element.querySelectorAll(".survey-row")[k]
    .querySelectorAll("button")).map((b) => /** @type {HTMLButtonElement} */ (b).disabled);
  expect(buttons(2)).toEqual([false, false, true, true]);
  expect(buttons(3)).toEqual([false, true, true, true]);
});

test("a survey refused at its own address offers only its download, and a read-only one offers all", async () => {
  const { store, paused } = await twoDatasets();
  const refused = entry(at("A", "branch_score", "g3"), ["0,0"],
    { framework: { framework_digest: "other", base: { framework_digest: "base-other" } } });
  refused.session.output = output(["(a,(b,c));"]);
  const readOnly = { ...paused, address: at("A", "branch_score", "g4"), state: /** @type {const} */ ("readonly"),
    readOnly: "This survey was saved on another adapter." };
  store.put(refused);
  store.put(readOnly);
  const rows = surveysView(store, null).groups[0].rows.slice(2);
  expect(rows.map((r) => [r.state, r.canGo, r.canDownload, r.canTrees, r.canLayer])).toEqual([
    ["refused", false, true, false, false],
    ["read-only", true, true, true, true],
  ]);
  /** @type {string[]} */
  const calls = [];
  const tool = createSurveysTool({ onGo: () => calls.push("go"), onDownload: () => {}, onLayer: () => {} });
  tool.render(surveysView(store, null));
  const row = tool.element.querySelectorAll(".survey-row")[2];
  const disabled = Array.from(row.querySelectorAll("button")).map((b) => /** @type {HTMLButtonElement} */ (b).disabled);
  expect(disabled).toEqual([true, false, true, true]);
  /** @type {HTMLButtonElement} */ (row.querySelector("button.survey-go")).click();
  expect(calls).toEqual([]);
});

test("a second view of an unchanged store counts only the entry of the leg that runs", async () => {
  const { store, paused } = await twoDatasets();
  const live = { ...paused, address: at("A", "quartet", "g1"), state: /** @type {const} */ ("running"),
    session: new Session() };
  live.session.recordCheckpoint(10, new Map([["2,2", -4]]));
  store.put(live);
  /** @type {any[]} */
  const counted = [];
  const sizes = new SurveySizes((value, seen) => { counted.push(value); return sizeOf(value, seen); });
  const leg = { state: /** @type {const} */ ("running"), result: null };
  // With no leg on the page, every entry is kept, and a second view counts nothing.
  surveysView(store, paused.address, null, sizes);
  counted.length = 0;
  surveysView(store, paused.address, null, sizes);
  expect(counted).toEqual([]);
  const first = surveysView(store, live.address, leg, sizes);
  expect(first.totalBytes).toBe(storeBytes(store).total);
  counted.length = 0;
  const second = surveysView(store, live.address, leg, sizes);
  // entryBytes counts four parts: the output, the history, the saved state
  // and the charts.  The live row and the total each count them once.
  const parts = [live.session.output, [live.session.traces, live.session.history, live.session.trees], live.saved,
    [live.framework, live.task]];
  expect(counted).toEqual([...parts, ...parts]);
  expect(second.totalBytes).toBe(storeBytes(store).total);
});

test("the cached total equals storeBytes when a survey joins the store and when one leaves it", async () => {
  const { store, halted } = await twoDatasets();
  const sizes = new SurveySizes();
  surveysView(store, null, null, sizes);
  // A survey that shares its output with a kept survey: the total counts the output once.
  const joined = entry(at("B", "quartet", "g3"), ["0,0"]);
  joined.session.output = halted.session.output;
  store.put(joined);
  await store.frameworkOf("A", "quartet", async () => ({ framework_digest: "base-Aq", n: new Float64Array(9) }));
  expect(surveysView(store, null, null, sizes).totalBytes).toBe(storeBytes(store).total);
  store.put({ ...halted, state: "ended", result: result("stopped") });
  expect(surveysView(store, null, null, sizes).totalBytes).toBe(storeBytes(store).total);
});

test("the cached input and output equal storeBytes, with a leg that runs and after a survey joins", async () => {
  const { store, halted, paused } = await twoDatasets();
  const sizes = new SurveySizes();
  expect(sizes.split(store, null)).toEqual(storeBytes(store));
  const live = { ...paused, state: /** @type {const} */ ("running") };
  store.put(live);
  expect(sizes.split(store, live)).toEqual(storeBytes(store));
  const joined = entry(at("B", "quartet", "g3"), ["0,0"]);
  joined.session.output = halted.session.output;
  store.put(joined);
  expect(sizes.split(store, live)).toEqual(storeBytes(store));
  // A data set and its framework that join after the first count are input.
  const before = sizes.split(store, live);
  store.addDataset(dataset("C", "Gamma"));
  await store.frameworkOf("C", "branch_score", async () => ({ framework_digest: "base-Cb", n: new Float64Array(5) }));
  const grown = sizes.split(store, live);
  expect(grown).toEqual(storeBytes(store));
  expect(grown.input).toBeGreaterThan(before.input);
  expect(grown.output).toBe(before.output);
});

test("the row of a leg that runs gives the page's state, and a failed leg reads as a kept one does", async () => {
  const { store, paused } = await twoDatasets();
  const live = { ...paused, state: /** @type {const} */ ("running") };
  store.put(live);
  /** @param {any} state @param {any} result */
  const label = (state, result) => surveysView(store, live.address, { state, result }).groups[0].rows[0].state;
  expect(label("stopping", null)).toBe("stopping");
  expect(label("paused", result("paused"))).toBe("paused");
  expect(label("finished", result("budget"))).toBe("ended: budget");
  expect(label("ended", null)).toBe("ended: failed");
  // With no leg on the page, the row gives the state that the store keeps.
  expect(surveysView(store, live.address).groups[0].rows[0].state).toBe("running");
});

test("a render that changes the elite count keeps the focus on the row's button", async () => {
  const { store, paused } = await twoDatasets();
  const tool = createSurveysTool({ onGo: () => {}, onDownload: () => {}, onLayer: () => {} });
  document.body.append(tool.element);
  tool.render(surveysView(store, paused.address));
  const go = /** @type {HTMLButtonElement} */ (tool.element.querySelector(".survey-row button.survey-go"));
  go.focus();
  expect(document.activeElement).toBe(go);
  const grown = entry(paused.address, ["0,0", "0,1", "0,2"]);
  grown.session.output = paused.session.output;
  store.put(grown);
  tool.render(surveysView(store, paused.address));
  expect(document.activeElement).toBe(go);
  expect(go.textContent).toContain("3 elites");
  expect(go.getAttribute("aria-current")).toBe("true");
  // The active row moves with the address shown.
  tool.render(surveysView(store, null));
  expect(go.hasAttribute("aria-current")).toBe(false);
  tool.element.remove();
});

test("the footer gives the total size", async () => {
  const { store } = await twoDatasets();
  const tool = createSurveysTool({ onGo: () => {}, onDownload: () => {}, onLayer: () => {} });
  const view = surveysView(store, null);
  tool.render(view);
  expect(tool.element.querySelector(".surveys-total")?.textContent).toBe(`Total ${formatBytes(view.totalBytes)}`);
  expect(view.totalBytes).toBeGreaterThan(0);
});

/** A store of two data sets, with a survey that its own address refuses. */
async function withRefused() {
  const two = await twoDatasets();
  const refused = entry(at("A", "branch_score", "g3"), ["0,0"],
    { framework: { framework_digest: "other", base: { framework_digest: "base-other" } } });
  refused.session.output = output(["(a,(b,c));"]);
  two.store.put(refused);
  return { ...two, refused };
}

test("downloadsView lists each data set's surveys with the downloads that each offers", async () => {
  const { store, paused, halted, lost, refused } = await withRefused();
  const empty = new SurveyStore();
  empty.addDataset(dataset("C", "Gamma"));
  expect(downloadsView(empty)).toEqual([]);
  const view = downloadsView(store);
  expect(view.map((g) => [g.id, g.name])).toEqual([["A", "Alpha"], ["B", "Beta"]]);
  expect(view.flatMap((g) => g.entries).map((e) => [e.address, e.label, e.canJson, e.canTrees])).toEqual([
    [paused.address, "Branch score · g1 · p+q+r", true, true],
    [halted.address, "Branch score · g2 · p+q+r", true, true],
    [refused.address, "Branch score · g3 · p+q+r", true, false],
    [lost.address, "Branch score · g1 · p+q+r", true, false],
  ]);
});

/**
 * The downloads menu of a store, in the document.
 * @param {SurveyStore} store
 */
function downloadsMenu(store) {
  /** @type {any[][]} */
  const calls = [];
  const downloads = createDownloadsMenu({ view: () => downloadsView(store),
    onDownload: (address, kind) => calls.push([address, kind]) });
  const outside = document.createElement("button");
  document.body.append(downloads.toggle, downloads.menu, outside);
  const items = () => /** @type {HTMLButtonElement[]} */ (Array.from(downloads.menu.querySelectorAll("[role=menuitem]")));
  /** @param {Element} target @param {string} key */
  const press = (target, key) => target.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
  const remove = () => { for (const n of [downloads.toggle, downloads.menu, outside]) n.remove(); };
  return { ...downloads, calls, outside, items, press, remove };
}

test("the downloads menu gives a group for each survey with its JSON and its trees", async () => {
  const { store, paused, refused } = await withRefused();
  const m = downloadsMenu(store);
  expect([m.toggle.textContent, m.toggle.getAttribute("aria-label"), m.toggle.getAttribute("aria-haspopup"),
    m.toggle.getAttribute("aria-expanded"), m.toggle.getAttribute("aria-controls")])
    .toEqual(["▾", "Downloads", "menu", "false", m.menu.id]);
  expect([m.menu.getAttribute("role"), m.menu.hidden]).toEqual(["menu", true]);
  m.toggle.click();
  expect([m.toggle.getAttribute("aria-expanded"), m.menu.hidden]).toEqual(["true", false]);
  const groups = Array.from(m.menu.querySelectorAll("[role=group]"));
  expect(groups.map((g) => g.getAttribute("aria-label"))).toEqual(["Alpha · Branch score · g1 · p+q+r",
    "Alpha · Branch score · g2 · p+q+r", "Alpha · Branch score · g3 · p+q+r", "Beta · Branch score · g1 · p+q+r"]);
  expect(Array.from(groups[0].querySelectorAll("[role=menuitem]"), (b) => b.textContent)).toEqual(["JSON", "Trees (Newick)"]);
  expect(m.items().map((b) => b.disabled)).toEqual([false, false, false, false, false, true, false, true]);
  // A press on the toggle puts the focus on the first item.
  expect(document.activeElement).toBe(m.items()[0]);
  m.items()[1].click();
  expect(m.calls).toEqual([[paused.address, "newick"]]);
  expect([m.menu.hidden, m.toggle.getAttribute("aria-expanded"), document.activeElement])
    .toEqual([true, "false", m.toggle]);
  m.toggle.click();
  m.items()[4].click();
  expect(m.calls.at(-1)).toEqual([refused.address, "json"]);
  // A click outside the menu closes it.
  m.toggle.click();
  m.outside.click();
  expect(m.menu.hidden).toBe(true);
  m.remove();
});

test("the downloads menu moves with the arrow keys over its enabled items, and Escape returns to the toggle", async () => {
  const { store } = await withRefused();
  const m = downloadsMenu(store);
  m.press(m.toggle, "ArrowDown");
  expect(m.menu.hidden).toBe(false);
  const items = m.items();
  expect(document.activeElement).toBe(items[0]);
  m.press(items[0], "ArrowDown");
  expect(document.activeElement).toBe(items[1]);
  // The disabled Trees (Newick) of the refused survey is skipped.
  m.press(items[1], "ArrowDown");
  m.press(items[2], "ArrowDown");
  m.press(items[3], "ArrowDown");
  m.press(items[4], "ArrowDown");
  expect(document.activeElement).toBe(items[6]);
  // The last enabled item goes on to the first.
  m.press(items[6], "ArrowDown");
  expect(document.activeElement).toBe(items[0]);
  m.press(items[0], "ArrowUp");
  expect(document.activeElement).toBe(items[6]);
  m.press(items[6], "Home");
  expect(document.activeElement).toBe(items[0]);
  m.press(items[0], "End");
  expect(document.activeElement).toBe(items[6]);
  expect(items.every((b) => b.tabIndex === -1)).toBe(true);
  m.press(items[6], "Escape");
  expect([m.menu.hidden, m.toggle.getAttribute("aria-expanded"), document.activeElement])
    .toEqual([true, "false", m.toggle]);
  // ArrowUp on the toggle opens the menu at its last enabled item.
  m.press(m.toggle, "ArrowUp");
  expect(document.activeElement).toBe(m.items()[6]);
  // Tab leaves the menu and closes it.
  m.press(m.items()[6], "Tab");
  expect(m.menu.hidden).toBe(true);
  m.remove();
});
