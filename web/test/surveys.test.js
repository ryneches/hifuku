// @vitest-environment happy-dom
// The Surveys tool (docs/app/surveys.js): the rows of the kept surveys by
// data set, and the buttons of each row.
import { expect, test } from "vitest";
import { createSurveysTool, stateLabel, surveysView } from "../../docs/app/surveys.js";
import { SurveyStore, datasetBytes, entryBytes, storeBytes } from "../../docs/app/store.js";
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
    runSettings: { budget: 1, tau: 0, halt: false }, raise: 0, seedUsed: null, fit: null, ...extra,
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
  const [json, layer] = Array.from(rows[0].querySelectorAll("button:not(.survey-go)"));
  expect([json.textContent, layer.textContent]).toEqual(["JSON", "Show as layer"]);
  go.click();
  /** @type {HTMLButtonElement} */ (json).click();
  /** @type {HTMLButtonElement} */ (layer).click();
  expect(calls).toEqual([["go", paused.address], ["download", paused.address, "json"], ["layer", paused.address]]);
});

test("a survey with no output offers no download, and a survey with no trees offers no layer", async () => {
  const { store, lost } = await twoDatasets();
  const running = entry(at("B", "quartet", "g2"), ["0,0"], { state: "running" });
  store.put(running);
  const rows = surveysView(store, null).groups[1].rows;
  expect(rows.map((r) => [r.state, r.canDownload, r.canLayer])).toEqual([
    ["ended: device lost", true, false],
    ["running", false, false],
  ]);
  expect(rows[0].address).toBe(lost.address);
  const tool = createSurveysTool({ onGo: () => {}, onDownload: () => {}, onLayer: () => {} });
  tool.render(surveysView(store, null));
  const buttons = (/** @type {number} */ k) => Array.from(tool.element.querySelectorAll(".survey-row")[k]
    .querySelectorAll("button")).map((b) => /** @type {HTMLButtonElement} */ (b).disabled);
  expect(buttons(2)).toEqual([false, false, true]);
  expect(buttons(3)).toEqual([false, true, true]);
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
  expect(rows.map((r) => [r.state, r.canGo, r.canDownload, r.canLayer])).toEqual([
    ["refused", false, true, false],
    ["read-only", true, true, true],
  ]);
  /** @type {string[]} */
  const calls = [];
  const tool = createSurveysTool({ onGo: () => calls.push("go"), onDownload: () => {}, onLayer: () => {} });
  tool.render(surveysView(store, null));
  const row = tool.element.querySelectorAll(".survey-row")[2];
  const disabled = Array.from(row.querySelectorAll("button")).map((b) => /** @type {HTMLButtonElement} */ (b).disabled);
  expect(disabled).toEqual([true, false, true]);
  /** @type {HTMLButtonElement} */ (row.querySelector("button.survey-go")).click();
  expect(calls).toEqual([]);
});

test("the footer gives the total size", async () => {
  const { store } = await twoDatasets();
  const tool = createSurveysTool({ onGo: () => {}, onDownload: () => {}, onLayer: () => {} });
  const view = surveysView(store, null);
  tool.render(view);
  expect(tool.element.querySelector(".surveys-total")?.textContent).toBe(`Total ${formatBytes(view.totalBytes)}`);
  expect(view.totalBytes).toBeGreaterThan(0);
});
