// The data set identity and the survey store (docs/app/store.js).
import { expect, test } from "vitest";
import { SurveyStore, addressKey, datasetId, datasetBytes, entryBytes, liveEntry, newSurveyEntry, sizeOf, storeBytes }
  from "../../docs/app/store.js";
import { Session } from "../../docs/app/session.js";

const U = new TextEncoder();
/** @param {string} name @param {string} text */
const file = (name, text) => ({ name, bytes: U.encode(text) });

test("the same alignments in another order, with another extension or inside a folder, have one data set id", async () => {
  const one = await datasetId([file("b.fasta", ">x\nAC\n"), file("a.fasta", ">x\nGT\n")]);
  expect(await datasetId([file("a.fa", ">x\nGT\n"), file("b.fa", ">x\nAC\n")])).toBe(one);
  expect(await datasetId([file("x/a.fasta", ">x\nGT\n"), file("x/b.fasta", ">x\nAC\n")])).toBe(one);
  expect(await datasetId([file("a.fasta", ">x\nGT\n"), file("b.fasta", ">x\nAG\n")])).not.toBe(one);
  await expect(datasetId([file("a.fa", "x"), file("d/a.fasta", "y")])).rejects.toThrow(
    "two files would both be labeled a; rename one",
  );
});

/** @param {string} id @param {string} [name] */
const dataset = (id, name = id) => ({ id, key: id, name, files: [file(`${id}.fa`, ">x\nAC\n")] });
/** @param {string} dataset @param {string} [chart] @param {"branch_score"|"quartet"} [metric] @returns {import("../../docs/app/store.js").Address} */
const address = (dataset, chart = "p+q+r", metric = /** @type {"branch_score"} */ ("branch_score")) => ({ dataset, metric, gene: "g", chart });

/** @param {import("../../docs/app/store.js").Address} addr @param {object} [extra] @returns {import("../../docs/app/store.js").SurveyEntry} */
function entry(addr, extra = {}) {
  return {
    address: addr,
    frameworkDigest: "d",
    framework: { chart: addr.chart },
    task: null,
    result: null,
    session: new Session(),
    view: null,
    saved: null,
    state: /** @type {"ready"} */ ("ready"),
    readOnly: null,
    runSettings: { budget: 1, tau: 0, halt: false },
    raise: 0,
    seedUsed: null,
    fit: null,
    leg: 1,
    ...extra,
  };
}

test("reopening a held data set returns the kept one", () => {
  const store = new SurveyStore();
  const first = store.addDataset(dataset("A"));
  expect(first.added).toBe(true);
  const again = store.addDataset(dataset("A", "other name"));
  expect(again.added).toBe(false);
  expect(again.dataset).toBe(first.dataset);
});

test("a framework is built once for each data set and metric", async () => {
  const store = new SurveyStore();
  let builds = 0;
  const build = async () => ({ n: ++builds });
  await store.frameworkOf("A", "branch_score", build);
  await store.frameworkOf("A", "branch_score", build);
  await Promise.all([store.frameworkOf("A", "quartet", build), store.frameworkOf("A", "quartet", build)]);
  expect(builds).toBe(2);
  expect(store.hasFramework("A", "quartet")).toBe(true);
  expect(store.hasFramework("B", "quartet")).toBe(false);
});

test("a failed build is not kept, and the next call builds again", async () => {
  const store = new SurveyStore();
  let builds = 0;
  await expect(
    store.frameworkOf("A", "quartet", async () => {
      builds++;
      throw new Error("no");
    }),
  ).rejects.toThrow("no");
  expect(store.hasFramework("A", "quartet")).toBe(false);
  await store.frameworkOf("A", "quartet", async () => ++builds);
  expect(builds).toBe(2);
});

test("a return to a kept address runs no chart search and no chart framework again", async () => {
  const store = new SurveyStore();
  let builds = 0;
  let charts = 0;
  const makers = {
    build: async () => ({ n: ++builds }),
    chart: async (/** @type {any} */ base, /** @type {string[]} */ anchors) => ({ base, anchors, n: ++charts }),
  };
  const a = address("A", "p+q+r");
  const first = await store.visit(a, makers);
  expect(first.entry).toBeUndefined();
  expect(first.framework.anchors).toEqual(["p", "q", "r"]);
  const kept = entry(a, { framework: first.framework });
  store.put(kept);
  await store.visit(address("A", "p+q+s"), makers);
  const back = await store.visit(a, makers);
  expect(builds).toBe(1);
  expect(charts).toBe(2);
  expect(back.entry).toBe(kept);
  expect(back.framework).toBe(kept.framework);
});

test("groups list the data sets in the order opened, each with its surveys in the order made", () => {
  const store = new SurveyStore();
  store.addDataset(dataset("B"));
  store.addDataset(dataset("A"));
  const b1 = entry(address("B", "1"));
  const a1 = entry(address("A", "1"));
  const b2 = entry(address("B", "2"));
  store.put(b1);
  store.put(a1);
  store.put(b2);
  const replaced = entry(address("B", "1"));
  store.put(replaced);
  const groups = store.groups();
  expect(groups.map((g) => g.dataset.id)).toEqual(["B", "A"]);
  expect(groups[0].entries).toEqual([replaced, b2]);
  expect(groups[0].entries[0]).toBe(replaced);
  expect(groups[1].entries).toEqual([a1]);
  expect(store.get(address("B", "1"))).toBe(replaced);
  expect(addressKey(address("B", "1"))).toBe('["B","branch_score","g","1"]');
});

test("sizeOf counts typed arrays by bytes, strings by code units, and a shared object once", () => {
  expect(sizeOf(new Uint32Array(3))).toBe(12);
  expect(sizeOf(new ArrayBuffer(5))).toBe(5);
  expect(sizeOf("abc")).toBe(6);
  expect(sizeOf(1.5)).toBe(8);
  expect(sizeOf(true)).toBe(4);
  expect(sizeOf(7n)).toBe(8);
  expect(sizeOf([1, "a"])).toBe(10);
  expect(sizeOf({ ab: 1 })).toBe(4 + 8);
  expect(sizeOf(new Map([["k", new Uint8Array(4)]]))).toBe(2 + 4);
  expect(sizeOf(new Set([1, 2]))).toBe(16);
  const shared = new Float32Array(10);
  expect(sizeOf({ a: shared, b: shared })).toBe(2 + 40 + 2);
});

test("entryBytes and storeBytes add up their parts", () => {
  const store = new SurveyStore();
  const d = dataset("A");
  store.addDataset(d);
  const e = entry(address("A"), { saved: { buffers: { x: [{ offset: 0, words: new Uint32Array(4) }] } } });
  e.session.output = { blob: new Uint8Array(10) };
  e.session.traces.set("0,0", { iters: [1], logl: [2] });
  store.put(e);
  const eb = entryBytes(e);
  expect(eb.output).toBe(sizeOf(e.session.output));
  expect(eb.history).toBe(sizeOf([e.session.traces, e.session.history, e.session.trees]));
  expect(eb.saved).toBe(sizeOf(e.saved));
  expect(eb.charts).toBe(sizeOf([e.framework, e.task]));
  expect(eb.total).toBe(eb.output + eb.history + eb.saved + eb.charts);
  expect(eb.output).toBeGreaterThan(10);
  const db = datasetBytes(d, store);
  expect(db).toEqual({ alignments: d.files[0].bytes.byteLength, frameworks: 0, total: d.files[0].bytes.byteLength });
  const sb = storeBytes(store);
  expect(sb).toEqual({ input: db.total, output: eb.total, total: db.total + eb.total });
});

test("views on one buffer count that buffer once, and a small view counts the whole buffer", () => {
  const buf = new ArrayBuffer(16);
  expect(sizeOf({ a: new Float32Array(buf), b: new Uint8Array(buf) })).toBe(2 + 16 + 2);
  expect(sizeOf(new Uint8Array(buf, 0, 4))).toBe(16);
  expect(sizeOf([buf, new Uint8Array(buf)])).toBe(16);
});

test("sizeOf ends on a cycle", () => {
  /** @type {any} */
  const a = { next: null };
  a.next = a;
  expect(sizeOf(a)).toBe(2 * 4 + 0);
});

test("a rejected build reaches every caller that shares it", async () => {
  const store = new SurveyStore();
  let builds = 0;
  const build = async () => {
    builds++;
    throw new Error("no");
  };
  const results = await Promise.allSettled([
    store.frameworkOf("A", "quartet", build),
    store.frameworkOf("A", "quartet", build),
  ]);
  expect(results.map((r) => r.status)).toEqual(["rejected", "rejected"]);
  expect(builds).toBe(1);
  await expect(
    store.frameworkOf("A", "quartet", () => {
      throw new Error("sync");
    }),
  ).rejects.toThrow("sync");
  expect(store.hasFramework("A", "quartet")).toBe(false);
});

test("datasetBytes counts the built frameworks, and the chart count leaves out the base framework", async () => {
  const store = new SurveyStore();
  const d = dataset("A");
  store.addDataset(d);
  const base = { table: new Float32Array(25) };
  await store.frameworkOf("A", "branch_score", async () => base);
  expect(store.frameworksOf("A")).toEqual([base]);
  const db = datasetBytes(d, store);
  expect(db.frameworks).toBe(sizeOf([base]));
  expect(db.frameworks).toBeGreaterThan(100);
  const e = entry(address("A"), { framework: { base, own: new Uint8Array(8) } });
  store.put(e);
  const sb = storeBytes(store);
  expect(sb.output).toBe(entryBytes(e).total - db.frameworks);
});

test("a new survey's entry is running, holds the page's session, a copy of the run settings and its leg", () => {
  const session = new Session();
  const runSettings = { budget: 40, tau: 0.5, halt: true };
  const framework = { framework_digest: "f" };
  const e = newSurveyEntry({ address: address("A"), framework, session, runSettings, raise: 40, leg: 3 });
  expect(e.leg).toBe(3);
  expect(e.state).toBe("running");
  expect(e.session).toBe(session);
  expect(e.framework).toBe(framework);
  expect(e.frameworkDigest).toBe("f");
  expect([e.task, e.result, e.view, e.saved, e.readOnly, e.seedUsed, e.fit]).toEqual([null, null, null, null, null,
    null, null]);
  expect(e.runSettings).toEqual(runSettings);
  expect(e.runSettings).not.toBe(runSettings);
  expect(e.raise).toBe(40);
});

test("the live entry of a leg goes on in the kept entry or is a new entry, with the leg", () => {
  const session = new Session();
  const start = { address: address("A"), framework: { framework_digest: "new" }, session,
    runSettings: { budget: 40, tau: 0.5, halt: true }, raise: 40 };
  const kept = entry(address("A"), { framework: { framework_digest: "old" }, frameworkDigest: "old",
    task: { task_digest: "t" }, result: { elites: [] }, view: {}, saved: { header: {} }, state: "readonly",
    readOnly: "another walker count", fit: { m: 1 } });
  // A reopen keeps the result and the view of the kept entry.
  const reopened = liveEntry({ onKept: true, restart: false, leg: 2 }, kept, start);
  expect(reopened).toMatchObject({ frameworkDigest: "old", task: kept.task, result: kept.result, view: kept.view,
    saved: null, state: "running", readOnly: null, fit: kept.fit, leg: 2 });
  expect(reopened.session).toBe(session);
  // A Restart of the kept entry clears its result and its view.
  expect(liveEntry({ onKept: true, restart: true, leg: 2 }, kept, start)).toMatchObject({ frameworkDigest: "old",
    result: null, view: null, state: "running", leg: 2 });
  // A new entry has nothing of the entry at the address.
  expect(liveEntry({ onKept: false, restart: true, leg: 2 }, kept, start)).toEqual(newSurveyEntry({ ...start, leg: 2 }));
  expect(liveEntry({ onKept: true, restart: true, leg: 2 }, undefined, start))
    .toEqual(newSurveyEntry({ ...start, leg: 2 }));
});

test("a data set of no files has no id", async () => {
  await expect(datasetId([])).rejects.toThrow("a data set needs at least one alignment file");
});
