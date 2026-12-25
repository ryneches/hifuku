// The refusals of a kept survey (docs/app/backend.js, docs/app/store.js): a
// saved state that another device or variant made, and a survey under charts
// other than its own.
import { expect, test } from "vitest";
import { READ_ONLY_NOTE, restoreRefusal } from "../../docs/app/backend.js";
import { attachRefusal, baseDigestOf } from "../../docs/app/store.js";
import { Session } from "../../docs/app/session.js";

/** @type {import("../../docs/app/backend.js").SavedStateHeader} */
const HEADER = { format: "hifuku-saved-state", version: 1,
  adapter: '["nvidia","blackwell","","NVIDIA GB10"]', arithmetic: "f32", walkers: 64, capacity: 4096,
  taskDigest: "task-a", frameworkDigest: "framework-a" };

/**
 * For each field: another value, and the words that a reason for it holds.
 * @type {Record<string, [string|number, RegExp]>}
 */
const CHANGES = {
  format: ["another-format", /format another-format.*format hifuku-saved-state/],
  version: [2, /version 2.*version 1/],
  adapter: ['["limits",268435456,134217728,32768,256]', /another GPU .*limits.*NVIDIA GB10/],
  arithmetic: ["ff", /arithmetic ff.*f32/],
  walkers: [32, /32 walkers.*64/],
  capacity: [2048, /pool capacity of 2048 .*4096/],
  taskDigest: ["task-b", /task digest task-b.*task-a/],
  frameworkDigest: ["framework-b", /framework digest framework-b.*framework-a/],
};

test("restoreRefusal gives null for equal headers, and for each field a reason that names it", () => {
  expect(restoreRefusal({ ...HEADER }, { ...HEADER })).toBeNull();
  expect(Object.keys(CHANGES)).toEqual(Object.keys(HEADER));
  for (const [field, [value, names]] of Object.entries(CHANGES)) {
    const reason = restoreRefusal({ ...HEADER, [field]: value }, { ...HEADER });
    expect(reason, field).toMatch(names);
    expect(reason?.endsWith(READ_ONLY_NOTE), field).toBe(true);
  }
});

test("restoreRefusal names the first field in its order when two fields differ", () => {
  const reason = restoreRefusal({ ...HEADER, walkers: 32, taskDigest: "task-b" }, { ...HEADER });
  expect(reason).toMatch(/walkers/);
  expect(reason).not.toMatch(/task digest/);
});

test("restoreRefusal gives the adapter identities as they are when their names read the same", () => {
  const saved = '["nvidia","","","GB10"]';
  const here = '["nvidia","GB10","",""]';
  const reason = restoreRefusal({ ...HEADER, adapter: saved }, { ...HEADER, adapter: here });
  expect(reason).toContain(`another GPU (${saved}). This page runs on ${here}.`);
});

test("baseDigestOf gives the base's digest for the base and for a chart framework made from it", () => {
  const base = { framework_digest: "base-a" };
  expect(baseDigestOf(base)).toBe("base-a");
  expect(baseDigestOf({ ...base, base, framework_digest: "chart-a" })).toBe("base-a");
});

test("attachRefusal names a different metric, data set or base framework digest, and accepts a match", () => {
  // A chart framework of withChart: its own digest includes the added chart.
  const framework = { framework_digest: "chart-a", base: { framework_digest: "base-a" } };
  /** @type {import("../../docs/app/store.js").SurveyEntry} */
  const entry = {
    address: { dataset: "set-a", metric: "branch_score", gene: "g", chart: "p+q+r" },
    frameworkDigest: "chart-a", framework, task: null, result: null,
    session: new Session(), view: null, saved: null, state: "paused", readOnly: null,
    runSettings: { budget: 1, tau: 0, halt: false }, raise: 0, seedUsed: null, fit: null, leg: 1,
  };
  /** @type {{dataset: string, metric: import("../../docs/app/store.js").Metric, baseDigest: string}} */
  const here = { dataset: "set-a", metric: "branch_score", baseDigest: "base-a" };
  expect(attachRefusal(entry, here)).toBeNull();
  expect(attachRefusal(entry, { ...here, dataset: "set-b" })).toMatch(/data set set-a.*set-b/);
  expect(attachRefusal(entry, { ...here, metric: "quartet" })).toMatch(/metric Branch score.*Quartet/);
  expect(attachRefusal(entry, { ...here, baseDigest: "base-b" }))
    .toMatch(/base framework digest base-a.*base-b/);
});
