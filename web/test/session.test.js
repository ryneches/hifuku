import { expect, test } from "vitest";
import { cellsOf, readCheckpoint, Session } from "../../docs/app/session.js";

test("a session keeps each niche's trace and the run's trees, until it is reset", () => {
  const s = new Session();
  s.recordCheckpoint(64, new Map([["0,0", -10], ["0,1", -12]]));
  s.recordCheckpoint(128, new Map([["0,0", -9]]));
  expect(s.traceOf("0,0")).toEqual({ iters: [64, 128], logl: [-10, -9] });
  expect(s.traceOf("0,1")).toEqual({ iters: [64], logl: [-12] });
  s.finish([{ i: 0, j: 0, newick: "(a,b,c);" }], { gene: "geneA" });
  expect(s.treeOf("0,0")).toBe("(a,b,c);");
  expect(s.output).toEqual({ gene: "geneA" });

  s.reset();
  expect(s.traceOf("0,0")).toBeUndefined();
  expect(s.treeOf("0,0")).toBeUndefined();
  expect(s.output).toBeNull();
});

test("a session keeps the tree of each niche from each checkpoint where its elite changed", () => {
  const s = new Session();
  const first = new Map([["0,0", -10], ["0,1", -12]]);
  expect(s.changed(first)).toEqual(["0,0", "0,1"]);
  s.recordCheckpoint(64, first);
  s.recordTrees(64, new Map([["0,0", "(a,b,c);"], ["0,1", "(a,c,b);"]]));
  // At the next checkpoint only niche 0,0 improved.
  const second = new Map([["0,0", -9], ["0,1", -12]]);
  expect(s.changed(second)).toEqual(["0,0"]);
  s.recordCheckpoint(128, second);
  s.recordTrees(128, new Map([["0,0", "((a,b),c);"]]));
  expect(s.treeAt("0,0", 64)).toBe("(a,b,c);");
  expect(s.treeAt("0,0", 100)).toBe("(a,b,c);");
  expect(s.treeAt("0,0", 128)).toBe("((a,b),c);");
  expect(s.treeAt("0,1", 128)).toBe("(a,c,b);");
  expect(s.treeAt("0,0", 10)).toBeUndefined();
  expect(s.treeAt("5,5", 128)).toBeUndefined();
  s.reset();
  expect(s.treeAt("0,0", 128)).toBeUndefined();
});

test("a copy of a session is equal to it, and a change to the copy does not reach the session", () => {
  const s = new Session();
  s.recordCheckpoint(64, new Map([["0,0", -10]]));
  s.recordTrees(64, new Map([["0,0", "(a,b,c);"]]));
  s.finish([{ i: 0, j: 0, newick: "(a,b,c);" }], { gene: "geneA" });
  const c = s.copy();
  expect(c).toEqual(s);
  c.recordCheckpoint(128, new Map([["0,0", -9]]));
  c.recordTrees(128, new Map([["0,0", "((a,b),c);"]]));
  c.trees = new Map();
  c.output = null;
  expect(s.traceOf("0,0")).toEqual({ iters: [64], logl: [-10] });
  expect(s.history.get("0,0")).toEqual({ iters: [64], newick: ["(a,b,c);"] });
  expect(s.treeOf("0,0")).toBe("(a,b,c);");
  expect(s.output).toEqual({ gene: "geneA" });
});

test("an elite without a tree, after a lost device, has no tree", () => {
  const s = new Session();
  s.finish([{ i: 1, j: 2, newick: null }], null);
  expect(s.treeOf("1,2")).toBeUndefined();
});

test("a checkpoint read gives the filled niches, and reads the trees of the changed niches only", async () => {
  const s = new Session();
  s.recordCheckpoint(64, new Map([["-1,0", -10]]));
  // A 2 x 2 map at row 0, column 1, with one niche empty; nOff 1.
  const map = { r0: 0, c0: 1, rows: 2, cols: 2, values: Float64Array.from([-10, NaN, -12, -11]) };
  /** @type {string[][]} */
  const asked = [];
  const read = await readCheckpoint(s, map, 1, async (keys) => {
    asked.push(keys);
    return new Map(keys.map((k) => [k, `(${k});`]));
  });
  expect([...read.cells]).toEqual([-1, 0, 0, 0, 0, 1]);
  expect([...read.values]).toEqual([-10, -12, -11]);
  expect(cellsOf(map, 1).byKey).toEqual(read.byKey);
  expect(asked).toEqual([["0,0", "0,1"]]);
  s.recordRead(128, read);
  expect(s.traceOf("-1,0")).toEqual({ iters: [64, 128], logl: [-10, -10] });
  expect(s.history.get("0,1")).toEqual({ iters: [128], newick: ["(0,1);"] });
  const none = await readCheckpoint(s, map, 1, async () => { throw new Error("no niche changed"); });
  expect(none.trees).toBeNull();
});
