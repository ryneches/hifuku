import { expect, test } from "vitest";
import { Session } from "../../docs/app/session.js";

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

test("an elite without a tree, after a lost device, has no tree", () => {
  const s = new Session();
  s.finish([{ i: 1, j: 2, newick: null }], null);
  expect(s.treeOf("1,2")).toBeUndefined();
});
