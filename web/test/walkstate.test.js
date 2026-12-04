import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { stateToNewick } from "../../docs/app/walkstate.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../fixtures/newick.json", import.meta.url), "utf8"));

test("a packed state writes Python's Newick", () => {
  expect(F.cases.length).toBeGreaterThan(0);
  for (const c of F.cases)
    expect(stateToNewick(Float32Array.from(c.state), c.canon, c.n_nodes, c.n_leaves)).toBe(c.newick);
});
