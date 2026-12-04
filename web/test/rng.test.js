import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { Pcg64 } from "../../docs/app/rng.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../fixtures/rng.json", import.meta.url), "utf8"));

test("draws and state match numpy bit for bit", () => {
  for (const c of F.cases) {
    const g = new Pcg64(c.initial);
    for (const block of c.blocks)
      expect(Array.from(g.drawMany(block.n, block.draws.length))).toEqual(block.draws);
    expect(g.state).toEqual(c.final);
  }
});
