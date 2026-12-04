import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { landscapeRow } from "../../docs/app/landscape.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../fixtures/landscape.json", import.meta.url), "utf8"));

test("landscape rows equal Python's", () => {
  for (const c of F.cases)
    expect(landscapeRow(Int32Array.from(c.ij.flat()), Float64Array.from(c.logl), c.floor, F.constants))
      .toEqual(c.row);
});
