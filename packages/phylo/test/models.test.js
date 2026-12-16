// The published models and their resolution against hifuku.substitution and
// cli._resolve_model, from the fixture that scripts/phylo_conformance.py writes.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { frameworkModel, MODELS, resolveModel } from "@hifuku/phylo/models.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../conformance/models.json", import.meta.url), "utf8"));

describe("each model's parameters are substitution's, value for value", () => {
  for (const [name, m] of Object.entries(F.models)) {
    test(name, () => {
      expect(MODELS[name].exchangeabilities).toEqual(m.exchangeabilities);
      expect(MODELS[name].freqs).toEqual(m.freqs);
    });
  }
  test("there are no others", () => {
    expect(Object.keys(MODELS).sort()).toEqual(Object.keys(F.models).sort());
  });
});

test("resolveModel is cli._resolve_model", () => {
  for (const c of F.resolve) {
    const where = `${JSON.stringify(c.name)} ${c.seq_type}`;
    if (c.error) {
      expect(() => resolveModel(c.name, c.seq_type), where).toThrow(/unsupported model/);
      continue;
    }
    const r = resolveModel(c.name, c.seq_type);
    expect(r.label, where).toBe(c.label);
    expect(r.exchangeabilities, where).toEqual(c.exchangeabilities);
    expect(r.freqs, where).toEqual(c.freqs);
  }
});

test("a framework's label names its model by its first word", () => {
  expect(frameworkModel("lg (auto)").key).toBe("lg");
  expect(frameworkModel("jc69 (auto)").key).toBe("jc69");
  expect(frameworkModel("  wag").key).toBe("wag");
});
