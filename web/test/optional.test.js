import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { OPTIONAL_GROUPS, optional } from "./optional.js";

test("a group is on when the variable names it", () => {
  expect(optional("quartet_full", "quartet_full")).toBe(true);
  expect(optional("quartet_full", "bench,quartet_full")).toBe(true);
  expect(optional("quartet_full", " bench , quartet_full ")).toBe(true);
});

test("all turns every group on", () => {
  expect(optional("quartet_full", "all")).toBe(true);
});

test("a group is off when the list is empty or names others", () => {
  expect(optional("quartet_full", "")).toBe(false);
  expect(optional("quartet_full", "bench")).toBe(false);
});

test("an unknown group name is refused, in the list or in a test", () => {
  expect(() => optional("quartet_full", "quartet_full_extra")).toThrow(/quartet_full_extra/);
  expect(() => optional("quartet_full", "all,bogus")).toThrow(/bogus/);
  expect(() => optional("nosuchgroup", "")).toThrow(/nosuchgroup/);
  // The message lists the groups, as pytest --optional does.
  expect(() => optional("quartet_full", "bogus")).toThrow(/milestone/);
});

test("the groups are the list that the Python suite reads", () => {
  const file = JSON.parse(readFileSync(new URL("../../tests/optional_groups.json",
    import.meta.url), "utf8"));
  expect(OPTIONAL_GROUPS).toEqual(file);
  expect(Object.keys(OPTIONAL_GROUPS)).toContain("quartet_full");
});

test("the variable HIFUKU_OPTIONAL is the default source", () => {
  const before = process.env.HIFUKU_OPTIONAL;
  try {
    process.env.HIFUKU_OPTIONAL = "quartet_full";
    expect(optional("quartet_full")).toBe(true);
    expect(optional("bench")).toBe(false);
    process.env.HIFUKU_OPTIONAL = "all";
    expect(optional("bench")).toBe(true);
    delete process.env.HIFUKU_OPTIONAL;
    expect(optional("quartet_full")).toBe(false);
  } finally {
    if (before === undefined) delete process.env.HIFUKU_OPTIONAL;
    else process.env.HIFUKU_OPTIONAL = before;
  }
});
