import { expect, test } from "vitest";
import { optional } from "./optional.js";

test("a group is on when the variable names it", () => {
  expect(optional("quartet_full", "quartet_full")).toBe(true);
  expect(optional("quartet_full", "other,quartet_full")).toBe(true);
  expect(optional("quartet_full", " other , quartet_full ")).toBe(true);
});

test("all turns every group on", () => {
  expect(optional("quartet_full", "all")).toBe(true);
});

test("a group is off when the list is empty or names others", () => {
  expect(optional("quartet_full", "")).toBe(false);
  expect(optional("quartet_full", "other")).toBe(false);
  expect(optional("quartet_full", "quartet_full_extra")).toBe(false);
});

test("the variable HIFUKU_OPTIONAL is the default source", () => {
  const before = process.env.HIFUKU_OPTIONAL;
  try {
    process.env.HIFUKU_OPTIONAL = "quartet_full";
    expect(optional("quartet_full")).toBe(true);
    expect(optional("other")).toBe(false);
    process.env.HIFUKU_OPTIONAL = "all";
    expect(optional("other")).toBe(true);
    delete process.env.HIFUKU_OPTIONAL;
    expect(optional("quartet_full")).toBe(false);
  } finally {
    if (before === undefined) delete process.env.HIFUKU_OPTIONAL;
    else process.env.HIFUKU_OPTIONAL = before;
  }
});
