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
  const named = (process.env.HIFUKU_OPTIONAL ?? "").split(",").map((s) => s.trim());
  expect(optional("quartet_full")).toBe(named.includes("quartet_full") || named.includes("all"));
});
