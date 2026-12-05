import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { channel } from "./link.js";

test("subscribers of one group receive its events, and no other group's", () => {
  /** @type {any[]} */
  const a = [];
  /** @type {any[]} */
  const b = [];
  const offA = channel("group-a").subscribe((e) => a.push(e));
  const offB = channel("group-b").subscribe((e) => b.push(e));
  channel("group-a").publish({ kind: "hover", key: "1,2" });
  expect(a).toEqual([{ kind: "hover", key: "1,2" }]);
  expect(b).toEqual([]);
  offA();
  offB();
});

test("an unsubscribed listener receives nothing more", () => {
  /** @type {any[]} */
  const seen = [];
  const off = channel("g").subscribe((e) => seen.push(e));
  off();
  channel("g").publish({ kind: "select", key: "x" });
  expect(seen).toEqual([]);
});

test("a second copy of the code finds the same registry", () => {
  const text = readFileSync(new URL("./link.js", import.meta.url), "utf8");
  const block = text.slice(text.indexOf("// link begin"), text.indexOf("// link end"));
  const copy = new Function(`${block}; return channel;`)();
  /** @type {any[]} */
  const seen = [];
  const off = channel("shared").subscribe((e) => seen.push(e));
  copy("shared").publish({ kind: "hover", key: "k" });
  expect(seen).toEqual([{ kind: "hover", key: "k" }]);
  off();
});
