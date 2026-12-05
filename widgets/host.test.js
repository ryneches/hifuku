import { expect, test } from "vitest";
import { createModel, mount } from "./host.js";

test("a set fires the change event of its field, with the value", () => {
  const model = createModel({ n: 0 });
  /** @type {number[]} */
  const seen = [];
  model.on("change:n", () => seen.push(model.get("n")));
  model.set("n", 3);
  expect(seen).toEqual([3]);
});

test("off removes a listener", () => {
  const model = createModel({ n: 0 });
  /** @type {number[]} */
  const seen = [];
  const fn = () => seen.push(1);
  model.on("change:n", fn);
  model.off("change:n", fn);
  model.set("n", 1);
  expect(seen).toEqual([]);
});

test("messages pass both ways between the widget and the controller", () => {
  const model = createModel({});
  /** @type {any[]} */
  const toWidget = [];
  /** @type {any[]} */
  const toController = [];
  model.on("msg:custom", (/** @type {any} */ m) => toWidget.push(m));
  model.onMessage((/** @type {any} */ m) => toController.push(m));
  model.receive({ kind: "extend" });
  model.send({ kind: "ready" });
  expect(toWidget).toEqual([{ kind: "extend" }]);
  expect(toController).toEqual([{ kind: "ready" }]);
});

test("mount renders the widget and returns its cleanup", async () => {
  const model = createModel({});
  let cleaned = false;
  const widget = {
    render: (/** @type {{el: {textContent: string}}} */ { el }) => {
      el.textContent = "drawn";
      return () => { cleaned = true; };
    },
  };
  const el = { textContent: "" };
  const cleanup = await mount(widget, /** @type {any} */ (el), model);
  expect(el.textContent).toBe("drawn");
  cleanup();
  expect(cleaned).toBe(true);
});
