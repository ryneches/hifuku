import { expect, test } from "vitest";
import { createAnnouncer } from "../../docs/app/announce.js";

/** A live region and a clock that the test moves. */
function setup() {
  const region = { textContent: "" };
  let t = 0;
  const announcer = createAnnouncer(/** @type {any} */ (region), { gapMs: 10000, clock: () => t });
  return { region, announcer, at: (/** @type {number} */ ms) => { t = ms; } };
}

test("progress is announced at most once in each interval of wall-clock time", () => {
  const { region, announcer, at } = setup();
  at(0);
  announcer.progress("checkpoint 1");
  expect(region.textContent).toBe("checkpoint 1");
  at(3000);
  announcer.progress("checkpoint 2");
  at(9999);
  announcer.progress("checkpoint 3");
  expect(region.textContent).toBe("checkpoint 1");
  at(10000);
  announcer.progress("checkpoint 4");
  expect(region.textContent).toBe("checkpoint 4");
});

test("a fast machine with many checkpoints a second gets no more announcements than a slow one", () => {
  const { region, announcer, at } = setup();
  /** @type {string[]} */
  const heard = [];
  for (let k = 0; k < 600; k++) {
    at(k * 50);                     // twenty checkpoints a second for thirty seconds
    const before = region.textContent;
    announcer.progress(`checkpoint ${k}`);
    if (region.textContent !== before) heard.push(region.textContent);
  }
  expect(heard.length).toBe(3);
});

test("an urgent message is announced at once, and starts the interval again", () => {
  const { region, announcer, at } = setup();
  at(0);
  announcer.progress("checkpoint 1");
  at(2000);
  announcer.urgent("Paused.");
  expect(region.textContent).toBe("Paused.");
  at(11000);
  announcer.progress("checkpoint 9");
  expect(region.textContent).toBe("Paused.");
  at(12000);
  announcer.progress("checkpoint 10");
  expect(region.textContent).toBe("checkpoint 10");
});

test("the same urgent text twice is announced twice", () => {
  const { region, announcer, at } = setup();
  at(0);
  announcer.urgent("Paused.");
  at(20000);
  announcer.urgent("Paused.");
  // A live region speaks a change of its text; the text is changed so that
  // the second message is a change.
  expect(region.textContent.trim()).toBe("Paused.");
  expect(region.textContent).not.toBe("Paused.");
});
