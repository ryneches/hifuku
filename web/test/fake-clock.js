// A clock for tests: time moves only when the test advances it, so what code
// records of time is exact and does not depend on the machine
// (docs/app/clock.js).

/** @returns {import("../../docs/app/clock.js").Clock & {advance(ms: number): void, readonly t: number}} */
export function fakeClock() {
  let t = 0;
  /** @type {{at: number, resolve: () => void}[]} */
  let waiting = [];
  return {
    get t() { return t; },
    now: () => t,
    after: (ms) => new Promise((resolve) => { waiting.push({ at: t + ms, resolve }); }),
    advance(ms) {
      t += ms;
      const due = waiting.filter((w) => w.at <= t);
      waiting = waiting.filter((w) => w.at > t);
      for (const w of due) w.resolve();
    },
  };
}
