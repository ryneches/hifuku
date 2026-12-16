// The page's source of time.  Code that measures time takes a clock as a
// parameter, so that a test passes its own and what the code records of time
// does not depend on how fast the machine is or how busy it is.

/**
 * A source of time: now() in milliseconds, and after(ms), a promise that
 * resolves once that many milliseconds have passed.
 * @typedef {{now: () => number, after: (ms: number) => Promise<void>}} Clock
 */

/** The page's clock. @type {Clock} */
export const SYSTEM_CLOCK = {
  now: () => performance.now(),
  after: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
};
