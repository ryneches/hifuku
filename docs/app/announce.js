// What a screen reader hears of a running survey.  The page writes messages
// to a polite live region.  Progress goes out at most once in each interval
// of wall-clock time, whatever the speed of the machine, so that a fast
// device does not send a stream of messages that overlap; a pause, the end
// of a run and an error go out at once.

/**
 * An announcer that writes to a live region.
 * @param {{textContent: string|null}} region  an element with aria-live
 * @param {{gapMs?: number, clock?: () => number}} [options]
 */
export function createAnnouncer(region, { gapMs = 10000, clock = () => performance.now() } = {}) {
  let last = -Infinity;
  /** @param {string} text */
  const say = (text) => {
    // A live region speaks a change of its text, so the same text again is
    // made a change by a space that is not read.
    region.textContent = region.textContent === text ? `${text} ` : text;
    last = clock();
  };
  return {
    /** A progress message, which goes out only when the interval has passed. @param {string} text */
    progress(text) {
      if (clock() - last >= gapMs) say(text);
    },
    /** A message that goes out at once, and starts the interval again. @param {string} text */
    urgent(text) {
      say(text);
    },
  };
}
