// The page state of the application page, and the dispatch that moves it.
// The dispatch gives each event to the statechart (lifecycle.js), stores the
// next state, and gives each effect to its runner.  The runners do the
// asynchronous work and send the result events back through the dispatch.
import { initialState, transition } from "./lifecycle.js";

/** @typedef {import("./lifecycle.js").PageState} PageState */
/** @typedef {import("./lifecycle.js").PageEvent} PageEvent */
/** @typedef {import("./lifecycle.js").Effect} Effect */
/**
 * The runner of each kind of effect.  A runner gets its effect and the
 * dispatch.  A runner sends the result of its work as an event, also when
 * the work fails.
 * @typedef {{[K in Effect["kind"]]: (effect: Extract<Effect, {kind: K}>, dispatch: (event: PageEvent) => void)
 *   => void|Promise<void>}} Runners
 */

/**
 * Make the page state and its dispatch.  The dispatch runs each event to
 * completion.  An event that comes while another event runs waits in a
 * queue, and runs after it, in the order that it came.  The dispatch
 * stores the next state before it calls the runners of the effects.  When
 * a runner throws or gives a promise that rejects, the page writes the
 * error to the console and sends no event.  When the transition of an
 * event throws, the page writes the error to the console, drops the
 * event and goes on with the queue.  After the queue is empty, the
 * dispatch calls draw one time with the state.
 * @param {Runners} runners
 * @param {(state: PageState) => void} draw
 * @returns {{readonly state: PageState, dispatch(event: PageEvent): void}}
 */
export function createPage(runners, draw) {
  let state = initialState();
  /** @type {PageEvent[]} */
  const queue = [];
  let dispatching = false;

  /** @param {unknown} error @param {Effect} effect */
  const report = (error, effect) => console.error(`The runner of the effect ${effect.kind} failed:`, error);

  /** @param {PageEvent} event */
  function dispatch(event) {
    queue.push(event);
    if (dispatching) return;
    dispatching = true;
    try {
      while (queue.length > 0) {
        const event = /** @type {PageEvent} */ (queue.shift());
        /** @type {import("./lifecycle.js").Step} */
        let step;
        try {
          step = transition(state, event);
        } catch (error) {
          // The event is dropped, and the state stays as it was.
          console.error(`The page state could not take an event (${event?.type}):`, error);
          continue;
        }
        state = step.state;
        for (const effect of step.effects) {
          const runner = /** @type {(effect: Effect, dispatch: (event: PageEvent) => void) => void|Promise<void>} */ (
            runners[effect.kind]);
          try {
            const done = runner(effect, dispatch);
            if (done instanceof Promise) done.catch((error) => report(error, effect));
          } catch (error) {
            report(error, effect);
          }
        }
      }
    } finally {
      dispatching = false;
    }
    draw(state);
  }

  return { get state() { return state; }, dispatch };
}
