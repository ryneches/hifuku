// A host for anywidget front-end modules on a static page.  A widget gets a
// model with the methods that anywidget's model has, and the page's code
// sets the model's fields as Python does in a notebook.

/**
 * A model with the given fields.
 * @param {Record<string, any>} fields
 */
export function createModel(fields) {
  const values = new Map(Object.entries(fields));
  /** @type {Map<string, Set<Function>>} */
  const listeners = new Map();
  /** @type {Set<Function>} */
  const controller = new Set();
  /** @param {string} event @param {any[]} args */
  const emit = (event, ...args) => {
    for (const fn of [...(listeners.get(event) ?? [])]) fn(...args);
  };
  return {
    /** @param {string} name */
    get: (name) => values.get(name),
    /** @param {string} name @param {any} value */
    set(name, value) {
      values.set(name, value);
      emit(`change:${name}`, value);
    },
    /** @param {string} event @param {Function} fn */
    on(event, fn) {
      if (!listeners.has(event)) listeners.set(event, new Set());
      /** @type {Set<Function>} */ (listeners.get(event)).add(fn);
    },
    /** @param {string} event @param {Function} fn */
    off(event, fn) {
      listeners.get(event)?.delete(fn);
    },
    /** A page has no other side to send changes to. */
    save_changes() {},
    /** A message from the widget to the controller. @param {any} msg */
    send(msg) {
      for (const fn of [...controller]) fn(msg);
    },
    /** A message from the controller to the widget. @param {any} msg */
    receive(msg) {
      emit("msg:custom", msg);
    },
    /** Receive the widget's messages. @param {Function} fn */
    onMessage(fn) {
      controller.add(fn);
    },
  };
}

/** @typedef {ReturnType<typeof createModel>} HostModel */

/**
 * Render a widget into el, and return its cleanup.
 * @param {{render: Function}} widget  a module's default export
 * @param {HTMLElement} el
 * @param {HostModel} model
 * @returns {Promise<() => void>}
 */
export async function mount(widget, el, model) {
  const cleanup = await widget.render({ model, el });
  return typeof cleanup === "function" ? cleanup : () => {};
}
