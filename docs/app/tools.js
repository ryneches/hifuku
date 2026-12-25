// The tools of the application page: panels beside the chart, each opened
// and closed by a button on a rail.  Open panels stack in one column and
// share its height; with every panel closed, the chart takes the column's
// width.  The page remembers which panels are open.

/** The localStorage item that holds the ids of the open tools. */
export const OPEN_TOOLS_KEY = "hifuku.openTools";

/**
 * Icon paths on a 24-unit square.  The tree is drawn for Hifuku: a rooted
 * phylogram of four tips, ((A,B),(C,D)), with branches of unequal length,
 * in lines 2 units wide like the others.  The settings icon is drawn for
 * Hifuku too: three slider tracks, each with a knob at a different place.
 * The others are from Material Design Icons by Pictogrammers (Apache
 * License 2.0), as Material for MkDocs ships them.
 */
export const ICONS = {
  trace: "m16 11.78 4.24-7.33 1.73 1-5.23 9.05-6.51-3.75L5.46 19H22v2H2V3h2v14.54L9.5 8z",
  tree: "M2 11h5v2H2zM5 5h2v14H5zM5 5h7v2H5zM10 2h2v8h-2zM10 2h12v2H10zM10 8h7v2h-7zM5 17h10v2H5z"
    + "M13 14h2v8h-2zM13 14h6v2h-6zM13 20h9v2h-9z",
  diagnostics: "M12 2A10 10 0 0 0 2 12a10 10 0 0 0 10 10 10 10 0 0 0 10-10A10 10 0 0 0 12 2m0 2a8 8 0 0 1 8 8c0 2.4-1 4.5-2.7 6-1.4-1.3-3.3-2-5.3-2s-3.8.7-5.3 2C5 16.5 4 14.4 4 12a8 8 0 0 1 8-8m2 1.89c-.38.01-.74.26-.9.65l-1.29 3.23-.1.23c-.71.13-1.3.6-1.57 1.26-.41 1.03.09 2.19 1.12 2.6s2.19-.09 2.6-1.12c.26-.66.14-1.42-.29-1.98l.1-.26 1.29-3.21.01-.03c.2-.51-.05-1.09-.56-1.3-.13-.05-.26-.07-.41-.07M10 6a1 1 0 0 0-1 1 1 1 0 0 0 1 1 1 1 0 0 0 1-1 1 1 0 0 0-1-1M7 9a1 1 0 0 0-1 1 1 1 0 0 0 1 1 1 1 0 0 0 1-1 1 1 0 0 0-1-1m10 0a1 1 0 0 0-1 1 1 1 0 0 0 1 1 1 1 0 0 0 1-1 1 1 0 0 0-1-1",
  help: "M11 18h2v-2h-2zm1-16A10 10 0 0 0 2 12a10 10 0 0 0 10 10 10 10 0 0 0 10-10A10 10 0 0 0 12 2m0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8m0-14a4 4 0 0 0-4 4h2a2 2 0 0 1 2-2 2 2 0 0 1 2 2c0 2-3 1.75-3 5h2c0-2.25 3-2.5 3-5a4 4 0 0 0-4-4",
  settings: "M3 4h18v2H3zM3 11h18v2H3zM3 18h18v2H3zM7 2h4v6H7zM13 9h4v6h-4zM9 16h4v6H9z",
  // Material Design Icons' format-list-bulleted.
  surveys: "M7 5h14v2H7zm0 8v-2h14v2zM4 4.5A1.5 1.5 0 0 1 5.5 6 1.5 1.5 0 0 1 4 7.5 1.5 1.5 0 0 1 2.5 6 1.5 1.5 0 0 1 4 4.5m0 6A1.5 1.5 0 0 1 5.5 12 1.5 1.5 0 0 1 4 13.5 1.5 1.5 0 0 1 2.5 12 1.5 1.5 0 0 1 4 10.5M7 19v-2h14v2zm-3-2.5A1.5 1.5 0 0 1 5.5 18 1.5 1.5 0 0 1 4 19.5 1.5 1.5 0 0 1 2.5 18 1.5 1.5 0 0 1 4 16.5",
  close: "M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z",
};

/**
 * The tools that start open: those the storage names, when it names any
 * list, else the defaults.  An id the page does not have is dropped.
 * @param {Storage|null} storage
 * @param {string[]} ids  every tool of the page
 * @param {string[]} defaults
 * @returns {Set<string>}
 */
export function openAtStart(storage, ids, defaults) {
  let saved = null;
  try {
    saved = JSON.parse(storage?.getItem(OPEN_TOOLS_KEY) ?? "null");
  } catch {
    saved = null;
  }
  const list = Array.isArray(saved) ? saved : defaults;
  return new Set(list.filter((id) => ids.includes(id)));
}

/**
 * @param {Storage|null} storage
 * @param {Set<string>} open
 */
function remember(storage, open) {
  try {
    storage?.setItem(OPEN_TOOLS_KEY, JSON.stringify([...open]));
  } catch {
    // A blocked storage only forgets which tools were open.
  }
}

/** An icon of ICONS, as an SVG element. @param {string} path */
export function icon(path) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", path);
  svg.append(p);
  return svg;
}

/**
 * @param {string} tag
 * @param {Record<string, string>} [attrs]
 * @param {(Node|string)[]} [children]
 */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

/**
 * One tool: a panel with a heading, and a button on the rail.
 * @typedef {{id: string, title: string, icon: string, body: Node, extra?: Node[], grow?: boolean}} Tool
 */

/**
 * Build the panels of tools into column and their buttons into rail.  A
 * tool with grow takes a share of the column's spare height; the others
 * take the height of their content, up to a part of the column.
 *
 * One tool can also show alone (showAlone): its panel shows and the others
 * hide, and the open tools do not change, so that they show again when it
 * ends.  While a tool shows alone, its close button ends that, and does not
 * close it.  A layout can show some tools always (showAlways), whether they
 * are open or not, again without a change of the open tools.
 * @param {HTMLElement} rail
 * @param {HTMLElement} column
 * @param {Tool[]} tools
 * onPress, when given, hears a press of a rail button first, and returns
 * true when it has handled the press itself.  onAlone hears each change of
 * the tool that shows alone.
 * @param {{defaults: string[], storage?: Storage|null, onChange?: (open: Set<string>) => void,
 *   onPress?: (id: string) => boolean, onAlone?: (id: string|null) => void}} options
 */
export function createTools(rail, column, tools, { defaults, storage = globalThis.localStorage ?? null,
                                                    onChange = () => {}, onPress = () => false,
                                                    onAlone = () => {} }) {
  const open = openAtStart(storage, tools.map((t) => t.id), defaults);
  /** @type {string|null} */
  let active = null;
  /** The tool that shows alone, or null. @type {string|null} */
  let alone = null;
  /** The tools that show whether they are open or not, as a layout needs. @type {Set<string>} */
  let always = new Set();
  /** @type {Map<string, {panel: HTMLElement, button: HTMLElement, pin: HTMLElement}>} */
  const parts = new Map();
  for (const tool of tools) {
    const pin = el("span", { class: "pin" });
    const close = el("button", { class: "tool-close", type: "button", "aria-label": `Close ${tool.title.toLowerCase()}`,
      title: "Close" }, [icon(ICONS.close)]);
    const heading = el("h2", { class: "tool-title", id: `tool-${tool.id}` }, [tool.title]);
    const panel = el("section", { class: `tool tool-${tool.id}${tool.grow ? " grow" : ""}`,
      "aria-labelledby": `tool-${tool.id}` }, [
      el("div", { class: "tool-head" }, [heading, pin, ...(tool.extra ?? []), close]),
      el("div", { class: "tool-body" }, [tool.body])]);
    const button = el("button", { class: "rail-button", type: "button", title: tool.title,
      "aria-label": tool.title, "aria-controls": `panel-${tool.id}` }, [icon(tool.icon)]);
    panel.id = `panel-${tool.id}`;
    close.addEventListener("click", () => { if (alone === tool.id) api.showAlone(null); else api.close(tool.id); });
    button.addEventListener("click", () => { if (!onPress(tool.id)) api.toggle(tool.id); });
    column.append(panel);
    rail.append(button);
    parts.set(tool.id, { panel, button, pin });
  }
  const show = () => {
    for (const [id, { panel, button }] of parts) {
      const shown = alone !== null ? id === alone : open.has(id) || always.has(id);
      panel.hidden = !shown;
      button.setAttribute("aria-pressed", String(shown));
    }
    column.classList.toggle("empty", alone === null && open.size === 0 && always.size === 0);
  };
  const api = {
    /** @param {string} id */
    isOpen: (id) => open.has(id),
    /** @param {string} id */
    open(id) { if (!open.has(id)) { open.add(id); show(); remember(storage, open); onChange(open); } },
    /** @param {string} id */
    close(id) { if (open.delete(id)) { show(); remember(storage, open); onChange(open); } },
    /** @param {string} id */
    toggle(id) { if (open.has(id)) api.close(id); else api.open(id); },
    /**
     * Show one tool alone, or, with null, the open tools again.  The open
     * tools do not change.
     * @param {string|null} id
     */
    showAlone(id) {
      const next = id !== null && parts.has(id) ? id : null;
      if (next === alone) return;
      alone = next;
      show();
      onAlone(alone);
    },
    /** The tool that shows alone, or null. */
    alone: () => alone,
    /**
     * The tools that show whether they are open or not, for a layout that
     * always shows them; the open tools, which are saved, do not change.
     * @param {string[]} ids
     */
    showAlways(ids) {
      always = new Set(ids.filter((id) => parts.has(id)));
      show();
    },
    /** The label beside a tool's title, for what it shows. @param {string} id */
    pin: (id) => /** @type {HTMLElement} */ (parts.get(id)?.pin),
    /**
     * Mark one tool as the active one, or none: the tab that a layout of
     * one tool at a time shows.  Its panel and its button get the class
     * "active".
     * @param {string|null} id
     */
    setActive(id) {
      active = id !== null && parts.has(id) ? id : null;
      for (const [key, { panel, button }] of parts) {
        panel.classList.toggle("active", key === active);
        button.classList.toggle("active", key === active);
      }
    },
    /** The active tool, or null. */
    active: () => active,
    /** Draw the panels and the buttons from the open tools again. */
    refresh: () => show(),
    /** The tools that are open. */
    openIds: () => new Set(open),
  };
  show();
  return api;
}
