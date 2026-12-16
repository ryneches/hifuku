// The tests read the export that scripts/web_export.py writes.  It is not in
// the repository, so a missing export is said plainly.
import { existsSync } from "node:fs";
for (const path of ["../docs/app/data/probe.json", "./fixtures/setup.json"]) {
  if (!existsSync(new URL(path, import.meta.url))) {
    throw new Error("the browser export is missing: run `python scripts/web_export.py` " +
      "at the repository root first");
  }
}

// Dawn for Node, as navigator.gpu is in a browser.
import { create, globals } from "webgpu";
Object.assign(globalThis, globals);
if (!globalThis.navigator) Object.defineProperty(globalThis, "navigator", { value: {} });
Object.defineProperty(globalThis.navigator, "gpu", { value: create([]), configurable: true });

// happy-dom has no 2D canvas.  The widget tests check what a widget shows and
// publishes, not its pixels, so every drawing call is accepted and ignored.
if (typeof HTMLCanvasElement !== "undefined") {
  const sink = new Proxy({}, {
    get: (_target, name) => (name === "measureText" ? () => ({ width: 0 })
      : name === "canvas" ? undefined : () => {}),
    set: () => true,
  });
  HTMLCanvasElement.prototype.getContext = /** @type {any} */ (() => sink);
  // uPlot builds its paths as Path2D objects, which happy-dom also lacks.
  if (typeof globalThis.Path2D === "undefined") {
    globalThis.Path2D = /** @type {any} */ (class {
      moveTo() {} lineTo() {} rect() {} arc() {} closePath() {} bezierCurveTo() {} addPath() {}
    });
  }
}
