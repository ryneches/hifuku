// Dawn for Node, as navigator.gpu is in a browser.
import { create, globals } from "webgpu";
Object.assign(globalThis, globals);
if (!globalThis.navigator) Object.defineProperty(globalThis, "navigator", { value: {} });
Object.defineProperty(globalThis.navigator, "gpu", { value: create([]), configurable: true });
