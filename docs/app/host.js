// What the browser benchmark can learn of the machine it runs on, and the
// records it writes, in the format of scripts/bench.py.
//
// Browsers hide much of this on purpose, to make fingerprinting harder: the
// user agent string is frozen or reduced, WebGPU's adapter information is
// coarse, and WebGL's renderer may be masked.  What can be read is read; the
// person who runs the benchmark fills in the rest, and every field says
// where it came from.

/** The version of the record format, as bench.SCHEMA. */
export const SCHEMA = 1;

/** The high-entropy client hints the benchmark asks for, where they exist. */
const HINTS = ["platform", "platformVersion", "architecture", "bitness", "model",
  "fullVersionList", "mobile", "formFactors"];

/**
 * The browser's name and version, from the client hints where they exist and
 * the user agent string otherwise.
 * @param {string} ua
 * @param {{brand: string, version: string}[]|null} [brands]
 * @returns {{name: string, version: string}}
 */
export function browserOf(ua, brands = null) {
  const known = ["Microsoft Edge", "Opera", "Brave", "Samsung Internet", "Google Chrome", "Chromium"];
  for (const name of known) {
    const hit = brands?.find((b) => b.brand === name);
    if (hit) return { name: name.replace(/^Google /, "").replace(/^Microsoft /, ""), version: hit.version };
  }
  /** @type {[RegExp, string][]} */
  const patterns = [[/Edg(?:A|iOS)?\/([\d.]+)/, "Edge"], [/OPR\/([\d.]+)/, "Opera"],
    [/SamsungBrowser\/([\d.]+)/, "Samsung Internet"], [/Firefox\/([\d.]+)/, "Firefox"],
    [/FxiOS\/([\d.]+)/, "Firefox"], [/CriOS\/([\d.]+)/, "Chrome"], [/Chrome\/([\d.]+)/, "Chrome"],
    [/Version\/([\d.]+).*Safari/, "Safari"]];
  for (const [pattern, name] of patterns) {
    const m = ua.match(pattern);
    if (m) return { name, version: m[1] };
  }
  return { name: "unknown browser", version: "" };
}

/**
 * The operating system and its version.  The client hints give the real
 * version; a user agent string may give a frozen one (macOS always says
 * 10.15.7), which is left out.
 * @param {string} ua
 * @param {{platform?: string, platformVersion?: string}|null} [hints]
 */
export function osOf(ua, hints = null) {
  if (hints?.platform) {
    const version = hints.platformVersion ?? "";
    if (hints.platform === "Windows") {
      // Windows 11 reports a platform version of 13 or more.
      return Number(version.split(".")[0]) >= 13 ? "Windows 11" : "Windows 10";
    }
    return `${hints.platform} ${version}`.trim();
  }
  const ios = ua.match(/(?:iPhone|iPad|iPod).* OS (\d+)[._](\d+)/);
  if (ios) return `iOS ${ios[1]}.${ios[2]}`;
  const android = ua.match(/Android (\d+(?:\.\d+)?)/);
  if (android) return `Android ${android[1]}`;
  if (/Windows NT/.test(ua)) return "Windows";
  if (/CrOS/.test(ua)) return "ChromeOS";
  if (/Macintosh|Mac OS X/.test(ua)) return "macOS";
  if (/Linux/.test(ua)) return "Linux";
  return "unknown OS";
}

/**
 * The graphics API a browser on this OS most likely runs WebGPU on.  No
 * browser says, so the record marks it as inferred.
 * @param {string} os
 */
export function inferredBackend(os) {
  if (/^(macOS|iOS)/.test(os)) return "Metal (inferred)";
  if (/^Windows/.test(os)) return "D3D12 (inferred)";
  if (/^(Android|Linux|ChromeOS)/.test(os)) return "Vulkan (inferred)";
  return null;
}

/**
 * The renderer that WebGL reports.  Chrome and Edge give the GPU's name;
 * Safari gives "Apple GPU"; Firefox gives a coarse name.
 * @returns {{vendor: string|null, renderer: string|null}}
 */
export function webglRenderer() {
  try {
    const canvas = document.createElement("canvas");
    const gl = /** @type {WebGLRenderingContext|null} */ (canvas.getContext("webgl"));
    if (!gl) return { vendor: null, renderer: null };
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    const out = {
      vendor: String(gl.getParameter(ext ? ext.UNMASKED_VENDOR_WEBGL : gl.VENDOR)),
      renderer: String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER)) };
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return out;
  } catch {
    return { vendor: null, renderer: null };
  }
}

/**
 * What this browser says of the machine.  The high-entropy client hints
 * (Chromium browsers) ask no permission, but a browser may refuse them.
 */
export async function hostInfo() {
  const nav = /** @type {any} */ (globalThis.navigator ?? {});
  /** @type {any} */
  let hints = null;
  try {
    hints = nav.userAgentData?.getHighEntropyValues
      ? await nav.userAgentData.getHighEntropyValues(HINTS) : null;
  } catch { hints = null; }
  const screen = /** @type {any} */ (globalThis.screen);
  return {
    ua: String(nav.userAgent ?? ""), hints,
    cores: nav.hardwareConcurrency ?? null,
    device_memory_gib: nav.deviceMemory ?? null,
    screen: screen ? { width: screen.width, height: screen.height,
      pixel_ratio: globalThis.devicePixelRatio ?? null } : null,
    webgl: typeof document === "undefined" ? { vendor: null, renderer: null } : webglRenderer(),
  };
}

/**
 * A WebGL renderer name worth offering as the GPU: not one of the masked
 * or generic names.
 * @param {string|null} renderer
 */
export function usefulRenderer(renderer) {
  if (!renderer) return null;
  if (/^(Apple GPU|WebKit WebGL|Mozilla|Generic Renderer)$/i.test(renderer)) return null;
  // ANGLE wraps the name: "ANGLE (Qualcomm, Adreno (TM) 740, OpenGL ES 3.2)".
  const angle = renderer.match(/^ANGLE \((?:[^,]+), (.+?)(?:, [^,]*)?\)$/);
  return (angle ? angle[1] : renderer).replace(/\s+Direct3D.*$/, "").trim();
}

/**
 * The machine field of every record of a browser run, as bench.machine,
 * with the browser's own fields.  host is always null: a record never names
 * a person's machine.
 * @param {{host: Awaited<ReturnType<typeof hostInfo>>, adapterInfo: any, limits: any,
 *   profile: any, user: Record<string, string>, bench: any}} parts
 */
export function machineOf({ host, adapterInfo, limits, profile, user, bench }) {
  const os = osOf(host.ua, host.hints);
  return {
    host: null, os, cpu: null, cpus: host.cores, memory_bytes: null,
    python: null, numpy: null, numba: null, wgpu: null, hifuku_installed: null,
    commit: bench.commit ?? null, dirty: bench.dirty ?? null,
    runtime: "browser",
    browser: { ...browserOf(host.ua, host.hints?.fullVersionList ?? null), ua: host.ua,
      hints: host.hints, device_memory_gib: host.device_memory_gib, screen: host.screen },
    adapter: {
      device: adapterInfo.device || null, vendor: adapterInfo.vendor || null,
      architecture: adapterInfo.architecture || null, description: adapterInfo.description || null,
      backend: inferredBackend(os),
      type: adapterInfo.isFallbackAdapter ? "CPU" : null,
      renderer: usefulRenderer(host.webgl.renderer), webgl: host.webgl,
      max_binding_bytes: limits.maxStorageBufferBindingSize ?? null,
      max_buffer_bytes: limits.maxBufferSize ?? null },
    cuda: null, user, profile,
  };
}

/**
 * The records of a run, as bench.run writes them.
 * @param {any} machine
 * @param {string} size
 * @param {{level: string, workload: string, status?: string, reason?: string,
 *   body?: any}[]} measurements
 */
export function recordsOf(machine, size, measurements) {
  const run = globalThis.crypto?.randomUUID?.().replaceAll("-", "")
    ?? Math.random().toString(16).slice(2);
  return measurements.map((m) => {
    const record = { schema: SCHEMA, run, time: new Date().toISOString(), machine,
      level: m.level, workload: m.workload, engine: "wgsl", params: {}, metric: null,
      unit: null, values: [], warmup: [], timing: null, status: m.status ?? "ok",
      ...(m.body ?? {}) };
    if (m.reason !== undefined) record.reason = m.reason;
    record.params = { ...record.params, size };
    return record;
  });
}

/** The format of a packed run, as bench.PACKED. */
export const PACKED = "hifuku-bench-run";

/**
 * One run's records as one JSON document, as bench.pack: schema, run and
 * machine once, then the measurements.
 * @param {any[]} records
 */
export function pack(records) {
  const [first] = records;
  return { format: PACKED, schema: first.schema, run: first.run, machine: first.machine,
    measurements: records.map(({ schema, run, machine, ...rest }) => rest) };
}

/** The GitHub issue form for a benchmark run. */
export const ISSUE_FORM = "https://github.com/ryneches/hifuku/issues/new?template=benchmark.yml";

/**
 * The link that opens the benchmark issue form with its text fields filled
 * in.  Issue forms take a text field's value from the query parameter named
 * by its id.  There is no labels parameter: GitHub refuses one from anyone
 * who may not label issues, and the form labels the issue itself.
 * @param {{device?: string, gpu?: string, browser?: string, os?: string, notes?: string}} fields
 */
export function issueUrl({ device = "", gpu = "", browser = "", os = "", notes = "" }) {
  const named = [device, gpu && `(${gpu})`].filter(Boolean).join(" ");
  const params = new URLSearchParams({
    title: `Benchmark: ${named || "a device"}${browser ? ` in ${browser}` : ""}`,
    device: named, browser: [browser, os].filter(Boolean).join(" on "), notes });
  return `${ISSUE_FORM}&${params}`;
}
