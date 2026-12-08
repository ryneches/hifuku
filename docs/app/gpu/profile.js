// The device profile in the browser: the probes of hifuku.wgsl.profile, which
// Python exports (profile.json), run on this browser's device and checked as
// profile.check checks them.  The result has the shape of profile.profile, so
// that a browser run and a native run read alike.

import { bytesOf, checkDigest, runKernel, variantSupport } from "./device.js";

/** @param {string} text */
const f32 = (text) => new Float32Array(bytesOf(text).buffer);
/** @param {string} text */
const f64 = (text) => new Float64Array(bytesOf(text).buffer);

/**
 * What the output of probe shows, as profile.check: for a behavior probe,
 * the outcome whose words it gave, or "other"; for a rule probe, the count
 * of results outside their interval and the worst error as a fraction of
 * the half-width of its interval.
 * @param {any} probe  one of profile.json's probes
 * @param {ArrayBuffer} raw
 * @returns {{outcome: string, words: number[]}|{violations: number, worst: number}}
 */
export function checkProbe(probe, raw) {
  if (probe.kind === "behavior") {
    const words = Array.from(new Uint32Array(raw));
    const outcome = Object.entries(probe.outcomes).find(([, want]) =>
      /** @type {number[]} */ (want).length === words.length
      && /** @type {number[]} */ (want).every((w, k) => w === words[k]));
    return { outcome: outcome ? outcome[0] : "other", words };
  }
  const got = probe.out === "f32" ? new Float32Array(raw) : new Int32Array(raw);
  const exact = f64(probe.exact);
  const lo = f64(probe.lo);
  const hi = f64(probe.hi);
  let violations = 0;
  let worst = 0;
  for (let k = 0; k < got.length; k++) {
    const g = got[k];
    if (g < lo[k] || g > hi[k]) violations++;
    const half = Math.max(exact[k] - lo[k], hi[k] - exact[k]);
    const error = Math.abs(g - exact[k]);
    const ratio = half > 0 ? error / half : (error === 0 ? 0 : Infinity);
    if (ratio > worst) worst = ratio;
  }
  return { violations, worst };
}

/**
 * Run one probe on device, and check it.
 * @param {GPUDevice} device
 * @param {any} probe
 */
export async function runProbe(device, probe) {
  await checkDigest(probe.source, probe.sha256, `the probe ${probe.name}`);
  const n = probe.count;
  const raw = await runKernel(device, probe.source, [f32(probe.x), f32(probe.y), f32(probe.z)],
    4 * n, Math.ceil(n / 64), null);
  return checkProbe(probe, raw);
}

/**
 * fused, unfused or mixed over the three fma probes, as profile.fma_summary.
 * @param {Record<string, string>} behavior
 */
export function fmaSummary(behavior) {
  const seen = new Set(["fma_expression", "fma_function", "fma_from_memory"]
    .filter((k) => k in behavior).map((k) => behavior[k]));
  return seen.size === 1 ? [...seen][0] : "mixed";
}

/**
 * kept, flushed or mixed over the subnormal probes, as profile.subnormal_summary.
 * @param {Record<string, string>} behavior
 */
export function subnormalSummary(behavior) {
  const seen = new Set(Object.entries(behavior)
    .filter(([k]) => k.startsWith("subnormal_")).map(([, v]) => v));
  return seen.size === 1 ? [...seen][0] : "mixed";
}

/**
 * The adapter's information, features and limits, as the browser gives them.
 * Browsers hide some of the information on purpose; what they hide is
 * absent or empty.
 * @param {GPUAdapter} adapter
 */
export function adapterDescription(adapter) {
  const info = /** @type {any} */ (adapter.info ?? {});
  /** @type {Record<string, any>} */
  const described = {};
  for (const key of ["vendor", "architecture", "device", "description",
    "subgroupMinSize", "subgroupMaxSize", "isFallbackAdapter"]) {
    if (info[key] !== undefined) described[key] = info[key];
  }
  /** @type {Record<string, number>} */
  const limits = {};
  // The limits are attributes of the prototype, which for...in reaches.
  for (const key in adapter.limits) {
    const value = /** @type {any} */ (adapter.limits)[key];
    if (typeof value === "number") limits[key] = value;
  }
  return { info: described, features: [...adapter.features].sort(), limits };
}

/**
 * The profile of this browser's device: the adapter, the behavior and rule
 * probes, and the support of each float-float variant.
 * @param {GPUDevice} device
 * @param {GPUAdapter} adapter
 * @param {any} probes  the contents of profile.json
 * @param {any} probe  the contents of probe.json
 * @param {(name: string) => void} [progress]  called before each probe
 */
export async function runProfile(device, adapter, probes, probe, progress) {
  /** @type {Record<string, string>} */
  const behavior = {};
  /** @type {Record<string, {violations: number, worst: number}>} */
  const rules = {};
  for (const p of probes.probes) {
    progress?.(p.name);
    const result = await runProbe(device, p);
    if ("outcome" in result) behavior[p.name] = result.outcome;
    else rules[p.name] = result;
  }
  progress?.("float-float variants");
  const variants = await variantSupport(device, probe);
  const chosen = Object.keys(variants).find((k) => variants[k] === "supported") ?? null;
  return { schema: 1, ...adapterDescription(adapter), runtime: "browser", behavior,
    summary: { rounding: behavior.rounding_add, fma: fmaSummary(behavior),
      subnormals: subnormalSummary(behavior),
      rules_met: Object.values(rules).every((r) => r.violations === 0) },
    rules, variants, chosen };
}
