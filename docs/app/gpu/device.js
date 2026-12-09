// The WebGPU device: adapter choice, pipelines, and the arithmetic self-test.
// Mirrors hifuku.wgsl.device and hifuku.wgsl.likelihood.choose_arithmetic.

/** Why WebGPU cannot run a survey here. */
export class GpuUnavailable extends Error {
  /**
   * @param {"no-webgpu"|"no-adapter"|"software-only"|"not-round-to-nearest"|"no-exact-arithmetic"} reason
   * @param {string} message
   */
  constructor(reason, message) {
    super(message);
    this.reason = reason;
  }
}

/**
 * True for an adapter that runs on the CPU.  Browsers mark one as a fallback
 * adapter; Dawn names llvmpipe, lavapipe or SwiftShader in its information.
 * @param {any} adapter
 */
export function isSoftware(adapter) {
  const info = adapter.info ?? {};
  const name = `${info.vendor ?? ""} ${info.device ?? ""} ${info.architecture ?? ""} ${info.description ?? ""}`;
  return Boolean(adapter.isFallbackAdapter || info.isFallbackAdapter || info.type === "cpu"
    || /llvmpipe|lavapipe|swiftshader/i.test(name));
}

/**
 * Open a device with the adapter's limits on a storage binding and on a
 * buffer, so that a survey sizes its walkers and its pool to the hardware.
 * lost resolves with a message when the device is lost.
 * @param {{allowSoftware?: boolean}} [options]
 * @returns {Promise<{device: GPUDevice, adapter: GPUAdapter, adapterInfo: GPUAdapterInfo, limits: GPUSupportedLimits, lost: Promise<string>}>}
 */
export async function openDevice({ allowSoftware = false } = {}) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) {
    throw new GpuUnavailable("no-webgpu",
      "This browser has no WebGPU. Recent Chrome, Edge and Safari have it; in Firefox, " +
      "set dom.webgpu.enabled to true in about:config. The page also needs to be served " +
      "over https or from localhost.");
  }
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new GpuUnavailable("no-adapter",
      "WebGPU found no graphics adapter. Hardware acceleration may be turned off in this " +
      "browser's settings, or the graphics driver may not be supported.");
  }
  if (isSoftware(adapter) && !allowSoftware) {
    throw new GpuUnavailable("software-only",
      "The only WebGPU adapter here runs on the CPU, which is too slow for a survey. " +
      "Turn on hardware acceleration in the browser's settings, or try another browser.");
  }
  const device = await adapter.requestDevice({ requiredLimits: {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize } });
  const lost = device.lost.then((info) => info.message || "the GPU device was lost");
  return { device, adapter, adapterInfo: adapter.info, limits: device.limits, lost };
}

/** @type {WeakMap<GPUDevice, Map<string, Promise<GPUComputePipeline>>>} */
const PIPELINES = new WeakMap();

/**
 * The compute pipeline of the entry point main of code, compiled once per
 * device.  A compilation error throws with the compiler's messages.
 * @param {GPUDevice} device
 * @param {string} code
 * @returns {Promise<GPUComputePipeline>}
 */
export function computePipeline(device, code) {
  let cache = PIPELINES.get(device);
  if (!cache) PIPELINES.set(device, (cache = new Map()));
  let pipeline = cache.get(code);
  if (!pipeline) {
    pipeline = (async () => {
      const module = device.createShaderModule({ code });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === "error");
      if (errors.length) {
        throw new Error(errors.map((m) => `line ${m.lineNum}: ${m.message}`).join("; "));
      }
      return device.createComputePipelineAsync({
        layout: "auto", compute: { module, entryPoint: "main" } });
    })();
    cache.set(code, pipeline);
  }
  return pipeline;
}

/**
 * The bind group that holds the runtime zero of the float-float library, at
 * the group index that the exported kernels declare.
 * @param {GPUDevice} device
 * @param {GPUComputePipeline} pipeline
 * @param {number} group
 */
export function runtimeGroup(device, pipeline, group) {
  const zero = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE });
  return device.createBindGroup({
    layout: pipeline.getBindGroupLayout(group),
    entries: [{ binding: 0, resource: { buffer: zero } }] });
}

/**
 * Run code once, and return its output, as device.run_kernel: the inputs at
 * bindings 0 to n - 1, the output at binding n.
 * @param {GPUDevice} device
 * @param {string} code
 * @param {ArrayBufferView[]} inputs
 * @param {number} outBytes
 * @param {number} workgroups
 * @param {number|null} group  the runtime zero's group, or null when the code needs none
 * @returns {Promise<ArrayBuffer>}
 */
export async function runKernel(device, code, inputs, outBytes, workgroups, group) {
  const pipeline = await computePipeline(device, code);
  const buffers = inputs.map((a) => {
    const b = device.createBuffer({ size: Math.max(4, a.byteLength), usage: GPUBufferUsage.STORAGE,
      mappedAtCreation: true });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    b.unmap();
    return b;
  });
  const output = device.createBuffer({ size: outBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const staging = device.createBuffer({ size: outBytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const io = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: [...buffers, output].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, io);
  if (group !== null) pass.setBindGroup(group, runtimeGroup(device, pipeline, group));
  pass.dispatchWorkgroups(workgroups);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, staging, 0, outBytes);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const bytes = staging.getMappedRange().slice(0);
  staging.unmap();
  for (const b of [...buffers, output, staging]) b.destroy();
  return bytes;
}

/**
 * Refuse a kernel source whose SHA-256 is not the digest it was exported with.
 * @param {string} text
 * @param {string} digest
 * @param {string} what
 */
export async function checkDigest(text, digest, what) {
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  const hex = Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
  if (hex !== digest) throw new Error(`the source of ${what} does not match its digest`);
}

/**
 * Bytes from base64.
 * @param {string} text
 */
export function bytesOf(text) {
  return Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
}

/** @param {string} text */
const floatsOf = (text) => new Float32Array(bytesOf(text).buffer);

/**
 * Whether this device fuses fma, as device.fused_fma: the residual of
 * (1 + 2^-12)^2 is 2^-24 when fma rounds once, and zero when it rounds twice.
 * @param {GPUDevice} device
 * @param {any} probe  the contents of probe.json
 */
export async function fusedFma(device, probe) {
  await checkDigest(probe.fma.source, probe.fma.sha256, "the fma probe");
  const raw = await runKernel(device, probe.fma.source, [Float32Array.from(probe.fma.factors)],
    4, 1, null);
  return new Float32Array(raw)[0] !== 0;
}

/**
 * Why a variant fails its checks on this device, or null, as self_test: its
 * TwoSum and TwoProduct must give the exact results the export holds, and
 * its product of site values must be within its bound on both inputs.
 * @param {GPUDevice} device
 * @param {any} probe  the contents of probe.json
 * @param {any} v  one of probe.variants
 * @returns {Promise<string|null>}
 */
export async function variantReason(device, probe, v) {
  const group = v.needs_runtime ? probe.runtime_group : null;
  const e = probe.error_free;
  await checkDigest(v.error_free_source, v.error_free_sha256, `the error-free check of ${v.name}`);
  const n = e.count;
  const got = new Float32Array(await runKernel(device, v.error_free_source,
    [floatsOf(e.a), floatsOf(e.b)], 16 * n, Math.ceil(n / 64), group));
  /** @type {string[]} */
  const inexact = [];
  /** @type {[string, number, string, string][]} */
  const checks = [["TwoSum", 0, "sum_hi", "sum_lo"], ["TwoProduct", 2, "product_hi", "product_lo"]];
  for (const [name, offset, high, low] of checks) {
    const hi = floatsOf(e[high]);
    const lo = floatsOf(e[low]);
    let bad = 0;
    for (let k = 0; k < n; k++) {
      if (got[4 * k + offset] !== hi[k] || got[4 * k + offset + 1] !== lo[k]) bad++;
    }
    if (bad) inexact.push(`${name} is inexact on ${bad} of ${n} pairs`);
  }
  if (inexact.length) return inexact.join("; ");
  await checkDigest(v.product_source, v.sha256, `the self-test of ${v.name}`);
  for (const input of probe.inputs) {
    const m = input.sites.length;
    const groups = Math.ceil(m / 64);
    const raw = await runKernel(device, v.product_source,
      [Float32Array.from(input.sites.flat()), Uint32Array.from(input.weights), Uint32Array.from([m])],
      16 * groups, groups, group);
    const f32 = new Float32Array(raw);
    const i32 = new Int32Array(raw);
    let total = 0;
    for (let g = 0; g < groups; g++) total += Math.log(f32[4 * g] + f32[4 * g + 1]);
    let exponent = 0;
    for (let g = 0; g < groups; g++) exponent += i32[4 * g + 2];
    total += exponent * Math.LN2;
    const off = Math.abs(total - input.want);
    if (!(off <= input.bound)) {
      return `on the ${input.name} input, the product differs from the host sum by ` +
        `${off.toExponential(3)}, past the bound of ${input.bound.toExponential(3)}`;
    }
  }
  return null;
}

/**
 * Whether the device rounds float32 addition to nearest, as rounds_to_nearest.
 * @param {GPUDevice} device
 * @param {any} probe  the contents of probe.json
 */
export async function roundsToNearest(device, probe) {
  const r = probe.rounding;
  await checkDigest(r.source, r.sha256, "the rounding probe");
  const raw = await runKernel(device, r.source, [Float32Array.from(r.addends)], 16, 1, null);
  const words = Array.from(new Uint32Array(raw));
  return words.every((w, k) => w === r.expected_words[k]);
}

/**
 * Each variant, mapped to "supported" or to why this device does not support
 * it, as likelihood.variant_support.  A variant that needs a fused fma is
 * refused on a device that does not fuse fma, without its checks, since the
 * checks are a sample and could pass by chance.  With first, the search
 * stops at the first supported variant.
 * @param {GPUDevice} device
 * @param {any} probe  the contents of probe.json
 * @param {{first?: boolean}} [options]
 * @returns {Promise<Record<string, string>>}
 */
export async function variantSupport(device, probe, { first = false } = {}) {
  if (probe.schema !== 2) throw new Error(`probe.json has schema ${probe.schema}; this page reads 2`);
  /** @type {Record<string, string>} */
  const support = {};
  if (!(await roundsToNearest(device, probe))) {
    for (const v of probe.variants) {
      support[v.name] = "float32 addition not rounded to nearest";
    }
    return support;
  }
  /** @type {boolean|null} */
  let fused = null;
  for (const v of probe.variants) {
    if (v.needs_fused_fma) {
      if (fused === null) fused = await fusedFma(device, probe);
      if (!fused) {
        support[v.name] = "fma not fused (TwoProduct requires it)";
        continue;
      }
    }
    try {
      support[v.name] = (await variantReason(device, probe, v)) ?? "supported";
    } catch (error) {
      support[v.name] = error instanceof Error ? error.message : String(error);
    }
    if (first && support[v.name] === "supported") break;
  }
  return support;
}

/**
 * The arithmetic variant of the float-float library that this device runs
 * exactly, as choose_arithmetic: the first variant the device supports.
 * @param {GPUDevice} device
 * @param {any} probe  the contents of probe.json
 * @returns {Promise<{name: string, needsRuntime: boolean, runtimeGroup: number}>}
 */
export async function chooseArithmetic(device, probe) {
  const support = await variantSupport(device, probe, { first: true });
  const chosen = probe.variants.find((/** @type {any} */ v) => support[v.name] === "supported");
  if (chosen) {
    return { name: chosen.name, needsRuntime: chosen.needs_runtime, runtimeGroup: probe.runtime_group };
  }
  if (Object.values(support).every((r) => r === "float32 addition not rounded to nearest")) {
    throw new GpuUnavailable("not-round-to-nearest",
      "This GPU does not round float32 addition to nearest, which the survey arithmetic needs.");
  }
  throw new GpuUnavailable("no-exact-arithmetic",
    "No float-float arithmetic is exact on this GPU. " +
    Object.entries(support).map(([name, reason]) => `${name}: ${reason}.`).join(" "));
}
