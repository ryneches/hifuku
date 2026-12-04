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
 * Open a device with the default limits, which the exported surveys are
 * sized to.  lost resolves with a message when the device is lost.
 * @param {{allowSoftware?: boolean}} [options]
 * @returns {Promise<{device: GPUDevice, adapterInfo: GPUAdapterInfo, limits: GPUSupportedLimits, lost: Promise<string>}>}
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
  const device = await adapter.requestDevice({ requiredLimits: {} });
  const lost = device.lost.then((info) => info.message || "the GPU device was lost");
  return { device, adapterInfo: adapter.info, limits: device.limits, lost };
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
 * The arithmetic variant of the float-float library that this device runs
 * exactly, as choose_arithmetic: the device must round to nearest, and the
 * first variant whose product kernel is within its bound is chosen.
 * @param {GPUDevice} device
 * @param {any} probe  the contents of probe.json
 * @returns {Promise<{name: string, needsRuntime: boolean, runtimeGroup: number}>}
 */
export async function chooseArithmetic(device, probe) {
  const group = probe.runtime_group;
  const r = probe.rounding;
  await checkDigest(r.source, r.sha256, "the rounding probe");
  const raw = await runKernel(device, r.source, [Float32Array.from(r.addends)], 16, 1, null);
  const words = Array.from(new Uint32Array(raw));
  if (words.some((w, k) => w !== r.expected_words[k])) {
    throw new GpuUnavailable("not-round-to-nearest",
      "This GPU does not round float32 addition to nearest, which the survey arithmetic needs.");
  }
  /** @type {string[]} */
  const reasons = [];
  for (const v of probe.variants) {
    await checkDigest(v.product_source, v.sha256, `the self-test of ${v.name}`);
    try {
      const n = v.sites.length;
      const groups = Math.ceil(n / 64);
      const raw = await runKernel(device, v.product_source,
        [Float32Array.from(v.sites.flat()), Uint32Array.from(v.weights), Uint32Array.from([n])],
        16 * groups, groups, v.needs_runtime ? group : null);
      const f32 = new Float32Array(raw);
      const i32 = new Int32Array(raw);
      let total = 0;
      for (let g = 0; g < groups; g++) total += Math.log(f32[4 * g] + f32[4 * g + 1]);
      let exponent = 0;
      for (let g = 0; g < groups; g++) exponent += i32[4 * g + 2];
      total += exponent * Math.LN2;
      if (Math.abs(total - v.want) <= v.bound) {
        return { name: v.name, needsRuntime: v.needs_runtime, runtimeGroup: group };
      }
      reasons.push(`${v.name}: off by ${Math.abs(total - v.want).toExponential(3)}`);
    } catch (error) {
      reasons.push(`${v.name}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  throw new GpuUnavailable("no-exact-arithmetic",
    `No float-float arithmetic is exact on this GPU. ${reasons.join(" ")}`);
}
