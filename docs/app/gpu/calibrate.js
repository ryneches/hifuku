// The calibration workloads of scripts/bench.py, in the browser: copy
// bandwidth, fma throughput and the cost of one submission.  The kernels and
// sizes come from Python (bench.json), and each time is taken as bench.py's
// WGSL times are: from the submission to the end of the device work, waited
// on the host ("host" timing).

import { checkDigest, computePipeline } from "./device.js";

/**
 * @typedef {{params: Record<string, any>, metric: string, unit: string,
 *   values: number[], warmup: number[], timing: string|null}} Measurement
 */

/**
 * The seconds from the submission of what encode returns to the end of its
 * work on the device.
 * @param {GPUDevice} device
 * @param {() => GPUCommandBuffer} encode
 */
export async function timeSubmission(device, encode) {
  const commands = encode();
  const start = performance.now();
  device.queue.submit([commands]);
  await device.queue.onSubmittedWorkDone();
  return (performance.now() - start) / 1000;
}

/**
 * [dispatches, warmup, values] for a kernel run k times in one submission,
 * with each value the time of one dispatch, as bench._amortized: the count
 * doubles from one until a submission lasts target seconds, judged by the
 * faster of two runs; timed repeats much shorter than the target double it
 * again.  The first run, which compiles, is not part of the doubling.
 * @param {(k: number) => Promise<number>} runN  seconds of one submission of k dispatches
 * @param {number} target
 * @param {number} repeats
 * @param {number} most  the largest count
 * @returns {Promise<[number, number[], number[]]>}
 */
export async function amortized(runN, target, repeats, most) {
  const warmup = [await runN(1)];
  let n = 1;
  for (;;) {
    const pair = [await runN(n), await runN(n)];
    warmup.push(...pair.map((s) => s / n));
    if (Math.min(...pair) >= target || n >= most) break;
    n *= 2;
  }
  for (;;) {
    /** @type {number[]} */
    const values = [];
    for (let r = 0; r < repeats; r++) values.push(await runN(n));
    if (Math.min(...values) >= 0.5 * target || n >= most) {
      return [n, warmup, values.map((v) => v / n)];
    }
    warmup.push(...values.map((v) => v / n));
    n *= 2;
  }
}

/**
 * The same measurement as amount per second, as bench.rate.
 * @param {Measurement} m
 * @param {string} metric
 * @param {string} unit
 * @param {number} amount
 * @returns {Measurement}
 */
export function rate(m, metric, unit, amount) {
  return { ...m, metric, unit, values: m.values.map((v) => amount / v),
    warmup: m.warmup.map((v) => amount / v) };
}

/**
 * The least time of a calibration submission on a device whose empty
 * submission takes floor seconds: bench.json's target, or ten times the
 * floor when that is longer, so that the cost of a submission is at most a
 * tenth of each measurement.  A browser can take far longer than a native
 * runtime to report that a submission's work is done (Firefox about 0.1 s),
 * and a target below that would time the wait, not the GPU.
 * @param {number} target
 * @param {number} floor
 */
export function calibrationTarget(target, floor) {
  return Math.max(target, 10 * floor);
}

/**
 * A storage buffer of words, each set to fill.
 * @param {GPUDevice} device
 * @param {number} words
 * @param {number} fill
 */
function storage(device, words, fill = 0) {
  const buffer = device.createBuffer({ size: 4 * words,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
  if (fill) new Uint32Array(buffer.getMappedRange()).fill(fill);
  buffer.unmap();
  return buffer;
}

/**
 * The contents of a storage buffer, copied to the host.
 * @param {GPUDevice} device
 * @param {GPUBuffer} buffer
 */
async function readBack(device, buffer) {
  const staging = device.createBuffer({ size: buffer.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const bytes = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return bytes;
}

/**
 * Why the fma loop's results do not show its work, or null, as
 * bench.fma_check_reason: the device's result at each sampled invocation
 * must match the host's within the tolerance, and the workgroups the kernel
 * counted must be those submitted.
 * @param {Float32Array} sink
 * @param {{indices: number[], expected: number[], tolerance: number}} check
 * @param {number} launched
 * @param {number} counted
 */
export function fmaCheckReason(sink, check, launched, counted) {
  for (let k = 0; k < check.indices.length; k++) {
    const i = check.indices[k];
    const want = check.expected[k];
    if (!(Math.abs(sink[i] - want) / want <= check.tolerance)) {
      return `the fma loop's result at invocation ${i} is ${sink[i].toPrecision(6)}, not ` +
        `${want.toPrecision(6)}: the device did not run the loop as written`;
    }
  }
  if (counted !== launched % 2 ** 32) {
    return `the kernel counted ${counted} workgroups of the ${launched} submitted: ` +
      "some dispatches did not run";
  }
  return null;
}

/**
 * A function that runs a kernel k times in one submission, and returns the
 * seconds the submission took.
 * @param {GPUDevice} device
 * @param {{source: string, sha256: string}} kernel
 * @param {GPUBuffer[]} buffers
 * @param {number} groups
 */
async function dispatcher(device, kernel, buffers, groups) {
  await checkDigest(kernel.source, kernel.sha256, "a calibration kernel");
  const pipeline = await computePipeline(device, kernel.source);
  const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const limit = device.limits.maxComputeWorkgroupsPerDimension;
  const [x, y] = groups <= limit ? [groups, 1] : [limit, Math.ceil(groups / limit)];
  const run = (/** @type {number} */ k) => {
    run.workgroups += k * x * y;
    return timeSubmission(device, () => {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      for (let i = 0; i < k; i++) pass.dispatchWorkgroups(x, y);
      pass.end();
      return encoder.finish();
    });
  };
  /** The workgroups submitted so far. */
  run.workgroups = 0;
  return run;
}

/**
 * copy_bandwidth: a copy by a compute kernel, one word per invocation.
 * @param {GPUDevice} device
 * @param {any} bench  the contents of bench.json
 * @param {number} repeats
 * @returns {Promise<Measurement[]>}
 */
export async function copyBandwidth(device, bench, repeats) {
  const words = Math.min(bench.copy.words, Math.floor(device.limits.maxStorageBufferBindingSize / 4));
  const source = storage(device, words, 1);
  const sink = storage(device, words);
  try {
    const run = await dispatcher(device, bench.copy, [source, sink],
      Math.ceil(words / bench.workgroup_size));
    const [n, warmup, values] = await amortized(run, bench.target_seconds, repeats, bench.max_dispatches);
    const m = { params: { bytes_moved: 8 * words, method: "kernel",
      target_seconds: bench.target_seconds, dispatches: n },
    metric: "seconds", unit: "s", values, warmup, timing: "host" };
    return [m, rate(m, "bandwidth", "GB/s", (8 * words) / 1e9)];
  } finally {
    source.destroy();
    sink.destroy();
  }
}

/**
 * fma_throughput: float32 fma chains, four per invocation.
 * @param {GPUDevice} device
 * @param {any} bench
 * @param {number} repeats
 * @returns {Promise<Measurement[]>}
 */
export async function fmaThroughput(device, bench, repeats) {
  const n = bench.fma.invocations;
  const flops = 2 * 4 * bench.fma.loop * n;
  const sink = storage(device, n);
  const counter = storage(device, 1);
  try {
    const run = await dispatcher(device, bench.fma, [sink, counter], Math.ceil(n / bench.workgroup_size));
    const [count, warmup, values] = await amortized(run, bench.target_seconds, repeats,
      bench.max_dispatches);
    const reason = fmaCheckReason(new Float32Array(await readBack(device, sink)), bench.fma.check,
      run.workgroups, new Uint32Array(await readBack(device, counter))[0]);
    if (reason !== null) throw new Error(reason);
    const m = { params: { invocations: n, loop: bench.fma.loop, flops,
      target_seconds: bench.target_seconds, dispatches: count, checked: true },
    metric: "seconds", unit: "s", values, warmup, timing: "host" };
    return [m, rate(m, "fma_throughput", "GFLOP/s", flops / 1e9)];
  } finally {
    sink.destroy();
    counter.destroy();
  }
}

/**
 * submission: one submission of a kernel that does nothing.
 * @param {GPUDevice} device
 * @param {any} bench
 * @param {number} repeats
 * @returns {Promise<Measurement[]>}
 */
export async function submission(device, bench, repeats) {
  const sink = storage(device, 1);
  try {
    const run = await dispatcher(device, bench.submission, [sink], 1);
    const warmup = [await run(1)];
    /** @type {number[]} */
    const values = [];
    for (let r = 0; r < repeats; r++) values.push(await run(1));
    return [{ params: {}, metric: "seconds", unit: "s", values, warmup, timing: "host" }];
  } finally {
    sink.destroy();
  }
}
