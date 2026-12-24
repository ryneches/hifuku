// The squared quartet distance of every pair of a set of trees, on the
// WebGPU device.  Mirrors hifuku.wgsl.pairs.pair_squared_distances: the same
// kernel (role pairs.quartet of the kernel file), the same blocks, the same
// submits and the same buffers.
//
// The host reads the quartet columns of each tree on one sample once
// (@hifuku/phylo/quartet.js pairColumns).  The device gives the shape term
// d_shape^2 of each pair in float32, and the host adds the rate term in
// float64:
//
//     d^2 = (1 - rho) d_shape^2 + rho H^2.
//
// The columns of many trees do not fit one storage binding.  So the trees go
// in blocks of blockSize trees, and the kernel binds two blocks at a time.
// One submit holds at most pair_submit pairs of the pairs within one block or
// across two blocks.  Each submit is read back before the next.

import { rateTerm } from "@hifuku/phylo/quartet.js";
import { LOSS_REPORT_MS } from "../driver.js";
import { pairConstants } from "./constants.js";
import { computePipeline } from "./device.js";

/** The role of the pair kernel in the kernel file. */
export const PAIR_ROLE = "pairs.quartet";

/** The 32-bit words of the columns of one tree for each quartet: the topology and c_q. */
const COLUMN_WORDS = 2;

/** The device was lost during the pair distances. */
export class DeviceLost extends Error {
  /** @param {{reason?: string, message?: string}} info  the device's GPUDeviceLostInfo */
  constructor(info) {
    const reason = info.reason ?? "unknown";
    super(`the GPU device was lost during the quartet pair distances (reason: ${reason})` +
          (info.message ? `: ${info.message}` : ""));
    this.name = "DeviceLost";
    this.reason = reason;
  }
}

/**
 * The largest buffer, in bytes, that one binding of the device can hold.
 * @param {{limits: GPUSupportedLimits}} device
 */
export function bindingLimit(device) {
  return Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
}

/**
 * The most trees whose columns fit one storage binding, as
 * hifuku.wgsl.pairs.block_size.  The columns of one tree take 8 nQuartets
 * bytes.  Throws if the columns of one tree do not fit one binding.
 * @param {number} nQuartets
 * @param {number} limit  the binding limit, in bytes
 */
export function blockSize(nQuartets, limit) {
  const perTree = 4 * COLUMN_WORDS * nQuartets;
  if (perTree > limit) {
    throw new Error(`the quartet columns of one tree take ${perTree} bytes, more than the ` +
                    `${limit} bytes of one storage binding of this device.`);
  }
  return Math.floor(limit / perTree);
}

/**
 * A storage buffer that holds the bytes of a typed array.
 * @param {GPUDevice} device @param {ArrayBufferView} data @param {number} [usage]
 */
function upload(device, data, usage = GPUBufferUsage.STORAGE) {
  const buffer = device.createBuffer({ size: data.byteLength, usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  buffer.unmap();
  return buffer;
}

/**
 * The column buffer of trees first to last - 1: two planes of N words for
 * each tree, the topology and then the central length.
 * @param {Int32Array} top @param {Float32Array} central @param {number} N
 * @param {number} first @param {number} last
 */
function blockWords(top, central, N, first, last) {
  const words = new Uint32Array((last - first) * COLUMN_WORDS * N);
  const topWords = new Uint32Array(top.buffer, top.byteOffset, top.length);
  const centralWords = new Uint32Array(central.buffer, central.byteOffset, central.length);
  for (let t = first; t < last; t++) {
    const at = (t - first) * COLUMN_WORDS * N;
    words.set(topWords.subarray(t * N, (t + 1) * N), at);
    words.set(centralWords.subarray(t * N, (t + 1) * N), at + N);
  }
  return words;
}

/**
 * The pairs (i, j), i < j, of trees i in block A and j in block B, in
 * row-major order, as local indices of the blocks, i and j interleaved.
 * @param {number} sizeA @param {number} sizeB @param {boolean} same  whether A and B are one block
 */
function blockPairs(sizeA, sizeB, same) {
  const local = new Uint32Array(2 * (same ? (sizeA * (sizeA - 1)) / 2 : sizeA * sizeB));
  let at = 0;
  for (let i = 0; i < sizeA; i++) {
    for (let j = same ? i + 1 : 0; j < sizeB; j++) {
      local[at++] = i;
      local[at++] = j;
    }
  }
  return local;
}

/**
 * The index of the pair (i, j), i < j, in the condensed order of n trees.
 * @param {number} i @param {number} j @param {number} n
 */
const condensed = (i, j, n) => (i * (2 * n - i - 1)) / 2 + (j - i - 1);

/** The error of a stopped call. @param {number} done @param {number} total */
const stopped = (done, total) =>
  new DOMException(`the quartet pair distances stopped after ${done} of ${total} pairs`, "AbortError");

/**
 * The squared quartet distance of every pair of trees, from their columns
 * on one sample.
 *
 * Entry p is d^2 of the pair (i, j), i < j, in the condensed order of the
 * upper triangle: row-major, as scipy.spatial.distance.squareform orders it.
 * Each value is within the sum of the float32 bound and the float64 bound
 * of hifuku.precision.quartet_squared_distance_error of the square of the
 * numba distance.
 *
 * The signal is read when the function starts and before each submit.  An
 * abort takes effect before the next submit: the function then rejects with
 * an AbortError and gives no partial result, and the device stays usable.
 * An abort after the last submit has no effect, and the function gives the
 * full result, as in Python.  When the device is lost, the function
 * rejects with a DeviceLost error that gives the reason of the loss.
 *
 * @param {GPUDevice} device
 * @param {import("./kernels.js").Kernels} kernels  the kernels of the device's arithmetic variant
 * @param {{top: Int32Array, central: Float32Array, s: Float64Array}} columns
 *   pairColumns of the trees, one row of N for each tree
 * @param {{k: number, rho: number, pair_submit: number}} quartet
 *   the quartet fields of framework.json: the scale constant, the weight of
 *   the rate term and the most pairs in one submit
 * @param {{progress?: (done: number, total: number) => void, signal?: AbortSignal}} [options]
 *   progress is called after each submit, with the pairs done and all pairs
 * @returns {Promise<Float64Array>}  n (n - 1) / 2 values; empty for fewer than two trees, with no dispatch
 */
export async function pairSquaredDistances(device, kernels, columns, { k, rho, pair_submit: submit },
                                           { progress, signal } = {}) {
  const { top, central, s } = columns;
  const n = s.length;
  const total = (n * (n - 1)) / 2;
  if (n < 2) return new Float64Array(0);
  if (signal?.aborted) throw stopped(0, total);
  const N = top.length / n;
  if (!(N > 0)) throw new Error("the quartet pair distances need a sample with at least one quartet");
  if (central.length !== top.length || !Number.isInteger(N)) {
    throw new Error(`the columns hold ${top.length} topologies and ${central.length} lengths, ` +
                    `which is not one row of equal length for each of ${n} trees`);
  }

  /** @type {GPUDeviceLostInfo|null} */
  let lostInfo = null;
  const lost = device.lost.then((info) => { lostInfo = info; return info; });
  const s32 = Float32Array.from(s);
  const groupsMax = device.limits.maxComputeWorkgroupsPerDimension;
  const limit = bindingLimit(device);
  // A pair takes 8 bytes of the pair list and 4 of the output, and each of
  // the two is one buffer in one binding.
  const perSubmit = Math.max(1, Math.min(submit, Math.floor(limit / 8)));
  const m = blockSize(N, limit);
  const storage = GPUBufferUsage.STORAGE;

  const shape = new Float64Array(total);
  let done = 0;
  /** The buffers not yet destroyed. @type {Set<GPUBuffer>} */
  const held = new Set();
  /** @param {GPUBuffer} buffer */
  const keep = (buffer) => { held.add(buffer); return buffer; };
  /** @param {GPUBuffer[]} buffers */
  const release = (...buffers) => { for (const b of buffers) { b.destroy(); held.delete(b); } };
  try {
    const source = await kernels.sized(() => pairConstants(N, k)).source("", PAIR_ROLE);
    const pipeline = await computePipeline(device, source);
    const layout = pipeline.getBindGroupLayout(0);
    for (let a = 0; a < n; a += m) {
      const endA = Math.min(a + m, n);
      const colsA = keep(upload(device, blockWords(top, central, N, a, endA)));
      const sA = keep(upload(device, s32.subarray(a, endA)));
      for (let b = a; b < n; b += m) {
        const endB = Math.min(b + m, n);
        let colsB = colsA, sB = sA;
        if (b !== a) {
          colsB = keep(upload(device, blockWords(top, central, N, b, endB)));
          sB = keep(upload(device, s32.subarray(b, endB)));
        }
        const local = blockPairs(endA - a, endB - b, b === a);
        const count = local.length / 2;
        for (let first = 0; first < count; first += perSubmit) {
          if (signal?.aborted) throw stopped(done, total);
          if (lostInfo !== null) throw new DeviceLost(lostInfo);
          const P = Math.min(perSubmit, count - first);
          const pairBuffer = keep(upload(device, local.subarray(2 * first, 2 * (first + P))));
          const out = keep(device.createBuffer({ size: 4 * P, usage: storage | GPUBufferUsage.COPY_SRC }));
          const staging = keep(device.createBuffer({ size: 4 * P,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
          const members = [colsA, colsB, sA, sB, pairBuffer, out];
          const group = device.createBindGroup({ layout,
            entries: members.map((buffer, binding) => ({ binding, resource: { buffer } })) });
          const encoder = device.createCommandEncoder();
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, group);
          const x = Math.min(P, groupsMax);
          pass.dispatchWorkgroups(x, Math.ceil(P / x));
          pass.end();
          encoder.copyBufferToBuffer(out, 0, staging, 0, 4 * P);
          device.queue.submit([encoder.finish()]);
          const reported = await Promise.race([staging.mapAsync(GPUMapMode.READ).then(() => null), lost]);
          if (reported !== null) throw new DeviceLost(reported);
          const values = new Float32Array(staging.getMappedRange().slice(0));
          staging.unmap();
          for (let p = 0; p < P; p++) {
            const at = 2 * (first + p);
            shape[condensed(local[at] + a, local[at + 1] + b, n)] = values[p];
          }
          release(pairBuffer, out, staging);
          done += P;
          progress?.(done, total);
        }
        if (b !== a) release(colsB, sB);
      }
      release(colsA, sA);
    }
  } catch (error) {
    release(...held);
    if (error instanceof DeviceLost || (error instanceof DOMException && error.name === "AbortError")) throw error;
    // A device that is lost makes its pending reads fail, before or after it
    // reports the loss.  An error is a loss when the report comes in time.
    if (lostInfo === null) {
      await Promise.race([lost, new Promise((resolve) => setTimeout(resolve, LOSS_REPORT_MS))]);
    }
    if (lostInfo !== null) throw new DeviceLost(lostInfo);
    throw error;
  }
  if (rho === 0) return shape;
  const out = new Float64Array(total);
  for (let i = 0, p = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++, p++) out[p] = (1 - rho) * shape[p] + rho * rateTerm(s[i], s[j]);
  }
  return out;
}
