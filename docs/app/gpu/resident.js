// Storage buffers that stay on the device between kernels, in 32-bit words.
// Mirrors hifuku.wgsl.resident.Resident.

import { fromBase64Words } from "../numeric.js";
import { computePipeline, runtimeGroup } from "./device.js";

/**
 * One dispatch: a kernel by role, its workgroups, and group 0's bindings in
 * order, each a resident buffer's name or host words for this submission.
 * arithmetic marks a kernel of the float-float library.
 * @typedef {{role: string, workgroups: number|number[], bindings: (string|Uint32Array)[], arithmetic: boolean}} Step
 */

export class Resident {
  /**
   * @param {GPUDevice} device
   * @param {import("./kernels.js").KernelSource} kernels
   * @param {string} gene
   * @param {{needsRuntime: boolean, runtimeGroup: number}} arithmetic
   */
  constructor(device, kernels, gene, arithmetic) {
    this.device = device;
    this.kernels = kernels;
    this.gene = gene;
    this.arithmetic = arithmetic;
    /** @type {Map<string, {buffer: GPUBuffer, words: number}>} */
    this.buffers = new Map();
    /** The time from the last submission to the end of its work, in seconds. */
    this.lastSubmitSeconds = 0;
  }

  /** @param {string} name */
  get(name) {
    const b = this.buffers.get(name);
    if (!b) throw new Error(`no resident buffer is named ${name}`);
    return b;
  }

  /**
   * Create the buffer name of words 32-bit words, filled with zeros.
   * @param {string} name
   * @param {number} words
   */
  alloc(name, words) {
    const buffer = this.device.createBuffer({ size: Math.max(4, words * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.buffers.set(name, { buffer, words });
  }

  /**
   * Copy words into name from word offset.
   * @param {string} name
   * @param {number} offset
   * @param {Uint32Array<ArrayBuffer>} words
   */
  write(name, offset, words) {
    const b = this.get(name);
    if (offset < 0 || offset + words.length > b.words) {
      throw new Error(`a write of ${words.length} words at ${offset} runs past the end of ${name}, which holds ${b.words}`);
    }
    if (words.length) this.device.queue.writeBuffer(b.buffer, offset * 4, words);
  }

  /**
   * Copy words [lo, hi) of name to the host, after every earlier submission.
   * @param {string} name
   * @param {number} lo
   * @param {number} hi
   * @returns {Promise<Uint32Array>}
   */
  async read(name, lo, hi) {
    const b = this.get(name);
    if (!(0 <= lo && lo <= hi && hi <= b.words)) {
      throw new Error(`a read of [${lo}, ${hi}) runs past the end of ${name}, which holds ${b.words}`);
    }
    if (hi === lo) return new Uint32Array(0);
    const bytes = (hi - lo) * 4;
    const staging = this.device.createBuffer({ size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(b.buffer, lo * 4, staging, 0, bytes);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return out;
  }

  /**
   * A workgroup count as (x, y) within the per-dimension limit.  A kernel
   * that takes (x, y) numbers its invocations id.x + id.y * x * 64.
   * @param {number} groups
   * @returns {number|number[]}
   */
  grid(groups) {
    const limit = this.device.limits.maxComputeWorkgroupsPerDimension;
    return groups <= limit ? groups : [limit, Math.ceil(groups / limit)];
  }

  /**
   * Encode steps in order in one submission, and wait for its work.
   * @param {Step[]} steps
   */
  async run(steps) {
    const prepared = [];
    for (const step of steps) {
      const code = await this.kernels.source(this.gene, step.role);
      prepared.push({ step, pipeline: await computePipeline(this.device, code) });
    }
    /** @type {GPUBuffer[]} */
    const temporary = [];
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const { step, pipeline } of prepared) {
      const entries = step.bindings.map((entry, binding) => {
        if (typeof entry === "string") return { binding, resource: { buffer: this.get(entry).buffer } };
        const buffer = this.device.createBuffer({ size: Math.max(4, entry.byteLength),
          usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
        new Uint32Array(buffer.getMappedRange()).set(entry);
        buffer.unmap();
        temporary.push(buffer);
        return { binding, resource: { buffer } };
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
      if (step.arithmetic && this.arithmetic.needsRuntime) {
        const group = this.arithmetic.runtimeGroup;
        pass.setBindGroup(group, runtimeGroup(this.device, pipeline, group));
      }
      const [x, y = 1] = Array.isArray(step.workgroups) ? step.workgroups : [step.workgroups];
      pass.dispatchWorkgroups(x, y);
    }
    pass.end();
    const started = performance.now();
    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    this.lastSubmitSeconds = (performance.now() - started) / 1000;
    for (const b of temporary) b.destroy();
  }

  /** Destroy every buffer, so that the device gives its memory back at once. */
  release() {
    for (const { buffer } of this.buffers.values()) buffer.destroy();
    this.buffers.clear();
  }
}

/**
 * Run a setup's ops in order: allocations, writes, constant fills and runs.
 * Data is words, or base64 of words as web_export.py records it.
 * @param {Resident} resident
 * @param {any[]} ops
 */
export async function replaySetup(resident, ops) {
  /** @param {string|Uint32Array<ArrayBuffer>} data */
  const words = (data) => (typeof data === "string" ? fromBase64Words(data) : data);
  for (const op of ops) {
    if (op.op === "alloc") {
      resident.alloc(op.name, op.words);
    } else if (op.op === "write") {
      resident.write(op.name, op.offset, words(op.data));
    } else if (op.op === "fill") {
      resident.write(op.name, op.offset, new Uint32Array(op.count).fill(op.word));
    } else if (op.op === "run") {
      await resident.run(op.steps.map((/** @type {any} */ s) => ({
        role: s.role, workgroups: s.workgroups, arithmetic: s.arithmetic,
        bindings: s.bindings.map((/** @type {any} */ b) =>
          typeof b === "string" ? b : words(b.data)) })));
    } else {
      throw new Error(`a setup op ${op.op} is not known`);
    }
  }
}
