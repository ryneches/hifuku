// The WGSL kernels of one arithmetic variant, by role, each as one template
// for every task: a placeholder stands for each constant that the task or the
// run sets.  Python writes them (scripts/web_export.py); the page fills each
// template with the constants of its setup (constants.js), and assembles
// nothing else.

import { checkDigest } from "./device.js";
import { kernelSource } from "./setup.js";

/**
 * @typedef {{variant: string, templates: Record<string, string>,
 *            sources: Record<string, string>}} KernelFile
 */

/** @typedef {{source(gene: string, role: string): Promise<string>}} KernelSource */

export class Kernels {
  /** @param {KernelFile} file */
  constructor(file) {
    this.file = file;
    this.variant = file.variant;
    /** @type {Map<string, string>} */
    this.checked = new Map();
  }

  /** @param {string} url */
  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    return new Kernels(await response.json());
  }

  /**
   * The text stored under a digest, after its SHA-256 is checked against it.
   * @param {string} digest
   * @param {string} what  the kernel, for an error
   */
  async checkedText(digest, what) {
    const known = this.checked.get(digest);
    if (known !== undefined) return known;
    const text = this.file.sources[digest];
    await checkDigest(text, digest, `${what} (${digest.slice(0, 12)})`);
    this.checked.set(digest, text);
    return text;
  }

  /**
   * The kernels of a setup: each source made from its template and the
   * setup's constants, after the template's digest is checked.  The template
   * is the same for every task, so the gene does not choose it.
   * @param {(role: string) => Record<string, string>} constants  kernelConstants of the setup
   * @returns {KernelSource}
   */
  sized(constants) {
    return {
      source: async (_gene, role) => {
        const digest = this.file.templates[role];
        if (!digest) throw new Error(`there is no kernel ${role}`);
        return kernelSource(await this.checkedText(digest, role), constants(role));
      },
    };
  }
}
