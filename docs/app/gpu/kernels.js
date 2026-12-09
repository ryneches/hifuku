// The WGSL kernels of one dataset in one arithmetic variant, by role, as
// templates of the layout that the walker count sets.  Python writes them
// (scripts/web_export.py); the page fills each template for the walker count
// it chooses (setup.js), and assembles nothing else.

import { checkDigest } from "./device.js";
import { kernelSource } from "./setup.js";

/**
 * @typedef {{variant: string, templates: Record<string, Record<string, string>>,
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
   * The kernels for a layout of buildSetup: each source made from its
   * template, after the template's digest is checked.
   * @param {Record<string, number>} layout
   * @returns {KernelSource}
   */
  sized(layout) {
    return {
      source: async (gene, role) => {
        const digest = this.file.templates[gene]?.[role];
        if (!digest) throw new Error(`there is no kernel ${role} for ${gene}`);
        return kernelSource(await this.checkedText(digest, role), layout);
      },
    };
  }
}
