// The WGSL sources of one dataset in one arithmetic variant, by role.
// Python writes them (scripts/web_export.py), each also as a template of the
// layout that the walker count sets; the page fills a template for the
// walker count it chooses (setup.js), and assembles nothing else.

import { checkDigest } from "./device.js";
import { kernelSource } from "./setup.js";

/**
 * @typedef {{variant: string, roles: Record<string, Record<string, string>>,
 *            templates?: Record<string, Record<string, string>>,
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
   * The source of a role for a gene, as Python wrote it for the walker
   * count of the export.
   * @param {string} gene
   * @param {string} role
   * @returns {Promise<string>}
   */
  async source(gene, role) {
    const digest = this.file.roles[gene]?.[role];
    if (!digest) throw new Error(`there is no kernel ${role} for ${gene}`);
    return this.checkedText(digest, role);
  }

  /**
   * The kernels for a layout of buildSetup: each source made from its
   * template.
   * @param {Record<string, number>} layout
   * @returns {KernelSource}
   */
  sized(layout) {
    return {
      source: async (gene, role) => {
        const digest = this.file.templates?.[gene]?.[role];
        if (!digest) throw new Error(`there is no kernel template ${role} for ${gene}`);
        return kernelSource(await this.checkedText(digest, `${role} template`), layout);
      },
    };
  }
}
