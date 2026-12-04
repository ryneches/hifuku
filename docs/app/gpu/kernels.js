// The WGSL sources of one dataset in one arithmetic variant, by role.
// Python writes them (scripts/web_export.py); the browser never assembles WGSL.

/**
 * @typedef {{variant: string, roles: Record<string, Record<string, string>>, sources: Record<string, string>}} KernelFile
 */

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
   * The source of a role for a gene, after its SHA-256 is checked against
   * the digest it is stored under.
   * @param {string} gene
   * @param {string} role
   * @returns {Promise<string>}
   */
  async source(gene, role) {
    const digest = this.file.roles[gene]?.[role];
    if (!digest) throw new Error(`there is no kernel ${role} for ${gene}`);
    const known = this.checked.get(digest);
    if (known !== undefined) return known;
    const text = this.file.sources[digest];
    const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
    const hex = Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
    if (hex !== digest) {
      throw new Error(`the source of ${role} does not match its digest ${digest.slice(0, 12)}`);
    }
    this.checked.set(digest, text);
    return text;
  }
}
