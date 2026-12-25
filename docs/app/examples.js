// The examples of the application page, as the export writes them
// (scripts/web_export.py): a manifest, data/examples/index.json, that names
// each example and lists its files, and the alignment files of each example
// in data/examples/<key>/, with their own names.  The page opens the files
// of an example as it opens the files that a reader drops.  This module has
// no DOM and no GPU code.

/** @typedef {import("./store.js").NamedBytes} NamedBytes */
/** @typedef {{schema: number, examples: Record<string, {name: string, files: string[]}>}} Manifest */
/** An example as the page opens it: its name and its files. @typedef {{name: string, files: NamedBytes[]}} Example */

/**
 * The keys of the examples in the order of the page's lists.  A key of the
 * manifest that is not here comes after these keys, in manifest order.
 */
export const EXAMPLE_ORDER = ["synthetic_2d", "ncldv_markers"];

/**
 * The key and the name of each example of a manifest, in the order of the
 * page's lists (EXAMPLE_ORDER).
 * @param {Manifest} manifest
 * @returns {{key: string, name: string}[]}
 */
export function exampleList(manifest) {
  const rank = (/** @type {string} */ key) => {
    const at = EXAMPLE_ORDER.indexOf(key);
    return at < 0 ? EXAMPLE_ORDER.length : at;
  };
  return Object.keys(manifest.examples).sort((a, b) => rank(a) - rank(b))
    .map((key) => ({ key, name: manifest.examples[key].name }));
}

/**
 * Make the reader of the examples.  read gives the bytes of a path in the
 * folder of the examples, and rejects when it cannot.  The reader reads
 * the manifest one time.  After a failed read of the manifest, the next
 * call reads it again.
 * @param {(path: string) => Promise<Uint8Array>} read
 */
export function createExampleReader(read) {
  /** @type {Promise<Manifest>|null} */
  let manifest = null;
  /** The manifest. @returns {Promise<Manifest>} */
  const index = () => {
    if (manifest === null) {
      const reading = read("index.json").then((bytes) => JSON.parse(new TextDecoder().decode(bytes)));
      reading.catch(() => { if (manifest === reading) manifest = null; });
      manifest = reading;
    }
    return manifest;
  };
  return {
    manifest: index,
    /**
     * The name and the files of an example, each file with its name in the
     * manifest.
     * @param {string} key
     * @returns {Promise<Example>}
     */
    async example(key) {
      const entry = (await index()).examples[key];
      if (!entry) throw new Error(`the page has no example ${key}`);
      const files = await Promise.all(entry.files.map(async (name) => ({ name, bytes: await read(`${key}/${name}`) })));
      return { name: entry.name, files };
    },
  };
}

/**
 * A read of the files in a folder of the site, by fetch.  It rejects when
 * the fetch fails or the server does not give the file.
 * @param {string} folder  the URL of the folder, with a final "/"
 * @returns {(path: string) => Promise<Uint8Array>}
 */
export function fetchReader(folder) {
  return async (path) => {
    /** @type {Response} */
    let response;
    try {
      response = await fetch(new URL(path, folder));
    } catch (error) {
      throw new Error(`it could not fetch ${path}: ${error instanceof Error ? error.message : String(error)}`);
    }
    if (!response.ok) throw new Error(`it could not fetch ${path} (HTTP ${response.status})`);
    return new Uint8Array(await response.arrayBuffer());
  };
}
