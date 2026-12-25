// The examples of the page as the export writes them (scripts/web_export.py,
// write_examples): a manifest that names each example and lists its files,
// and each file as the study's alignment file, with its own name.  The page
// opens an example as it opens a reader's files, so the folder of an
// example holds no framework.
import { expect, test } from "vitest";
import { readdirSync, readFileSync } from "node:fs";
import { createExampleReader, exampleList } from "../../docs/app/examples.js";
import { alignmentFiles } from "../../docs/app/files.js";

const U = new TextEncoder();

/**
 * A read of the files of a folder from a table of their texts.  It counts
 * the reads of each path, and rejects for a path that the table does not
 * hold.
 * @param {Record<string, string>} texts
 */
function tableRead(texts) {
  /** @type {Record<string, number>} */
  const reads = {};
  /** @param {string} path */
  const read = async (path) => {
    reads[path] = (reads[path] ?? 0) + 1;
    if (!(path in texts)) throw new Error(`it could not fetch ${path} (HTTP 404)`);
    return U.encode(texts[path]);
  };
  return { read, reads };
}

/** A manifest of three examples, whose keys are not in the order of the page's lists. */
const MANIFEST = { schema: 1, examples: {
  another: { name: "Another example", files: ["x.fasta"] },
  ncldv_markers: { name: "NCLDV", files: ["a.faa"] },
  synthetic_2d: { name: "Synthetic", files: ["geneA.fasta", "geneB.fasta"] },
} };

test("the reader reads the manifest one time, orders the examples, and gives the files with their names", async () => {
  const { read, reads } = tableRead({ "index.json": JSON.stringify(MANIFEST), "synthetic_2d/geneA.fasta": ">a\nAC\n",
    "synthetic_2d/geneB.fasta": ">a\nGT\n" });
  const reader = createExampleReader(read);
  expect(exampleList(await reader.manifest())).toEqual([{ key: "synthetic_2d", name: "Synthetic" },
    { key: "ncldv_markers", name: "NCLDV" }, { key: "another", name: "Another example" }]);
  const example = await reader.example("synthetic_2d");
  expect(example.name).toBe("Synthetic");
  expect(example.files.map((f) => [f.name, new TextDecoder().decode(f.bytes)]))
    .toEqual([["geneA.fasta", ">a\nAC\n"], ["geneB.fasta", ">a\nGT\n"]]);
  await expect(reader.example("none")).rejects.toThrow("the page has no example none");
  expect(reads["index.json"]).toBe(1);
});

test("a failed read of the manifest rejects, and the next call reads it again", async () => {
  /** @type {Record<string, string>} */
  const texts = {};
  const { read, reads } = tableRead(texts);
  const reader = createExampleReader(read);
  await expect(reader.manifest()).rejects.toThrow("it could not fetch index.json (HTTP 404)");
  await expect(reader.example("synthetic_2d")).rejects.toThrow("it could not fetch index.json (HTTP 404)");
  texts["index.json"] = JSON.stringify(MANIFEST);
  expect(Object.keys((await reader.manifest()).examples)).toHaveLength(3);
  expect(reads["index.json"]).toBe(3);
});

test("a manifest of another schema, or with an example that has no list of files, is refused", async () => {
  const other = createExampleReader(tableRead({ "index.json": JSON.stringify({ ...MANIFEST, schema: 2 }) }).read);
  await expect(other.manifest()).rejects.toThrow(
    "the manifest of the examples has schema 2, and this page reads schema 1");
  const bad = createExampleReader(tableRead({ "index.json": JSON.stringify(
    { schema: 1, examples: { synthetic_2d: { name: "Synthetic" } } }) }).read);
  await expect(bad.manifest()).rejects.toThrow(
    "the manifest of the examples does not give a name and a list of files for each example");
});

const EXAMPLES = new URL("../../docs/app/data/examples/", import.meta.url);

test("the manifest lists every example and each file is served raw", async () => {
  const manifest = JSON.parse(readFileSync(new URL("index.json", EXAMPLES), "utf8"));
  expect(manifest.schema).toBe(1);
  expect(Object.keys(manifest.examples).sort()).toEqual(["ncldv_markers", "synthetic_2d"]);
  const folders = readdirSync(EXAMPLES, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name);
  expect(folders.sort()).toEqual(Object.keys(manifest.examples).sort());
  for (const [key, example] of Object.entries(manifest.examples)) {
    expect(typeof example.name).toBe("string");
    expect(example.name.length).toBeGreaterThan(0);
    const folder = new URL(`${key}/`, EXAMPLES);
    expect(readdirSync(folder).sort()).toEqual([...example.files].sort());
    expect(example.files).not.toContain("framework.json");
    const files = example.files.map((/** @type {string} */ name) =>
      ({ name, bytes: new Uint8Array(readFileSync(new URL(name, folder))) }));
    const { alignments, skipped } = await alignmentFiles(files);
    expect(skipped).toEqual([]);
    expect(alignments.map((f) => f.name)).toEqual(example.files);
  }
});
