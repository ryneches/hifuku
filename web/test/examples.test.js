// The examples of the page as the export writes them (scripts/web_export.py,
// write_examples): a manifest that names each example and lists its files,
// and each file as the study's alignment file, with its own name.  The page
// opens an example as it opens a reader's files, so the folder of an
// example holds no framework.
import { expect, test } from "vitest";
import { readdirSync, readFileSync } from "node:fs";
import { alignmentFiles } from "../../docs/app/files.js";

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
