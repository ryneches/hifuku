// The alignment files in what a reader drops (docs/app/files.js), from
// archives that Python's zipfile, tarfile and gzip wrote (the fixture
// archives.json).
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { alignmentFiles } from "../../docs/app/files.js";

const F = JSON.parse(readFileSync(new URL("../fixtures/archives.json", import.meta.url), "utf8"));
const UTF8 = new TextEncoder();
const TEXT = new TextDecoder();

for (const c of F.cases) {
  test(`${c.name}: the alignments, and the files it skips`, async () => {
    const { alignments, skipped } = await alignmentFiles([{ name: c.name, bytes: Buffer.from(c.data, "base64") }]);
    expect(alignments.map((a) => a.name)).toEqual(c.alignments);
    for (const a of alignments) {
      const want = F.texts[a.name] ?? F.texts[`aln/${a.name.replace(/^.*\//, "").replace("-long", "")}`];
      expect(TEXT.decode(a.bytes), a.name).toBe(want);
    }
    expect(skipped.map((s) => s.name)).toEqual(c.skipped);
  });
}

test("plain FASTA files pass, with or without a byte-order mark; other files are skipped", async () => {
  const { alignments, skipped } = await alignmentFiles([
    { name: "a.fasta", bytes: UTF8.encode("\n>x\nACGT\n") },
    { name: "b.faa", bytes: Uint8Array.of(0xef, 0xbb, 0xbf, ...UTF8.encode(">y\nMKV\n")) },
    { name: "notes.txt", bytes: UTF8.encode("hello") },
    { name: "._a.fasta", bytes: Uint8Array.of(0, 5, 22, 7) },
  ]);
  expect(alignments.map((a) => a.name)).toEqual(["a.fasta", "b.faa"]);
  expect(skipped).toEqual([{ name: "notes.txt", reason: "it is not a FASTA file" }]);
});

test("a damaged ZIP archive is refused with its name", async () => {
  const zip = Buffer.from(F.cases[0].data, "base64");
  await expect(alignmentFiles([{ name: "cut.zip", bytes: zip.subarray(0, 200) }])).rejects.toThrow(/cut\.zip/);
});
