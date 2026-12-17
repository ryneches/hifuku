// The alignment files in what a reader drops or opens: FASTA files, and
// FASTA files inside ZIP archives, tar archives and gzip files (.tar.gz,
// .tgz, .fasta.gz), to any depth.  An archive is known by its first bytes,
// not by its name.  The files that macOS adds to an archive (__MACOSX/,
// ._ files, .DS_Store) and folders are passed over; any other file that is
// not FASTA text is reported as skipped.
//
// Formats: the ZIP application note of PKWARE (APPNOTE.TXT, sections
// 4.3.7, 4.3.12 and 4.3.16: the local header, the central directory and the
// end of central directory record; methods 0, stored, and 8, deflate); the
// POSIX ustar format and its pax extended headers (IEEE 1003.1, pax), and
// GNU tar's ././@LongLink names; gzip (RFC 1952) and raw deflate
// (RFC 1951), which DecompressionStream reads.

/** @typedef {{name: string, bytes: Uint8Array}} NamedBytes */

const UTF8 = new TextDecoder("utf-8");

/**
 * The bytes that a DecompressionStream of format gives from bytes.
 * @param {Uint8Array} bytes @param {"gzip"|"deflate-raw"} format
 */
async function decompress(bytes, format) {
  const stream = new Blob([/** @type {BlobPart} */ (bytes)]).stream().pipeThrough(new DecompressionStream(format));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** @param {Uint8Array} b @param {number[]} magic @param {number} [at] */
const startsWith = (b, magic, at = 0) => magic.every((x, k) => b[at + k] === x);

const isZip = (/** @type {Uint8Array} */ b) => startsWith(b, [0x50, 0x4b, 0x03, 0x04]) || startsWith(b, [0x50, 0x4b, 0x05, 0x06]);
const isGzip = (/** @type {Uint8Array} */ b) => startsWith(b, [0x1f, 0x8b]);
/** "ustar" at offset 257 of the first header. */
const isTar = (/** @type {Uint8Array} */ b) => b.length >= 512 && startsWith(b, [0x75, 0x73, 0x74, 0x61, 0x72], 257);

/** Whether a path names a file that macOS adds to an archive, or a folder. @param {string} path */
function passedOver(path) {
  const base = path.replace(/^.*\//, "");
  return path.endsWith("/") || path.split("/").includes("__MACOSX") || base.startsWith("._") || base === ".DS_Store";
}

/** Whether bytes are FASTA text: past a byte-order mark and blank space, a ">". @param {Uint8Array} b */
function isFasta(b) {
  let k = startsWith(b, [0xef, 0xbb, 0xbf]) ? 3 : 0;
  while (k < b.length && (b[k] === 0x20 || b[k] === 0x09 || b[k] === 0x0a || b[k] === 0x0d)) k++;
  return b[k] === 0x3e;
}

/**
 * The files of a ZIP archive, from its central directory.
 * @param {Uint8Array} b @param {string} where  the archive's name, for errors
 * @returns {Promise<{files: NamedBytes[], skipped: {name: string, reason: string}[]}>}
 */
async function unzip(b, where) {
  const view = new DataView(b.buffer, b.byteOffset, b.byteLength);
  // The end of central directory record is in the last 22 + 65535 bytes.
  let end = -1;
  for (let k = b.length - 22; k >= Math.max(0, b.length - 22 - 65535); k--) {
    if (view.getUint32(k, true) === 0x06054b50) {
      end = k;
      break;
    }
  }
  if (end < 0) throw new Error(`${where} is not a complete ZIP archive`);
  const count = view.getUint16(end + 10, true);
  let at = view.getUint32(end + 16, true);
  if (count === 0xffff || at === 0xffffffff) throw new Error(`${where} is a ZIP64 archive, which this page does not read`);
  const files = [];
  const skipped = [];
  for (let i = 0; i < count; i++) {
    if (view.getUint32(at, true) !== 0x02014b50) throw new Error(`${where}: its central directory is damaged`);
    const flags = view.getUint16(at + 8, true);
    const method = view.getUint16(at + 10, true);
    const size = view.getUint32(at + 20, true);
    const nameLength = view.getUint16(at + 28, true);
    const extraLength = view.getUint16(at + 30, true);
    const commentLength = view.getUint16(at + 32, true);
    const local = view.getUint32(at + 42, true);
    const name = UTF8.decode(b.subarray(at + 46, at + 46 + nameLength));
    at += 46 + nameLength + extraLength + commentLength;
    if (passedOver(name)) continue;
    if (flags & 1) {
      skipped.push({ name, reason: "it is encrypted" });
      continue;
    }
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    const data = b.subarray(start, start + size);
    if (method === 0) files.push({ name, bytes: data });
    else if (method === 8) files.push({ name, bytes: await decompress(data, "deflate-raw") });
    else skipped.push({ name, reason: `it is compressed by method ${method}, which this page does not read` });
  }
  return { files, skipped };
}

/**
 * The regular files of a tar archive, with the long names of pax extended
 * headers ("path") and GNU ././@LongLink entries.
 * @param {Uint8Array} b @param {string} where
 * @returns {NamedBytes[]}
 */
function untar(b, where) {
  const files = [];
  /** @param {number} at @param {number} n */
  const text = (at, n) => {
    const field = b.subarray(at, at + n);
    const zero = field.indexOf(0);
    return UTF8.decode(zero < 0 ? field : field.subarray(0, zero));
  };
  let at = 0;
  /** @type {string|null} */
  let longName = null;
  while (at + 512 <= b.length) {
    if (b.subarray(at, at + 512).every((x) => x === 0)) break;
    const size = parseInt(text(at + 124, 12).trim() || "0", 8);
    if (!Number.isFinite(size)) throw new Error(`${where}: a tar header is damaged`);
    const type = String.fromCharCode(b[at + 156] || 0x30);
    const prefix = text(at + 257, 6).startsWith("ustar") ? text(at + 345, 155) : "";
    const ownName = prefix ? `${prefix}/${text(at, 100)}` : text(at, 100);
    const data = b.subarray(at + 512, at + 512 + size);
    at += 512 + Math.ceil(size / 512) * 512;
    if (type === "x") {
      // Records "<length> <key>=<value>\n".
      const records = UTF8.decode(data);
      const path = /(?:^|\n)\d+ path=([^\n]*)\n/.exec(records);
      if (path) longName = path[1];
    } else if (type === "L") {
      longName = UTF8.decode(data).replace(/\0+$/, "");
    } else {
      const name = longName ?? ownName;
      longName = null;
      if (type === "0" || type === "7") files.push({ name, bytes: data });
    }
  }
  return files;
}

/**
 * The alignment files of what a reader dropped or opened.
 * @param {NamedBytes[]} given
 * @returns {Promise<{alignments: NamedBytes[], skipped: {name: string, reason: string}[]}>}
 */
export async function alignmentFiles(given) {
  /** @type {NamedBytes[]} */
  const alignments = [];
  /** @type {{name: string, reason: string}[]} */
  const skipped = [];
  /** @param {NamedBytes} file @param {number} depth */
  const visit = async (file, depth) => {
    if (passedOver(file.name)) return;
    const b = file.bytes;
    if (depth > 4 && (isZip(b) || isGzip(b) || isTar(b))) {
      skipped.push({ name: file.name, reason: "it is an archive nested too deep" });
    } else if (isZip(b)) {
      const { files, skipped: s } = await unzip(b, file.name);
      skipped.push(...s);
      for (const f of files) await visit(f, depth + 1);
    } else if (isGzip(b)) {
      const name = file.name.replace(/\.tgz$/i, ".tar").replace(/\.gz$/i, "");
      await visit({ name, bytes: await decompress(b, "gzip") }, depth + 1);
    } else if (isTar(b)) {
      for (const f of untar(b, file.name)) await visit(f, depth + 1);
    } else if (isFasta(b)) {
      alignments.push(file);
    } else {
      skipped.push({ name: file.name, reason: "it is not a FASTA file" });
    }
  };
  for (const file of given) await visit(file, 0);
  return { alignments, skipped };
}
