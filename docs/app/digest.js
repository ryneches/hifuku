// The framework and task digests, as hifuku.digest makes them: SHA-256
// over length-prefixed parts (canonical_digest), so that a survey the page
// makes carries the same identities as one Python makes from the same data.
import { pyRepr } from "@hifuku/exact/format.js";

/** @param {Uint8Array} bytes @returns {Promise<string>} */
export async function sha256Hex(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", /** @type {BufferSource} */ (bytes)));
  return Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
}

const UTF8 = new TextEncoder();

/**
 * digest.canonical_digest: SHA-256 over the scheme, a zero byte, and each
 * part prefixed by its length as 8 little-endian bytes.
 * @param {string} scheme @param {Uint8Array[]} parts
 */
export async function canonicalDigest(scheme, parts) {
  const head = UTF8.encode(scheme);
  const size = head.length + 1 + parts.reduce((n, p) => n + 8 + p.length, 0);
  const out = new Uint8Array(size);
  out.set(head, 0);
  let at = head.length + 1;
  const view = new DataView(out.buffer);
  for (const p of parts) {
    view.setBigUint64(at, BigInt(p.length), true);
    out.set(p, at + 8);
    at += 8 + p.length;
  }
  return sha256Hex(out);
}

/**
 * digest._f8: values as little-endian float64 bytes, in row order.
 * @param {ArrayLike<number>|number[][]} values
 */
function f8(values) {
  const flat = Array.from(/** @type {any} */ (values)).flat();
  const out = new Uint8Array(8 * flat.length);
  const view = new DataView(out.buffer);
  flat.forEach((x, k) => view.setFloat64(8 * k, /** @type {number} */ (x), true));
  return out;
}

/**
 * digest.framework_digest: the taxa in their order; each alignment's label,
 * SHA-256 and neighbor-joining tree, sorted as Python sorts the tuples;
 * each chart's position and anchors, vertices, distances and qualities; the
 * model and the metric weight.  A framework of the quartet metric adds the
 * parts of digest._quartet_parts: the word "quartet", the sample size n and
 * the salt as decimal text, and x_star, k and rho as float64 values.  A
 * framework of the branch score adds nothing.
 * @param {{scheme: string, taxa: string[], alignments: [string, string, string][],
 *   charts: [string[], number[][], number[][], number[][]][], model: string, w: number,
 *   quartet?: {n: number, salt: string, x_star: number, k: number, rho: number}}} f
 */
export async function frameworkDigest(f) {
  /** Python's order of strings: by code point. @param {string} a @param {string} b */
  const cmp = (a, b) => {
    const x = Array.from(a, (c) => /** @type {number} */ (c.codePointAt(0)));
    const y = Array.from(b, (c) => /** @type {number} */ (c.codePointAt(0)));
    for (let k = 0; k < Math.min(x.length, y.length); k++) if (x[k] !== y[k]) return x[k] - y[k];
    return x.length - y.length;
  };
  const sorted = [...f.alignments].sort((a, b) => cmp(a[0], b[0]) || cmp(a[1], b[1]) || cmp(a[2], b[2]));
  const parts = [UTF8.encode("taxa"), UTF8.encode(f.taxa.join("\0")), UTF8.encode("alignments")];
  for (const [label, sha, newick] of sorted) parts.push(UTF8.encode(label), UTF8.encode(sha), UTF8.encode(newick));
  parts.push(UTF8.encode("charts"));
  f.charts.forEach(([anchors, P, dist, qual], position) => {
    parts.push(UTF8.encode(`${position}\0${anchors.join("\0")}`), f8(P), f8(dist), f8(qual));
  });
  parts.push(UTF8.encode("settings"), UTF8.encode(f.model), f8([f.w]));
  if (f.quartet) {
    const { n, salt, x_star, k, rho } = f.quartet;
    for (const [name, value] of Object.entries({ x_star, k, rho })) {
      if (!Number.isFinite(value)) throw new Error(`the quartet parameter ${name} must be finite, not ${value}`);
    }
    parts.push(UTF8.encode("quartet"), UTF8.encode(String(n)), UTF8.encode(BigInt(salt).toString()),
               f8([x_star, k, rho]));
  }
  return canonicalDigest(f.scheme, parts);
}

/**
 * A string as Python's json.dumps writes it, with ensure_ascii: the
 * escapes \" \\ \n \r \t \b \f, and \u00XX for any other code unit below
 * 0x20 or above 0x7e, in lower-case hexadecimal.
 * @param {string} s
 */
function pyJsonString(s) {
  /** @type {Record<string, string>} */
  const short = { '"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f" };
  let out = '"';
  for (let k = 0; k < s.length; k++) {
    const c = s[k];
    const u = s.charCodeAt(k);
    if (c in short) out += short[c];
    else if (u < 0x20 || u > 0x7e) out += `\\u${u.toString(16).padStart(4, "0")}`;
    else out += c;
  }
  return `${out}"`;
}

/**
 * A value as Python's json.dumps(value, sort_keys=True,
 * separators=(",", ":")) writes it.  A number is a float where kind says
 * so, written as repr writes it, and otherwise an int.  A bigint is an int
 * of any size.
 * @param {any} value  @param {(path: string[]) => string} kind  the kind of the number at a path
 * @param {string[]} [path]
 * @returns {string}
 */
export function pyJson(value, kind, path = []) {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "string") return pyJsonString(value);
  if (typeof value === "bigint") return value.toString();
  if (typeof value === "number") {
    if (kind(path) === "float") return pyRepr(value);
    if (!Number.isSafeInteger(value)) throw new Error(`${path.join(".")} = ${value} is not an integer`);
    return String(value);
  }
  if (Array.isArray(value)) return `[${value.map((v, k) => pyJson(v, kind, [...path, String(k)])).join(",")}]`;
  const keys = Object.keys(value).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${keys.map((k) => `${pyJsonString(k)}:${pyJson(value[k], kind, [...path, k])}`).join(",")}}`;
}

/**
 * digest.task_digest for a task that starts from nothing (ab initio): the
 * framework digest, then the JSON of the chart's anchors and the gene, each
 * (label, SHA-256), the model, the metric weight and the digested run
 * parameters.  A task of the quartet metric adds the constants of the
 * metric: the sample size n and the salt as ints, and x_star, k and rho as
 * floats.
 * @param {{scheme: string, framework: string, anchors: [string, string][], gene: [string, string],
 *   model: string, w: number, params: Record<string, any>, kinds: Record<string, string>,
 *   quartet?: {n: number, salt: bigint, x_star: number, k: number, rho: number}}} t
 */
export async function taskDigest(t) {
  const params = Object.fromEntries(Object.keys(t.kinds).map((name) => {
    if (!(name in t.params)) throw new Error(`the run parameters have no ${name}, which the task digest needs`);
    return [name, t.params[name]];
  }));
  /** @type {Record<string, any>} */
  const payload = { anchors: t.anchors, gene: t.gene, model: t.model, w: t.w, params };
  if (t.quartet) payload.quartet = t.quartet;
  const floats = new Set(["x_star", "k", "rho"]);
  const blob = pyJson(payload, (path) => (path[0] === "w" ? "float"
    : path[0] === "params" ? t.kinds[path[1]]
    : path[0] === "quartet" && floats.has(path[1]) ? "float" : "int"));
  return canonicalDigest(t.scheme, [UTF8.encode("task"), UTF8.encode(t.framework), UTF8.encode(blob)]);
}
