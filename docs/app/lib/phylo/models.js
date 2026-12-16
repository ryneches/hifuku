// Reversible substitution models: the symmetric matrix of a model and its
// eigensystem.  Mirrors hifuku.substitution._symmetric_matrix and
// _build_model, operation for operation.  Every operation is a binary64
// addition, subtraction, multiplication, division, absolute value or square
// root, which ECMA-262 fixes to round to nearest, ties to even (Sections
// 6.1.6.1 and 21.3.2.33), as IEEE 754 fixes them for Python, so both compute
// the same bits.
//
// Derived in docs/theory/algebra/higham2002accuracy-tavare1986gtr-model-construction.py
// and rutishauser1966jacobi-golub2013matrix-jacobi-rotation.py.
// Ref: rutishauser1966jacobi; tavare1986gtr; ecma2026.

import { jacobiEigh } from "@hifuku/exact/linalg.js";
import { pyStrip } from "./text.js";

/**
 * @typedef {{nStates: number, freqs: number[], sqrtPi: number[], invSqrtPi: number[],
 *            eigvals: number[], U: number[][], S: number[][]}} Model
 */

/**
 * The frequencies, their roots and the symmetric matrix S = D^(1/2) Q D^(-1/2)
 * of a reversible model normalized to a mean rate of one, in the order of
 * operations of substitution._symmetric_matrix.
 * @param {ArrayLike<number>} exchangeabilities  r_ij for i < j, in row order
 * @param {ArrayLike<number>} freqs  the frequencies, which need not sum to one
 */
export function symmetricMatrix(exchangeabilities, freqs) {
  const f = Array.from(freqs, Number);
  const n = f.length;
  const r = Array.from(exchangeabilities, Number);
  if (r.length !== (n * (n - 1)) / 2) {
    throw new Error(`${n} states need ${(n * (n - 1)) / 2} exchangeabilities, and ` +
                    `${r.length} were given`);
  }
  if (!f.every((x) => x > 0) || !r.every((x) => x > 0)) {
    throw new Error("every frequency and every exchangeability must be positive");
  }
  const rate = Array.from({ length: n }, () => new Array(n).fill(0));
  let k = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      rate[i][j] = rate[j][i] = r[k++];
    }
  }
  let total = f[0];
  for (let i = 1; i < n; i++) total = total + f[i];
  const pi = f.map((x) => x / total);
  const sqrtPi = pi.map((p) => Math.sqrt(p));
  const invSqrtPi = sqrtPi.map((q) => 1 / q);
  /** @type {number[]} */
  const d = [];
  for (let i = 0; i < n; i++) {
    /** @type {number|null} */
    let acc = null;
    for (let j = 0; j < n; j++) {
      if (j !== i) {
        const term = rate[i][j] * pi[j];
        acc = acc === null ? term : acc + term;
      }
    }
    d.push(/** @type {number} */ (acc));
  }
  let mu = pi[0] * d[0];
  for (let i = 1; i < n; i++) mu = mu + pi[i] * d[i];
  const S = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    S[i][i] = -(d[i] / mu);
    for (let j = i + 1; j < n; j++) {
      S[i][j] = S[j][i] = ((rate[i][j] * sqrtPi[i]) * sqrtPi[j]) / mu;
    }
  }
  return { pi, sqrtPi, invSqrtPi, S };
}

/**
 * The model of these exchangeabilities and frequencies, as
 * substitution._build_model holds it.
 * @param {ArrayLike<number>} exchangeabilities
 * @param {ArrayLike<number>} freqs
 * @param {number} maxSweeps  the most Jacobi sweeps before the method is refused
 * @returns {Model}
 */
export function buildModel(exchangeabilities, freqs, maxSweeps) {
  const { pi, sqrtPi, invSqrtPi, S } = symmetricMatrix(exchangeabilities, freqs);
  const { eigvals, U } = jacobiEigh(S, maxSweeps);
  return { nStates: pi.length, freqs: pi, sqrtPi, invSqrtPi, eigvals, U, S };
}

// The published models, as hifuku.substitution holds them.  Amino acids are
// in the order ARNDCQEGHILKMFPSTWYV; exchangeabilities are r_ij for i < j, in
// row order.

// LG.  Ref: le2008lg.
const LG_EXCH = [
  0.425093, 0.276818, 0.395144, 2.489084, 0.969894, 1.038545, 2.066040,
  0.358858, 0.149830, 0.395337, 0.536518, 1.124035, 0.253701, 1.177651,
  4.727182, 2.139501, 0.180717, 0.218959, 2.547870,
  0.751878, 0.123954, 0.534551, 2.807908, 0.363970, 0.390192, 2.426601,
  0.126991, 0.301848, 6.326067, 0.484133, 0.052722, 0.332533, 0.858151,
  0.578987, 0.593607, 0.314440, 0.170887,
  5.076149, 0.528768, 1.695752, 0.541712, 1.437645, 4.509238, 0.191503,
  0.068427, 2.145078, 0.371004, 0.089525, 0.161787, 4.008358, 2.000679,
  0.045376, 0.612025, 0.083688,
  0.062556, 0.523386, 5.243870, 0.844926, 0.927114, 0.010690, 0.015076,
  0.282959, 0.025548, 0.017416, 0.394456, 1.240275, 0.425860, 0.029890,
  0.135107, 0.037967,
  0.084808, 0.003499, 0.569265, 0.640543, 0.320627, 0.594007, 0.013266,
  0.893680, 1.105251, 0.075382, 2.784478, 1.143480, 0.670128, 1.165532,
  1.959291,
  4.128591, 0.267959, 4.813505, 0.072854, 0.582457, 3.234294, 1.672569,
  0.035855, 0.624294, 1.223828, 1.080136, 0.236199, 0.257336, 0.210332,
  0.348847, 0.423881, 0.044265, 0.069673, 1.807177, 0.173735, 0.018811,
  0.419409, 0.611973, 0.604545, 0.077852, 0.120037, 0.245034,
  0.311484, 0.008705, 0.044261, 0.296636, 0.139538, 0.089586, 0.196961,
  1.739990, 0.129836, 0.268491, 0.054679, 0.076701,
  0.108882, 0.366317, 0.697264, 0.442472, 0.682139, 0.508851, 0.990012,
  0.584262, 0.597054, 5.306834, 0.119013,
  4.145067, 0.159069, 4.273607, 1.112727, 0.078281, 0.064105, 1.033739,
  0.111660, 0.232523, 10.649107,
  0.137500, 6.312358, 2.592692, 0.249060, 0.182287, 0.302936, 0.619632,
  0.299648, 1.702745,
  0.656604, 0.023918, 0.390322, 0.748683, 1.136863, 0.049906, 0.131932,
  0.185202,
  1.798853, 0.099849, 0.346960, 2.020366, 0.696175, 0.481306, 1.898718,
  0.094464, 0.361819, 0.165001, 2.457121, 7.803902, 0.654683,
  1.338132, 0.571468, 0.095131, 0.089613, 0.296501,
  6.472279, 0.248862, 0.400547, 0.098369,
  0.140825, 0.245841, 2.188158,
  3.151815, 0.189510,
  0.249313,
];
const LG_FREQS = [
  0.079066, 0.055941, 0.041977, 0.053052, 0.012937, 0.040767, 0.071586,
  0.057337, 0.022355, 0.062157, 0.099081, 0.064600, 0.022951, 0.042302,
  0.044040, 0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
];

// WAG.  Ref: whelan2001wag.
const WAG_EXCH = [
  0.551571, 0.509848, 0.738998, 1.027040, 0.908598, 1.582850, 1.416720,
  0.316954, 0.193335, 0.397915, 0.906265, 0.893496, 0.210494, 1.438550,
  3.370790, 2.121110, 0.113133, 0.240735, 2.006010,
  0.635346, 0.147304, 0.528191, 3.035500, 0.439157, 0.584665, 2.137150,
  0.186979, 0.497671, 5.351420, 0.683162, 0.102711, 0.679489, 1.224190,
  0.554413, 1.163920, 0.381533, 0.251849,
  5.429420, 0.265256, 1.543640, 0.947198, 1.125560, 3.956290, 0.554236,
  0.131528, 3.012010, 0.198221, 0.0961621, 0.195081, 3.974230, 2.030060,
  0.0719167, 1.086000, 0.196246,
  0.0302949, 0.616783, 6.174160, 0.865584, 0.930676, 0.039437, 0.0848047,
  0.479855, 0.103754, 0.0467304, 0.423984, 1.071760, 0.374866, 0.129767,
  0.325711, 0.152335,
  0.0988179, 0.021352, 0.306674, 0.248972, 0.170135, 0.384287, 0.0740339,
  0.390482, 0.398020, 0.109404, 1.407660, 0.512984, 0.717070, 0.543833,
  1.002140,
  5.469470, 0.330052, 4.294110, 0.113917, 0.869489, 3.894900, 1.545260,
  0.0999208, 0.933372, 1.028870, 0.857928, 0.215737, 0.227710, 0.301281,
  0.567717, 0.570025, 0.127395, 0.154263, 2.584430, 0.315124, 0.0811339,
  0.682355, 0.704939, 0.822765, 0.156557, 0.196303, 0.588731,
  0.249410, 0.0304501, 0.0613037, 0.373558, 0.174100, 0.049931, 0.243570,
  1.341820, 0.225833, 0.336983, 0.103604, 0.187247,
  0.138190, 0.499462, 0.890432, 0.404141, 0.679371, 0.696198, 0.740169,
  0.473307, 0.262569, 3.873440, 0.118358,
  3.170970, 0.323832, 4.257460, 1.059470, 0.0999288, 0.319440, 1.458160,
  0.212483, 0.420170, 7.821300,
  0.257555, 4.854020, 2.115170, 0.415844, 0.344739, 0.326622, 0.665309,
  0.398618, 1.800340,
  0.934276, 0.088836, 0.556896, 0.967130, 1.386980, 0.137505, 0.133264,
  0.305434,
  1.190630, 0.171329, 0.493905, 1.516120, 0.515706, 0.428437, 2.058450,
  0.161444, 0.545931, 0.171903, 1.529640, 6.454280, 0.649892,
  1.613280, 0.795384, 0.139405, 0.216046, 0.314887,
  4.378020, 0.523742, 0.786993, 0.232739,
  0.110864, 0.291148, 1.388230,
  2.485390, 0.365369,
  0.314730,
];
const WAG_FREQS = [
  0.0866279, 0.043972, 0.0390894, 0.0570451, 0.0193078, 0.0367281,
  0.0580589, 0.0832518, 0.0244313, 0.048466, 0.086209, 0.0620286,
  0.0195027, 0.0384319, 0.0457631, 0.0695179, 0.0610127, 0.0143859,
  0.0352742, 0.0708956,
];

// JTT, as the integers of PAML's jones.dat, lower triangle by rows.
// Ref: jones1992jtt.
const JTT_LOWER = [
  58, 54, 45, 81, 16, 528, 56, 113, 34, 10, 57, 310, 86, 49, 9, 105, 29,
  58, 767, 5, 323, 179, 137, 81, 130, 59, 26, 119, 27, 328, 391, 112, 69,
  597, 26, 23, 36, 22, 47, 11, 17, 9, 12, 6, 16, 30, 38, 12, 7, 23, 72, 9,
  6, 56, 229, 35, 646, 263, 26, 7, 292, 181, 27, 45, 21, 14, 54, 44, 30,
  15, 31, 43, 18, 14, 33, 479, 388, 65, 15, 5, 10, 4, 78, 4, 5, 5, 40, 89,
  248, 4, 43, 194, 74, 15, 15, 14, 164, 18, 24, 115, 10, 102, 21, 16, 17,
  378, 101, 503, 59, 223, 53, 30, 201, 73, 40, 59, 47, 29, 92, 285, 475, 64,
  232, 38, 42, 51, 32, 33, 46, 245, 25, 103, 226, 12, 118, 477, 9, 126, 8,
  4, 115, 18, 10, 55, 8, 9, 52, 10, 24, 53, 6, 35, 12, 11, 20, 70, 46, 209,
  24, 7, 8, 573, 32, 24, 8, 18, 536, 10, 63, 21, 71, 298, 17, 16, 31, 62,
  20, 45, 47, 11, 961, 180, 14, 323, 62, 23, 38, 112, 25, 16,
];
const JTT_FREQS = [
  0.076748, 0.051691, 0.042645, 0.051544, 0.019803, 0.040752, 0.061830,
  0.073152, 0.022944, 0.053761, 0.091904, 0.058676, 0.023826, 0.040126,
  0.050901, 0.068765, 0.058565, 0.014261, 0.032102, 0.066005,
];

/**
 * The upper triangle by rows of a symmetric matrix given as PAML's lower
 * triangle by rows, as substitution._paml_lower_to_upper_flat.
 * @param {number[]} lower  n (n - 1)/2 values, rows 1 to n - 1
 * @param {number} n
 */
export function pamlLowerToUpper(lower, n) {
  const m = Array.from({ length: n }, () => new Array(n).fill(0));
  let pos = 0;
  for (let i = 1; i < n; i++) {
    for (let j = 0; j < i; j++) m[i][j] = m[j][i] = lower[pos++];
  }
  /** @type {number[]} */
  const upper = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) upper.push(m[i][j]);
  return upper;
}

/**
 * The exchangeabilities and frequencies of each published model, as
 * hifuku.substitution's constructors give them to _build_model.
 * @type {Record<string, {exchangeabilities: number[], freqs: number[]}>}
 */
export const MODELS = {
  jc69: { exchangeabilities: new Array(6).fill(1), freqs: new Array(4).fill(0.25) },
  lg: { exchangeabilities: LG_EXCH, freqs: LG_FREQS },
  wag: { exchangeabilities: WAG_EXCH, freqs: WAG_FREQS },
  jtt: { exchangeabilities: pamlLowerToUpper(JTT_LOWER, 20), freqs: JTT_FREQS },
};

/**
 * A model name resolved to its parameters and its label, as
 * cli._resolve_model: the name is read in lower case, and "auto" is JC69 for
 * DNA and LG otherwise.  An unknown name is refused.
 * @param {string} name
 * @param {"DNA"|"AA"|null} seqType  the type of the data, which "auto" reads
 * @returns {{key: string, label: string, exchangeabilities: number[], freqs: number[]}}
 */
export function resolveModel(name, seqType) {
  const key = name.toLowerCase();
  if (key === "auto") {
    const chosen = seqType === "DNA" ? "jc69" : "lg";
    return { key: chosen, label: `${chosen} (auto)`, ...MODELS[chosen] };
  }
  if (!Object.hasOwn(MODELS, key)) {
    throw new Error(`unsupported model '${name}'; use one of ${Object.keys(MODELS).sort().join(", ")} or 'auto'`);
  }
  return { key, label: key, ...MODELS[key] };
}

/**
 * The model a framework records, read from its label, as
 * SurveyRun._model: the first word of "lg" or "lg (auto)".
 * @param {string} label
 */
export function frameworkModel(label) {
  return resolveModel(pyStrip(label).split(/\s+/)[0], null);
}
