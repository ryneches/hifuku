// The page's model and chart constants against Python's, bit for bit: the
// symmetric matrix, the Jacobi eigensystem and the model words of every
// shipped model, and the trilateration constants of every chart.  Python's
// values are the fixture host_math.json, which web_export.py writes.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { buildModel, jacobiEigh, modelWords, symmetricMatrix } from "../../docs/app/model.js";
import { trilaterationArrays } from "../../docs/app/chart.js";
import { toBase64Words } from "../../docs/app/numeric.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const F = read("../fixtures/host_math.json");

/**
 * The binary64 bit patterns of numbers, nested as given, so that a
 * comparison sees every bit, the sign of zero included.
 * @param {any} x
 * @returns {any}
 */
function bits(x) {
  if (Array.isArray(x)) return x.map(bits);
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  return view.getBigUint64(0).toString(16);
}

describe("models", () => {
  for (const [name, m] of Object.entries(F.models)) {
    test(`${name}: the symmetric matrix and the roots of the frequencies are Python's`, () => {
      const got = symmetricMatrix(m.exchangeabilities, m.freqs);
      expect(bits(got.pi)).toEqual(bits(m.pi));
      expect(bits(got.sqrtPi)).toEqual(bits(m.sqrt_pi));
      expect(bits(got.invSqrtPi)).toEqual(bits(m.inv_sqrt_pi));
      expect(bits(got.S)).toEqual(bits(m.S));
    });

    test(`${name}: the Jacobi eigensystem is Python's`, () => {
      const got = jacobiEigh(m.S, F.jacobi_max_sweeps);
      expect(bits(got.eigvals)).toEqual(bits(m.eigvals));
      expect(bits(got.U)).toEqual(bits(m.U));
    });

    test(`${name}: the model words are Python's`, () => {
      const model = buildModel(m.exchangeabilities, m.freqs, F.jacobi_max_sweeps);
      expect(toBase64Words(modelWords(model))).toBe(m.words);
    });
  }

  test("a model that cannot be built is refused", () => {
    expect(() => symmetricMatrix([1, 1, 1, 1, 1], [0.25, 0.25, 0.25, 0.25])).toThrow(/exchangeabilities/);
    expect(() => symmetricMatrix([1, 1, 1, 1, 1, 1], [0.25, 0.25, 0.5, 0])).toThrow(/positive/);
  });
});

describe("charts", () => {
  for (const [name, c] of Object.entries(F.charts)) {
    test(`${name}: the trilateration constants are Python's`, () => {
      const [P1, P2, P3] = c.vertices;
      const got = trilaterationArrays(P1, P2, P3);
      expect(bits(got.aInv)).toEqual(bits(c.a_inv));
      expect(bits(got.mBaryInv)).toEqual(bits(c.m_bary_inv));
      expect(bits(got.rhsOff)).toEqual(bits(c.rhs_off));
      expect(bits(got.p3)).toEqual(bits(c.p3));
    });
  }

  test("a singular chart is refused", () => {
    expect(() => trilaterationArrays([0, 0], [1, 0], [2, 0])).toThrow(/singular/);
  });
});

describe("exported tasks", () => {
  for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
    const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);
    for (const task of fw.tasks) {
      test(`${dataset} ${task.gene}: the model words built from the model as given are the export's`, () => {
        const { exchangeabilities, freqs } = task.inputs.model_params;
        const model = buildModel(exchangeabilities, freqs, fw.constants.jacobi_max_sweeps);
        expect(toBase64Words(modelWords(model))).toBe(task.inputs.model);
      });
    }
  }
});
