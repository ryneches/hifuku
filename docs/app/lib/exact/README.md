# @hifuku/exact

Floating-point utilities for JavaScript that give the same bits as a Python
or numpy reference. Each function names the reference that it matches, and
the tests compare it with fixtures that the reference wrote.

The package is plain ES modules with no dependencies and no build step. The
same files run in Node, in a worker and in a browser. Import each module by
its file:

```js
import { fsum } from "@hifuku/exact/sum.js";
```

## Why the results agree

ECMA-262 and IEEE 754 fix the result of each addition, subtraction,
multiplication, division and square root of binary64 values: the exact
result, rounded to nearest with ties to even. A function that uses only
these operations, in the order of its reference, gives the reference's bits
on any machine. A function whose result is defined exactly, such as a
correctly rounded sum, gives the reference's bits in any order. The
functions here use no approximated `Math` function, such as `Math.log2` or
`Math.exp`, whose results ECMA-262 does not fix.

## Modules

| Module | Exports | Reference |
| --- | --- | --- |
| `sum.js` | `fsum` | Python's `math.fsum`, correctly rounded |
| `stats.js` | `quantileLinear` | `numpy.quantile`, linear method |
| `format.js` | `formatG17`, `pyRepr`, `floatHex` | Python's `format(x, ".17g")`, `repr` of a float, and `float.hex` |
| `round.js` | `roundHalfEven` | Python's `round` |
| `pcg64.js` | `Pcg64` | numpy's `PCG64` and `Generator.integers(0, n)` |
| `seedsequence.js` | `generateState`, `pcg64Seeded` | numpy's `SeedSequence(seed).generate_state` for an integer seed, and the state of `np.random.default_rng(seed)` |
| `splitmix64.js` | `splitmix64` | SplitMix64, as `hifuku.tree_io.leaf_value` |
| `xoroshiro.js` | `step`, `jump` | xoroshiro128+, as `hifuku.wgsl.xoroshiro` |
| `linalg.js` | `jacobiEigh`, `inverse2x2` | `hifuku.substitution.jacobi_eigh`, `hifuku.anchor_triangle._inverse_2x2` |

## Conformance fixtures

The folder `conformance/` holds one fixture for each module: inputs, and
the outputs of the reference, with the versions of Python and numpy that
computed them. The script `scripts/exact_conformance.py` of the Hifuku
repository writes them, and a test of that repository makes sure that they
are current. The tests in `test/` compare each module with its fixture.

## License

BSD 3-Clause, as Hifuku.
