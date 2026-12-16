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

The modules arrive in phase 2 of `PLAN_JS_PACKAGES.md` in the repository.

## License

BSD 3-Clause, as Hifuku.
