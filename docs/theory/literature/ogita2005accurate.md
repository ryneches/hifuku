# Review: Accurate Sum and Dot Product

!!! info "Citation"
    - **Ogita, T., Rump, S. M. and Oishi, S. (2005).** Accurate sum and dot product. *SIAM Journal on Scientific Computing*, **26**(6), 1955–1988.
    - [:material-lock: DOI](https://doi.org/10.1137/030601818)

## Abstract

> Algorithms for summation and dot product of floating-point numbers are
> presented which are fast in terms of measured computing time. We show that
> the computed results are as accurate as if computed in twice or K-fold
> working precision, K ≥ 3. For twice the working precision our algorithms for
> summation and dot product are some 40% faster than the corresponding XBLAS
> routines while sharing similar error estimates. Our algorithms are widely
> applicable because they require only addition, subtraction, and
> multiplication of floating-point numbers in the same working precision as
> the given data. Higher precision is unnecessary, algorithms are straight
> loops without branch, and no access to mantissa or exponent is necessary.

## The question

The paper asks for summation and dot product algorithms whose results are as
accurate as if computed in twice, or K times, the working precision and then
rounded to working precision. The algorithms must use only addition,
subtraction and multiplication in the working precision, with no branches and
no access to the exponent or significand, so that they are fast in measured
time and not only in operation count (Section 1).

## The method

The algorithms rest on two error-free transformations (Section 3). Knuth's
TwoSum gives, for floating-point a and b, the pair x = fl(a + b) and y with
a + b = x + y exactly, in 6 operations and with no branch (Algorithm 3.1).
TwoProduct gives x = fl(a b) and y with a b = x + y, either through Dekker's
splitting in 17 operations (Algorithms 3.2 and 3.3) or, with a fused
multiply-add, as y = FMA(a, b, -x) in 2 operations (Algorithm 3.5).
Theorem 3.4 states the bounds |y| <= eps |x| for both, and the effect of
underflow on TwoProduct.

Dot2 (Algorithm 5.3) runs the ordinary dot product and, beside it, sums the
error terms of every product and every partial sum:

    [p, s] = TwoProduct(x_1, y_1)
    for i = 2 : n
        [h, r] = TwoProduct(x_i, y_i)
        [p, q] = TwoSum(p, h)
        s = fl(s + (q + r))
    res = fl(p + s)

The paper notes that p equals fl(x^T y), the plain floating-point dot product,
so that res is that result plus the summed error terms (Section 5). The error
terms are added in working precision, not by further error-free
transformations, because they are already small relative to p. This reduces the
cost from 31n to 25n operations, or to 6n - 3 with a fused multiply-add and an
exact three-term addition (Proposition 5.5).

## The results

Proposition 5.5 bounds the error of Dot2 by

    |res - x^T y| <= eps |x^T y| + gamma_n^2 |x^T| |y|,

with gamma_n = n eps / (1 - n eps), and Corollary 5.7 restates it relative to
the condition number of the dot product: the relative error is at most eps plus
a modest multiple of eps^2 times the condition number. This is the bound that a
result computed in twice the working precision and then rounded would have.
Dot2Err (Algorithm 5.8) also returns a rigorous bound err with
res - err <= x^T y <= res + err, computed in floating point and valid with
underflow, at a cost of 27n + 4 operations, or 8n + 8 with a fused multiply-add
(Corollary 5.9). SumK and DotK (Algorithms 4.8 and 5.10) extend the scheme to K
times the working precision.

In measured time, Dot2 was about 40% faster than the corresponding XBLAS
routine with a similar bound (abstract), close to the ratio 37 : 25 of their
operation counts (Section 6). A matrix-vector residual through Dot2 took about
4 to 5 times as long as the BLAS routine in working precision (Table 6.6).

## Relevance to Hifuku

The WGSL rebuild of a transition matrix forms each entry as a dot product of
length S over the eigenvalues, with every input held as a float-float pair and
every product and sum taken in float-float. Dot2 gives the same order of error
with fewer operations: the plain float32 dot product of the high parts, plus an
error accumulator in float32. Its structure also answers whether a base and a
correction separate. The base p is the ordinary float32 result, and s depends
only on the operands and on the partial sums of the base, which a second pass
can recompute. The terms of the low parts of the inputs, which the paper does
not need because its inputs are exact floating-point numbers, are of first
order and are added to s in the same way. The paper assumes exact rounding to
nearest; the WGSL engine checks this on each device, and its error-free
transformations need the defenses against reassociation that the engine
already uses.
