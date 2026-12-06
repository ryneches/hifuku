# Review: Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates

!!! info "Citation"
    - **Shewchuk, J. R. (1997).** Adaptive precision floating-point arithmetic and fast robust geometric predicates. *Discrete & Computational Geometry*, **18**(3), 305–363.
    - [:material-lock: DOI](https://doi.org/10.1007/PL00009321)

## Abstract

> Exact computer arithmetic has a variety of uses, including the robust
> implementation of geometric algorithms. This article has three purposes. The
> first is to offer fast software-level algorithms for exact addition and
> multiplication of arbitrary precision floating-point values. The second is to
> propose a technique for adaptive precision arithmetic that can often speed
> these algorithms when they are used to perform multiprecision calculations
> that do not always require exact arithmetic, but must satisfy some error
> bound. The third is to use these techniques to develop implementations of
> several common geometric calculations whose required degree of accuracy
> depends on their inputs. These robust geometric predicates are adaptive;
> their running time depends on the degree of uncertainty of the result, and is
> usually small.
>
> These algorithms work on computers whose floating-point arithmetic uses radix
> two and exact rounding, including machines complying with the IEEE 754
> standard. The inputs to the predicates may be arbitrary single or double
> precision floating-point numbers. C code is publicly available for the
> two-dimensional and three-dimensional orientation and incircle tests, and
> robust Delaunay triangulation using these tests. Timings of the
> implementations demonstrate their effectiveness.

## The question

The paper has three parts. The first gives algorithms for exact addition and
multiplication of floating-point numbers held as expansions, which are sums of
ordinary floating-point numbers with nonoverlapping significands (Section 2).
The second asks how to compute an expression to only the accuracy that each
input requires, reusing earlier, less accurate work instead of starting again
(Section 3). The third applies both to the orientation and incircle predicates,
in two and three dimensions (Section 4).

## The method

The algorithms assume binary arithmetic that rounds exactly to nearest, with
ties to even for some of them. TWO-SUM, FAST-TWO-SUM and TWO-PRODUCT each
compute an approximate result in their first line, and the roundoff error of
that result in the remaining lines (Section 3.2). The paper notes that the
error lines can be postponed until the error is needed.

Section 3.2 extends this to a whole expression. In the expression tree, each
lowest operation is written as x_i + y_i, where x_i is the computed value and
y_i its roundoff error, with |y_i| <= eps |x_i|. The expression is then
expanded into a polynomial in the x_i and y_i, and its terms are grouped by the
number of y factors: T_0 holds the terms with no y factor, T_1 those with one,
and so on, so that T_k has magnitude O(eps^k). The sum of T_0 to T_{j-1},
computed exactly, is an approximation A_j with error O(eps^j), and A_j is
A_{j-1} plus T_{j-1}.

The method that the paper recommends computes, at each stage, C_j = A_{j-1}
plus a floating-point approximation of T_{j-1}, a correctional term
(Figure 18). Because T_{j-1} is already of order eps^{j-1}, its own rounding
error is of order eps^j, so C_j has an O(eps^j) bound for little work. If C_j is
not accurate enough, it is discarded, and the exact T_{j-1} is added to A_{j-1}
to form A_j. The exact work is reused; the correctional terms are not. The
first stage, C_1, is the floating-point value of T_0, and testing it against its
bound is Fortune and Van Wyk's floating-point filter.

Each stage has a forward error bound that is computed at run time from the
operands, with coefficients rounded up to p-bit constants and the rounding of
the bound itself included (Section 4.3 and Table 1). For ORIENT2D the first
stage is correct in sign if |A| >= (3 eps + 16 eps^2) (|x_5| + |x_6|), where
x_5 and x_6 are the two computed products.

## The results

ORIENT2D runs up to four stages, A to D, and INCIRCLE, ORIENT3D and INSPHERE
are built the same way. In a two-dimensional Delaunay triangulation of a
million points, almost every call stopped at the first stage, and the robust
predicates added about 8% to the run time on random points and up to 30% on
difficult point sets (Table 8). In three dimensions the cost was about 35% on
random points and larger on points near a sphere (Table 9). On a tilted grid,
the program with plain floating-point predicates did not terminate, because a
rounding error had made its mesh inconsistent. Three of the four predicates
were faster than the two-level LN predicates of Fortune and Van Wyk, which use
a static bound; the paper attributes this to the run-time bound and the extra
stages (Section 4.5).

Two observations bear on an implementation. When only a sign is needed, a
stage can be tested earlier, and a value that survives the stage before the
exact one is nearly always zero (Section 4.3). Moving the first stage into a
procedure of its own, which calls the later stages only when needed, reduced
the time of the first stage by 25%, which the author attributes to register
allocation (Section 4.3).

## Caveats the paper states

A compiler that treats floating-point expressions as real expressions can
remove the error terms; for example, it can simplify the second line of
FAST-TWO-SUM away. Extended-precision registers round twice and break the
error terms. Both must be checked on each platform (Section 5).

## Relevance to Hifuku

The decomposition into T_0, T_1, ... is the one that applies to the transition
matrix rebuild of the WGSL engine, which computes each entry
R_ij sum_l U_il U_jl expm1(lambda_l t) in float-float. With the high parts of the
inputs as the first approximation, T_0 is the float32 evaluation from the high
parts alone. The first correction holds the terms linear in the low parts and
the roundoff errors of the float32 evaluation. Both can be formed from the
inputs without values stored by the first evaluation, and the remaining terms
are of second order. The caveat on compilers applies directly: the WGSL
specification permits reassociation, which is the failure that Section 5
describes, so the error terms need the defenses that the WGSL engine already
uses.
