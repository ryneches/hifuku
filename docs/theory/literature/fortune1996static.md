# Review: Static Analysis Yields Efficient Exact Integer Arithmetic for Computational Geometry

!!! info "Citation"
    - **Fortune, S. and Van Wyk, C. J. (1996).** Static analysis yields efficient exact integer arithmetic for computational geometry. *ACM Transactions on Graphics*, **15**(3), 223–248.
    - [:material-lock: DOI](https://doi.org/10.1145/231731.231735)

## Abstract

> Geometric algorithms are usually described assuming that arithmetic
> operations are performed exactly on real numbers. A program implemented using
> a naive substitution of floating-point arithmetic for real arithmetic can
> fail, since geometric primitives depend upon sign-evaluation and may not be
> reliable if evaluated approximately. Geometric primitives are reliable if
> evaluated exactly with integer arithmetic, but this degrades performance
> since software extended-precision arithmetic is required.
>
> We describe static-analysis techniques that reduce the performance cost of
> exact integer arithmetic used to implement geometric algorithms. We have used
> the techniques for a number of examples, including line-segment intersection
> in two dimensions, Delaunay triangulations, and a three-dimensional
> boundary-based polyhedral modeller. In general, the techniques are
> appropriate for algorithms that use primitives of relatively low algebraic
> total degree, e.g., those involving flat objects (points, lines, planes) in
> two or three dimensions. The techniques have been packaged in a preprocessor
> for reasonably convenient use.

## The question

A geometric predicate, such as the orientation of four points or the incircle
test, needs only the sign of a polynomial in its inputs. Floating-point
evaluation of the polynomial is fast but can give the wrong sign when the value
is close to zero. Exact integer evaluation always gives the right sign but, with
a general multiprecision library, costs a factor of about 60 to 100 (Section
3.1). The paper asks how to keep the speed of floating point on the common
inputs and still decide every sign correctly.

## The method

The paper evaluates each predicate in two levels, which it calls a
floating-point filter (Section 3.2). The first level evaluates the polynomial in
double precision. If the magnitude of the result exceeds an error bound, its
sign is the true sign. Only otherwise does the second level evaluate the
polynomial exactly.

The paper gives a cost model for this scheme. If a program spends a fraction
a of its time in arithmetic and the arithmetic becomes f times slower, the
program becomes 1 + (f - 1) a times slower. For a two-level scheme,

    f = f_E + f_R + x e,

where f_E is the cost of the error bound and its test, f_R the cost of recording
the expression for a later exact evaluation, x the fraction of tests that need
the exact level, and e the cost of that level. The terms f_E and f_R apply when
no test needs the exact level, so they bound f from below. When the error bound
and the record are kept at run time, operator by operator, the paper measured
f between 35 and 48 with x = 0.

The contribution is to move f_E and f_R to compile time (Section 4). The
predicates of an algorithm are fixed polynomials, and the bit lengths of their
inputs are known. From these alone, a static bound on the absolute error of the
double-precision evaluation follows by induction over the expression
(Section 4.1): a bound on the bit length of each subexpression, then a bound
maxerr on its error. The run-time test is then two comparisons of the computed
value against a constant. The exact level is generated code specialized to the
expression, with each integer held as a sum of doubles of radix 2^23
(Section 4.2). A preprocessor, LN, generates both levels from a description of
the predicate (Section 5).

## The results

On generic inputs, programs built with LN run almost as fast as their
floating-point versions; on inputs constructed to be nearly degenerate, the
penalty was usually below a factor of two (Section 1). The fraction of tests
that needed the exact level rose from a few percent on random data to nearly
all tests on nearly degenerate data (Figures 8 to 10), and the run time grew
much less than that fraction, because the cost of the exact level is paid only
by those tests.

The static bound does not use the values of the inputs, so it is larger than a
bound computed at run time from the actual operands. For the homogeneous
three-dimensional orientation test on 31-bit inputs, the paper gives a static
bound of about 1.2 x 10^24 against a run-time bound of about 4 x 10^21, and notes that
it is tightest when the inputs are near their largest allowed magnitude
(Section 4.1).

The paper also notes a choice that precedes any filter: which parts of a
program need exact arithmetic at all (Section 7.1). Its polyhedral modeller
rounds the results of transformations and filters only the Boolean
operations.

## Relevance to Hifuku

A survey compares the log-likelihood of each candidate tree with the gate and
with the elite of its niche, and compares its chart coordinates with the edges
of a cell. Only the outcome of each comparison matters, as only the sign of a
predicate matters here. A filter in the paper's sense would evaluate a
candidate at the hardware precision of the device, and repeat the evaluation at
full precision only when the comparison falls within the error bound of the
first evaluation. The cost model applies as stated: the fraction x is the
fraction of candidates within the bound, and f_E is the cost of computing and
testing the bound. The static bound is the form that fits a GPU kernel best,
because it adds no per-operation work to the first level.
