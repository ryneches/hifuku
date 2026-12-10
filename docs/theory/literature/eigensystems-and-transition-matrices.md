# Review: Jacobi's method for the symmetric eigenproblem, and the sensitivity of the matrix exponential

!!! info "Citations"
    - **Rutishauser, H. (1966).** The Jacobi method for real symmetric
      matrices. *Numerische Mathematik*, **9**(1), 1-10.
      [:material-lock: DOI](https://doi.org/10.1007/BF02165223)
      Bibliography key `rutishauser1966jacobi`.
    - **Demmel, J., & Veselić, K. (1992).** Jacobi's method is more accurate
      than QR. *SIAM Journal on Matrix Analysis and Applications*, **13**(4),
      1204-1245.
      [:material-lock: DOI](https://doi.org/10.1137/0613074)
      Bibliography key `demmel1992jacobi`.
    - **Golub, G. H., & Van Loan, C. F. (2013).** *Matrix Computations*, fourth
      edition. Johns Hopkins University Press.
      [:material-lock: DOI](https://doi.org/10.1137/1.9781421407944)
      Bibliography key `golub2013matrix`.
    - **Van Loan, C. (1977).** The sensitivity of the matrix exponential.
      *SIAM Journal on Numerical Analysis*, **14**(6), 971-981.
      [:material-lock: DOI](https://doi.org/10.1137/0714065)
      Bibliography key `vanloan1977sensitivity`.
    - **Higham, N. J. (2008).** *Functions of Matrices: Theory and
      Computation*. Society for Industrial and Applied Mathematics.
      [:material-lock: DOI](https://doi.org/10.1137/1.9780898717778)
      Bibliography key `higham2008functions`.
    - **Ecma International (2026).** *ECMAScript 2026 Language
      Specification*, Standard ECMA-262, 17th edition.
      [:material-web: Specification](https://262.ecma-international.org/17.0/)
      Bibliography key `ecma2026`.

## Scope

Hifuku's engines compute each transition matrix \( P(t) = e^{Qt} \) of a
reversible substitution model from an eigensystem of the symmetric matrix
\( S = D^{1/2} Q D^{-1/2} \), \( D = \mathrm{diag}(\pi) \). This review
collects what the derivations of that computation use: a deterministic
eigensolver (Rutishauser; Golub and Van Loan), the accuracy of its result
(Demmel and Veselić; Golub and Van Loan), the sensitivity of the exponential
to an error in its argument (Van Loan; Higham), and the rules that make the
eigensolver give the same bits in Python and in JavaScript (ECMA-262).

The parts read are: all of Rutishauser and of Van Loan; sections 1, 2.1 and
the opening of section 3 of Demmel and Veselić; sections 8.1.2, 8.1.4 and 8.5.1
to 8.5.5 of Golub and Van Loan; sections 4.5, 10.2 and 10.7.2 of Higham; and
sections 6.1.6.1, 21.3.2 (introduction), 21.3.2.17 and 21.3.2.33 of ECMA-262.
Page numbers are those of each source. Golub and Van Loan is a scanned book,
so every statement below from it was checked against the page image.

## Abstracts

> **Demmel & Veselić (1992).** It is shown that Jacobi's method (with a
> proper stopping criterion) computes small eigenvalues of symmetric positive
> definite matrices with a uniformly better relative accuracy bound than QR,
> divide and conquer, traditional bisection, or any algorithm which first
> involves tridiagonalizing the matrix. Modulo an assumption based on
> extensive numerical tests, Jacobi's method is optimally accurate in the
> following sense: if the matrix is such that small relative errors in its
> entries cause small relative errors in its eigenvalues, Jacobi will compute
> them with nearly this accuracy. In other words, as long as the matrix has
> small relative errors in each component, even using infinite precision will
> not improve on Jacobi (modulo factors of dimensionality). It is also shown
> that the eigenvectors are computed more accurately by Jacobi than
> previously thought possible. Similar results are proved for using one-sided
> Jacobi for the singular value decomposition of a general matrix.

> **Van Loan (1977).** In this paper we examine how the matrix exponential
> \( e^{At} \) is affected by perturbations in \( A \). Elementary techniques
> using log norms and the Jordan and Schur factorizations indicate that
> \( e^{At} \) is least sensitive when \( A \) is normal. Through the
> formulation of an exponential condition number, more insight is gained into
> the complicated connection between the condition of the eigensystem of
> \( A \) and the sensitivity of \( e^{At} \).

Rutishauser's paper is a handbook procedure and has no abstract. The two
books and the specification are summarized by section below.

## Jacobi's method

### The rotation

A Jacobi rotation \( J(p, q, \theta) \) differs from the identity only in
rows and columns \( p \) and \( q \), where it holds \( c \) and \( s \)
(Rutishauser p. 1; Golub and Van Loan §8.5.1, p. 477). The method replaces
\( A \) by \( B = J^T A J \) with \( c \) and \( s \) chosen so that
\( b_{pq} = 0 \). Because the Frobenius norm is invariant under orthogonal
transformations,

$$\mathrm{off}(B)^2 = \mathrm{off}(A)^2 - 2a_{pq}^2, \qquad \mathrm{off}(A) = \Big(\sum_{i \ne j} a_{ij}^2\Big)^{1/2}, \tag{8.5.2}$$

so each rotation moves \( A \) toward diagonal form (Golub and Van Loan
p. 477).

The two sources compute the rotation the same way. Golub and Van Loan's
Algorithm 8.5.1, `symSchur2` (p. 478), sets \( c = 1, s = 0 \) when
\( a_{pq} = 0 \), and otherwise

$$\tau = \frac{a_{qq} - a_{pp}}{2a_{pq}}, \qquad t = \begin{cases} 1/(\tau + \sqrt{1 + \tau^2}) & \tau \ge 0, \\ 1/(\tau - \sqrt{1 + \tau^2}) & \tau < 0, \end{cases} \qquad c = \frac{1}{\sqrt{1 + t^2}}, \qquad s = t c.$$

Rutishauser writes the same root as
\( t = \operatorname{sign}(\theta)/(|\theta| + \sqrt{1 + \theta^2}) \) with
\( \theta = \tau \) (p. 4; p. 6). Both take the root of smaller modulus,
which gives \( |\theta| \le \pi/4 \) for the rotation angle. Golub and Van
Loan state that this choice maximizes \( c \), minimizes
\( \|B - A\|_F \), and is needed in the convergence theory because it
prevents the exchange of nearly converged diagonal entries (pp. 478-479).
Rutishauser takes \( t = a_{pq}/h \), \( h = a_{qq} - a_{pp} \), when
\( |h| + 100|a_{pq}| = |h| \) in floating point (p. 4).

### Updates

The new diagonal entries are \( b_{pp} = a_{pp} - t a_{pq} \) and
\( b_{qq} = a_{qq} + t a_{pq} \) (Golub and Van Loan p. 480; Rutishauser
p. 6). Rutishauser recommends these forms in place of the direct
\( c^2 a_{pp} - 2cs\, a_{pq} + s^2 a_{qq} \), and likewise, with
\( \tau_R = \tan(\varphi/2) = s/(1 + c) \), the forms

$$a_{pj}^{(\mathrm{new})} = a_{pj} - s\,(a_{qj} + \tau_R\, a_{pj}), \qquad a_{qj}^{(\mathrm{new})} = a_{qj} + s\,(a_{pj} - \tau_R\, a_{qj})$$

for the other entries of rows \( p \) and \( q \) and for the eigenvector
matrix (p. 6). He also accumulates the diagonal increments \( t a_{pq} \)
over a sweep in a separate array and adds them to the diagonal at the end of
each sweep (p. 7). Both measures reduce the accumulation of rounding error.

Demmel and Veselić's Algorithm 3.1 (p. 1218) is a simplified version of
Rutishauser's that applies the rotation with \( c \) and \( s \) directly and
omits the delayed diagonal updates, to keep their error analysis clear.

### Sweep order and termination

The cyclic-by-row order takes the pivots \( (p, q) \) row by row over the
upper triangle, \( p = 1, \dots, n-1 \), \( q = p+1, \dots, n \). One pass of
the \( N = n(n-1)/2 \) rotations is a sweep (Rutishauser p. 5; Golub and Van
Loan Algorithm 8.5.3, p. 480). The cyclic method converges quadratically
(Rutishauser p. 2; Golub and Van Loan p. 480, citing Wilkinson 1962 and van
Kempen 1966). No theory predicts the number of sweeps. Brent and Luk argued
heuristically that it grows as \( \log n \) (Golub and Van Loan p. 480), and
Rutishauser reports 6 to 10 sweeps in practice (p. 2).

Rutishauser's procedure has no tolerance. It stops when the sum of the
moduli of the superdiagonal entries is exactly zero, and runs at most 50
sweeps (pp. 2-3). In the first three sweeps it rotates only when
\( |a_{pq}| > 0.2\, s_{\mathrm{off}}/n^2 \), with \( s_{\mathrm{off}} \) that
sum. After the fourth sweep it sets \( a_{pq} \) to zero, and skips the
rotation, when \( |d_p| + 100|a_{pq}| = |d_p| \) and
\( |d_q| + 100|a_{pq}| = |d_q| \) (pp. 4-5). His footnote 2 (p. 2) states
the condition for this to terminate: \( a + \varepsilon = a \) must hold for
\( \varepsilon \) small against \( a \), and an underflow must give zero.
The procedure does not order the eigenvalues (p. 3).

Golub and Van Loan's algorithms instead stop when
\( \mathrm{off}(A) \le \mathrm{tol} \cdot \|A\|_F \) (pp. 479-480). Demmel
and Veselić stop when \( |H_{ij}| \le \mathrm{tol} \cdot (H_{ii} H_{jj})^{1/2} \)
for every pair, the criterion their relative accuracy needs (p. 1206).

## Accuracy of the computed eigensystem

### A priori

Jacobi and QR are both backward stable, and so compute every eigenvalue
with an absolute error of order \( p(n)\,\varepsilon\,\|H\|_2 \), with
\( p(n) \) a slowly growing function of \( n \) (Demmel and Veselić p. 1204).
From Wilkinson's analysis, if \( r \) sweeps of the cyclic algorithm give the
diagonal \( d_1, \dots, d_n \), then

$$\Big(\sum_{i=1}^{n} (d_i - \lambda_i)^2\Big)^{1/2} \le (\mathrm{tol} + k_r u)\, \|A\|_F$$

for some ordering of the eigenvalues, where \( k_r \) depends mildly on
\( r \) (Golub and Van Loan §8.5.5, pp. 480-481). Rutishauser quotes
Wilkinson's bound \( 18.2\, n^{1.5} r\, \|A_0\|\, \Theta \) on each
eigenvalue (p. 7). The relative bounds of Demmel and Veselić (their (1.2),
Theorem 2.3) need \( H \) positive definite and grow with
\( \kappa(A) \), \( H = DAD \).

### A posteriori

Golub and Van Loan §8.1 gives bounds in terms of quantities that can be
computed from the result. For symmetric \( A \) and \( A + E \),

$$|\lambda_k(A + E) - \lambda_k(A)| \le \|E\|_2 \tag{Corollary 8.1.6, p. 442}$$

and \( \sum_i (\lambda_i(A + E) - \lambda_i(A))^2 \le \|E\|_F^2 \)
(Wielandt-Hoffman, Theorem 8.1.4, p. 442). If \( Q_1 \) has orthonormal
columns and \( AQ_1 - Q_1 S = E_1 \) with \( S \) symmetric, then there are
eigenvalues \( \mu_k \) of \( A \) with
\( |\mu_k - \lambda_k(S)| \le \sqrt{2}\, \|E_1\|_2 \) (Theorem 8.1.13,
p. 446).

Theorem 8.1.16 (p. 447) drops the orthonormality: if
\( AX_1 - X_1 S = F_1 \), \( S = X_1^T A X_1 \), and
\( \|X_1^T X_1 - I_r\|_2 = \tau < 1 \), then
\( |\mu_k - \lambda_k(S)| \le \sqrt{2}\,(\|F_1\|_2 + \tau(2 + \tau)\|A\|_2) \).
Its proof (p. 448) takes the thin SVD \( U^T X_1 V = \Sigma \) and the matrix
\( Q = UV^T \) with orthonormal columns, and shows

$$\|Q - X_1\|_2 = \|I_r - \Sigma\|_2 \le \tau. \tag{8.1.7}$$

The printed proof writes this through the smallest singular value. The
general statement follows from \( |1 - \sigma| \le |1 - \sigma^2| \) for
\( \sigma \ge 0 \), so \( \max_i |1 - \sigma_i| \le \max_i |1 - \sigma_i^2| = \tau \)
whichever singular value is extreme. The proof also gives
\( \|X_1\|_2^2 \le 1 + \tau \) (8.1.6) and
\( \|E_1\|_2 \le \|F_1\|_2 + \|Q - X_1\|_2 \|A\|_2 (1 + \|X_1\|_2^2) \)
(8.1.5), where \( E_1 = AQ - QS \).

## Sensitivity of the matrix exponential

### The perturbation identity

For any \( A \) and \( E \),

$$e^{(A+E)t} = e^{At} + \int_0^t e^{A(t-s)}\, E\, e^{(A+E)s}\, ds \tag{Van Loan (1.3), p. 971}$$

(Higham (10.13), p. 238). With
\( \phi(t) = \|e^{(A+E)t} - e^{At}\| / \|e^{At}\| \), the identity gives
\( \phi(t) \le (\|E\|/\|e^{At}\|) \int_0^t \|e^{A(t-s)}\|\, \|e^{(A+E)s}\|\, ds \)
(Van Loan (1.4)). Van Loan works in the 2-norm, with
\( \alpha(A) = \max \operatorname{Re}\lambda(A) \) (p. 972).

### Normal matrices

For normal \( A \), \( \|e^{At}\|_2 = e^{\alpha(A)t} \) (Van Loan (2.12),
p. 976; Higham Theorem 10.12, p. 238, with equality for normal \( A \)).
Van Loan's Lemma 1 (p. 976) and Theorems 2 to 4 (p. 977) then give the
corollary

$$A^*A = AA^* \;\Rightarrow\; \frac{\|e^{(A+E)t} - e^{At}\|_2}{\|e^{At}\|_2} \le t\,\|E\|_2\, e^{\|E\|_2 t} \tag{Van Loan (3.5), p. 977}$$

for any perturbation \( E \), normal or not. When \( A \) and \( E \) commute
the bound is immediate (Van Loan (1.2), p. 971).

### Condition

The Fréchet derivative of the exponential is

$$L(A, E) = \int_0^1 e^{A(1-s)}\, E\, e^{As}\, ds \tag{Higham (10.15), p. 238}$$

(Van Loan p. 972, with \( t \) in place of 1). The relative condition number
is \( \kappa_{\exp}(A) = \|L(A)\|\,\|A\|/\|e^A\| \) (Higham p. 239), and
\( \|A\| \le \kappa_{\exp}(A) \le e^{\|A\|}\|A\|/\|e^A\| \) in any
subordinate norm (Higham Lemma 10.15, p. 240). For normal \( A \),
\( \kappa_{\exp}(A) = \|A\|_2 \), the smallest possible value (Higham Theorem
10.16, p. 240; Van Loan Corollary 2, p. 979, as
\( \nu(A, t) = t\|A\| \)). The proof shows
\( \|L(A, E)\|_2 \le \|e^A\|_2 \|E\|_2 \). Van Loan's Theorem 6 (p. 980)
gives a nonasymptotic relative bound through
\( \hat\nu(A, t) = \max_{0 \le s \le t} \nu(A, s) \).

### Intensity matrices

A matrix is essentially nonnegative if its off-diagonal entries are
nonnegative, and \( e^{At} \ge 0 \) for all \( t \ge 0 \) exactly when
\( A \) is essentially nonnegative (Higham Theorem 10.29, p. 260). An
intensity matrix is essentially nonnegative with zero row sums. Its
exponential is stochastic, and in the \( \infty \)-norm
\( \kappa_{\exp}(A) = \|A\|_\infty \) (Higham Theorem 10.30, pp. 260-261).
A substitution rate matrix \( Q \) is such a matrix.

### Evaluating a function through an eigensystem

If \( A = Z\,\mathrm{diag}(\lambda_i)\,Z^{-1} \), then
\( f(A) = Z\,\mathrm{diag}(f(\lambda_i))\,Z^{-1} \), and an error \( E \) in
evaluating \( f \) of the diagonal gives
\( \|\tilde f(A) - f(A)\| \le \kappa(Z)\,\|E\| \) (Higham §4.5, pp. 81-82).
The method is recommended only when the diagonalizing transformation is
well conditioned. Normal matrices, and so symmetric matrices, are
diagonalized by a unitary matrix, which is perfectly conditioned in the
2-norm. For a symmetric matrix the method is the one of choice (pp. 83-84).

## Exactness of JavaScript arithmetic

ECMA-262 defines "the Number value for \( x \)", written
\( \mathbb{F}(x) \), for an exact real \( x \): the nearest finite Number,
with ties to the even significand. The specification states that this
"corresponds exactly to the behaviour of the IEEE 754-2019 roundTiesToEven
mode" (§6.1.6.1, introduction). `Number::multiply`, `Number::divide` and
`Number::add` each perform the operation "according to the rules of IEEE
754-2019 binary double-precision arithmetic" and return
\( \mathbb{F} \) of the exact result for finite operands (§6.1.6.1.4,
§6.1.6.1.5, §6.1.6.1.7). Subtraction is addition of the negation
(§6.1.6.1.8). Two Math functions are specified exactly:

- `Math.sqrt(x)` returns \( \mathbb{F}(\sqrt{\mathbb{R}(n)}) \), the
  correctly rounded square root (§21.3.2.33).
- `Math.fround(x)` converts to binary32 with roundTiesToEven and back to
  binary64 (§21.3.2.17).

The functions `acos`, `acosh`, `asin`, `asinh`, `atan`, `atanh`, `atan2`,
`cbrt`, `cos`, `cosh`, `exp`, `expm1`, `hypot`, `log`, `log1p`, `log2`,
`log10`, `pow`, `random`, `sin`, `sinh`, `tan` and `tanh` are
implementation-approximated: the specification fixes only boundary cases and
recommends, without requiring, the algorithms of fdlibm (§21.3.2,
introductory note). These sections were read in the living draft of the
specification at tc39.es on 10 December 2026. Their numbers in the cited
edition are to be confirmed against it.

## Relevance to Hifuku

### A shared eigensolver

The engines need one eigensystem of \( S \) that Python and JavaScript
compute identically. A cyclic-by-row Jacobi method with Rutishauser's
rotation, run to exact termination, uses only addition, subtraction,
multiplication, division, the absolute value and the square root. IEEE 754
fixes each of these in Python, and ECMA-262 fixes each in JavaScript, so the
two produce the same bits when they perform the same operations in the same
order. LAPACK's routines, which `scipy.linalg.eigh` calls, do not give this:
their results depend on the BLAS build and the processor. The Python side
must avoid library reductions (`np.dot`, `@`, `np.sum`), whose order the
library chooses. A fixed order of the eigenpairs is part of the algorithm,
because the procedure itself does not sort them.

The relative accuracy of Demmel and Veselić does not apply. \( -S \) is
positive semidefinite with a zero eigenvalue, so \( \kappa(A) \) is not
finite. The absolute backward stability does apply.

### A bound on each transition matrix against the model

For a reversible model, \( S \) is symmetric and its largest eigenvalue is
zero, so \( \alpha(S) = 0 \) and \( \|e^{St}\|_2 = 1 \). The derivation that
follows from this review has three steps, each from a source above:

1. The computed eigenvector matrix \( \tilde U \) is close to orthogonal. Its
   orthogonal polar factor \( Q \) satisfies
   \( \|Q - \tilde U\|_2 \le \tau = \|\tilde U^T \tilde U - I\|_2 \)
   (Golub and Van Loan (8.1.7)).
2. \( Q \tilde\Lambda Q^T \) is symmetric and its exponential is exactly
   \( Q e^{\tilde\Lambda t} Q^T \). Its distance from \( S \) follows from
   the computed residual \( S\tilde U - \tilde U\tilde\Lambda \) and from
   \( \tau \) (Golub and Van Loan (8.1.5)-(8.1.7)).
3. With \( E = Q\tilde\Lambda Q^T - S \), Van Loan's (3.5) for the normal
   matrix \( S \) bounds
   \( \|e^{(S+E)t} - e^{St}\|_2 \le t\,\|E\|_2\, e^{\|E\|_2 t} \).

The distance between \( \tilde U e^{\tilde\Lambda t} \tilde U^T \) and
\( Q e^{\tilde\Lambda t} Q^T \) follows from step 1, and the scaling by
\( D^{\pm 1/2} \) carries the bound from \( e^{St} \) to \( P(t) \) entry by
entry. The derivation is made symbolically in `docs/theory/algebra/`, with
the residual and \( \tau \) as free symbols.

## In-document navigation

| Source | Section | Content |
|---|---|---|
| Rutishauser | pp. 1-2 | Jacobi rotations, cyclic row-wise scanning, quadratic convergence |
| Rutishauser | pp. 3-5 | The ALGOL procedure, thresholds, termination at exact zero |
| Rutishauser | pp. 6-7 | The rotation parameters and the updates that limit rounding error |
| Demmel & Veselić | 1, pp. 1204-1207 | Absolute backward stability; relative accuracy for positive definite matrices |
| Demmel & Veselić | 3, Algorithm 3.1, p. 1218 | Two-sided Jacobi and its model of arithmetic (3.1) |
| Golub & Van Loan | 8.1.2, p. 442 | Weyl (Corollary 8.1.6) and Wielandt-Hoffman (Theorem 8.1.4) |
| Golub & Van Loan | 8.1.4, pp. 446-448 | Residual bounds, Theorems 8.1.13 and 8.1.16, and (8.1.7) |
| Golub & Van Loan | 8.5.1-8.5.4, pp. 477-480 | off(A), `symSchur2`, classical and cyclic Jacobi |
| Golub & Van Loan | 8.5.5, pp. 480-481 | Wilkinson's error bound for cyclic Jacobi |
| Van Loan | 1-3, pp. 971-977 | The identity (1.3), bounds on the exponential, (3.5) for normal matrices |
| Van Loan | 4, pp. 978-981 | The exponential condition number, Corollary 2, Theorem 6 |
| Higham | 4.5, pp. 81-84 | Functions through an eigensystem; the factor \( \kappa(Z) \) |
| Higham | 10.2, pp. 238-240 | The Fréchet derivative, \( \kappa_{\exp} \), Theorem 10.16 |
| Higham | 10.7.2, pp. 260-261 | Essentially nonnegative and intensity matrices |
| ECMA-262 | 6.1.6.1, 6.1.6.1.4-6.1.6.1.8 | The Number value for \( x \); add, subtract, multiply, divide |
| ECMA-262 | 21.3.2.17; 21.3.2.33 | `Math.fround`, `Math.sqrt` |
| ECMA-262 | 21.3.2, note | The implementation-approximated Math functions |
