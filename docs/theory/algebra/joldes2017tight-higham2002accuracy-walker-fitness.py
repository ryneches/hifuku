"""Derive the error of a walker's fitness on a WebGPU device, and its distance
from the CUDA engine's fitness for the same tree.

The kernels
-----------
WGSL: one workgroup of W invocations per walker.  Invocation i takes patterns
i, i + W, i + 2W, ...; for each it peels the tree to a site value m 2^E with m
in [1/2, 1), raises it to the pattern's weight by the right-to-left binary
method, and multiplies the power into its running product (h + l) 2^E, in
float-float, renormalized after every product as in product.wgsl.  The
workgroup multiplies the W running products by a tree reduction.  Invocation
0 forms

    fitness = fl32( log(h) + E ln 2 ),

with log(h) from WGSL's float32 log, and E ln 2 in float-float from the two
parts E_hi = 4096 floor(E / 4096) and E_lo = E - E_hi, each an exact float32
value: two ff_mul_f of a float-float ln 2, and two ff_add.

CUDA: each of T threads adds, in float64, w_p (log(site_L) + log_scale) over
its patterns p = t, t + T, ...; the block adds the T sums by a tree reduction
of log2(T) levels; the fitness is the float32 rounding of the total.

Result
------
With eps' the per-product bound of the weighted-product derivation, the
WGSL product carries relative error at most delta = (1 + eps')^K - 1 with

    K = sum_p w_p + W - 1,

and its log is off by at most -log(1 - delta).  The fitness adds, before its
rounding, at most

    2^-21 + 2^-23 + (eps_m + delta_c)(|E| + 2^13) ln 2
    + eps_a |E| ln 2 + eps_a (|E| ln 2 + 1),

and the CUDA total adds gamma_(ceil(n/T) + log2(T) + 1)(v) sum_p w_p |l_p|.
The distance between the two float32 fitness values is the sum of these, the
pruning error of each engine for each pattern (times its weight), the log
shift from the difference of the two engines' matrices, and half a float32
unit of each fitness.

The argument
------------
1. The chain.  Within one pattern's binary powering the multiplicities of the
   rounding errors total w_p (the weighted-product derivation, item 1,
   checked again below for one pattern).  An invocation's running product
   is the accumulator of every pattern it takes: each multiplication into it
   is one of a pattern's set-bit products, so the chain adds no product of
   its own, and a chain of patterns carries sum w_p factors.  The tree adds
   W - 1.  The domain argument (exact TwoProduct and TwoSum with the low
   part kept or set to zero) is that of the weighted-product derivation,
   item 2, which depends only on the normalized operands, not on the shape.
2. The log of the product.  h is the renormalized high part, in [1/2, 1),
   so the float32 log has absolute error at most 2^-21 (w3c2026wgsl,
   section 15.7.4.1, log on [0.5, 2.0]).  The low part l satisfies
   |l| <= ulp(h)/2 = 2^-25, so |log(h + l) - log(h)| <= |l| / (h - |l|),
   below 2^-23.
3. E ln 2.  The kernel flags |E| > 2^30, so |E| <= 2^30.  E_hi =
   4096 floor(E / 4096) is 2^12 times an integer of magnitude at most
   2^18 + 1, and 0 <= E_lo < 2^12, so float32 holds both exactly.  Each
   ff_mul_f of the float-float ln 2 (within delta_c of ln 2) has relative
   error at most eps_m + delta_c to first order, on |E_hi| ln 2 <=
   (|E| + 2^12) ln 2 and on E_lo ln 2 < 2^12 ln 2.  The ff_add of the two
   products adds eps_a relative to |E| ln 2, and the ff_add of log(h) adds
   eps_a relative to the exact sum, whose magnitude is at most |E| ln 2 + 1.
4. The CUDA total.  Each term w_p (log + scale) is a product (one rounding),
   added to a chain of at most ceil(n/T) terms and then through log2(T)
   levels of the tree.  The per-pattern log and scale sum are inside
   pruning_log_error.  Recursive summation (Higham (3.5)) bounds the error
   by gamma_k(v) times the sum of the absolute values of the terms, with
   k = 1 + ceil(n/T) + log2(T).
5. The rounding to float32.  The float-float result is renormalized, so its
   high part is within half a unit of its value.  The CUDA fitness rounds a
   float64 value.  Each adds half a float32 unit of the fitness.

No measured number enters.  eps_m, eps_a, delta_c, v, W, T, n and the
weights and magnitudes are free symbols.

Ref: joldes2017tight (Algorithm 10, DWTimesDW1); muller2022formalization
(Theorems 2.7 and 2.8); knuth1997seminumerical (section 4.6.3, Algorithm A);
higham2002accuracy (Lemma 3.1; eq. (3.5)); w3c2026wgsl (section 15.7.4.1).
Implemented in hifuku.precision.walker_product_log_error, fitness_log_error
and walker_fitness_error, and hifuku/wgsl/walker_product.wgsl.
"""
import sympy as sp


def gamma(k, unit):
    """gamma_k = k u / (1 - k u), higham2002accuracy Lemma 3.1."""
    return k * unit / (1 - k * unit)


# 1. The chain.  For one pattern with eight weight bits, the multiplicities of
#    the squarings plus one per set bit total w (as in the weighted-product
#    derivation).  For two patterns in one chain the totals add, and the
#    accumulator's multiplications are the set-bit products already counted.
def powering_count(bits):
    squarings = sum(sum(bits[i] * 2**(i - 1 - j) for i in range(j + 1, len(bits)))
                    for j in range(len(bits)))
    return squarings + sum(bits)


a = sp.symbols("a0:8")
b = sp.symbols("b0:8")
w_a = sum(x * 2**i for i, x in enumerate(a))
w_b = sum(x * 2**i for i, x in enumerate(b))
assert sp.expand(powering_count(a) - w_a) == 0
assert sp.expand(powering_count(a) + powering_count(b) - (w_a + w_b)) == 0
eps_p, W, W_sum = sp.symbols("eps' W W_sum", positive=True)
K = W_sum + W - 1
delta = (1 + eps_p)**K - 1
print("1. a chain of patterns carries sum w_p factors; K = sum w_p + W - 1;",
      "product log error <= -log(1 - delta), delta =", delta)

# 2. The log of the high part.  With h in [1/2, 1) and |l| <= 2^-25,
#    |log(h + l) - log(h)| <= |l| / (h - |l|), largest at h = 1/2.
h, l = sp.symbols("h l", positive=True)
mean_value = l / (h - l)
worst = mean_value.subs({h: sp.Rational(1, 2), l: sp.Rational(1, 2**25)})
# The derivative in h is -l / (h - l)^2, negative, so the bound is largest at
# the smallest h.
assert sp.simplify(sp.diff(mean_value, h) + l / (h - l)**2) == 0
assert worst <= sp.Rational(1, 2**23)
print("2. log of the high part: 2^-21 (w3c2026wgsl) + low part <=", worst, "<= 2^-23")

# 3. E ln 2 and the sum.
eps_m, eps_a, delta_c, E_abs = sp.symbols("eps_m eps_a delta_c E_abs", positive=True)
# The split, at the ends of the range and around multiples of 4096.  A float32
# holds every integer of magnitude at most 2^24, and 2^12 times such an integer.
for E in [0, 1, -1, 4095, 4096, -4096, -4097, 2**24 + 1, -(2**24 + 1),
          2**30, -2**30, 2**30 - 1, -(2**30 - 1)]:
    E_hi = 4096 * sp.floor(sp.Rational(E, 4096))
    E_lo = E - E_hi
    assert 0 <= E_lo < 2**12
    assert abs(E_hi) <= abs(E) + 2**12
    assert abs(E_hi) / 2**12 <= 2**18 + 1 < 2**24
fitness_log = (sp.Rational(1, 2**21) + sp.Rational(1, 2**23)
               + (eps_m + delta_c) * (E_abs + 2**13) * sp.log(2)
               + eps_a * E_abs * sp.log(2) + eps_a * (E_abs * sp.log(2) + 1))
print("3. fitness before rounding, error <=", fitness_log)

# 4. The CUDA total.
n, T, v, A = sp.symbols("n T v A", positive=True)
cuda_count = 1 + sp.ceiling(n / T) + sp.log(T, 2)
assert sp.simplify(cuda_count.subs({n: 400, T: 128})) == 1 + 4 + 7
cuda_total = gamma(cuda_count, v) * A
print("4. CUDA total error <=", cuda_total, "with A = sum_p w_p |l_p|")

# 5. The distance.  P_w and P_c are the per-pattern pruning bounds of the two
#    engines; S_m is the matrix shift; F is the magnitude of the fitness.
P_w, P_c, S_m, ulp_F = sp.symbols("P_w P_c S_m ulp_F", positive=True)
distance = P_w + P_c + S_m - sp.log(1 - delta) + fitness_log + cuda_total + ulp_F
print("5. |fitness_wgsl - fitness_cuda| <=", distance)
