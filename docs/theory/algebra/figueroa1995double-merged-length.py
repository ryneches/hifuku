"""Show that the WGSL walk's float32 sums of branch lengths equal the CUDA
walk's float32 roundings of float64 sums.

The sums
--------
The CUDA walk (spr_device_2d and branch_slide_device_2d) forms three
lengths from float32 values a and b in float64 and rounds them to float32:

- the merged length of a pruned node's parent and sibling:
  fl32(fl64(a + b)), a, b >= 0;
- the half of a split edge: fl32(fl64(a + b) * 0.5), a, b >= 0;
- a slid length: fl32(|fl64(a + d)|), a >= 0 and d of either sign.

The WGSL walk rounds once: fl32(a + b), fl32(a + b) * 0.5 (the half of the
exact float-float sum, rounded), and |fl32(a + d)|.

Result
------
For float32 (p = 24 significand bits) and float64 (q = 53), with both
engines rounding to nearest with ties to even, each WGSL length equals the
CUDA length bit for bit.

The argument
------------
1. Addition of two positive values (figueroa1995double, Theorem 1): rounding
   x + y first to q digits and then to p digits gives the p-digit value
   nearest x + y if and only if q >= 2p + 1.  A zero operand makes the sum
   exact.  53 >= 49.
2. Addition of values of opposite sign (Theorem 2, the subtraction of the
   smaller magnitude from the larger): with unbiased rounding (ties to even)
   the same holds if and only if q >= 2p + 1.  53 >= 49.
3. Scaling by a power of two commutes with rounding to nearest while no
   result leaves the normal range, so fl32(fl64(s) * 0.5) =
   fl32(fl64(s)) * 0.5 = fl32(s) * 0.5 by item 1.
4. Negation commutes with rounding to nearest with ties to even, which is
   symmetric about zero, so fl32(|fl64(a + d)|) = |fl32(fl64(a + d))| =
   |fl32(a + d)| by items 1 and 2.

The WGSL specification does not state a rounding mode (w3c2026wgsl, section
15.7.4), so the condition of ties to even is a property of the device;
hifuku.wgsl.device.rounds_to_nearest checks rounding to nearest, and the
tests check ties.

Ref: figueroa1995double (Theorems 1 and 2, Table 1); w3c2026wgsl
(section 15.7.4).  Used in hifuku/wgsl/moves.wgsl.
"""
import sympy as sp

p, q = 24, 53
assert q >= 2 * p + 1
print(f"1, 2. q = {q} >= 2p + 1 = {2 * p + 1}: double rounding of a sum or a difference "
      "is innocuous")

# 3. Scaling by 2^k: if r is the nearest p-digit value to s, then r 2^k is the
#    nearest to s 2^k, because the p-digit values scale with it.  Checked on
#    the representation r = m 2^e with an integer m of p digits.
m, e, k = sp.symbols("m e k", integer=True)
assert sp.simplify((m * 2**e) * 2**k - m * 2**(e + k)) == 0
print("3. a p-digit value times 2^k is a p-digit value: rounding commutes with scaling")

# 4. Symmetry: the p-digit values are symmetric about zero, and the tie rule
#    (even last digit) does not depend on the sign.
assert sp.simplify(-(m * 2**e) - (-m) * 2**e) == 0
print("4. the p-digit values and the even tie rule are symmetric about zero")
