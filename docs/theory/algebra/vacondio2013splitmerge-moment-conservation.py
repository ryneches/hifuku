"""Verify moment conservation for the conservative merge and split.

The bias field is V(x) = sum_j w_j phi(||x - c_j|| / h).  Two field moments matter:

    integral V dA    = (integral phi) * sum_j w_j          (mass)
    integral x V dA  = (integral phi) * sum_j w_j c_j       (first moment)

The second identity holds because the kernel first moment integral u phi(u) dA = 0
(radial symmetry).  This script confirms that, computes the kernel second moment
integral ||u||^2 phi dA (which controls the residual of a merge), and checks that the
particle-level merge and split preserve sum(w) and sum(w c).

Run: python docs/theory/algebra/vacondio2013splitmerge-moment-conservation.py
"""
import sympy as sp

q, h, theta = sp.symbols("q h theta", real=True, positive=True)

phi_inner = 1 - 6 * q**2 + 6 * q**3
phi_outer = 2 * (1 - q) ** 3

# Kernel first moment over R^2 is zero: the angular part integral cos(theta) = 0.
assert sp.integrate(sp.cos(theta), (theta, 0, 2 * sp.pi)) == 0

# Kernel second moment integral ||u||^2 phi dA = 2 pi h^4 * int_0^1 q^3 phi(q) dq.
I2 = sp.integrate(phi_inner * q**3, (q, 0, sp.Rational(1, 2))) + sp.integrate(
    phi_outer * q**3, (q, sp.Rational(1, 2), 1)
)
second_moment = 2 * sp.pi * h**4 * I2

# Particle-level merge conservation.
wa, wb, cax, cay, cbx, cby = sp.symbols("wa wb cax cay cbx cby", real=True)
w_new = wa + wb
cnx = (wa * cax + wb * cbx) / w_new
cny = (wa * cay + wb * cby) / w_new
assert sp.simplify(w_new * cnx - (wa * cax + wb * cbx)) == 0
assert sp.simplify(w_new * cny - (wa * cay + wb * cby)) == 0

# Particle-level split conservation.
w, cx, cy, ox, oy = sp.symbols("w cx cy ox oy", real=True)
assert sp.simplify((w / 2 + w / 2) - w) == 0
assert sp.simplify((w / 2) * (cx - ox) + (w / 2) * (cx + ox) - w * cx) == 0
assert sp.simplify((w / 2) * (cy - oy) + (w / 2) * (cy + oy) - w * cy) == 0

print(f"kernel second moment integral ||u||^2 phi dA = {sp.simplify(second_moment)}")
print("OK: kernel first moment = 0; merge and split preserve sum(w) and sum(w c).")
