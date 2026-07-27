"""Verify the field-basis kernel integral for the scatter deposit.

The bias field uses the shape kernel phi(q) with phi(0) = 1:

    phi(q) = 1 - 6 q^2 + 6 q^3      0   <= q < 1/2
             2 (1 - q)^3            1/2 <= q < 1
             0                      q >= 1

The scatter deposit adds total weight D to the particles, and the shares sum to 1,
so sum(weights) is the exact conserved quantity.  The field integral grows in
proportion: integral V dA = (integral phi dA) * sum(weights).  This script confirms
integral phi over R^2 = 7 pi h^2 / 40.

Run: python docs/theory/algebra/monaghan1992sph-kernel-integral.py
"""
import sympy as sp

q, h = sp.symbols("q h", positive=True)

phi_inner = 1 - 6 * q**2 + 6 * q**3
phi_outer = 2 * (1 - q) ** 3

# integral phi dA = 2 pi h^2 * int_0^1 phi(q) q dq
I_phi = sp.integrate(phi_inner * q, (q, 0, sp.Rational(1, 2))) + sp.integrate(
    phi_outer * q, (q, sp.Rational(1, 2), 1)
)
integral_phi = 2 * sp.pi * h**2 * I_phi

assert sp.simplify(I_phi - sp.Rational(7, 80)) == 0
assert sp.simplify(integral_phi - 7 * sp.pi * h**2 / 40) == 0

print(f"I_phi = int_0^1 phi(q) q dq = {I_phi}")
print(f"integral phi over R^2 = {sp.simplify(integral_phi)}")
print("OK: integral phi = 7 pi h^2 / 40.")
