"""Verify Shepard's compact-support interpolation weight is continuous and C1.

Source: shepard1968, section "Selecting Nearby Points", page 519.  The weight for
a data point at distance d from the query, with search radius r', is

    s(d) = 1/d                       for 0 < d <= r'/3
           (27/(4 r')) (d/r' - 1)^2  for r'/3 < d <= r'
           0                         for r' < d.

The render uses w = s(d)^2 as the interpolation weight (Shepard's f2).  Beyond r'
the weight is zero, so a query with no data point within r' is blank.  Shepard
states s is continuously differentiable; this script confirms continuity and a
matching first derivative at the two breakpoints d = r'/3 and d = r'.

Run: python docs/theory/algebra/shepard1968-weight.py
"""
import sympy as sp

d, r = sp.symbols("d r", positive=True)

s_inner = 1 / d
s_mid = (27 / (4 * r)) * (d / r - 1) ** 2
s_outer = sp.Integer(0)

b1 = r / 3     # inner / mid breakpoint
b2 = r         # mid / outer breakpoint

# --- Continuity ---
assert sp.simplify(s_inner.subs(d, b1) - s_mid.subs(d, b1)) == 0, "discontinuous at r/3"
assert sp.simplify(s_mid.subs(d, b2) - s_outer) == 0, "discontinuous at r"

# --- First derivative matches (C1) ---
ds_inner = sp.diff(s_inner, d)
ds_mid = sp.diff(s_mid, d)
assert sp.simplify(ds_inner.subs(d, b1) - ds_mid.subs(d, b1)) == 0, "kink at r/3"
assert sp.simplify(ds_mid.subs(d, b2) - 0) == 0, "kink at r"

# --- Closed forms at the breakpoints, for the record ---
val_b1 = sp.simplify(s_inner.subs(d, b1))     # expect 3/r
slope_b1 = sp.simplify(ds_inner.subs(d, b1))  # expect -9/r^2

assert val_b1 == 3 / r
assert slope_b1 == -9 / r**2

print("All Shepard weight checks passed.")
print(f"  s(r/3) = {val_b1}  (both branches agree)")
print(f"  s'(r/3) = {slope_b1}  (both branches agree)")
print(f"  s(r) = 0 and s'(r) = 0  (joins the zero tail smoothly)")
