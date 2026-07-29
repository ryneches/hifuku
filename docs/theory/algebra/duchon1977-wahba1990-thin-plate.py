"""Verify the thin-plate and membrane spline identities behind the bias kernel.

Sources: duchon1977 (rotation-invariant Sobolev seminorm and thin-plate splines),
wahba1990 (smoothing splines).  The Hifuku bias field is a scattered-data radial
basis interpolant, V(x) = sum_j w_j phi(||x - c_j|| / h).  Thin-plate and membrane
splines are the variational-optimal interpolants of this kind, and this script
verifies the classical facts that justify the connection.  Hifuku replaces the
global spline kernel by a compactly supported SPH kernel for locality and O(1)
evaluation; the constant BIAS_MEMBRANE_TENSION = h / delta_s is a tuning ratio,
not derived here.

This script confirms:
  1. the Duchon bending seminorm integrand f_xx^2 + 2 f_xy^2 + f_yy^2 is the
     squared Frobenius norm of the Hessian, so it is invariant under rotation of
     the coordinates,
  2. the membrane Green's function log r is harmonic away from the origin,
     grad^2 (log r) = 0 (the membrane response to a point force; Wahba's
     first-order case),
  3. the thin-plate radial basis function r^2 log r is biharmonic away from the
     origin, grad^4 (r^2 log r) = 0 (the Euler-Lagrange condition of the Duchon
     seminorm).

Run: python docs/theory/algebra/duchon1977-wahba1990-thin-plate.py
"""
import sympy as sp

# --- 1. Rotation invariance of the Duchon seminorm integrand ---
# For any f, the Hessian is symmetric; write it as [[p, q], [q, s]].
p, q, s, phi = sp.symbols("p q s phi", real=True)
H = sp.Matrix([[p, q], [q, s]])
seminorm = p**2 + 2 * q**2 + s**2                      # f_xx^2 + 2 f_xy^2 + f_yy^2
assert sp.simplify(seminorm - sp.trace(H.T * H)) == 0  # = squared Frobenius norm

R = sp.Matrix([[sp.cos(phi), -sp.sin(phi)], [sp.sin(phi), sp.cos(phi)]])
H_rot = R.T * H * R                                    # Hessian in rotated frame
seminorm_rot = sp.expand_trig(sp.simplify(sp.trace(H_rot.T * H_rot)))
assert sp.simplify(seminorm_rot - seminorm) == 0, "seminorm not rotation-invariant"

# --- radial Laplacian in 2D: grad^2 g = g'' + g' / r ---
r = sp.symbols("r", positive=True)

def lap(g):
    return sp.diff(g, r, 2) + sp.diff(g, r) / r

# --- 2. Membrane Green's function: log r is harmonic for r > 0 ---
assert sp.simplify(lap(sp.log(r))) == 0, "log r is not harmonic"

# --- 3. Thin-plate RBF: r^2 log r is biharmonic for r > 0 ---
g = r**2 * sp.log(r)
lap1 = sp.simplify(lap(g))                 # grad^2 (r^2 log r)
lap2 = sp.simplify(lap(lap1))              # grad^4 (r^2 log r)
assert sp.simplify(lap1 - (4 * sp.log(r) + 4)) == 0, f"grad^2 (r^2 log r) = {lap1}"
assert lap2 == 0, f"r^2 log r is not biharmonic: {lap2}"

print("All thin-plate / membrane checks passed.")
print("  seminorm f_xx^2 + 2 f_xy^2 + f_yy^2 = ||Hessian||_F^2, rotation-invariant")
print(f"  grad^2 (log r) = 0")
print(f"  grad^2 (r^2 log r) = {lap1};  grad^4 (r^2 log r) = 0")
