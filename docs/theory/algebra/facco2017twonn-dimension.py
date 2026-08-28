"""Verify the TWO-NN intrinsic dimension estimator.

Ref: facco2017twonn.

The estimator uses only the distances to the first and second nearest neighbor
of each point.  Write r1 and r2 for those distances and mu = r2 / r1.  The paper
derives, for a locally uniform density,

    R    = mu^d - 1                              (equation 4)
    g(R) = 1 / (1 + R)^2                         (equation 3)
    f(mu) = d mu^(-d-1)                          (equation 5)
    F(mu) = 1 - mu^(-d)                          (equation 6)
    -log(1 - F(mu)) / log(mu) = d                (equation 7)

The density rho cancels, which is what makes the estimator usable on data that
is not uniform.  Each step is checked below, along with the least-squares slope
through the origin that the fitting step uses.
"""
import sympy as sp

d = sp.Symbol("d", positive=True)
mu = sp.Symbol("mu", positive=True)
R = sp.Symbol("R", positive=True)
r1, r2 = sp.symbols("r1 r2", positive=True)
omega = sp.Symbol("omega_d", positive=True)


def check_shell_ratio_is_mu_to_the_d():
    """Equation 4 from equation 1, with r_0 = 0.

    Equation 1 gives the volume of the shell between neighbors l-1 and l as
    omega_d (r_l^d - r_{l-1}^d).  The first two shells are therefore
    omega_d r1^d and omega_d (r2^d - r1^d), and their ratio loses omega_d.
    """
    dv1 = omega * (r1 ** d - 0)
    dv2 = omega * (r2 ** d - r1 ** d)
    ratio = sp.simplify(dv2 / dv1)
    assert sp.simplify(ratio - ((r2 / r1) ** d - 1)) == 0
    print("  equation 4: the shell ratio is mu^d - 1, and omega_d cancels")


def check_pdf_of_mu_from_pdf_of_r():
    """Equation 5 by change of variables from equation 3.

    With g(R) = 1 / (1 + R)^2 and R = mu^d - 1, the density of mu is
    g(R(mu)) |dR/dmu|.
    """
    g = 1 / (1 + R) ** 2
    R_of_mu = mu ** d - 1
    jacobian = sp.diff(R_of_mu, mu)
    f = sp.simplify(g.subs(R, R_of_mu) * jacobian)
    assert sp.simplify(f - d * mu ** (-d - 1)) == 0
    print("  equation 5: f(mu) = d mu^(-d-1)")


def check_cdf_is_one_minus_mu_to_the_minus_d():
    """Equation 6 by integrating equation 5 from 1 to mu."""
    t = sp.Symbol("t", positive=True)
    F = sp.integrate(d * t ** (-d - 1), (t, 1, mu))
    assert sp.simplify(F - (1 - mu ** (-d))) == 0
    print("  equation 6: F(mu) = 1 - mu^(-d)")


def check_the_linear_relation():
    """Equation 7: the estimator reads d off a straight line through the origin."""
    F = 1 - mu ** (-d)
    lhs = -sp.log(1 - F) / sp.log(mu)
    assert sp.simplify(sp.expand_log(lhs, force=True) - d) == 0
    # In the coordinates the paper plots, the points lie on y = d x exactly.
    x = sp.log(mu)
    y = -sp.log(1 - F)
    assert sp.simplify(sp.expand_log(y, force=True) - d * x) == 0
    print("  equation 7: (log mu, -log(1 - F)) lies on the line y = d x")


def check_least_squares_slope_through_the_origin():
    """Step 5 fits a line through the origin, so the slope is sum(xy)/sum(x^2).

    Minimizing sum_i (y_i - s x_i)^2 over the slope s.
    """
    n = 4
    xs = sp.symbols("x0:%d" % n, positive=True)
    ys = sp.symbols("y0:%d" % n)
    s = sp.Symbol("s")
    loss = sum((y - s * x) ** 2 for x, y in zip(xs, ys))
    solution = sp.solve(sp.diff(loss, s), s)[0]
    want = sum(x * y for x, y in zip(xs, ys)) / sum(x ** 2 for x in xs)
    assert sp.simplify(solution - want) == 0
    # And it is a minimum, not a maximum.
    assert sp.simplify(sp.diff(loss, s, 2)) == 2 * sum(x ** 2 for x in xs)
    print("  step 5: the through-origin slope is sum(x y) / sum(x^2)")


def check_the_fit_is_exact_on_ideal_points():
    """Points that lie exactly on y = d x return d, whatever the sample."""
    n = 4
    xs = sp.symbols("x0:%d" % n, positive=True)
    ys = [d * x for x in xs]
    slope = sum(x * y for x, y in zip(xs, ys)) / sum(x ** 2 for x in xs)
    assert sp.simplify(slope - d) == 0
    print("  an exact sample returns d exactly")


if __name__ == "__main__":
    print("Facco et al. 2017: the TWO-NN estimator")
    check_shell_ratio_is_mu_to_the_d()
    check_pdf_of_mu_from_pdf_of_r()
    check_cdf_is_one_minus_mu_to_the_minus_d()
    check_the_linear_relation()
    check_least_squares_slope_through_the_origin()
    check_the_fit_is_exact_on_ideal_points()
    print("\nTWO-NN identities verified.")
