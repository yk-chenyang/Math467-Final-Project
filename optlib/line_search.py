"""One-dimensional search methods (Ch. 7) used as line searches.

Every multidimensional method in this project moves as
    x_{k+1} = x_k + alpha_k d_k,
and alpha_k should (approximately) minimise phi(alpha) = f(x_k + alpha d_k)
over alpha >= 0 (Section 7.8). This file supplies several ways to choose it:

    "exact"   closed form for quadratics: alpha = -g^T d / d^T Q d
    "golden"  bracketing (7.7) followed by golden section search (7.2)
    "secant"  secant method on phi'(alpha) = grad f(x + alpha d)^T d (7.6)
    "armijo"  backtracking until a sufficient-decrease condition holds
    "fixed"   a constant step (Theorem 8.3 studies this one)
"""

import math

import numpy as np

GOLDEN_RHO = (3.0 - math.sqrt(5.0)) / 2.0   # ~0.382, Section 7.2


def bracket(phi, phi0, step=1e-3, grow=2.0, max_iter=80):
    """Section 7.7: find [a, c] that contains a minimiser of phi on alpha >= 0.

    Assumes phi'(0) < 0 (d is a descent direction). Evaluates phi at
    step, 2 step, 4 step, ... until phi stops decreasing.
    """
    a_prev, a_cur = 0.0, step
    f_cur = phi(a_cur)
    if f_cur >= phi0:                       # already went past the minimiser
        return 0.0, a_cur
    for _ in range(max_iter):
        a_next = grow * a_cur
        f_next = phi(a_next)
        if f_next >= f_cur:                 # phi went back up -> bracketed
            return a_prev, a_next
        a_prev, a_cur, f_cur = a_cur, a_next, f_next
    return a_prev, a_cur                    # unbounded below along d (rare)


def golden_section(phi, a, b, rel_tol=1e-8):
    """Section 7.2: golden section search on [a, b].

    Each iteration shrinks the interval by 1 - rho ~ 0.618 and re-uses one of
    the two interior points, so it costs one new evaluation of phi.
    Stops once the interval is rel_tol times its starting length.
    """
    L0 = b - a
    x1 = a + GOLDEN_RHO * (b - a)
    x2 = b - GOLDEN_RHO * (b - a)
    f1, f2 = phi(x1), phi(x2)
    while (b - a) > rel_tol * L0:
        if f1 < f2:                         # minimiser lies in [a, x2]
            b, x2, f2 = x2, x1, f1
            x1 = a + GOLDEN_RHO * (b - a)
            f1 = phi(x1)
        else:                               # minimiser lies in [x1, b]
            a, x1, f1 = x1, x2, f2
            x2 = b - GOLDEN_RHO * (b - a)
            f2 = phi(x2)
    return x1 if f1 < f2 else x2


def secant(dphi, a0, a1, rel_tol=1e-8, max_iter=50):
    """Section 7.6: secant method for solving phi'(alpha) = 0."""
    d0, d1 = dphi(a0), dphi(a1)
    for _ in range(max_iter):
        denom = d1 - d0
        if denom == 0.0:
            break
        a2 = a1 - d1 * (a1 - a0) / denom
        if abs(a2 - a1) <= rel_tol * max(abs(a1), 1e-16):
            return a2
        a0, d0 = a1, d1
        a1, d1 = a2, dphi(a2)
    return a1


def armijo(phi, phi0, dphi0, alpha0=1.0, c=1e-4, shrink=0.5, max_iter=60):
    """Backtracking: largest alpha0*shrink^j with phi(a) <= phi(0) + c a phi'(0)."""
    a = alpha0
    for _ in range(max_iter):
        if phi(a) <= phi0 + c * a * dphi0:
            return a
        a *= shrink
    return a


def _ensure_decrease(phi, phi0, dphi0, a):
    """Golden section assumes phi is unimodal on the bracket. When it is not,
    it can return a local minimiser with phi(a) > phi(0). In that case fall
    back to backtracking from a, which guarantees f decreases (dphi0 < 0).
    Near x* the values of phi agree to round-off, so allow a tiny slack."""
    if phi(a) <= phi0 + 1e-13 * max(1.0, abs(phi0)):
        return a
    return armijo(phi, phi0, dphi0, alpha0=a)


def choose_step(F, x, fx, g, d, method, init_step=1e-3, alpha_fixed=None,
                rel_tol=1e-8):
    """Return the step size alpha along direction d using `method`.

    F is a counted problem wrapper (see methods.Counted) so that every function
    and gradient evaluation spent inside the line search is recorded.
    """
    if method == "fixed":
        return alpha_fixed
    if method == "exact":                   # quadratic only
        Q = F.problem.Q
        if Q is None:
            raise ValueError("exact line search needs a quadratic problem")
        return -(g @ d) / (d @ Q @ d)

    def phi(a):
        return F.f(x + a * d)

    if method == "golden":
        lo, hi = bracket(phi, fx, step=init_step)
        a = golden_section(phi, lo, hi, rel_tol=rel_tol)
        return _ensure_decrease(phi, fx, g @ d, a)
    if method == "secant":
        def dphi(a):
            return F.grad(x + a * d) @ d
        a = secant(dphi, 0.0, init_step, rel_tol=rel_tol)
        # safeguard: the secant method can return a bad/negative root
        if not np.isfinite(a) or a <= 0 or phi(a) > fx:
            lo, hi = bracket(phi, fx, step=init_step)
            a = golden_section(phi, lo, hi, rel_tol=rel_tol)
        return _ensure_decrease(phi, fx, g @ d, a)
    if method == "armijo":
        return armijo(phi, fx, g @ d, alpha0=max(init_step, 1.0))
    raise ValueError(f"unknown line search {method!r}")
