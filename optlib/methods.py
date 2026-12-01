"""The four families of unconstrained methods, written from the textbook.

    steepest_descent    Ch. 8   d_k = -g_k
    newton              Ch. 9   d_k = -F(x_k)^{-1} g_k
    conjugate_gradient  Ch. 10  d_{k+1} = -g_{k+1} + beta_k d_k
    quasi_newton        Ch. 11  d_k = -H_k g_k, H_k ~ F^{-1} built from gradients

All of them return a `Result` holding the full iterate history so the
experiments can plot paths, error curves, and convergence orders.
Notation follows the book: g = gradient, F = Hessian, H = inverse-Hessian guess.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .line_search import choose_step

DIVERGE = 1e100   # treat |f| or ||x|| above this as divergence


class Counted:
    """Wraps a Problem and counts f / gradient / Hessian evaluations."""

    def __init__(self, problem):
        self.problem = problem
        self.nf = self.ng = self.nh = 0

    def f(self, x):
        self.nf += 1
        return self.problem.f(x)

    def grad(self, x):
        self.ng += 1
        return self.problem.grad(x)

    def hess(self, x):
        self.nh += 1
        return self.problem.hess(x)


@dataclass
class Result:
    method: str
    xs: List[np.ndarray] = field(default_factory=list)   # x_0, x_1, ...
    fs: List[float] = field(default_factory=list)        # f(x_k)
    gnorms: List[float] = field(default_factory=list)    # ||g_k||
    alphas: List[float] = field(default_factory=list)    # step sizes
    ds: List[np.ndarray] = field(default_factory=list)   # search directions
    Hs: Optional[List[np.ndarray]] = None                # quasi-Newton H_k
    nfev: int = 0
    ngev: int = 0
    nhev: int = 0
    converged: bool = False
    diverged: bool = False
    seconds: float = 0.0

    @property
    def iters(self) -> int:
        return len(self.xs) - 1

    @property
    def x(self) -> np.ndarray:
        return self.xs[-1]

    def record(self, x, fx, g):
        self.xs.append(np.array(x, dtype=float))
        self.fs.append(float(fx))
        self.gnorms.append(float(np.linalg.norm(g)))

    def finish(self, F, t0, converged):
        self.nfev, self.ngev, self.nhev = F.nf, F.ng, F.nh
        self.converged = converged
        self.seconds = time.perf_counter() - t0
        return self


def _bad(x, fx):
    return (not np.all(np.isfinite(x)) or not np.isfinite(fx)
            or abs(fx) > DIVERGE or np.linalg.norm(x) > DIVERGE)


# --------------------------------------------------------------------------- #
# Ch. 8: steepest descent / gradient method
# --------------------------------------------------------------------------- #
def steepest_descent(problem, x0, ls="golden", alpha=None, tol=1e-6,
                     max_iter=10000, init_step=1e-3, name=None):
    """x_{k+1} = x_k - alpha_k g_k.

    ls="exact"/"golden"/"secant"/"armijo" gives the steepest descent method
    (alpha_k minimises f along -g_k); ls="fixed" with `alpha` gives the
    fixed-step gradient algorithm of Theorem 8.3.
    """
    F = Counted(problem)
    res = Result(name or (f"SD (fixed a={alpha:g})" if ls == "fixed" else f"SD ({ls})"))
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    fx, g = F.f(x), F.grad(x)
    res.record(x, fx, g)
    for _ in range(max_iter):
        if np.linalg.norm(g) <= tol:
            return res.finish(F, t0, True)
        d = -g
        a = choose_step(F, x, fx, g, d, ls, init_step=init_step, alpha_fixed=alpha)
        x = x + a * d
        fx, g = F.f(x), F.grad(x)
        res.alphas.append(a)
        res.ds.append(d)
        res.record(x, fx, g)
        if _bad(x, fx):
            res.diverged = True
            return res.finish(F, t0, False)
    return res.finish(F, t0, np.linalg.norm(g) <= tol)


# --------------------------------------------------------------------------- #
# Ch. 9: Newton's method
# --------------------------------------------------------------------------- #
def newton(problem, x0, ls=None, tol=1e-6, max_iter=200, name=None):
    """x_{k+1} = x_k - alpha_k F(x_k)^{-1} g_k.

    ls=None is the pure Newton method (alpha_k = 1, Theorem 9.1).
    ls="golden" etc. is the modified Newton method of Section 9.2 with the
    Levenberg-Marquardt modification: if F(x_k) is not positive definite
    (so Theorem 9.2 does not guarantee descent) we use F + mu I with mu just
    large enough to make it positive definite.
    """
    F = Counted(problem)
    res = Result(name or ("Newton (pure)" if ls is None else f"Newton ({ls})"))
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    n = x.size
    fx, g = F.f(x), F.grad(x)
    res.record(x, fx, g)
    for _ in range(max_iter):
        if np.linalg.norm(g) <= tol:
            return res.finish(F, t0, True)
        Hx = F.hess(x)
        if ls is None:
            try:
                d = -np.linalg.solve(Hx, g)  # solve F d = -g (never invert F)
            except np.linalg.LinAlgError:
                d = -g
            a = 1.0
        else:
            mu = 0.0
            while True:                      # Levenberg-Marquardt: F + mu I > 0
                try:
                    L = np.linalg.cholesky(Hx + mu * np.eye(n))
                    break
                except np.linalg.LinAlgError:
                    mu = max(2.0 * mu, 1e-3 * max(1.0, np.abs(Hx).max()))
            d = -np.linalg.solve(L.T, np.linalg.solve(L, g))
            a = choose_step(F, x, fx, g, d, ls, init_step=1.0)
        x = x + a * d
        fx, g = F.f(x), F.grad(x)
        res.alphas.append(a)
        res.ds.append(d)
        res.record(x, fx, g)
        if _bad(x, fx):
            res.diverged = True
            return res.finish(F, t0, False)
    return res.finish(F, t0, np.linalg.norm(g) <= tol)


# --------------------------------------------------------------------------- #
# Ch. 10: conjugate gradient
# --------------------------------------------------------------------------- #
def _beta(rule, g_new, g, d):
    """Section 10.4 formulas; all three agree on a quadratic with exact steps."""
    y = g_new - g
    if rule == "HS":                         # Hestenes-Stiefel
        den = d @ y
        return 0.0 if den == 0 else (g_new @ y) / den
    if rule == "PR":                         # Polak-Ribiere
        return (g_new @ y) / (g @ g)
    if rule == "FR":                         # Fletcher-Reeves
        return (g_new @ g_new) / (g @ g)
    raise ValueError(rule)


def conjugate_gradient(problem, x0, beta="PR", ls="golden", tol=1e-6,
                       max_iter=10000, restart="n", init_step=1e-3, name=None):
    """d_0 = -g_0,  d_{k+1} = -g_{k+1} + beta_k d_k.

    restart="n" resets d to -g every n iterations (book's advice for
    non-quadratic problems); restart=None never resets.
    With ls="exact" on a quadratic this is the CG algorithm of Section 10.3
    and Theorem 10.1 says it terminates in at most n steps.
    """
    F = Counted(problem)
    res = Result(name or f"CG-{beta} ({ls})")
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    n = x.size
    every = n if restart == "n" else restart
    fx, g = F.f(x), F.grad(x)
    res.record(x, fx, g)
    d = -g
    for k in range(max_iter):
        if np.linalg.norm(g) <= tol:
            return res.finish(F, t0, True)
        a = choose_step(F, x, fx, g, d, ls, init_step=init_step)
        x = x + a * d
        fx, g_new = F.f(x), F.grad(x)
        res.alphas.append(a)
        res.ds.append(d)
        res.record(x, fx, g_new)
        if _bad(x, fx):
            res.diverged = True
            return res.finish(F, t0, False)
        if every and (k + 1) % every == 0:
            d = -g_new                       # periodic restart
        else:
            d = -g_new + _beta(beta, g_new, g, d) * d
            if g_new @ d >= 0:               # lost descent -> restart
                d = -g_new
        g = g_new
    return res.finish(F, t0, np.linalg.norm(g) <= tol)


# --------------------------------------------------------------------------- #
# Ch. 11: quasi-Newton (rank one, DFP, BFGS)
#   dx = x_{k+1} - x_k,  dg = g_{k+1} - g_k
# --------------------------------------------------------------------------- #
def update_rank_one(H, dx, dg):
    """Section 11.3, symmetric rank-one correction."""
    u = dx - H @ dg
    den = dg @ u
    if abs(den) <= 1e-12 * np.linalg.norm(dg) * np.linalg.norm(u):
        return H                             # skip: update is ill-defined
    return H + np.outer(u, u) / den


def update_dfp(H, dx, dg):
    """Section 11.4, Davidon-Fletcher-Powell (rank two)."""
    Hdg = H @ dg
    return (H + np.outer(dx, dx) / (dx @ dg)
            - np.outer(Hdg, Hdg) / (dg @ Hdg))


def update_bfgs(H, dx, dg):
    """Section 11.5, Broyden-Fletcher-Goldfarb-Shanno (inverse-Hessian form)."""
    dxdg = dx @ dg
    Hdg = H @ dg
    return (H + (1.0 + (dg @ Hdg) / dxdg) * np.outer(dx, dx) / dxdg
            - (np.outer(Hdg, dx) + np.outer(dx, Hdg)) / dxdg)


UPDATES = {"SR1": update_rank_one, "DFP": update_dfp, "BFGS": update_bfgs}


def quasi_newton(problem, x0, update="BFGS", ls="golden", tol=1e-6,
                 max_iter=5000, H0=None, store_H=False, init_step=1.0, name=None):
    """x_{k+1} = x_k - alpha_k H_k g_k, then update H_k -> H_{k+1}.

    Theorem 11.1: on a quadratic, with exact line searches, any method whose H
    satisfies H_{k+1} dg_i = dx_i (Theorems 11.2, 11.3) finishes in <= n steps,
    and H_n = Q^{-1}. store_H=True keeps every H_k so we can check that.
    """
    upd = UPDATES[update]
    F = Counted(problem)
    res = Result(name or f"{'Rank-one' if update == 'SR1' else update} ({ls})")
    if store_H:
        res.Hs = []
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    n = x.size
    H = np.eye(n) if H0 is None else np.array(H0, dtype=float)
    fx, g = F.f(x), F.grad(x)
    res.record(x, fx, g)
    for _ in range(max_iter):
        if store_H:
            res.Hs.append(H.copy())
        if np.linalg.norm(g) <= tol:
            return res.finish(F, t0, True)
        d = -H @ g
        if g @ d >= 0:                       # H lost positive definiteness
            H = np.eye(n)                    # (possible for rank one, Ex. 11.2)
            d = -g
        a = choose_step(F, x, fx, g, d, ls, init_step=init_step)
        x_new = x + a * d
        fx, g_new = F.f(x_new), F.grad(x_new)
        dx, dg = x_new - x, g_new - g
        # curvature check dx^T dg > 0 keeps DFP/BFGS positive definite (Thm 11.4)
        if update == "SR1" or dx @ dg > 1e-12 * np.linalg.norm(dx) * np.linalg.norm(dg):
            H = upd(H, dx, dg)
        x, g = x_new, g_new
        res.alphas.append(a)
        res.ds.append(d)
        res.record(x, fx, g)
        if _bad(x, fx):
            res.diverged = True
            return res.finish(F, t0, False)
    if store_H:
        res.Hs.append(H.copy())
    return res.finish(F, t0, np.linalg.norm(g) <= tol)
