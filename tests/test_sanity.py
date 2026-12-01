"""Sanity checks ("test your program with simple sets of data").

Run:  python tests/test_sanity.py      (also works with pytest if installed)
Each test prints PASS/FAIL; the script exits non-zero if anything fails.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from optlib import (conjugate_gradient, logistic_regression, make_classification_data,
                    make_quadratic, newton, quasi_newton, rosenbrock, steepest_descent)
from optlib.line_search import bracket, golden_section, secant


def fd_grad(f, x, h=1e-6):
    """Central finite-difference gradient."""
    e = np.eye(x.size)
    return np.array([(f(x + h * e[i]) - f(x - h * e[i])) / (2 * h) for i in range(x.size)])


# ---- 1. analytic derivatives match finite differences -------------------- #
def test_gradients():
    rng = np.random.default_rng(1)
    X, y, _, _ = make_classification_data(m=50, d=6, seed=1)
    for p in [make_quadratic(5, 50), rosenbrock(2), rosenbrock(6),
              logistic_regression(X, y, 1e-2)]:
        x = rng.standard_normal(p.n)
        assert np.allclose(p.grad(x), fd_grad(p.f, x), rtol=1e-5, atol=1e-5), p.name
        H_fd = np.array([fd_grad(lambda z, i=i: p.grad(z)[i], x) for i in range(p.n)])
        assert np.allclose(p.hess(x), H_fd, rtol=1e-4, atol=1e-4), p.name


# ---- 2. 1-D searches find the minimiser of simple functions -------------- #
def test_line_searches():
    phi = lambda a: (a - 2.0) ** 2 + 1.0            # minimiser a* = 2
    lo, hi = bracket(phi, phi(0.0), step=1e-3)
    assert lo <= 2.0 <= hi
    assert abs(golden_section(phi, lo, hi, 1e-10) - 2.0) < 1e-6
    assert abs(secant(lambda a: 2 * (a - 2.0), 0.0, 1.0) - 2.0) < 1e-10
    quartic = lambda a: (a - 0.7) ** 4 + 0.1 * (a - 0.7) ** 2
    lo, hi = bracket(quartic, quartic(0.0), step=1e-3)
    assert abs(golden_section(quartic, lo, hi, 1e-10) - 0.7) < 1e-4


# ---- 3. every method solves a small, well-conditioned quadratic ---------- #
def test_all_methods_solve_quadratic():
    p = make_quadratic(5, 10, seed=3)
    x0 = np.zeros(5)
    runs = [steepest_descent(p, x0, ls="exact", tol=1e-8),
            steepest_descent(p, x0, ls="golden", tol=1e-8),
            steepest_descent(p, x0, ls="secant", tol=1e-8),
            newton(p, x0, tol=1e-8),
            conjugate_gradient(p, x0, ls="exact", tol=1e-8),
            quasi_newton(p, x0, "SR1", ls="exact", tol=1e-8),
            quasi_newton(p, x0, "DFP", ls="exact", tol=1e-8),
            quasi_newton(p, x0, "BFGS", ls="golden", tol=1e-8)]
    for r in runs:
        assert r.converged and np.allclose(r.x, p.x_star, atol=1e-6), r.method


# ---- 4. theory checks in miniature --------------------------------------- #
def test_newton_one_step_on_quadratic():
    p = make_quadratic(8, 100)
    r = newton(p, np.ones(8), tol=1e-9)
    assert r.iters == 1                              # Newton is exact on quadratics


def test_cg_and_qn_finish_in_n_steps():
    n = 10
    p = make_quadratic(n, 10, seed=4)
    x0 = np.ones(n)
    tol = 1e-8 * np.linalg.norm(p.grad(x0))
    for r in [conjugate_gradient(p, x0, ls="exact", restart=None, tol=tol),
              quasi_newton(p, x0, "DFP", ls="exact", tol=tol, store_H=True),
              quasi_newton(p, x0, "BFGS", ls="exact", tol=tol, store_H=True)]:
        assert r.iters <= n, (r.method, r.iters)    # Theorems 10.1 / 11.1
        if r.Hs is not None:                         # H_n = Q^{-1}
            assert np.allclose(r.Hs[-1], np.linalg.inv(p.Q), atol=1e-6), r.method


def test_fixed_step_threshold():
    p = make_quadratic(4, 20, seed=5)
    lam_max = p.info["lam_max"]
    ok = steepest_descent(p, np.ones(4), ls="fixed", alpha=1.9 / lam_max,
                          tol=1e-8, max_iter=20000)
    bad = steepest_descent(p, np.ones(4), ls="fixed", alpha=2.1 / lam_max,
                           tol=1e-8, max_iter=20000)
    assert ok.converged and not bad.converged         # Theorem 8.3


def test_rosenbrock_bfgs():
    r = quasi_newton(rosenbrock(2), np.array([-1.2, 1.0]), "BFGS", tol=1e-6)
    assert r.converged and np.allclose(r.x, [1, 1], atol=1e-5)


def test_line_search_methods_never_increase_f():
    """Regression test: golden section on a non-unimodal phi once let f go UP."""
    p = rosenbrock(2)
    for x0 in np.random.default_rng(0).uniform(-2, 2, size=(5, 2)):
        for r in [quasi_newton(p, x0, "SR1"), quasi_newton(p, x0, "BFGS"),
                  conjugate_gradient(p, x0), newton(p, x0, ls="golden")]:
            assert np.all(np.diff(r.fs) <= 1e-12), r.method


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
