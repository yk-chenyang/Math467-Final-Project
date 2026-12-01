"""Test problems with analytic f, gradient and Hessian.

Every problem is a `Problem` object exposing f(x), grad(x), hess(x) and, when it
is known, the minimizer x_star and the optimal value f_star.

Quadratics are the "lab" problems: the theory in Ch. 8-11 is stated for
    f(x) = 1/2 x^T Q x - b^T x,   Q = Q^T > 0,
so we can build Q with any condition number kappa = lambda_max / lambda_min we
want and compare measured behaviour with the theorems exactly.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class Problem:
    name: str
    f: Callable[[np.ndarray], float]
    grad: Callable[[np.ndarray], np.ndarray]
    hess: Callable[[np.ndarray], np.ndarray]
    n: int
    x_star: Optional[np.ndarray] = None
    f_star: Optional[float] = None
    Q: Optional[np.ndarray] = None          # only set for quadratics
    b: Optional[np.ndarray] = None
    info: dict = field(default_factory=dict)  # e.g. eigenvalues, kappa

    @property
    def is_quadratic(self) -> bool:
        return self.Q is not None


# --------------------------------------------------------------------------- #
# Quadratics
# --------------------------------------------------------------------------- #
def _quadratic_from(Q: np.ndarray, b: np.ndarray, name: str, eigs) -> Problem:
    Q = 0.5 * (Q + Q.T)                      # enforce exact symmetry
    x_star = np.linalg.solve(Q, b)           # minimizer solves Q x = b

    def f(x):
        return 0.5 * x @ Q @ x - b @ x

    def grad(x):
        return Q @ x - b                     # g(x) = Qx - b

    def hess(x):
        return Q

    eigs = np.asarray(eigs, dtype=float)
    return Problem(name=name, f=f, grad=grad, hess=hess, n=len(b),
                   x_star=x_star, f_star=float(f(x_star)), Q=Q, b=b,
                   info={"eigs": eigs, "kappa": eigs.max() / eigs.min(),
                         "lam_min": eigs.min(), "lam_max": eigs.max()})


def make_quadratic(n: int, kappa: float, seed: int = 0,
                   lam_min: float = 1.0) -> Problem:
    """Random n-D quadratic whose Hessian has condition number exactly `kappa`.

    Eigenvalues are log-spaced in [lam_min, kappa*lam_min] and rotated by a
    random orthogonal matrix, so the problem is not axis-aligned.
    """
    rng = np.random.default_rng(seed)
    if n == 1:
        eigs = np.array([lam_min])
    else:
        eigs = lam_min * np.logspace(0.0, np.log10(kappa), n)
    R, _ = np.linalg.qr(rng.standard_normal((n, n)))   # random orthogonal
    Q = R @ np.diag(eigs) @ R.T
    b = rng.standard_normal(n)
    return _quadratic_from(Q, b, f"quadratic(n={n}, kappa={kappa:g})", eigs)


def make_quadratic_2d(kappa: float = 10.0, angle_deg: float = 30.0) -> Problem:
    """2-D quadratic with minimizer at the origin, for contour plots."""
    t = np.deg2rad(angle_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    eigs = np.array([1.0, kappa])
    Q = R @ np.diag(eigs) @ R.T
    return _quadratic_from(Q, np.zeros(2), f"quadratic2d(kappa={kappa:g})", eigs)


# --------------------------------------------------------------------------- #
# Rosenbrock "banana" function (generalised to n dimensions)
#   f(x) = sum_{i=1}^{n-1} 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2
#   minimizer x* = (1, ..., 1), f* = 0
# --------------------------------------------------------------------------- #
def rosenbrock(n: int = 2) -> Problem:
    def f(x):
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2
                            + (1.0 - x[:-1]) ** 2))

    def grad(x):
        g = np.zeros_like(x, dtype=float)
        r = x[1:] - x[:-1] ** 2              # the "valley" residuals
        g[:-1] += -400.0 * x[:-1] * r - 2.0 * (1.0 - x[:-1])
        g[1:] += 200.0 * r
        return g

    def hess(x):
        H = np.zeros((n, n))
        diag = np.zeros(n)
        diag[:-1] += 1200.0 * x[:-1] ** 2 - 400.0 * x[1:] + 2.0
        diag[1:] += 200.0
        idx = np.arange(n)
        H[idx, idx] = diag
        off = -400.0 * x[:-1]
        H[idx[:-1], idx[1:]] = off
        H[idx[1:], idx[:-1]] = off
        return H

    return Problem(name=f"rosenbrock(n={n})", f=f, grad=grad, hess=hess, n=n,
                   x_star=np.ones(n), f_star=0.0)


# --------------------------------------------------------------------------- #
# L2-regularised logistic regression (the "final round" real-ish problem)
#   f(w) = (1/m) sum_i log(1 + exp(-s_i x_i^T w)) + (lam/2) ||w||^2,  s_i = +-1
# Strictly convex for lam > 0, so it has a unique minimizer.
# --------------------------------------------------------------------------- #
def _sigmoid(t):
    return 0.5 * (1.0 + np.tanh(0.5 * t))    # numerically stable logistic


def logistic_regression(X: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> Problem:
    m, d = X.shape
    s = 2.0 * np.asarray(y, dtype=float) - 1.0   # labels {0,1} -> {-1,+1}

    def f(w):
        z = s * (X @ w)
        return float(np.mean(np.logaddexp(0.0, -z)) + 0.5 * lam * w @ w)

    def grad(w):
        z = s * (X @ w)
        return -(X.T @ (s * _sigmoid(-z))) / m + lam * w

    def hess(w):
        p = _sigmoid(X @ w)
        D = p * (1.0 - p)                       # per-sample curvature
        return (X.T * D) @ X / m + lam * np.eye(d)

    return Problem(name=f"logreg(m={m}, d={d})", f=f, grad=grad, hess=hess, n=d,
                   info={"X": X, "y": y, "lam": lam})


def make_classification_data(m: int = 2000, d: int = 200, seed: int = 0,
                             feature_cond: float = 1e3):
    """Synthetic binary data with correlated (ill-conditioned) features.

    Returns X_train, y_train, X_test, y_test. A bias column of ones is included.
    """
    rng = np.random.default_rng(seed)
    scales = np.logspace(0, -0.5 * np.log10(feature_cond), d - 1)  # var ratio = cond
    R, _ = np.linalg.qr(rng.standard_normal((d - 1, d - 1)))
    Z = rng.standard_normal((2 * m, d - 1)) * scales @ R.T
    X = np.hstack([Z, np.ones((2 * m, 1))])
    w_true = rng.standard_normal(d) * 3.0
    y = (rng.random(2 * m) < _sigmoid(X @ w_true)).astype(float)
    return X[:m], y[:m], X[m:], y[m:]
