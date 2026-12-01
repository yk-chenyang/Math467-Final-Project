"""E1 - What the methods look like: iterate paths on contour plots.

Theory checked
  * Proposition 8.1: consecutive steepest-descent steps are orthogonal
    (the "zig-zag"). We report max |cos(angle)| between successive steps.
  * Newton solves a quadratic in exactly 1 step; CG and BFGS in n = 2 steps.
Outputs: figures/e1_quadratic_paths.png, figures/e1_rosenbrock_paths.png,
         results/e1_paths.md
"""

import numpy as np

from common import FAMILY_COLOR, INK2, family_of, plt, save, write_table
from optlib import (conjugate_gradient, make_quadratic_2d, newton, quasi_newton,
                    rosenbrock, steepest_descent)


def max_consecutive_cos(res):
    """Largest |cos| between step k and step k+1 (should be ~0 for SD)."""
    steps = np.diff(np.array(res.xs), axis=0)
    cos = [abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
           for a, b in zip(steps[:-1], steps[1:])
           if np.linalg.norm(a) > 1e-14 and np.linalg.norm(b) > 1e-14]
    return max(cos) if cos else float("nan")


def panel(ax, p, res, xlim, ylim, levels, log_levels=False):
    xx, yy = np.meshgrid(np.linspace(*xlim, 400), np.linspace(*ylim, 400))
    zz = np.array([[p.f(np.array([a, b])) for a, b in zip(ra, rb)]
                   for ra, rb in zip(xx, yy)])
    if log_levels:
        zz = np.log10(zz - p.f_star + 1e-3)
    ax.contour(xx, yy, zz, levels=levels, colors="#cfcec9", linewidths=0.7,
               linestyles="solid")
    P = np.array(res.xs)
    col = FAMILY_COLOR[family_of(res.method)]
    ax.plot(P[:, 0], P[:, 1], "-", color=col, lw=1.6, zorder=3)
    # markers only for the first iterates, otherwise thousands of dots smear
    Pm = P[:40]
    ax.plot(Pm[:, 0], Pm[:, 1], "o", color=col, ms=4, mec="white", mew=0.8, zorder=4)
    ax.plot(*P[0], "o", color=INK2, ms=7, mec="white", mew=1.0, zorder=5)
    ax.plot(*p.x_star, "*", color="#0b0b0b", ms=12, zorder=5)
    status = f"{res.iters} iteration{'' if res.iters == 1 else 's'}" if res.converged else f"stopped at {res.iters}"
    ax.set_title(f"{res.method}: {status}")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(False)


def main():
    print("\n=== E1: iterate paths ===")
    rows = []

    # ---- (a) ill-conditioned 2-D quadratic ------------------------------- #
    p = make_quadratic_2d(kappa=10, angle_deg=30)
    # Worst-case start for SD: x0 = kappa*v_min + v_max (equal gradient
    # components along both eigenvectors) -> the zig-zag is as slow as possible.
    w, V = np.linalg.eigh(p.Q)
    x0 = p.info["kappa"] * V[:, 0] + V[:, 1]
    x0 = -4.5 * x0 / np.linalg.norm(x0)
    runs = [steepest_descent(p, x0, ls="exact", tol=1e-8),
            conjugate_gradient(p, x0, ls="exact", restart=None, tol=1e-8),
            quasi_newton(p, x0, "BFGS", ls="exact", tol=1e-8),
            newton(p, x0, tol=1e-8)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), layout="constrained")
    levels = sorted({p.f(x0) * s for s in [0.005, 0.02, 0.06, 0.15, 0.3, 0.55, 1.0]})
    for ax, r in zip(axes, runs):
        panel(ax, p, r, (-5, 5), (-4, 4), levels)
        rows.append(["2-D quadratic, kappa=10", r.method, r.iters, r.nfev,
                     np.linalg.norm(r.x - p.x_star), max_consecutive_cos(r)])
    fig.suptitle("Ill-conditioned quadratic (kappa = 10): steepest descent zig-zags, "
                 "CG/BFGS finish in n = 2 steps, Newton in 1")
    save(fig, "e1_quadratic_paths.png")

    # ---- (b) Rosenbrock banana valley ------------------------------------ #
    p = rosenbrock(2)
    x0 = np.array([-1.2, 1.0])
    runs = [steepest_descent(p, x0, ls="golden", tol=1e-5, max_iter=20000),
            conjugate_gradient(p, x0, beta="PR", ls="golden", tol=1e-5),
            quasi_newton(p, x0, "BFGS", ls="golden", tol=1e-5),
            newton(p, x0, tol=1e-5)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), layout="constrained")
    levels = np.linspace(-1.0, 3.2, 11)
    for ax, r in zip(axes, runs):
        panel(ax, p, r, (-2, 2), (-1, 3), levels, log_levels=True)
        rows.append(["Rosenbrock, x0=(-1.2,1)", r.method, r.iters, r.nfev,
                     np.linalg.norm(r.x - p.x_star), max_consecutive_cos(r)])
    fig.suptitle("Rosenbrock valley from (-1.2, 1): the same four methods")
    save(fig, "e1_rosenbrock_paths.png")

    write_table("e1_paths",
                ["problem", "method", "iterations", "f evals", "error ‖x − x*‖",
                 "max abs cos(consecutive steps)"], rows,
                title="E1: paths (Prop. 8.1 predicts cos = 0 for exact-line-search SD)")


if __name__ == "__main__":
    main()
