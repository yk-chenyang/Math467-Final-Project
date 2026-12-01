"""E2 - Fixed-step gradient method: where is the cliff?

Theory checked
  * Theorem 8.3: x_k -> x* for every x0  <=>  0 < alpha < 2 / lambda_max.
  * Classical result: the best fixed step is alpha* = 2 / (lambda_min + lambda_max),
    giving ||x_{k+1} - x*|| <= (kappa - 1)/(kappa + 1) ||x_k - x*||.
Outputs: figures/e2_fixed_step.png, results/e2_fixed_step.md
"""

import numpy as np

from common import BLUES, INK2, PALETTE, plt, save, write_table
from optlib import make_quadratic, steepest_descent


def main():
    print("\n=== E2: fixed step size ===")
    p = make_quadratic(n=10, kappa=10, seed=1)
    lmin, lmax = p.info["lam_min"], p.info["lam_max"]
    kappa = p.info["kappa"]
    a_crit, a_opt = 2.0 / lmax, 2.0 / (lmin + lmax)
    x0 = np.random.default_rng(7).standard_normal(p.n) * 3
    tol = 1e-8

    # ---- (a) error curves for a few step sizes --------------------------- #
    fracs = [0.1, 0.3, a_opt / a_crit, 0.95, 0.995, 1.02]   # alpha / (2/lmax)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    rows = []
    for i, fr in enumerate(fracs):
        a = fr * a_crit
        r = steepest_descent(p, x0, ls="fixed", alpha=a, tol=tol, max_iter=300)
        err = [np.linalg.norm(x - p.x_star) for x in r.xs]
        label = (f"α = {fr:.3g}·(2/λmax)" + ("  (optimal)" if np.isclose(a, a_opt) else ""))
        col = PALETTE[7] if fr > 1 else BLUES[i + 1 if i < 5 else 5]
        ax1.semilogy(err, color=col, label=label)
        rows.append([fr, a, r.iters, "converged" if r.converged else
                     ("diverged" if r.diverged or err[-1] > err[0] else "not yet")])
    ax1.set_xlabel("iteration k")
    ax1.set_ylabel("error ‖x_k − x*‖")
    ax1.set_ylim(1e-9, 1e3)
    ax1.set_title("Error vs iteration for several fixed steps")
    ax1.legend(loc="lower left", fontsize=8.5)

    # ---- (b) iterations to converge across a fine alpha grid ------------- #
    grid = np.linspace(0.02, 1.08, 160)
    its = []
    for fr in grid:
        r = steepest_descent(p, x0, ls="fixed", alpha=fr * a_crit, tol=tol, max_iter=5000)
        its.append(r.iters if r.converged else np.nan)
    ax2.semilogy(grid, its, color=PALETTE[0])
    ax2.axvline(1.0, color=PALETTE[7], ls="--", lw=1.4)
    ax2.axvline(a_opt / a_crit, color=INK2, ls=":", lw=1.4)
    ax2.text(1.0, ax2.get_ylim()[1], "  α = 2/λmax\n  (Thm 8.3 limit)", va="top",
             fontsize=9, color=PALETTE[7])
    ax2.text(a_opt / a_crit, ax2.get_ylim()[1], "α* = 2/(λmin+λmax) ", va="top",
             ha="right", fontsize=9, color=INK2)
    ax2.set_xlabel("step size α as a fraction of 2/λmax")
    ax2.set_ylabel("iterations to reach ‖g‖ ≤ 1e-8  (gap = never)")
    ax2.set_title("Converges exactly when α < 2/λmax")
    fig.suptitle(f"Fixed-step gradient method on a quadratic (n = {p.n}, κ = {kappa:g})")
    save(fig, "e2_fixed_step.png")

    # measured contraction at alpha* vs theory (kappa-1)/(kappa+1)
    r = steepest_descent(p, x0, ls="fixed", alpha=a_opt, tol=1e-12, max_iter=5000)
    err = np.array([np.linalg.norm(x - p.x_star) for x in r.xs])
    ratio = np.max(err[1:] / err[:-1])
    rows.append(["optimal α*: worst per-step error ratio", a_opt, r.iters,
                 f"{ratio:.4f} measured vs {(kappa - 1) / (kappa + 1):.4f} theory"])
    last_ok = grid[~np.isnan(its)].max()
    rows.append(["largest α on grid that converged (×2/λmax)", last_ok * a_crit, "-",
                 f"{last_ok:.3f} (theory: just below 1)"])
    write_table("e2_fixed_step", ["α / (2/λmax)", "α", "iterations", "outcome"], rows,
                title="E2: fixed step (Theorem 8.3)")


if __name__ == "__main__":
    main()
