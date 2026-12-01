"""E5 - Order of convergence: linear vs superlinear vs quadratic.

If e_k = ||x_k - x*|| and e_{k+1} ~ C e_k^p, the slope of log e_{k+1} vs
log e_k is the order p. Estimate: p_k = log(e_{k+1}/e_k) / log(e_k/e_{k-1}).
Theory checked
  * Theorem 8.6: steepest descent is order 1 (linear) in the worst case.
  * Theorem 9.1: Newton's method has order >= 2 near x*.
  * Quasi-Newton (BFGS) is known to be superlinear: 1 < p < 2.
  * Theorem 9.2 remark: pure Newton is NOT a descent method - count the
    iterations where f went *up*.
Outputs: figures/e5_convergence_order.png, results/e5_convergence_order.md
"""

import numpy as np

from common import INK2, method_style, plt, save, write_table
from optlib import conjugate_gradient, newton, quasi_newton, rosenbrock, steepest_descent


def order_stats(err, lo=1e-12, hi=1.0):
    """Convergence-order diagnostics on the tail of the error sequence.

    p_fit : least-squares slope of log e_{k+1} vs log e_k over lo < e < hi
            (the asymptotic region; below lo round-off dominates)
    r1    : last e_{k+1}/e_k    -> constant in (0,1) for linear, -> 0 superlinear
    r2    : last e_{k+1}/e_k^2  -> stays bounded for order >= 2 (Theorem 9.1)
    """
    e = np.asarray(err)
    idx = [k for k in range(len(e) - 1) if lo < e[k] < hi and lo < e[k + 1] < hi]
    if len(idx) < 2:
        return np.nan, np.nan, np.nan
    x, y = np.log(e[idx]), np.log(e[[k + 1 for k in idx]])
    p_fit = np.polyfit(x, y, 1)[0]
    k = idx[-1]
    return p_fit, e[k + 1] / e[k], e[k + 1] / e[k] ** 2


def main():
    print("\n=== E5: order of convergence ===")
    p = rosenbrock(2)
    x0 = np.array([-1.2, 1.0])
    tol = 1e-11
    runs = [steepest_descent(p, x0, ls="golden", tol=tol, max_iter=40000),
            conjugate_gradient(p, x0, beta="PR", ls="golden", tol=tol),
            quasi_newton(p, x0, "BFGS", ls="golden", tol=tol),
            newton(p, x0, tol=tol)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    rows = []
    theory = {"SD": "1 (Thm 8.6)", "CG": "linear; n-step superlinear",
              "BFGS": "superlinear (1 < p < 2)", "Newton": "≥ 2 (Thm 9.1)"}
    for r in runs:
        st = method_style(r.method)
        err = np.array([np.linalg.norm(x - p.x_star) for x in r.xs])
        e = np.maximum(err, 1e-16)
        ax1.semilogy(np.arange(len(e)), e, label=f"{r.method} ({r.iters} it.)", **st)
        ax2.loglog(e[:-1], e[1:], marker="o" if len(e) < 200 else None, ms=3.5,
                   label=r.method, **st)
        p_fit, r1, r2 = order_stats(err)
        ups = int(np.sum(np.diff(r.fs) > 0))
        key = next(k for k in theory if k in r.method)
        rows.append([r.method, r.iters, r.nfev, p_fit, r1, r2, theory[key], ups])
    ax1.set_xscale("symlog", linthresh=20, linscale=1.5)
    ax1.set_xticks([0, 10, 20, 100, 1000, 10000])
    ax1.set_xticklabels(["0", "10", "20", "100", "1,000", "10,000"])
    ax1.set_xlabel("iteration k (linear up to 20, log scale after)")
    ax1.set_ylabel("error ‖x_k − x*‖")
    ax1.set_title("Error vs iteration on Rosenbrock from (−1.2, 1)")
    ax1.legend(fontsize=8.5, loc="lower left")

    # reference slopes p = 1 and p = 2 through a common point
    t = np.logspace(-12, 0, 50)
    ax2.loglog(t, t, color=INK2, lw=1, ls=(0, (1, 2)))
    ax2.loglog(t, t ** 2, color=INK2, lw=1, ls=(0, (6, 3)))
    ax2.text(1e-6, 3e-6, "slope 1 (linear)", color=INK2, fontsize=9, rotation=30)
    ax2.text(1e-5, 2e-10, "slope 2 (quadratic)", color=INK2, fontsize=9, rotation=52)
    ax2.set_xlim(1e-12, 3)
    ax2.set_ylim(1e-16, 3)
    ax2.set_xlabel(r"$e_k = \|x_k - x^*\|$")
    ax2.set_ylabel(r"$e_{k+1}$")
    ax2.set_title(r"Slope of $e_{k+1}$ vs $e_k$ = order of convergence")
    ax2.legend(fontsize=8.5, loc="upper left")
    save(fig, "e5_convergence_order.png")

    write_table("e5_convergence_order",
                ["method", "iterations", "f evals", "fitted order p",
                 "last e_{k+1}/e_k", "last e_{k+1}/e_k²", "theory",
                 "iterations where f increased"],
                rows, title="E5: order of convergence on Rosenbrock")


if __name__ == "__main__":
    main()
