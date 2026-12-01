"""E6 - The showdown: every method on Rosenbrock, many starting points.

Measures cost three ways (iterations, function evaluations, wall time) because
"fewest iterations" and "cheapest" are not the same thing - Newton needs the
fewest iterations but pays for a Hessian and a linear solve every step.
Also varies the line search (golden vs secant vs Armijo) for BFGS.
Outputs: figures/e6_race_curves.png, figures/e6_race_robustness.png,
         results/e6_race_single.md, results/e6_race_robustness.md
"""

import numpy as np

from common import FAMILY_COLOR, family_of, method_style, plt, save, write_table
from optlib import conjugate_gradient, newton, quasi_newton, rosenbrock, steepest_descent

TOL = 1e-6


def contenders(p, x0, sd_max=20000):
    """(label, callable) list so every method runs with identical settings."""
    return [
        ("SD (golden)", lambda: steepest_descent(p, x0, ls="golden", tol=TOL, max_iter=sd_max)),
        ("SD (armijo)", lambda: steepest_descent(p, x0, ls="armijo", tol=TOL, max_iter=sd_max)),
        ("Newton (pure)", lambda: newton(p, x0, tol=TOL)),
        ("Newton (golden)", lambda: newton(p, x0, ls="golden", tol=TOL)),
        ("CG-FR (golden)", lambda: conjugate_gradient(p, x0, beta="FR", tol=TOL)),
        ("CG-PR (golden)", lambda: conjugate_gradient(p, x0, beta="PR", tol=TOL)),
        ("CG-HS (golden)", lambda: conjugate_gradient(p, x0, beta="HS", tol=TOL)),
        ("Rank-one (golden)", lambda: quasi_newton(p, x0, "SR1", tol=TOL)),
        ("DFP (golden)", lambda: quasi_newton(p, x0, "DFP", tol=TOL)),
        ("BFGS (golden)", lambda: quasi_newton(p, x0, "BFGS", tol=TOL)),
        ("BFGS (secant)", lambda: quasi_newton(p, x0, "BFGS", ls="secant", tol=TOL)),
        ("BFGS (armijo)", lambda: quasi_newton(p, x0, "BFGS", ls="armijo", tol=TOL)),
    ]


def ok(r, p):
    return r.converged and np.linalg.norm(r.x - p.x_star) < 1e-4


def outcome(r, p):
    if ok(r, p):
        return "global min"
    if r.converged:   # gradient ~ 0 elsewhere: n-D Rosenbrock (n >= 4) has a
        return f"local min, f = {r.fs[-1]:.3f}"   # 2nd minimiser near (-1,1,...,1)
    return "diverged" if r.diverged else "hit iteration cap"


def main():
    print("\n=== E6: Rosenbrock race ===")

    # ---- (a) classic start, 2-D and 10-D -------------------------------- #
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, n in zip(axes, [2, 10]):
        p = rosenbrock(n)
        x0 = np.tile([-1.2, 1.0], n // 2)
        for label, run in contenders(p, x0):
            r = run()
            r.method = label
            rows.append([n, label, r.iters, r.nfev, r.ngev, r.nhev,
                         f"{r.seconds * 1e3:.1f}", r.fs[-1], outcome(r, p)])
            f = np.maximum(np.array(r.fs) - p.f_star, 1e-18)
            ax.loglog(np.arange(1, len(f) + 1), f, label=label, lw=1.6, **method_style(label))
        ax.set_title(f"Rosenbrock n = {n}, x0 = (−1.2, 1, …)")
        ax.set_xlabel("iteration k + 1")
        ax.set_ylabel("f(x_k) − f*")
        ax.set_ylim(1e-18, 1e4)
    axes[1].legend(fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("Colour = method family (SD, Newton, CG, quasi-Newton); line style = variant")
    save(fig, "e6_race_curves.png")
    write_table("e6_race_single",
                ["n", "method", "iterations", "f evals", "grad evals", "Hessian evals",
                 "time (ms)", "final f", "outcome"],
                rows, title=f"E6a: Rosenbrock race from the classic start (tol ‖g‖ ≤ {TOL:g})")

    # ---- (b) robustness over random starts ------------------------------ #
    p = rosenbrock(2)
    starts = np.random.default_rng(2026).uniform(-2, 2, size=(20, 2))
    stats = {}
    for x0 in starts:
        for label, run in contenders(p, x0, sd_max=20000):
            r = run()
            s = stats.setdefault(label, {"ok": 0, "it": [], "fe": [], "ms": []})
            if ok(r, p):
                s["ok"] += 1
                s["it"].append(r.iters)
                s["fe"].append(r.nfev + r.ngev + p.n * r.nhev)  # Hessian ~ n gradients
                s["ms"].append(r.seconds * 1e3)
    rows = []
    for label, s in stats.items():
        med = (lambda v: float(np.median(v)) if v else np.nan)
        rows.append([label, f"{s['ok']}/{len(starts)}", med(s["it"]), med(s["fe"]), med(s["ms"])])
    write_table("e6_race_robustness",
                ["method", "solved", "median iterations", "median work (f+g+n·H evals)",
                 "median time (ms)"], rows,
                title="E6b: 20 random starts in [−2, 2]² (2-D Rosenbrock)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    labels = [r[0] for r in rows]
    y = np.arange(len(labels))[::-1]
    cols = [FAMILY_COLOR[family_of(l)] for l in labels]
    for ax, j, xl in [(ax1, 2, "median iterations (log scale)"),
                      (ax2, 3, "median work: f + grad + n·Hessian evaluations (log scale)")]:
        vals = [r[j] for r in rows]
        ax.barh(y, vals, color=cols, height=0.7, edgecolor="white", linewidth=2)
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is ax1 else [""] * len(labels))
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
        for yi, v in zip(y, vals):
            ax.text(v * 1.08, yi, f"{v:,.0f}", va="center", fontsize=8.5)
    ax1.set_title("Fewest iterations")
    ax2.set_title("Least total work")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    ax2.legend(handles, ["Steepest descent", "Newton", "Conjugate gradient", "Quasi-Newton"],
               loc="lower right", fontsize=8.5)
    fig.suptitle("20 random starting points on 2-D Rosenbrock (medians over solved runs)")
    save(fig, "e6_race_robustness.png")


if __name__ == "__main__":
    main()
