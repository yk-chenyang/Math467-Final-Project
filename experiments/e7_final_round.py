"""E7 - Final round: the winners on a real-looking problem.

Train an L2-regularised logistic-regression classifier (a strictly convex,
smooth problem; cf. Ch. 29) with d = 200 correlated features. Now the cost per
iteration matters: Newton builds and factors a d x d Hessian every step, BFGS
only does O(d^2) matrix-vector work, CG and SD only O(d).

By default the data are synthetic. To use your own data (e.g. MNIST 3 vs 8):
    python experiments/e7_final_round.py --data my_data.npz
where the .npz has arrays X_train, y_train, X_test, y_test (labels 0/1).
Outputs: figures/e7_final_round.png, results/e7_final_round.md
"""

import argparse

import numpy as np

from common import method_style, plt, save, write_table
from optlib import (conjugate_gradient, logistic_regression, make_classification_data,
                    newton, quasi_newton, steepest_descent)


def accuracy(w, X, y):
    return float(np.mean((X @ w > 0) == (y > 0.5)))


def main(data=None):
    print("\n=== E7: final round - logistic regression ===")
    if data:
        D = np.load(data)
        Xtr, ytr, Xte, yte = D["X_train"], D["y_train"], D["X_test"], D["y_test"]
    else:
        Xtr, ytr, Xte, yte = make_classification_data(m=2000, d=200, seed=0)
    lam = 1e-3
    p = logistic_regression(Xtr, ytr, lam)
    w0 = np.zeros(p.n)

    # reference optimum: run Newton to machine precision
    ref = newton(p, w0, ls="golden", tol=1e-12)
    p.f_star = ref.fs[-1]

    tol = 1e-6
    runs = [steepest_descent(p, w0, ls="armijo", tol=tol, max_iter=20000),
            conjugate_gradient(p, w0, beta="PR", ls="secant", tol=tol, restart=50),
            quasi_newton(p, w0, "BFGS", ls="armijo", tol=tol),
            newton(p, w0, ls="golden", tol=tol)]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4.8), layout="constrained")
    rows = []
    for r in runs:
        st = method_style(r.method)
        gap = np.maximum(np.array(r.fs) - p.f_star, 1e-16)
        ax1.semilogy(gap, label=r.method, **st)
        # time after k iterations, assuming equal cost per iteration (k >= 1 so
        # the log-scale axis has no t = 0 point)
        t = np.arange(1, len(gap)) * r.seconds / max(r.iters, 1)
        ax2.semilogy(t * 1e3, gap[1:], label=r.method, **st)
        rows.append([r.method, r.iters, r.nfev, r.ngev, r.nhev,
                     f"{r.seconds * 1e3:.0f}", f"{r.seconds * 1e3 / max(r.iters, 1):.2f}",
                     gap[-1], accuracy(r.x, Xtr, ytr), accuracy(r.x, Xte, yte),
                     r.converged])
    ax1.set_xscale("symlog", linthresh=10)
    ax1.set_xlabel("iteration (log scale after 10)")
    ax1.set_ylabel("f(w_k) − f*")
    ax1.set_title("Progress per iteration")
    ax1.legend(fontsize=8.5)
    ax2.set_xscale("log")
    ax2.set_xlabel("wall-clock time after iteration k (ms, log scale)")
    ax2.set_title("Progress per millisecond")

    # ---- dimension sweep: per-iteration cost decides the winner ---------- #
    sweep_rows = []
    if not data:
        dims = [100, 250, 500, 1000, 2000]
        times = {}
        for d in dims:
            X, y, _, _ = make_classification_data(m=4000, d=d, seed=0)
            q = logistic_regression(X, y, lam)
            z = np.zeros(d)
            for r in [conjugate_gradient(q, z, beta="PR", ls="secant", tol=tol, restart=50),
                      quasi_newton(q, z, "BFGS", ls="armijo", tol=tol),
                      newton(q, z, ls="golden", tol=tol)]:
                times.setdefault(r.method, []).append(r.seconds * 1e3)
                sweep_rows.append([d, r.method, r.iters, f"{r.seconds * 1e3:.0f}"])
        for name, ts in times.items():
            ax3.loglog(dims, ts, marker="o", label=name, **method_style(name))
        ax3.set_xlabel("number of features d (m = 4000 samples)")
        ax3.set_ylabel("time to reach ‖g‖ ≤ 1e-6 (ms)")
        ax3.set_title("Time to solve vs dimension")
        ax3.legend(fontsize=8.5)
    else:
        ax3.set_visible(False)
    fig.suptitle(f"Logistic regression, m = {Xtr.shape[0]}, d = {p.n}, λ = {lam:g}")
    save(fig, "e7_final_round.png")

    write_table("e7_final_round",
                ["method", "iterations", "f evals", "grad evals", "Hessian evals",
                 "time (ms)", "ms / iteration", "final f − f*", "train acc", "test acc",
                 "converged"],
                rows, title="E7: final round on logistic regression")
    if sweep_rows:
        write_table("e7_dimension_sweep", ["d", "method", "iterations", "time (ms)"],
                    sweep_rows, title="E7b: time to solve as the dimension grows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help=".npz with X_train, y_train, X_test, y_test")
    main(ap.parse_args().data)
