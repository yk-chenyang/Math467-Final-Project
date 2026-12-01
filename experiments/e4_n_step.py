"""E4 - Finite termination: CG and quasi-Newton solve a quadratic in n steps.

Theory checked (quadratic f, exact line search)
  * Theorem 10.1 / Prop. 10.1: CG directions are Q-conjugate, x_n = x*.
  * Theorem 11.1: any quasi-Newton method with H_{k+1} dg_i = dx_i
    (rank one: Thm 11.2, DFP: Thm 11.3, BFGS) also terminates in n steps,
    and H_n = Q^{-1}.
  * Steepest descent has no such property (compare its iteration count).
Also shows the effect of floating-point round-off when kappa is huge.
Outputs: figures/e4_n_step.png, results/e4_n_step.md
"""

import numpy as np

from common import INK2, method_style, plt, save, write_table
from optlib import conjugate_gradient, make_quadratic, quasi_newton, steepest_descent


def runs_for(p, x0, tol, store_H=False):
    return [
        steepest_descent(p, x0, ls="exact", tol=tol, max_iter=20000),
        conjugate_gradient(p, x0, ls="exact", restart=None, tol=tol, max_iter=20000),
        quasi_newton(p, x0, "SR1", ls="exact", tol=tol, store_H=store_H),
        quasi_newton(p, x0, "DFP", ls="exact", tol=tol, store_H=store_H),
        quasi_newton(p, x0, "BFGS", ls="exact", tol=tol, store_H=store_H),
    ]


def conjugacy(res, Q):
    """max |d_i^T Q d_j| / (||d_i||_Q ||d_j||_Q) over i != j (0 = perfectly conjugate)."""
    D = np.array(res.ds)
    G = D @ Q @ D.T
    s = np.sqrt(np.diag(G))
    C = np.abs(G) / np.outer(s, s)
    np.fill_diagonal(C, 0.0)
    return C.max()


def main():
    print("\n=== E4: n-step termination ===")
    rows = []
    for n, kappa in [(5, 100), (10, 100), (20, 100), (50, 100), (20, 1e6)]:
        p = make_quadratic(n, kappa, seed=n)
        x0 = p.x_star + np.random.default_rng(n).standard_normal(n)
        tol = 1e-10 * np.linalg.norm(p.grad(x0))           # relative tolerance
        Qinv = np.linalg.inv(p.Q)
        for r in runs_for(p, x0, tol, store_H=True):
            h_err = conj = "-"
            if r.Hs is not None and len(r.Hs) > n:
                h_err = np.linalg.norm(r.Hs[n] - Qinv) / np.linalg.norm(Qinv)
            if not r.method.startswith("SD") and len(r.ds) >= 2:
                conj = conjugacy(r, p.Q) if r.iters <= n else conjugacy(
                    type(r)(r.method, ds=r.ds[:n]), p.Q)
            rows.append([n, kappa, r.method, r.iters,
                         "yes" if r.iters <= n else "no",
                         r.gnorms[min(n, r.iters)] / r.gnorms[0], h_err, conj])

    # ---- figure: n = 20, kappa = 100 ------------------------------------- #
    n = 20
    p = make_quadratic(n, 100, seed=n)
    x0 = p.x_star + np.random.default_rng(n).standard_normal(n)
    Qinv = np.linalg.inv(p.Q)
    runs = runs_for(p, x0, 1e-13 * np.linalg.norm(p.grad(x0)), store_H=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for r in runs:
        st = method_style(r.method)
        g = np.array(r.gnorms) / r.gnorms[0]
        ax1.semilogy(np.arange(len(g)), np.maximum(g, 1e-16), label=r.method, **st)
        if r.Hs is not None:
            herr = [np.linalg.norm(H - Qinv) / np.linalg.norm(Qinv) for H in r.Hs]
            ax2.semilogy(np.maximum(herr, 1e-16), label=r.method, **st)
    for ax in (ax1, ax2):
        ax.axvline(n, color=INK2, ls=":", lw=1.3)
        ax.set_xlabel("iteration k")
    ax1.text(n + 0.8, 1e-3, f"k = n = {n}", color=INK2, fontsize=9)
    ax1.text(n - 0.6, 1e-15, "rank-one, DFP and BFGS\noverlap: identical iterates", color=INK2,
             fontsize=8.5, ha="right")
    ax1.set_xlim(0, 60)
    ax1.set_ylabel("relative gradient ‖g_k‖ / ‖g_0‖")
    ax1.set_title("Quasi-Newton stops at k = n; CG a few steps later\n(round-off erodes conjugacy); SD crawls")
    ax1.legend(fontsize=8.5, loc="lower right")
    ax2.set_xlim(0, n + 3)
    ax2.set_ylabel("‖H_k − Q⁻¹‖ / ‖Q⁻¹‖")
    ax2.set_title("Quasi-Newton H_k becomes exactly Q⁻¹ at k = n")
    ax2.legend(fontsize=8.5)
    fig.suptitle(f"Quadratic with n = {n}, κ = 100, exact line searches")
    save(fig, "e4_n_step.png")

    write_table("e4_n_step",
                ["n", "κ", "method", "iterations to 1e-10", "≤ n?",
                 "‖g_n‖/‖g_0‖", "‖H_n − Q⁻¹‖/‖Q⁻¹‖", "max conjugacy error"],
                rows, title="E4: finite termination (Theorems 10.1, 11.1-11.3). Theory assumes exact "
                "arithmetic; CG's extra iterations come from floating-point loss of conjugacy "
                "(all four beta formulas, incl. the Q-based one of Sec. 10.3, behave the same).")


if __name__ == "__main__":
    main()
