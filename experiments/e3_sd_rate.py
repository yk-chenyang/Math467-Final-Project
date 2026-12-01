"""E3 - How the condition number slows steepest descent.

With V(x) = f(x) - f* = 1/2 (x - x*)^T Q (x - x*):
  * Theorem 8.4:  V(x_{k+1}) <= (1 - 1/kappa) V(x_k)              (book bound)
  * Kantorovich:  V(x_{k+1}) <= ((kappa-1)/(kappa+1))^2 V(x_k)    (tighter, classical)
  * Lemma 8.3: if g_0 is an eigenvector of Q, SD converges in ONE step.
We measure the per-step ratio V_{k+1}/V_k and plot the per-step *decrease*
1 - ratio, which both bounds say is at least ~1/kappa (Thm 8.4) or ~4/kappa.
Outputs: figures/e3_sd_rate.png, results/e3_sd_rate.md
"""

import numpy as np

from common import INK2, PALETTE, plt, save, write_table
from optlib import make_quadratic, steepest_descent


def main():
    print("\n=== E3: steepest descent rate vs condition number ===")
    n = 50
    kappas = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    seeds = range(5)
    rows, worst_dec, mean_dec, iters = [], [], [], []
    for kappa in kappas:
        w_dec, m_dec, its = [], [], []
        for s in seeds:
            p = make_quadratic(n, kappa, seed=s)
            x0 = p.x_star + np.random.default_rng(100 + s).standard_normal(n)
            tol = 1e-8 * np.linalg.norm(p.grad(x0))     # V then drops >> 1e10
            r = steepest_descent(p, x0, ls="exact", tol=tol, max_iter=200000)
            # stop counting once V has dropped by 1e-10 (avoid round-off region)
            V = np.array(r.fs) - p.f_star
            V0 = V[0]
            k_end = np.argmax(V <= 1e-10 * V0) if np.any(V <= 1e-10 * V0) else len(V) - 1
            ratios = V[1:k_end + 1] / V[:k_end]
            w_dec.append(1 - ratios.max())
            m_dec.append(1 - np.exp(np.mean(np.log(ratios))))
            its.append(k_end)
        kan = ((kappa - 1) / (kappa + 1)) ** 2
        worst_dec.append(min(w_dec))
        mean_dec.append(np.mean(m_dec))
        iters.append(np.mean(its))
        pred_its = np.log(1e10) / -np.log(kan)
        rows.append([kappa, max(1 - d for d in w_dec), kan, 1 - 1 / kappa,
                     np.mean(its), pred_its,
                     "yes" if max(1 - d for d in w_dec) <= kan + 1e-9 else "NO"])

    k = np.array(kappas, dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    ax1.loglog(k, mean_dec, "o-", color=PALETTE[0], label="measured: average decrease")
    ax1.loglog(k, worst_dec, "s-", color=PALETTE[1], label="measured: worst step")
    ax1.loglog(k, 1 - ((k - 1) / (k + 1)) ** 2, "--", color=INK2,
               label="Kantorovich bound 4κ/(κ+1)²")
    ax1.loglog(k, 1 / k, ":", color=INK2, label="Theorem 8.4 bound 1/κ")
    ax1.set_xlabel("condition number κ")
    ax1.set_ylabel(r"per-step decrease $1 - V(x_{k+1})/V(x_k)$")
    ax1.set_title("Every step guarantees at least the bound")
    ax1.legend(fontsize=8.5)

    ax2.loglog(k, iters, "o-", color=PALETTE[0], label="measured (mean of 5 runs)")
    ax2.loglog(k, [r[5] for r in rows], "--", color=INK2,
               label="predicted from Kantorovich bound")
    ax2.set_xlabel("condition number κ")
    ax2.set_ylabel("iterations to reduce V by 10¹⁰")
    ax2.set_title("Iterations grow linearly with κ")
    ax2.legend(fontsize=8.5)
    fig.suptitle(f"Steepest descent with exact line search, n = {n} random quadratics")
    save(fig, "e3_sd_rate.png")

    # ---- Lemma 8.3: start on an eigenvector -> one step ------------------- #
    p = make_quadratic(n, 1000, seed=0)
    w, V = np.linalg.eigh(p.Q)
    x0 = p.x_star + 5 * V[:, 7]
    r = steepest_descent(p, x0, ls="exact", tol=1e-8 * np.linalg.norm(p.grad(x0)))
    rows.append(["κ=1000, x0 − x* = eigenvector", "-", "-", "-", r.iters, 1,
                 "Lemma 8.3: 1 step"])

    write_table("e3_sd_rate",
                ["κ", "worst measured ratio", "Kantorovich ((κ−1)/(κ+1))²",
                 "Thm 8.4 (1 − 1/κ)", "mean iterations", "iterations predicted",
                 "bound respected"],
                rows, title="E3: steepest descent rate (Theorem 8.4)")


if __name__ == "__main__":
    main()
