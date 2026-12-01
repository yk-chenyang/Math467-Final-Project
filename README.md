# Optimizer Showdown — Math 467 final project

**From steepest descent to BFGS: do the convergence theorems hold up in practice?**

We implement the unconstrained methods of Chong, Lu & Żak (*An Introduction to
Optimization*, 5th ed., Ch. 7–11) from scratch, then check each convergence
theorem against measured behaviour. The test problems are quadratics with a
controlled condition number, the Rosenbrock function, and a final logistic-regression task.

Only **numpy** and **matplotlib** are needed.

```bash
python tests/test_sanity.py     # 8 sanity checks, < 5 s
python run_all.py               # all experiments -> figures/ and results/, ~1.5 min
python run_all.py e4            # just one experiment
```

## Files

| Path | What it is | Book |
|---|---|---|
| `optlib/line_search.py` | bracketing, golden section, secant, Armijo backtracking, exact step for quadratics | Ch. 7 (7.2, 7.6, 7.7, 7.8) |
| `optlib/methods.py` | steepest descent (fixed / line search), Newton (pure / Levenberg–Marquardt), CG (FR, PR, HS), quasi-Newton (rank-one, DFP, BFGS) | Ch. 8, 9, 10, 11 |
| `optlib/problems.py` | quadratic with chosen κ, n-D Rosenbrock, logistic regression; analytic gradients and Hessians | — |
| `tests/test_sanity.py` | finite-difference derivative checks, 1-D searches on known functions, miniature theory checks | — |
| `experiments/e1`–`e7` | one script per experiment; each writes a figure and a table | — |
| `figures/*.png` | report- and slide-ready figures (200 dpi) | — |
| `results/*.md`, `*.csv` | the same numbers as Markdown tables (paste into the report) and CSV (raw results) | — |

## Experiments: theory vs. what we measured

| # | Question | Theory | What we measured |
|---|---|---|---|
| **E1** paths | What do the methods *look* like? | Prop 8.1: successive SD steps are orthogonal. Newton solves a quadratic in 1 step, CG/BFGS in n | max \|cos\| between SD steps = 1e-15. CG/BFGS: 2 steps; Newton: 1 |
| **E2** fixed step | How large can a fixed step be? | Thm 8.3: converges ⇔ 0 < α < 2/λmax. Best α* = 2/(λmin+λmax) with rate (κ−1)/(κ+1) | Largest converging α on the grid: 0.993·(2/λmax); 1.02·(2/λmax) diverges. Rate at α*: 0.8184 measured vs 0.8182 theory |
| **E3** SD vs κ | How does conditioning slow SD? | Thm 8.4: V drops by ≥ 1/κ per step; Kantorovich (tighter): ratio ≤ ((κ−1)/(κ+1))². Lemma 8.3: an eigenvector start takes 1 step | The worst observed step sits *on* the Kantorovich bound for all 9 κ values. Iterations grow ∝ κ. Eigenvector start: 1 step |
| **E4** n-step termination | Do CG and quasi-Newton really finish in n steps? | Thm 10.1, 11.1–11.3: x_n = x*, H_n = Q⁻¹, directions Q-conjugate | Rank-one/DFP/BFGS: always ≤ n, ‖H_n − Q⁻¹‖/‖Q⁻¹‖ between 1e-15 and 1e-8 (1e-8 only at κ = 10⁶). CG takes slightly more than n for n ≥ 10 because round-off erodes conjugacy (see below) |
| **E5** order of convergence | Linear vs. superlinear vs. quadratic? | Thm 8.6: SD order 1. Thm 9.1: Newton ≥ 2. BFGS superlinear | Fitted p: SD 1.00, BFGS 1.55 (with e_{k+1}/e_k → 0), Newton 1.88 (with e_{k+1}/e_k² bounded). Pure Newton *increased* f twice (Thm 9.2 discussion) |
| **E6** Rosenbrock race | Which method is best overall? | — | See `results/e6_*.md`. Pure Newton has the fewest iterations. BFGS + inexact line search uses the least work among Hessian-free methods. SD needs about 10⁴ iterations |
| **E7** final round | Does the ranking survive a real ML problem? | — | Logistic regression (d = 200): Newton needs 4 iterations, CG 49, BFGS 222, SD 6355. Sweeping d shows CG overtaking Newton in wall time at d ≈ 2000, because the Hessian costs O(md² + d³) per step |

### Findings worth discussing in the report (they show understanding)

1. **Theory assumes exact arithmetic.**
   - CG on a 20-D quadratic with κ = 100 needs 25 iterations, not 20. The textbook's Q-based β (Sec. 10.3) and the HS/PR/FR formulas all behave identically, so this is round-off, not a bug.
   - Quasi-Newton keeps a full matrix and does not suffer from this.
2. **With exact line searches, rank-one, DFP and BFGS produce identical iterates on a quadratic.** Their curves overlap in `e4_n_step.png`.
3. **The line search matters as much as the direction.**
   - Golden section assumes φ is unimodal on the bracket. When it isn't, it can return a step that *increases* f.
   - That is exactly how our first rank-one runs failed (2/20 random starts solved).
   - We now fall back to Armijo backtracking whenever f doesn't decrease. After the fix, 20/20 are solved, and the regression test `test_line_search_methods_never_increase_f` guards it.
4. **Local methods find local minima.** On 10-D Rosenbrock, damped Newton converged to the *second* local minimiser near (−1, 1, …, 1), f ≈ 3.987. Pure Newton happened to reach the global one.
5. **E2 subtlety.** α* = 2/(λmin+λmax) minimises the *worst-case* contraction. For one particular x0, a slightly smaller α took fewer iterations (right panel), which is consistent with the theory.
6. **Iterations ≠ cost.** Compare the two panels of `e6_race_robustness.png` and the dimension sweep in `e7_final_round.png`.

## Team split (4 people)

Each person owns one method family: its code, its theory slide, and its experiment.

| Member | Code | Experiments | Theory to present |
|---|---|---|---|
| **A** | `line_search.py`, steepest descent | E2, E3 | Ch. 7 search methods, Thm 8.3, Thm 8.4 + Kantorovich, Lemma 8.3 |
| **B** | Newton (pure + Levenberg–Marquardt) | E5, E7 | Thm 9.1 (order 2), Thm 9.2 (descent), LM modification |
| **C** | Conjugate gradient | E4 (CG half), E1 | Conjugate directions, Thm 10.1, Prop 10.1, FR/PR/HS, round-off finding |
| **D** | Quasi-Newton | E4 (QN half), E6 | Thm 11.1–11.4, rank-one vs DFP vs BFGS, line-search bug story |

Everyone should be able to answer questions about the whole codebase (the guidelines say so).
`tests/test_sanity.py` is a good 10-minute tour.

## Report outline (< 20 pages)

1. **Introduction** (½ page): the problem min f(x), why compare methods, and the test problems.
2. **Methods** (4–5 pages, one subsection per family): update rule, the theorem(s) we test, and pseudocode.
3. **Implementation and verification** (1 page): code structure, the sanity tests (finite-difference gradients, known 1-D minima), and stopping criteria.
4. **Results** (7–8 pages, one subsection per experiment E1–E7): figure, table, and a paragraph comparing with theory.
5. **Discussion** (1–2 pages): the six findings above and a recommendation for which method to use when.
6. **Conclusion** (½ page).
7. **Appendix: code.** Paste `optlib/*.py`, then the experiments (the guidelines require the programs at the end).

## 15-minute presentation (about 3.5 minutes per person)

| Slide | Speaker | Content |
|---|---|---|
| 1–2 | A | Problem and test functions; `e1_quadratic_paths.png` as the hook |
| 3–5 | A | SD theory → `e2_fixed_step.png`, `e3_sd_rate.png` |
| 6–8 | B | Newton theory → `e5_convergence_order.png` (slope-2 line), the f-increase story |
| 9–11 | C | CG theory → `e4_n_step.png` left panel; the round-off surprise |
| 12–14 | D | Quasi-Newton → `e4_n_step.png` right panel (H_n = Q⁻¹), `e6_race_robustness.png` |
| 15 | B | Final round `e7_final_round.png` + "which method when" table |
| 16 | all | Live demo: `python experiments/e1_paths.py` (8 s) or `python tests/test_sanity.py` |

## Swapping in real data for E7

To use, for example, MNIST 3-vs-8 instead of the synthetic data, save an `.npz` file with
`X_train, y_train, X_test, y_test` (labels 0/1; add a column of ones for the bias), then run:

```bash
python experiments/e7_final_round.py --data mnist_3v8.npz
```
