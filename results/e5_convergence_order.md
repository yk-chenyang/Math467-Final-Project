### E5: order of convergence on Rosenbrock

| method | iterations | f evals | fitted order p | last e_{k+1}/e_k | last e_{k+1}/e_k² | theory | iterations where f increased |
|---|---|---|---|---|---|---|---|
| SD (golden) | 26156 | 1204136 | 1 | 0.9988 | 1.65e+11 | 1 (Thm 8.6) | 0 |
| CG-PR (golden) | 35 | 1730 | 1.747 | 3.89e-07 | 0.009828 | linear; n-step superlinear | 0 |
| BFGS (golden) | 14 | 637 | 1.553 | 0.002443 | 237 | superlinear (1 < p < 2) | 0 |
| Newton (pure) | 7 | 8 | 1.875 | 1.92e-06 | 0.2 | ≥ 2 (Thm 9.1) | 2 |
