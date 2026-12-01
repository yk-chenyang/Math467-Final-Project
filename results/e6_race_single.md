### E6a: Rosenbrock race from the classic start (tol ‖g‖ ≤ 1e-06)

| n | method | iterations | f evals | grad evals | Hessian evals | time (ms) | final f | outcome |
|---|---|---|---|---|---|---|---|---|
| 2 | SD (golden) | 14904 | 686179 | 14905 | 0 | 3179.9 | 7.01e-13 | global min |
| 2 | SD (armijo) | 13756 | 150556 | 13757 | 0 | 831.3 | 6.12e-13 | global min |
| 2 | Newton (pure) | 6 | 7 | 7 | 6 | 0.2 | 3.43e-20 | global min |
| 2 | Newton (golden) | 13 | 592 | 14 | 13 | 3.1 | 1.01e-23 | global min |
| 2 | CG-FR (golden) | 34 | 1685 | 35 | 0 | 7.8 | 2.54e-16 | global min |
| 2 | CG-PR (golden) | 34 | 1685 | 35 | 0 | 7.8 | 1.19e-19 | global min |
| 2 | CG-HS (golden) | 34 | 1685 | 35 | 0 | 7.8 | 9.90e-20 | global min |
| 2 | Rank-one (golden) | 13 | 596 | 14 | 0 | 2.8 | 2.17e-17 | global min |
| 2 | DFP (golden) | 13 | 614 | 14 | 0 | 3.0 | 3.01e-16 | global min |
| 2 | BFGS (golden) | 13 | 592 | 14 | 0 | 2.9 | 3.01e-16 | global min |
| 2 | BFGS (secant) | 22 | 67 | 198 | 0 | 2.1 | 2.00e-20 | global min |
| 2 | BFGS (armijo) | 34 | 88 | 35 | 0 | 1.2 | 2.75e-17 | global min |
| 10 | SD (golden) | 20000 | 900451 | 20001 | 0 | 4145.2 | 2.72e-11 | hit iteration cap |
| 10 | SD (armijo) | 20000 | 234256 | 20001 | 0 | 1257.5 | 3.76e-12 | hit iteration cap |
| 10 | Newton (pure) | 34 | 35 | 35 | 34 | 1.0 | 4.22e-26 | global min |
| 10 | Newton (golden) | 22 | 996 | 23 | 22 | 5.6 | 3.987 | local min, f = 3.987 |
| 10 | CG-FR (golden) | 111 | 5116 | 112 | 0 | 24.6 | 1.08e-16 | global min |
| 10 | CG-PR (golden) | 119 | 5509 | 120 | 0 | 26.2 | 1.40e-13 | global min |
| 10 | CG-HS (golden) | 114 | 5282 | 115 | 0 | 25.2 | 8.67e-16 | global min |
| 10 | Rank-one (golden) | 82 | 3629 | 83 | 0 | 17.6 | 8.17e-19 | global min |
| 10 | DFP (golden) | 51 | 2399 | 52 | 0 | 11.6 | 3.70e-16 | global min |
| 10 | BFGS (golden) | 51 | 2284 | 52 | 0 | 11.2 | 3.83e-16 | global min |
| 10 | BFGS (secant) | 51 | 154 | 408 | 0 | 4.4 | 4.67e-16 | global min |
| 10 | BFGS (armijo) | 83 | 256 | 84 | 0 | 3.1 | 1.48e-16 | global min |
