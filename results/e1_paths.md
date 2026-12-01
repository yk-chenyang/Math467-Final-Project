### E1: paths (Prop. 8.1 predicts cos = 0 for exact-line-search SD)

| problem | method | iterations | f evals | error ‖x − x*‖ | max abs cos(consecutive steps) |
|---|---|---|---|---|---|
| 2-D quadratic, kappa=10 | SD (exact) | 101 | 102 | 7.10e-09 | 1.07e-15 |
| 2-D quadratic, kappa=10 | CG-PR (exact) | 2 | 3 | 4.44e-16 | 0.6332 |
| 2-D quadratic, kappa=10 | BFGS (exact) | 2 | 3 | 1.78e-15 | 0.6332 |
| 2-D quadratic, kappa=10 | Newton (pure) | 1 | 2 | 1.11e-15 | nan |
| Rosenbrock, x0=(-1.2,1) | SD (golden) | 12060 | 555355 | 1.88e-05 | 9.22e-05 |
| Rosenbrock, x0=(-1.2,1) | CG-PR (golden) | 34 | 1685 | 1.54e-11 | 0.3441 |
| Rosenbrock, x0=(-1.2,1) | BFGS (golden) | 13 | 592 | 2.52e-08 | 0.9993 |
| Rosenbrock, x0=(-1.2,1) | Newton (pure) | 5 | 6 | 9.62e-06 | 0.9201 |
