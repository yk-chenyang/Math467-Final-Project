### E7: final round on logistic regression

| method | iterations | f evals | grad evals | Hessian evals | time (ms) | ms / iteration | final f − f* | train acc | test acc | converged |
|---|---|---|---|---|---|---|---|---|---|---|
| SD (armijo) | 6355 | 12711 | 6356 | 0 | 1672 | 0.26 | 4.35e-10 | 0.9635 | 0.9385 | yes |
| CG-PR (secant) | 49 | 148 | 289 | 0 | 43 | 0.89 | 4.99e-11 | 0.9635 | 0.9385 | yes |
| BFGS (armijo) | 222 | 445 | 223 | 0 | 95 | 0.43 | 4.01e-11 | 0.9635 | 0.9385 | yes |
| Newton (golden) | 4 | 182 | 5 | 4 | 18 | 4.57 | 4.63e-14 | 0.9635 | 0.9385 | yes |
