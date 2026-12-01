### E4: finite termination (Theorems 10.1, 11.1-11.3). Theory assumes exact arithmetic; CG's extra iterations come from floating-point loss of conjugacy (all four beta formulas, incl. the Q-based one of Sec. 10.3, behave the same).

| n | κ | method | iterations to 1e-10 | ≤ n? | ‖g_n‖/‖g_0‖ | ‖H_n − Q⁻¹‖/‖Q⁻¹‖ | max conjugacy error |
|---|---|---|---|---|---|---|---|
| 5 | 100 | SD (exact) | 753 | no | 0.04855 | - | - |
| 5 | 100 | CG-PR (exact) | 5 | yes | 5.58e-12 | - | 1.43e-10 |
| 5 | 100 | Rank-one (exact) | 5 | yes | 2.30e-17 | 1.18e-15 | 5.03e-15 |
| 5 | 100 | DFP (exact) | 5 | yes | 9.36e-18 | 1.29e-15 | 5.28e-15 |
| 5 | 100 | BFGS (exact) | 5 | yes | 1.68e-17 | 9.44e-16 | 4.35e-15 |
| 10 | 100 | SD (exact) | 723 | no | 0.02243 | - | - |
| 10 | 100 | CG-PR (exact) | 11 | no | 2.58e-08 | - | 2.10e-05 |
| 10 | 100 | Rank-one (exact) | 10 | yes | 1.25e-17 | 2.33e-14 | 3.02e-14 |
| 10 | 100 | DFP (exact) | 10 | yes | 9.03e-18 | 1.16e-14 | 1.04e-14 |
| 10 | 100 | BFGS (exact) | 10 | yes | 2.36e-17 | 5.70e-14 | 2.38e-14 |
| 20 | 100 | SD (exact) | 699 | no | 0.02219 | - | - |
| 20 | 100 | CG-PR (exact) | 25 | no | 9.16e-06 | - | 0.8581 |
| 20 | 100 | Rank-one (exact) | 20 | yes | 1.04e-16 | 4.26e-10 | 7.02e-11 |
| 20 | 100 | DFP (exact) | 20 | yes | 1.07e-16 | 1.53e-10 | 1.17e-10 |
| 20 | 100 | BFGS (exact) | 20 | yes | 6.96e-17 | 1.36e-10 | 7.35e-11 |
| 50 | 100 | SD (exact) | 874 | no | 0.00564 | - | - |
| 50 | 100 | CG-PR (exact) | 64 | no | 3.52e-08 | - | 0.6702 |
| 50 | 100 | Rank-one (exact) | 46 | yes | 6.01e-11 | - | 2.88e-08 |
| 50 | 100 | DFP (exact) | 46 | yes | 6.01e-11 | - | 3.09e-08 |
| 50 | 100 | BFGS (exact) | 46 | yes | 6.01e-11 | - | 2.34e-08 |
| 20 | 1.00e+06 | SD (exact) | 20000 | no | 0.01646 | - | - |
| 20 | 1.00e+06 | CG-PR (exact) | 84 | no | 1.22e-05 | - | 0.9981 |
| 20 | 1.00e+06 | Rank-one (exact) | 20 | yes | 3.60e-17 | 1.07e-08 | 1.04e-08 |
| 20 | 1.00e+06 | DFP (exact) | 20 | yes | 2.33e-17 | 2.23e-09 | 2.47e-08 |
| 20 | 1.00e+06 | BFGS (exact) | 20 | yes | 3.29e-17 | 1.20e-08 | 3.26e-08 |
