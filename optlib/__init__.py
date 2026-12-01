"""optlib: from-scratch unconstrained optimizers for the Math 467 project.

Everything follows Chong, Lu & Zak, *An Introduction to Optimization* (5th ed.):
    line_search.py  -> Ch. 7  (bracketing, golden section, secant) + Armijo backtracking
    methods.py      -> Ch. 8  (steepest descent), Ch. 9 (Newton),
                       Ch. 10 (conjugate gradient), Ch. 11 (rank-one, DFP, BFGS)
    problems.py     -> test functions with analytic gradients and Hessians
"""

from .problems import (Problem, make_quadratic, make_quadratic_2d, rosenbrock,
                       logistic_regression, make_classification_data)
from .methods import (Result, steepest_descent, newton, conjugate_gradient,
                      quasi_newton)

__all__ = [
    "Problem", "make_quadratic", "make_quadratic_2d", "rosenbrock",
    "logistic_regression", "make_classification_data",
    "Result", "steepest_descent", "newton", "conjugate_gradient", "quasi_newton",
]
