from __future__ import annotations

import numpy as np

from config import K_BUDGET
from problem import build_problem


def test_every_over_budget_solution_scores_below_every_feasible_solution():
    problem = build_problem()
    feasible = np.zeros(len(problem.mask), dtype=np.int8)
    feasible[:K_BUDGET] = 1
    infeasible = feasible.copy()
    infeasible[K_BUDGET] = 1

    assert problem.over_budget(feasible) == 0
    assert problem.over_budget(infeasible) == 1
    assert problem.fitness(infeasible) < 0.0
    assert problem.fitness(feasible) >= 0.0


def test_coverage_is_bounded():
    problem = build_problem()
    x = np.ones(len(problem.mask), dtype=np.int8)
    assert 0.0 <= problem.coverage_of(x) <= 1.0
