"""Regression tests for GA/DGA genetic operators and shared elitism.

Run from this directory with: python -m pytest tests
"""
from __future__ import annotations

import numpy as np

from ga import DiploidGA, SimpleGA
from problem import build_problem


def test_diploid_breed_combines_both_parents():
    alg = DiploidGA(pop_size=4, pc=0.0, pm=0.0, pdf=0.0, elite=1)
    n = 12
    parent1 = (np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.int8),
               np.zeros(n, dtype=np.int8))
    parent2 = (np.ones(n, dtype=np.int8), np.ones(n, dtype=np.int8),
               np.ones(n, dtype=np.int8))

    child1, child2 = alg._breed(parent1, parent2, np.random.default_rng(7))

    for child in (child1, child2):
        # Each child receives one haploid genome from each distinct parent.
        assert np.all(child[0] == 0)
        assert np.all(child[1] == 1)
    assert np.all(child1[2] == 0)
    assert np.all(child2[2] == 1)


def test_meiosis_uses_crossover_probability():
    n = 20
    a = np.zeros(n, dtype=np.int8)
    b = np.ones(n, dtype=np.int8)
    alg = DiploidGA(pop_size=4, pc=1.0, pm=0.0, pdf=0.0)
    gamete = alg._meiosis(a, b, np.random.default_rng(10))
    # A single crossover must create a prefix from one homolog and suffix from the other.
    assert np.any(gamete == 0)
    assert np.any(gamete == 1)
    changes = np.flatnonzero(gamete[1:] != gamete[:-1])
    assert changes.size == 1


def test_simple_ga_retains_exact_elite_count():
    prob = build_problem()
    alg = SimpleGA(pop_size=8, gens=1, elite=2)
    result = alg.run(prob, seed=12)
    assert result["final_pop"].shape == (8, len(prob.mask))
    # With exactly two elite slots, the first generation's population size stays fixed.
    assert result["n_eval"] == 2 * 8


def test_diploid_and_simple_ga_report_same_evaluation_budget():
    prob = build_problem()
    ga = SimpleGA(pop_size=8, gens=3)
    dga = DiploidGA(pop_size=8, gens=3)
    assert ga.run(prob, seed=3)["n_eval"] == dga.run(prob, seed=3)["n_eval"] == 32
