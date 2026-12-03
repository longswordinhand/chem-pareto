#!/usr/bin/env python3
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.mo_objectives import (
    non_dominated_front,
    prune_archive,
    raw_ucb_to_minimization,
    to_maximization,
)


def test_herg_sign_flip():
    raw = np.array([1.0, 1.0, 0.5, 8.0, 6.0])
    maximized = to_maximization(raw)
    assert maximized[4] == -6.0


def test_dominated_point_removed():
    better = raw_ucb_to_minimization(np.array([1.0, 1.0, 0.5, 8.0, 4.0]))
    worse = raw_ucb_to_minimization(np.array([0.5, 0.5, 0.0, 6.0, 7.0]))
    front = non_dominated_front(np.vstack([better, worse]))
    assert len(front) == 1


def test_archive_truncation_keeps_nondominated():
    pts = np.array(
        [
            raw_ucb_to_minimization(np.array([1.0, 0.8, 0.2, 7.0, 5.0])),
            raw_ucb_to_minimization(np.array([0.9, 0.9, 0.1, 6.5, 4.5])),
            raw_ucb_to_minimization(np.array([0.5, 0.5, 0.0, 5.0, 8.0])),
        ]
    )
    pruned = prune_archive(pts, max_size=2)
    assert len(pruned) == 2
    assert len(non_dominated_front(pruned)) == 2


def test_duplicate_or_dominated_point_has_zero_hv_increment():
    from scripts.mo_ppo import MOPPO

    agent = MOPPO(ref_point=np.full(5, 3.25))
    first = np.array([1.0, 1.0, 0.5, 1.5, 3.0])
    assert agent.calculate_hv_increment(first) > 0.0
    agent.update_pareto_front(first)

    assert agent.calculate_hv_increment(first) == 0.0
    dominated = np.array([0.5, 0.5, 0.0, 1.0, 3.2])
    assert agent.calculate_hv_increment(dominated) == 0.0
    agent.update_pareto_front(dominated)
    assert agent.pareto_front_size == 1


def test_reference_worse_point_is_ignored():
    from scripts.mo_ppo import MOPPO

    agent = MOPPO(ref_point=np.full(5, 3.25))
    outside_ref = np.array([1.0, 1.0, 0.5, 1.5, 4.0])
    assert agent.calculate_hv_increment(outside_ref) == 0.0
    agent.update_pareto_front(outside_ref)
    assert agent.pareto_front_size == 0


def test_empty_archive_allows_hv_increment():
    from scripts.mo_ppo import MOPPO

    ref = np.full(5, 3.25)
    agent = MOPPO(ref_point=ref)
    # Normalized UCB-like vector; all minimization coords must stay below ref.
    ucb = np.array([1.0, 1.0, 0.5, 1.5, 3.0])
    delta = agent.calculate_hv_increment(ucb)
    assert delta > 0.0


if __name__ == "__main__":
    test_herg_sign_flip()
    test_dominated_point_removed()
    test_archive_truncation_keeps_nondominated()
    test_duplicate_or_dominated_point_has_zero_hv_increment()
    test_reference_worse_point_is_ignored()
    test_empty_archive_allows_hv_increment()
    print("All mo_objectives tests passed.")
