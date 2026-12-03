#!/usr/bin/env python3
"""Shared multi-objective conventions for Chem-Pareto MO-PPO.

Objectives (BNN / RL vector order):
  0 AR pIC50          maximize
  1 AR-V7 pIC50       maximize
  2 logBB             maximize
  3 Half-life (h)     maximize
  4 hERG pIC50        minimize (cardiotoxicity liability proxy)
"""

from __future__ import annotations

import numpy as np

OBJECTIVE_NAMES = (
    "AR_pIC50",
    "AR_V7_pIC50",
    "logBB",
    "HalfLife_h",
    "hERG_pIC50",
)
NUM_OBJECTIVES = len(OBJECTIVE_NAMES)
HERG_INDEX = 4


def to_maximization(objectives: np.ndarray) -> np.ndarray:
    """Map raw surrogate objectives to a common maximization frame."""
    out = np.asarray(objectives, dtype=float).copy()
    out[HERG_INDEX] = -out[HERG_INDEX]
    return out


def to_minimization_hv(objectives_max: np.ndarray) -> np.ndarray:
    """Convert maximization objectives to minimization form for pymoo HV."""
    return -np.asarray(objectives_max, dtype=float)


def non_dominated_mask(points_min: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated rows (minimization)."""
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    points_min = np.asarray(points_min, dtype=float)
    if points_min.ndim == 1:
        points_min = points_min.reshape(1, -1)
    if len(points_min) == 0:
        return np.array([], dtype=bool)
    idx = NonDominatedSorting().do(points_min, only_non_dominated_front=True)
    mask = np.zeros(len(points_min), dtype=bool)
    mask[idx] = True
    return mask


def non_dominated_front(points_min: np.ndarray) -> np.ndarray:
    """Keep only non-dominated points (minimization)."""
    points_min = np.asarray(points_min, dtype=float)
    if points_min.ndim == 1:
        points_min = points_min.reshape(1, -1)
    if len(points_min) == 0:
        return points_min.reshape(0, points_min.shape[1] if points_min.ndim == 2 else NUM_OBJECTIVES)
    return points_min[non_dominated_mask(points_min)]


def crowding_distance(points_min: np.ndarray) -> np.ndarray:
    """NSGA-II crowding distance on minimization objectives."""
    points_min = np.asarray(points_min, dtype=float)
    n = len(points_min)
    if n == 0:
        return np.array([])
    if n <= 2:
        return np.full(n, np.inf)

    distance = np.zeros(n)
    for m in range(points_min.shape[1]):
        order = np.argsort(points_min[:, m])
        distance[order[0]] = np.inf
        distance[order[-1]] = np.inf
        f_min, f_max = points_min[order[0], m], points_min[order[-1], m]
        span = f_max - f_min
        if span < 1e-14:
            continue
        for i in range(1, n - 1):
            distance[order[i]] += (
                points_min[order[i + 1], m] - points_min[order[i - 1], m]
            ) / span
    return distance


def prune_archive(points_min: np.ndarray, max_size: int = 1000) -> np.ndarray:
    """Exact non-dominated sorting with crowding-based truncation."""
    front = non_dominated_front(points_min)
    if len(front) <= max_size:
        return front

    cd = crowding_distance(front)
    keep = np.argsort(-cd)[:max_size]
    return front[keep]


def raw_ucb_to_minimization(ucb_raw: np.ndarray) -> np.ndarray:
    """Convert raw 5D UCB vector from the env to minimization HV coordinates."""
    return to_minimization_hv(to_maximization(ucb_raw))


def compute_hv_ref_minimization(
    sample_points_min: np.ndarray | None = None,
    margin: float = 0.25,
    method: str = "winsorized_max",
) -> np.ndarray:
    """Reference point for pymoo HV (minimization); must be worse than archive points."""
    if sample_points_min is not None and len(sample_points_min) > 0:
        sample_points_min = np.asarray(sample_points_min, dtype=float)
        if method == "percentile":
            return np.percentile(sample_points_min, 95.0, axis=0) + margin
        if method == "max":
            return np.max(sample_points_min, axis=0) + margin
        # Default: cap extreme objectives (e.g. logBB proxies) then take nadir + margin.
        caps = np.percentile(sample_points_min, 99.0, axis=0)
        clipped = np.minimum(sample_points_min, caps)
        return np.max(clipped, axis=0) + margin
    return np.full(NUM_OBJECTIVES, 3.25)


def resolve_vae_checkpoint(root: str = ".") -> str | None:
    """Return first existing VAE checkpoint path (v2 name preferred for compatibility)."""
    from pathlib import Path

    root = Path(root)
    for name in ("vae_ar_v2_best.pt", "vae_ar_v3_best.pt", "vae_ar_v2_final.pt"):
        path = root / "checkpoints" / name
        if path.exists():
            return str(path)
    return None
