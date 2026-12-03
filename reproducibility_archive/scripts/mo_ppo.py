#!/usr/bin/env python3
"""
CHEM-PARETO Phase 2: Multi-Objective Proximal Policy Optimization (MO-PPO)
Uses Hypervolume Increment as the Advantage function for policy gradients.
Maintains an exact non-dominated archive (with crowding truncation).
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pymoo.indicators.hv import HV

from scripts.rl_policy_base import HierarchicalPolicyNetwork
from scripts.mo_objectives import (
    NUM_OBJECTIVES,
    compute_hv_ref_minimization,
    prune_archive,
    raw_ucb_to_minimization,
)


class MOPPO:
    def __init__(
        self,
        state_dim=16,
        action_dim=16,
        lr=3e-4,
        gamma=0.99,
        epsilon_clip=0.2,
        ref_point=None,
        archive_max_size=1000,
        hv_ref_samples=None,
        seed_archive_from_data: bool = False,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy = HierarchicalPolicyNetwork(
            state_dim, action_dim, use_grad_checkpointing=True
        ).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        self.gamma = gamma
        self.epsilon_clip = epsilon_clip
        self.archive_max_size = archive_max_size

        if ref_point is not None:
            ref_min = np.asarray(ref_point, dtype=float)
        elif hv_ref_samples is not None and len(hv_ref_samples) > 0:
            ref_min = compute_hv_ref_minimization(hv_ref_samples)
        else:
            ref_min = compute_hv_ref_minimization(None)

        self.ref_point_min = ref_min
        self.hv_indicator = HV(ref_point=ref_min)
        self.pareto_front_f_min = []

        # Default: empty archive so RL discoveries can increment HV. Seeding from the
        # full training NDS front saturates hypervolume and zeroes out policy advantages.
        if seed_archive_from_data and hv_ref_samples is not None and len(hv_ref_samples) > 0:
            initial_front = self._prepare_front(hv_ref_samples)
            self.pareto_front_f_min = [row.copy() for row in initial_front]

    @property
    def pareto_front_size(self) -> int:
        return len(self._current_front())

    def _current_front(self) -> np.ndarray:
        if not self.pareto_front_f_min:
            return np.empty((0, NUM_OBJECTIVES))
        stacked = np.stack(self.pareto_front_f_min, axis=0)
        return self._prepare_front(stacked)

    def _to_min(self, ucb_raw: np.ndarray) -> np.ndarray:
        return raw_ucb_to_minimization(ucb_raw)

    def _hv_eligible_mask(self, points_min: np.ndarray) -> np.ndarray:
        """Rows that can contribute positive hypervolume under the reference point."""
        points_min = np.asarray(points_min, dtype=float)
        if points_min.ndim == 1:
            points_min = points_min.reshape(1, -1)
        return np.all(np.isfinite(points_min), axis=1) & np.all(
            points_min < self.ref_point_min, axis=1
        )

    def _prepare_front(self, points_min: np.ndarray, max_size: int | None = None) -> np.ndarray:
        """Filter HV-ineligible rows, de-duplicate, then keep the NDS archive."""
        points_min = np.asarray(points_min, dtype=float)
        if points_min.ndim == 1:
            points_min = points_min.reshape(1, -1)
        if len(points_min) == 0:
            return np.empty((0, NUM_OBJECTIVES))

        points_min = points_min[self._hv_eligible_mask(points_min)]
        if len(points_min) == 0:
            return np.empty((0, NUM_OBJECTIVES))

        points_min = np.unique(points_min, axis=0)
        return prune_archive(points_min, max_size=max_size or self.archive_max_size)

    def calculate_hv_increment(self, ucb_raw):
        """
        ucb_raw: shape (5,), raw UCB from BNN (normalized training space).
        Returns pure non-negative hypervolume increment after NDS on the archive.
        """
        f_new_min = self._to_min(ucb_raw)
        if not self._hv_eligible_mask(f_new_min)[0]:
            return 0.0

        current_front = self._current_front()

        if len(current_front) == 0:
            current_hv = 0.0
        else:
            current_hv = self.hv_indicator(current_front)

        candidate_front = self._prepare_front(
            np.vstack([current_front, f_new_min.reshape(1, -1)]),
            max_size=self.archive_max_size,
        )
        new_hv = self.hv_indicator(candidate_front)
        return max(0.0, float(new_hv - current_hv))

    def update_pareto_front(self, ucb_raw):
        """Append a point and re-prune to an exact non-dominated archive."""
        f_new_min = self._to_min(ucb_raw)
        if self.pareto_front_f_min:
            stacked = np.vstack([np.stack(self.pareto_front_f_min), f_new_min.reshape(1, -1)])
        else:
            stacked = f_new_min.reshape(1, -1)
        pruned = self._prepare_front(stacked)
        self.pareto_front_f_min = [row.copy() for row in pruned]

    def select_action(self, state):
        """Select action during rollout."""
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_mean, value = self.policy(state)
            cov_mat = torch.diag(torch.ones(action_mean.shape[1])).to(self.device) * 0.1
            dist = torch.distributions.MultivariateNormal(action_mean, cov_mat)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return (
            action.squeeze(0).cpu().numpy(),
            float(log_prob.squeeze().cpu().item()),
            value.item(),
        )

    def update(self, rollouts):
        """PPO update step."""
        states = torch.FloatTensor(np.array(rollouts["states"])).to(self.device)
        actions = torch.FloatTensor(np.array(rollouts["actions"])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(rollouts["log_probs"])).to(self.device)
        advantages = torch.FloatTensor(np.array(rollouts["advantages"])).to(self.device)

        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(4):
            action_mean, values = self.policy(states)
            cov_mat = torch.diag(torch.ones(action_mean.shape[1])).to(self.device) * 0.1
            dist = torch.distributions.MultivariateNormal(action_mean, cov_mat)

            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratios = torch.exp(new_log_probs - old_log_probs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.epsilon_clip, 1 + self.epsilon_clip) * advantages

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(values, advantages)

            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()


if __name__ == "__main__":
    print("Testing MO-PPO with NDS archive...")
    agent = MOPPO(hv_ref_samples=np.full((4, 5), 2.0))

    f1 = np.array([0.5, 0.5, 0.5, 0.5, 1.5])
    delta1 = agent.calculate_hv_increment(f1)
    agent.update_pareto_front(f1)
    print(f"Delta HV 1: {delta1:.4f}, front size: {agent.pareto_front_size}")

    f_dominated = np.array([0.4, 0.4, 0.4, 0.4, 2.0])
    delta_dom = agent.calculate_hv_increment(f_dominated)
    agent.update_pareto_front(f_dominated)
    print(f"Delta HV dominated: {delta_dom:.4f}, front size: {agent.pareto_front_size}")

    f2 = np.array([0.6, 0.5, 0.5, 0.5, 1.4])
    delta2 = agent.calculate_hv_increment(f2)
    agent.update_pareto_front(f2)
    print(f"Delta HV 2: {delta2:.4f}, front size: {agent.pareto_front_size}")
    print("✅ MO-PPO archive test complete.")
