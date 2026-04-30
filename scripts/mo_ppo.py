#!/usr/bin/env python3
"""
CHEM-PARETO Phase 2: Multi-Objective Proximal Policy Optimization (MO-PPO)
Uses Hypervolume Increment as the Advantage function for policy gradients.
Incorporates the HierarchicalPolicyNetwork with memory optimization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pymoo.indicators.hv import HV

from scripts.rl_policy_base import HierarchicalPolicyNetwork

class MOPPO:
    def __init__(self, state_dim=16, action_dim=16, lr=3e-4, gamma=0.99, epsilon_clip=0.2, ref_point=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.policy = HierarchicalPolicyNetwork(state_dim, action_dim, use_grad_checkpointing=True).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.gamma = gamma
        self.epsilon_clip = epsilon_clip
        
        # Hypervolume indicator (pymoo expects minimization, so we will negate our rewards)
        if ref_point is None:
            # Assuming all 5 objectives are normalized or scaled such that 0 is worst, 1 is best
            # For pymoo minimization, we flip it. So ref_point = [0, 0, 0, 0, 0] for max -> [0, 0, 0, 0, 0] for min
            self.ref_point = np.zeros(5)
        else:
            self.ref_point = ref_point
            
        self.hv_indicator = HV(ref_point=self.ref_point * -1) # pymoo minimizes
        self.pareto_front_f_min = [] # Store minimized vectors
        
    def calculate_hv_increment(self, f_new):
        """
        f_new: shape (5,), objectives to MAXIMIZE
        Returns Delta HV
        """
        f_new_min = -1.0 * np.array(f_new)
        
        if len(self.pareto_front_f_min) == 0:
            current_hv = 0.0
            new_front = [f_new_min]
        else:
            current_hv = self.hv_indicator(np.array(self.pareto_front_f_min))
            new_front = self.pareto_front_f_min + [f_new_min]
            
        new_hv = self.hv_indicator(np.array(new_front))
        delta_hv = max(0.0, new_hv - current_hv)
        return delta_hv
        
    def update_pareto_front(self, f_new):
        """Update internal front (naive non-dominated sorting simplified for speed here)"""
        f_new_min = -1.0 * np.array(f_new)
        self.pareto_front_f_min.append(f_new_min)
        # In a full implementation, we run Non-Dominated Sorting here to prune the front.
        # For memory safety, keep max 1000 points
        if len(self.pareto_front_f_min) > 1000:
            # Simple random prune or actual NDS
            self.pareto_front_f_min.pop(0)

    def select_action(self, state):
        """Select action during rollout."""
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_mean, value = self.policy(state)
            # Add Gaussian noise for exploration
            cov_mat = torch.diag(torch.ones(action_mean.shape[1])).to(self.device) * 0.1
            dist = torch.distributions.MultivariateNormal(action_mean, cov_mat)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
        return action.squeeze(0).cpu().numpy(), log_prob.squeeze(0).cpu().numpy(), value.item()

    def update(self, rollouts):
        """
        PPO Update Step
        rollouts: dict containing 'states', 'actions', 'log_probs', 'advantages'
        """
        states = torch.FloatTensor(np.array(rollouts['states'])).to(self.device)
        actions = torch.FloatTensor(np.array(rollouts['actions'])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(rollouts['log_probs'])).to(self.device)
        advantages = torch.FloatTensor(np.array(rollouts['advantages'])).to(self.device)
        
        # Normalize advantages
        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
        # PPO epoch
        for _ in range(4): # 4 epochs per batch
            action_mean, values = self.policy(states)
            cov_mat = torch.diag(torch.ones(action_mean.shape[1])).to(self.device) * 0.1
            dist = torch.distributions.MultivariateNormal(action_mean, cov_mat)
            
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            
            ratios = torch.exp(new_log_probs - old_log_probs)
            
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.epsilon_clip, 1 + self.epsilon_clip) * advantages
            
            actor_loss = -torch.min(surr1, surr2).mean()
            
            # Critic loss (we use Advantages as the target values for simplicity since A = Delta HV)
            # In standard PPO, Critic predicts Value. Here we just train it to predict the Delta HV.
            critic_loss = nn.MSELoss()(values, advantages)
            
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()

if __name__ == '__main__':
    print("Testing MO-PPO initialization...")
    agent = MOPPO()
    
    # Test HV increment
    f1 = [0.5, 0.5, 0.5, 0.5, 0.5]
    delta1 = agent.calculate_hv_increment(f1)
    agent.update_pareto_front(f1)
    print(f"Delta HV 1: {delta1}")
    
    f2 = [0.6, 0.6, 0.5, 0.5, 0.5]
    delta2 = agent.calculate_hv_increment(f2)
    print(f"Delta HV 2: {delta2}")
    
    print("✅ MO-PPO is ready.")
