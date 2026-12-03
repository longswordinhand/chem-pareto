#!/usr/bin/env python3
"""
CHEM-PARETO Phase 2: Hierarchical Latent Space RL Environment
This environment models the Multi-Objective Molecular Optimization as an MDP.
State: Latent vector z (dim=16)
Action: Continuous vector delta_z (dim=16) restricted by epsilon-ball
Reward: UCB of the 5 objectives predicted by BNN
"""

import numpy as np
import torch
import gym
from gym import spaces

class LatentParetoEnv(gym.Env):
    """
    Custom Environment for Latent Space Molecular Optimization.
    """
    def __init__(self, bnn_proxy, initial_z_pool, max_steps=10, epsilon=1.0, beta_ucb=2.0):
        super(LatentParetoEnv, self).__init__()
        
        self.bnn_proxy = bnn_proxy
        self.initial_z_pool = initial_z_pool
        self.max_steps = max_steps
        self.epsilon = epsilon  # max step size in latent space (Theorem 2 constraint)
        self.beta_ucb = beta_ucb
        
        # State: z vector
        self.latent_dim = 16
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(self.latent_dim,), dtype=np.float32)
        
        # Action: delta_z vector
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.latent_dim,), dtype=np.float32)
        
        self.current_step = 0
        self.current_z = None
        self.device = next(self.bnn_proxy.parameters()).device
        
    def set_beta_ucb(self, beta):
        self.beta_ucb = beta
        
    def reset(self):
        self.current_step = 0
        # Randomly sample an initial z from the pool of valid scaffolds
        idx = np.random.randint(len(self.initial_z_pool))
        self.current_z = self.initial_z_pool[idx].clone().detach().cpu().numpy()
        return self.current_z
        
    def step(self, action):
        """
        Takes an action delta_z, updates z, and calculates rewards.
        """
        # 1. Apply action (enforce epsilon-ball constraint for local hierarchy)
        action = np.clip(action, -1.0, 1.0)
        delta_z = action * self.epsilon
        self.current_z = self.current_z + delta_z
        
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        # 2. Evaluate objectives using BNN with UCB
        z_tensor = torch.tensor(self.current_z, dtype=torch.float32).unsqueeze(0).to(self.device)
        mu, sigma = self.bnn_proxy.predict_with_uncertainty(z_tensor, num_samples=10)
        
        mu = mu.squeeze(0).cpu().numpy()
        sigma = sigma.squeeze(0).cpu().numpy()
        
        # Reward is a vector of 5 objectives
        # UCB = mu + beta * sigma for maximization (index 0, 1, 2, 3)
        # LCB = mu - beta * sigma for hERG cardiotoxicity minimization (index 4)
        ucb_reward = mu + self.beta_ucb * sigma
        ucb_reward[4] = mu[4] - self.beta_ucb * sigma[4]
        
        info = {
            'mu': mu,
            'sigma': sigma,
            'ucb_reward': ucb_reward, # Vector reward!
            'z': self.current_z.copy()
        }
        
        # In multi-objective RL, the reward returned can be the vector,
        # but traditional gym expects a scalar. We'll return 0 and use info for MO-PPO.
        return self.current_z, 0.0, done, info

if __name__ == '__main__':
    print("Testing LatentParetoEnv...")
    from bnn_predictor import BNNProxy
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    
    # Mock initial z pool
    mock_z_pool = torch.randn(100, 16)
    
    env = LatentParetoEnv(bnn, mock_z_pool)
    obs = env.reset()
    print(f"Initial obs shape: {obs.shape}")
    
    action = env.action_space.sample()
    next_obs, reward, done, info = env.step(action)
    print(f"Next obs shape: {next_obs.shape}")
    print(f"Info (mu): {info['mu']}")
    print(f"Info (sigma): {info['sigma']}")
    print(f"Info (ucb_reward): {info['ucb_reward']}")
    print("✅ LatentParetoEnv is ready.")
