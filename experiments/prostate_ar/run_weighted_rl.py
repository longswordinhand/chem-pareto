#!/usr/bin/env python3
"""
CHEM-PARETO Baseline: Weighted Scalarization RL
Ablation Study: No Pareto Hypervolume Increment.
The agent uses the hierarchical environment but optimizes a 
fixed scalarized linear combination of the 5 objectives.
"""

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import json

from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict
from scripts.bnn_predictor import BNNProxy
from scripts.rl_env import LatentParetoEnv
from scripts.rl_policy_base import HierarchicalPolicyNetwork

class WeightedPPO:
    def __init__(self, state_dim=16, action_dim=16, weights=None, lr=3e-4, epsilon_clip=0.2):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy = HierarchicalPolicyNetwork(state_dim, action_dim, use_grad_checkpointing=True).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.epsilon_clip = epsilon_clip
        
        if weights is None:
            # Default weights: [AR, AR_V7, logBB, HalfLife_h, hERG]
            self.weights = np.array([0.4, 0.2, 0.15, 0.15, 0.1])
        else:
            self.weights = np.array(weights)
            
    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_mean, value = self.policy(state)
            cov_mat = torch.diag(torch.ones(action_mean.shape[1])).to(self.device) * 0.1
            dist = torch.distributions.MultivariateNormal(action_mean, cov_mat)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.squeeze(0).cpu().numpy(), log_prob.squeeze(0).cpu().numpy(), value.item()

    def update(self, rollouts):
        states = torch.FloatTensor(np.array(rollouts['states'])).to(self.device)
        actions = torch.FloatTensor(np.array(rollouts['actions'])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(rollouts['log_probs'])).to(self.device)
        advantages = torch.FloatTensor(np.array(rollouts['advantages'])).to(self.device)
        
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

def main():
    print("=" * 70)
    print("  CHEM-PARETO Baseline: Weighted Scalarization RL")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. HIERARCHICAL Origins
    print("1. Building Initial Scaffold Pool...")
    df = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    scaffolds = df['murcko_scaffold'].unique()[:50]
    
    sample_g = mol_to_graph_dict(scaffolds[0])
    node_dim = sample_g['x'].shape[1] if sample_g is not None else 18
    
    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load('checkpoints/vae_ar_v2_best.pt', map_location=device))
    vae.eval()
    
    z_pool = []
    for scaf in scaffolds:
        g = mol_to_graph_dict(scaf)
        if g is not None:
            x, adj = g['x'].to(device), g['adj'].to(device)
            z_pool.append(vae.encode(x, adj).squeeze())
            
    print(f"   Loaded {len(z_pool)} valid scaffold latents.")
    
    # 2. Load BNN
    print("2. Loading BNN Proxy...")
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    bnn_path = 'checkpoints/bnn_proxy_best.pt'
    if os.path.exists(bnn_path):
        bnn.load_state_dict(torch.load(bnn_path, map_location=device)['model_state_dict'])
    bnn.eval()
    
    # 3. Init Env and Agent
    print("3. Initializing Environment and Weighted PPO Agent...")
    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=z_pool, max_steps=5, epsilon=0.5, beta_ucb=2.0)
    weights = [0.4, 0.2, 0.15, 0.15, 0.1]
    agent = WeightedPPO(state_dim=16, action_dim=16, weights=weights) 
    
    num_episodes = 100000 
    save_interval = 5000
    
    print(f"\n4. Starting Weighted RL Training Loop ({num_episodes} episodes)...")
    
    for episode in range(1, num_episodes + 1):
        state = env.reset()
        
        rollouts = {
            'states': [],
            'actions': [],
            'log_probs': [],
            'advantages': []
        }
        
        episode_rewards = []
        
        for step in range(env.max_steps):
            action, log_prob, value = agent.select_action(state)
            next_state, _, done, info = env.step(action)
            
            ucb_reward_vector = info['ucb_reward']
            
            # Scalarize the reward
            scalar_reward = np.dot(agent.weights, ucb_reward_vector)
            
            rollouts['states'].append(state)
            rollouts['actions'].append(action)
            rollouts['log_probs'].append(log_prob)
            rollouts['advantages'].append(scalar_reward) # Use scalar as advantage
            
            episode_rewards.append(scalar_reward)
            state = next_state
            
            if done:
                break
                
        agent.update(rollouts)
        
        if episode % 100 == 0 or episode == 1:
            r_sum = sum(episode_rewards)
            print(f"  Episode {episode:6d} | Total Scalar Reward: {r_sum:.4f}")
            
        if episode % save_interval == 0:
            torch.save(agent.policy.state_dict(), f'checkpoints/weighted_rl_ep{episode}.pt')
            
    os.makedirs('results', exist_ok=True)
    torch.save(agent.policy.state_dict(), 'checkpoints/weighted_rl_final.pt')
    with open('results/weighted_rl_final.json', 'w') as f:
        json.dump({"status": "Success"}, f)
        
    print("\n✅ Weighted RL Baseline Training Complete!")

if __name__ == '__main__':
    main()
