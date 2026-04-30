#!/usr/bin/env python3
"""
CHEM-PARETO Baseline: Flat RL
Ablation Study: No Hierarchical Scaffold Prior.
The agent explores the latent space starting from purely random origins
rather than using valid scaffold clusters.
"""

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import numpy as np
import json

from scripts.bnn_predictor import BNNProxy
from scripts.rl_env import LatentParetoEnv
from scripts.mo_ppo import MOPPO

def main():
    print("=" * 70)
    print("  CHEM-PARETO Baseline: Flat RL (No Hierarchy)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. FLAT RL: No Scaffolds, purely random continuous origins
    print("1. Initializing Flat Space Origins (Random N(0,1))...")
    # Using 50 random origins to match the 50 scaffolds in the main experiment
    z_pool = [torch.randn(16).to(device) for _ in range(50)]
    
    # 2. Load BNN Proxy
    print("2. Loading BNN Proxy...")
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    bnn_path = 'checkpoints/bnn_proxy_best.pt'
    if os.path.exists(bnn_path):
        checkpoint = torch.load(bnn_path, map_location=device)
        bnn.load_state_dict(checkpoint['model_state_dict'])
    bnn.eval()
    
    # 3. Init Env and Agent (Using MO-PPO to isolate the "Hierarchy" ablation)
    print("3. Initializing Environment and MO-PPO Agent...")
    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=z_pool, max_steps=5, epsilon=0.5, beta_ucb=2.0)
    agent = MOPPO(state_dim=16, action_dim=16, ref_point=np.array([-3.0]*5)) 
    
    num_episodes = 100000 
    save_interval = 5000
    
    print(f"\n4. Starting Flat RL Training Loop ({num_episodes} episodes)...")
    episode_hv_history = []
    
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
            
            delta_hv = agent.calculate_hv_increment(ucb_reward_vector)
            agent.update_pareto_front(ucb_reward_vector)
            
            rollouts['states'].append(state)
            rollouts['actions'].append(action)
            rollouts['log_probs'].append(log_prob)
            rollouts['advantages'].append(delta_hv)
            
            episode_rewards.append(delta_hv)
            state = next_state
            
            if done:
                break
                
        agent.update(rollouts)
        
        hv_sum = sum(episode_rewards)
        episode_hv_history.append(hv_sum)
        if episode % 100 == 0 or episode == 1:
            hv_sum = sum(episode_rewards)
            print(f"  Episode {episode:6d} | Total Delta HV: {hv_sum:.4f} | Front Size: {len(agent.pareto_front_f_min)}")
            
        if episode % save_interval == 0:
            torch.save(agent.policy.state_dict(), f'checkpoints/flat_rl_ep{episode}.pt')
            with open(f'results/flat_rl_front_ep{episode}.json', 'w') as f:
                json.dump({"episode": episode, "front": [f.tolist() for f in agent.pareto_front_f_min]}, f)
                
    os.makedirs('results', exist_ok=True)
    torch.save(agent.policy.state_dict(), 'checkpoints/flat_rl_final.pt')
    with open('results/flat_rl_final.json', 'w') as f:
        json.dump({"status": "Success", "front": [f.tolist() for f in agent.pareto_front_f_min]}, f)
        
    print("\n✅ Flat RL Baseline Training Complete!")

if __name__ == '__main__':
    main()
