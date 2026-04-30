#!/usr/bin/env python3
"""
CHEM-PARETO Phase 2: Main RL Training Loop
Integrates LatentParetoEnv, MOPPO Agent, and BNN Proxy.
Runs dry-run to verify MO-PPO connectivity and Hypervolume Advantage.
"""

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import json

from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict
from scripts.bnn_predictor import BNNProxy
from scripts.rl_env import LatentParetoEnv
from scripts.mo_ppo import MOPPO

def main():
    print("=" * 70)
    print("  CHEM-PARETO: Phase 2 MO-PPO Dry Run")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Data to build initial scaffold pool
    print("1. Building Initial Scaffold Pool...")
    df = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    scaffolds = df['murcko_scaffold'].unique()[:50] # Take top 50 scaffolds
    
    # Get dynamic node_dim from the first valid scaffold
    valid_scaf = scaffolds[0]
    sample_g = mol_to_graph_dict(valid_scaf)
    node_dim = sample_g['x'].shape[1] if sample_g is not None else 18
    
    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae_path = 'checkpoints/vae_ar_v2_best.pt'
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    
    z_pool = []
    for scaf in scaffolds:
        g = mol_to_graph_dict(scaf)
        if g is not None:
            x, adj = g['x'].to(device), g['adj'].to(device)
            mu = vae.encode(x, adj).squeeze()
            z_pool.append(mu)
            
    print(f"   Loaded {len(z_pool)} valid scaffold latents.")
    
    # 2. Load BNN Proxy
    print("2. Loading BNN Proxy...")
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    bnn_path = 'checkpoints/bnn_proxy_best.pt'
    if os.path.exists(bnn_path):
        checkpoint = torch.load(bnn_path, map_location=device)
        bnn.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("   [!] BNN Checkpoint not found. Using untrained BNN for Dry Run.")
    bnn.eval()
    
    # 3. Init Env and Agent
    print("3. Initializing Environment and MO-PPO Agent...")
    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=z_pool, max_steps=5, epsilon=0.5, beta_ucb=2.0)
    # ref_point is a baseline for 5 objectives. Assuming normalized ~0 is baseline.
    agent = MOPPO(state_dim=16, action_dim=16, ref_point=np.array([-3.0]*5)) 
    
    num_episodes = 10000 
    save_interval = 5000
    
    print(f"\n4. Starting RL Training Loop ({num_episodes} episodes)...")
    episode_stats = []
    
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
            
            # Calculate Advantage (Delta HV)
            delta_hv = agent.calculate_hv_increment(ucb_reward_vector)
            agent.update_pareto_front(ucb_reward_vector)
            
            rollouts['states'].append(state)
            rollouts['actions'].append(action)
            rollouts['log_probs'].append(log_prob)
            rollouts['advantages'].append(delta_hv) # PPO uses this as Advantage!
            
            episode_rewards.append(delta_hv)
            state = next_state
            
            if done:
                break
                
        # PPO Update
        agent.update(rollouts)
        
        # Adaptive UCB (beta) decay: 0.5% every 100 episodes
        if episode % 100 == 0:
            new_beta = max(0.1, env.beta_ucb * 0.995)
            env.set_beta_ucb(new_beta)
        
        if episode % 100 == 0 or episode == 1:
            hv_sum = sum(episode_rewards)
            print(f"  Episode {episode:6d} | Total Delta HV: {hv_sum:.4f} | Front Size: {len(agent.pareto_front_f_min)} | Beta: {env.beta_ucb:.2f}")
            
        # Save Checkpoints and Intermediate Results
        if episode % save_interval == 0:
            torch.save(agent.policy.state_dict(), f'checkpoints/moppo_ar_ep{episode}.pt')
            with open(f'results/pareto_front_ep{episode}.json', 'w') as f:
                json.dump({"episode": episode, "front": [f.tolist() for f in agent.pareto_front_f_min]}, f)
            print(f"  [Checkpoint] Saved episode {episode} results.")
            
    # Save final results
    os.makedirs('results', exist_ok=True)
    torch.save(agent.policy.state_dict(), 'checkpoints/moppo_ar_final.pt')
    with open('results/pareto_front_final.json', 'w') as f:
        json.dump({"status": "Success", "front": [f.tolist() for f in agent.pareto_front_f_min]}, f)
        
    print("\n✅ Main RL Training Complete!")

if __name__ == '__main__':
    main()
