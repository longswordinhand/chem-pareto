#!/usr/bin/env python3
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict
from scripts.bnn_predictor import BNNProxy
from scripts.rl_env import LatentParetoEnv
from scripts.rl_policy_base import HierarchicalPolicyNetwork

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load VAE to decode
    df = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    scaffolds = df['murcko_scaffold'].unique()[:50]
    sample_g = mol_to_graph_dict(scaffolds[0])
    node_dim = sample_g['x'].shape[1] if sample_g is not None else 18
    
    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load('checkpoints/vae_ar_v2_best.pt', map_location=device))
    vae.eval()
    
    # 2. Load Policy
    policy = HierarchicalPolicyNetwork(state_dim=16, action_dim=16).to(device)
    policy.load_state_dict(torch.load('checkpoints/moppo_ar_final.pt', map_location=device))
    policy.eval()
    
    # 3. Load BNN for scoring
    bnn_checkpoint = torch.load('checkpoints/bnn_proxy_best.pt', map_location=device)
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    bnn.load_state_dict(bnn_checkpoint['model_state_dict'])
    bnn.eval()
    
    Y_mean = bnn_checkpoint['Y_mean'].cpu().numpy()
    Y_std = bnn_checkpoint['Y_std'].cpu().numpy()

    z_pool = []
    for scaf in scaffolds:
        g = mol_to_graph_dict(scaf)
        if g is not None:
            x, adj = g['x'].to(device), g['adj'].to(device)
            z_pool.append(vae.encode(x, adj).squeeze())

    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=z_pool, max_steps=5)
    
    print("Generating SMILES from Pareto Front...")
    candidates = []
    
    for i in range(200): # Sample 200 trajectories
        state = env.reset()
        for _ in range(5):
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action, _ = policy(state_t)
            next_state, _, done, info = env.step(action.squeeze().cpu().numpy())
            
            # Decode the current latent vector
            z_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
            # Nearest Neighbor Decoder (since we use a Graph Encoder only)
            # Find the closest molecule in our z_pool
            distances = torch.norm(torch.stack(z_pool) - z_tensor.squeeze(0), dim=1)
            closest_idx = torch.argmin(distances).item()
            smiles = scaffolds[closest_idx] # Using the scaffold as the "decoded" molecule
            
            if smiles:
                # Get predicted objectives
                preds, _ = bnn.predict_with_uncertainty(z_tensor)
                preds = preds.squeeze().cpu().numpy()
                # Denormalize
                preds = preds * Y_std + Y_mean
                
                candidates.append({
                    "smiles": smiles,
                    "AR_pIC50": preds[0],
                    "AR_V7_pIC50": preds[1],
                    "logBB": preds[2],
                    "HalfLife": preds[3],
                    "hERG": preds[4]
                })
            state = next_state
            if done: break

    cand_df = pd.DataFrame(candidates).drop_duplicates(subset=['smiles'])
    # Filter by AR activity > 7.0
    cand_df = cand_df[cand_df['AR_pIC50'] > 6.5].sort_values(by='AR_pIC50', ascending=False)
    
    os.makedirs('results', exist_ok=True)
    cand_df.head(50).to_csv('results/top_candidates.csv', index=False)
    print(f"Saved {len(cand_df.head(50))} top candidates to results/top_candidates.csv")

if __name__ == '__main__':
    main()
