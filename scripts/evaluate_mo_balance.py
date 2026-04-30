#!/usr/bin/env python3
import pandas as pd
import torch
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict
from scripts.bnn_predictor import BNNProxy

def evaluate_mo(smiles_list):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vae_path = 'checkpoints/vae_ar_v2_best.pt'
    bnn_path = 'checkpoints/bnn_proxy_best.pt'
    
    # Load VAE
    df_meta = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    sample_g = mol_to_graph_dict(df_meta['canonical_smiles'].iloc[0])
    vae = MolecularVAE(node_dim=sample_g['x'].shape[1], hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    
    # Load BNN
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    checkpoint = torch.load(bnn_path, map_location=device)
    bnn.load_state_dict(checkpoint['model_state_dict'])
    Y_mean, Y_std = checkpoint['Y_mean'].to(device), checkpoint['Y_std'].to(device)
    bnn.eval()
    
    results = []
    for s in smiles_list:
        g = mol_to_graph_dict(s)
        if g:
            with torch.no_grad():
                z = vae.encode(g['x'].to(device), g['adj'].to(device))
                norm_preds, _ = bnn.predict_with_uncertainty(z, num_samples=1)
                preds = (norm_preds * Y_std + Y_mean).cpu().numpy()[0]
                results.append(preds)
    return np.array(results)

def main():
    print("Evaluating Multi-Objective Balance for Top Molecules...")
    
    moppo_smiles = pd.read_csv('results/docking_results_final.csv')['smiles'].head(10).tolist()
    flat_smiles = pd.read_csv('results/docking_flat_rl.csv')['smiles'].head(10).tolist()
    weighted_smiles = pd.read_csv('results/docking_weighted_rl.csv')['smiles'].head(10).tolist()
    
    moppo_vals = evaluate_mo(moppo_smiles)
    flat_vals = evaluate_mo(flat_smiles)
    weighted_vals = evaluate_mo(weighted_smiles)
    
    objs = ['AR', 'AR_V7', 'logBB', 'HalfLife', 'hERG']
    
    print("\nMean Objectives (Higher is better for all):")
    print(f"{'Model':<15} | {'AR':<6} | {'AR_V7':<6} | {'logBB':<6} | {'HalfLife':<8} | {'hERG':<6}")
    print("-" * 70)
    
    for name, vals in [('MO-PPO (Ours)', moppo_vals), ('Flat RL', flat_vals), ('Weighted RL', weighted_vals)]:
        if len(vals) == 0:
            print(f"{name:<15} | N/A")
            continue
        vals = np.atleast_2d(vals)
        m = vals.mean(axis=0)
        print(f"{name:<15} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.2f} | {m[4]:.2f}")

if __name__ == '__main__':
    main()
