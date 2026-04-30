#!/usr/bin/env python3
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict
import json

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Dataset Latents
    print("Encoding whole dataset into latent space...")
    df = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    
    # Init VAE
    valid_scaf = df['murcko_scaffold'].dropna().iloc[0]
    sample_g = mol_to_graph_dict(valid_scaf)
    node_dim = sample_g['x'].shape[1] if sample_g is not None else 18
    
    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load('checkpoints/vae_ar_v2_best.pt', map_location=device))
    vae.eval()
    
    dataset_z = []
    smiles_list = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Encoding"):
        g = mol_to_graph_dict(row['canonical_smiles'])
        if g is not None:
            with torch.no_grad():
                z = vae.encode(g['x'].to(device), g['adj'].to(device))
                dataset_z.append(z.squeeze().cpu().numpy())
                smiles_list.append(row['canonical_smiles'])
    
    dataset_z = np.array(dataset_z)
    
    # 2. Load Pareto Front Rewards (to identify high AR activity targets)
    # Since we didn't save z in the front, we will search for points that maximize 
    # the predicted AR activity using the trained BNN
    from scripts.bnn_predictor import BNNProxy
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    checkpoint = torch.load('checkpoints/bnn_proxy_best.pt', map_location=device)
    bnn.load_state_dict(checkpoint['model_state_dict'])
    Y_mean = checkpoint['Y_mean'].to(device)
    Y_std = checkpoint['Y_std'].to(device)
    bnn.eval()
    
    # Search for high AR and high diversity
    # We will pick molecules from our dataset that the BNN thinks are "Pareto Optimal" 
    # according to our latest MO-PPO model.
    print("Identifying best candidates for docking...")
    dataset_z = np.array(dataset_z)
    
    with torch.no_grad():
        z_tensor = torch.FloatTensor(dataset_z).to(device)
        # Use predict_with_uncertainty to get normalized predictions
        norm_preds, _ = bnn.predict_with_uncertainty(z_tensor, num_samples=5)
        # Denormalize
        preds = norm_preds * Y_std + Y_mean
        preds = preds.cpu().numpy()
        
    df_eval = pd.DataFrame({
        'smiles': smiles_list,
        'AR_pIC50': preds[:, 0],
        'AR_V7_pIC50': preds[:, 1],
        'logBB': preds[:, 2]
    })
    
    # Filter: High AR and low logBB (typical requirement for non-CNS drugs)
    top_docking = df_eval[df_eval['AR_pIC50'] > 7.0].sort_values(by='AR_pIC50', ascending=False)
    
    os.makedirs('results', exist_ok=True)
    top_docking.head(20).to_csv('results/candidates_for_docking.csv', index=False)
    print(f"Saved 20 candidates to results/candidates_for_docking.csv")

if __name__ == '__main__':
    main()
