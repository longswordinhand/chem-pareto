#!/usr/bin/env python3
"""
CHEM-PARETO Phase 2: Bayesian Neural Network (BNN) Predictor
Trains a BNN that maps VAE latent vectors (z) to 5 target objectives.
Uses MC-Dropout and explicit variance head for Uncertainty estimation.
Objectives: AR_pIC50, AR_V7_pIC50, logBB, HalfLife_h, hERG_pIC50
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from tqdm import tqdm

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict

class BNNProxy(nn.Module):
    def __init__(self, latent_dim=16, num_objectives=5, hidden_dim=128):
        super().__init__()
        self.num_objectives = num_objectives
        
        # Shared representation with MC-Dropout
        self.shared = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2), # Dropout is active during inference for MC-Dropout
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2)
        )
        
        # Mean head
        self.mu_head = nn.Linear(hidden_dim, num_objectives)
        
        # Variance head (aleatoric uncertainty)
        self.logvar_head = nn.Linear(hidden_dim, num_objectives)
        
    def forward(self, z):
        h = self.shared(z)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        # Prevent numerical explosion
        logvar = torch.clamp(logvar, min=-10, max=10)
        return mu, logvar
        
    def predict_with_uncertainty(self, z, num_samples=10):
        """MC-Dropout inference to get epistemic + aleatoric uncertainty."""
        self.train() # Enable dropout
        mus = []
        logvars = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                mu, logvar = self.forward(z)
                mus.append(mu.unsqueeze(0))
                logvars.append(logvar.unsqueeze(0))
                
        mus = torch.cat(mus, dim=0) # [samples, batch, objectives]
        logvars = torch.cat(logvars, dim=0)
        
        # Mean prediction
        mean_mu = torch.mean(mus, dim=0)
        
        # Epistemic variance (variance of the means)
        var_epistemic = torch.var(mus, dim=0)
        
        # Aleatoric variance (mean of the predicted variances)
        var_aleatoric = torch.mean(torch.exp(logvars), dim=0)
        
        # Total uncertainty
        total_std = torch.sqrt(var_epistemic + var_aleatoric)
        
        return mean_mu, total_std

def loss_fn(mu, logvar, target):
    # Gaussian NLL Loss
    precision = torch.exp(-logvar)
    return torch.mean(0.5 * precision * (target - mu)**2 + 0.5 * logvar)

def train_bnn():
    print("=" * 70)
    print("  CHEM-PARETO: Train BNN Proxy Model")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data_path = 'data/ar_multiobj_evaluated.csv'
    vae_path = 'checkpoints/vae_ar_v2_best.pt'
    
    if not os.path.exists(data_path) or not os.path.exists(vae_path):
        print("Data or VAE model not found!")
        return 1
        
    df = pd.read_csv(data_path)
    objectives = ['AR_pIC50', 'AR_V7_pIC50', 'logBB', 'HalfLife_h', 'hERG_pIC50']
    
    # Extract z using VAE
    print("1. Extracting VAE Latent Vectors...")
    sample_g = mol_to_graph_dict(df['canonical_smiles'].iloc[0])
    node_dim = sample_g['x'].shape[1]
    
    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    
    z_list = []
    y_list = []
    
    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            smiles = row['canonical_smiles']
            graph = mol_to_graph_dict(smiles)
            if graph is not None:
                x = graph['x'].to(device)
                adj = graph['adj'].to(device)
                mu = vae.encode(x, adj)
                z_list.append(mu.cpu().squeeze())
                
                y = [row[obj] for obj in objectives]
                y_list.append(torch.tensor(y, dtype=torch.float32))
                
    Z = torch.stack(z_list)
    Y = torch.stack(y_list)
    
    # Normalize Y
    Y_mean = Y.mean(dim=0)
    Y_std = Y.std(dim=0)
    Y_norm = (Y - Y_mean) / Y_std
    
    dataset = torch.utils.data.TensorDataset(Z, Y_norm)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    
    print("\n2. Training BNN Proxy...")
    model = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    epochs = 100
    model.train()
    
    for epoch in range(1, epochs + 1):
        epoch_loss = 0
        for z_batch, y_batch in loader:
            z_batch, y_batch = z_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            mu, logvar = model(z_batch)
            loss = loss_fn(mu, logvar, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} - NLL Loss: {epoch_loss/len(loader):.4f}")
            
    os.makedirs('checkpoints', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'Y_mean': Y_mean,
        'Y_std': Y_std
    }, 'checkpoints/bnn_proxy_best.pt')
    
    print("✅ BNN Training Complete! Saved to checkpoints/bnn_proxy_best.pt")

if __name__ == '__main__':
    train_bnn()
