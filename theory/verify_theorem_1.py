#!/usr/bin/env python3
"""
CHEM-PARETO Phase 1: Verify Theorem 1 (Latent Space Geometry)
This script loads the trained VAE model, extracts embeddings for molecules,
performs t-SNE clustering visualization, and computes clustering metrics
(Silhouette Score and Inter/Intra cluster distance ratio).
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm

# Ensure the scripts directory is in the python path to import model definitions
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict

def calc_inter_intra_ratio(X, labels):
    """Calculate the ratio of Inter-cluster distance to Intra-cluster distance"""
    unique_labels = np.unique(labels)
    centroids = []
    intra_dists = []
    
    # Calculate intra-cluster distances and centroids
    for label in unique_labels:
        cluster_points = X[labels == label]
        centroid = np.mean(cluster_points, axis=0)
        centroids.append(centroid)
        if len(cluster_points) > 1:
            dists = euclidean_distances(cluster_points, [centroid])
            intra_dists.append(np.mean(dists))
        else:
            intra_dists.append(0)
            
    mean_intra = np.mean(intra_dists)
    
    # Calculate inter-cluster distances
    if len(centroids) > 1:
        inter_dists = euclidean_distances(centroids, centroids)
        # Get upper triangle excluding diagonal
        inter_dists_flat = inter_dists[np.triu_indices_from(inter_dists, k=1)]
        mean_inter = np.mean(inter_dists_flat)
    else:
        mean_inter = 0
        
    ratio = mean_inter / mean_intra if mean_intra > 0 else float('inf')
    return ratio, mean_inter, mean_intra

def main():
    print("=" * 70)
    print("  CHEM-PARETO: Theorem 1 Verification")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Paths
    data_path = 'data/ar_with_scaffolds_v2.csv'
    model_path = 'checkpoints/vae_ar_v2_best.pt'
    output_dir = 'figures'
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('docs', exist_ok=True)
    
    if not os.path.exists(data_path) or not os.path.exists(model_path):
        print("Data or Model checkpoint not found!")
        return 1
        
    df = pd.read_csv(data_path)
    
    # Determine node_dim dynamically
    sample_g = mol_to_graph_dict(df['canonical_smiles'].iloc[0])
    node_dim = sample_g['x'].shape[1]
    
    # Re-instantiate model
    model = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print(f"Loaded {len(df)} compounds. Extracting embeddings...")
    embeddings = []
    scaffolds = []
    valid_indices = []
    
    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            smiles = row['canonical_smiles']
            scaf = row['murcko_scaffold']
            graph = mol_to_graph_dict(smiles)
            if graph is not None:
                x = graph['x'].to(device)
                adj = graph['adj'].to(device)
                mu = model.encode(x, adj)
                embeddings.append(mu.cpu().numpy().squeeze())
                scaffolds.append(scaf)
                valid_indices.append(idx)
                
    embeddings = np.array(embeddings)
    df_valid = df.loc[valid_indices].copy()
    df_valid['scaffold'] = scaffolds
    
    # Select top K scaffolds
    K = 15
    top_scaffolds = df_valid['scaffold'].value_counts().head(K).index.tolist()
    print(f"\nFiltering top {K} scaffolds...")
    
    mask = df_valid['scaffold'].isin(top_scaffolds)
    X_top = embeddings[mask]
    y_top = df_valid['scaffold'][mask].values
    
    if len(X_top) < 10:
        print("Not enough samples in top scaffolds for clustering.")
        return 1
        
    # Map scaffold string to integer label
    scaf_to_idx = {scaf: i for i, scaf in enumerate(top_scaffolds)}
    y_idx = np.array([scaf_to_idx[s] for s in y_top])
    
    # Metrics
    print("Calculating clustering metrics...")
    sil_score = silhouette_score(X_top, y_idx)
    ratio, mean_inter, mean_intra = calc_inter_intra_ratio(X_top, y_idx)
    
    print(f"  Silhouette Score: {sil_score:.4f} (Target > 0.5)")
    print(f"  Inter/Intra Ratio: {ratio:.4f} (Target > 3.0)")
    
    # t-SNE
    print("Computing t-SNE projection...")
    perplexity = min(30, len(X_top) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    X_tsne = tsne.fit_transform(X_top)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_idx, cmap='tab20', alpha=0.7, s=30)
    plt.title(f't-SNE of Latent Space (Top {K} Scaffolds)\nSilhouette: {sil_score:.3f} | Ratio: {ratio:.3f}')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.colorbar(scatter, label='Scaffold ID')
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'tsne_scaffolds_v2.png')
    plt.savefig(fig_path, dpi=300)
    print(f"Saved t-SNE plot to {fig_path}")
    
    # Save results to document
    with open('docs/theorem_1_results.md', 'w') as f:
        f.write("# Theorem 1 Verification Results\n\n")
        f.write("## Metrics\n")
        f.write(f"- **Silhouette Score**: {sil_score:.4f} (Threshold: > 0.5)\n")
        f.write(f"- **Inter/Intra Distance Ratio**: {ratio:.4f} (Threshold: > 3.0)\n")
        f.write(f"- Mean Inter-cluster Distance: {mean_inter:.4f}\n")
        f.write(f"- Mean Intra-cluster Distance: {mean_intra:.4f}\n\n")
        
        status = "PASSED" if (sil_score > 0.5 and ratio > 3.0) else "FAILED / MARGINAL"
        f.write(f"## Status: **{status}**\n\n")
        f.write("![t-SNE Projection](../figures/tsne_scaffolds_v2.png)\n")
        
    print("✅ Done!")

if __name__ == '__main__':
    main()
