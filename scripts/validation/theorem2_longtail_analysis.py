#!/usr/bin/env python3
import pandas as pd
import numpy as np
from collections import Counter
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import os
import json

def analyze_scaffold_distribution(df):
    print("Analyzing scaffold distribution...")
    scaffolds = []
    # If the column already exists, use it to save time
    if 'murcko_scaffold' in df.columns:
        scaffolds = df['murcko_scaffold'].dropna().tolist()
    else:
        for smi in df['canonical_smiles']:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                scaffold = MurckoScaffold.GetScaffoldForMol(mol)
                scaffolds.append(Chem.MolToSmiles(scaffold))

    scaffold_counts = Counter(scaffolds)
    counts = np.array(sorted(scaffold_counts.values(), reverse=True))

    total_scaffolds = len(scaffold_counts)
    total_molecules = len(scaffolds)
    
    top_10_percent_idx = max(1, int(total_scaffolds * 0.1))
    top_coverage = counts[:top_10_percent_idx].sum() / total_molecules
    
    mean_count = counts.mean()
    std_count = counts.std()
    cv = std_count / mean_count
    
    # Effective scaffold count k_eff
    k_eff = total_scaffolds / (1 + cv**2)
    correction_factor = k_eff / total_scaffolds

    return {
        'total_molecules': total_molecules,
        'total_scaffolds': total_scaffolds,
        'top_10_percent_coverage': round(top_coverage, 4),
        'cv': round(cv, 4),
        'k_eff': round(k_eff, 2),
        'correction_factor': round(correction_factor, 4)
    }

def main():
    data_path = 'data/ar_with_scaffolds_v2.csv'
    if not os.path.exists(data_path):
        # Fallback to the v1 if v2 is not found
        data_path = 'data/ar_with_scaffolds.csv'
        
    if not os.path.exists(data_path):
        print(f"Error: Data file {data_path} not found.")
        return

    df = pd.read_csv(data_path)
    stats = analyze_scaffold_distribution(df)
    
    # Theorem 2 Validation
    # Theoretical alpha = k / N_samples (assuming N_samples = 100 for evaluation)
    N_samples = 100
    alpha_theoretical = stats['total_scaffolds'] / N_samples
    alpha_corrected = alpha_theoretical * stats['correction_factor']
    
    results = {
        'distribution': stats,
        'theorem_validation': {
            'N_samples': N_samples,
            'alpha_theoretical': round(alpha_theoretical, 2),
            'alpha_corrected': round(alpha_corrected, 2),
            'status': 'Valid' if alpha_corrected > 1.5 else 'Requires More Diversity'
        }
    }
    
    output_path = 'results/analysis/theorem2_longtail_results.json'
    os.makedirs('results/analysis', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\nResults saved to {output_path}")
    print("=" * 40)
    print(f"Total Scaffolds (k): {stats['total_scaffolds']}")
    print(f"Effective Scaffolds (k_eff): {stats['k_eff']}")
    print(f"Correction Factor: {stats['correction_factor']}")
    print(f"Top 10% Scaffolds Coverage: {stats['top_10_percent_coverage'] * 100:.2f}%")
    print("-" * 40)
    print(f"Theoretical Advantage (alpha): {results['theorem_validation']['alpha_theoretical']}")
    print(f"Corrected Advantage (alpha'): {results['theorem_validation']['alpha_corrected']}")
    print("=" * 40)

if __name__ == '__main__':
    main()
