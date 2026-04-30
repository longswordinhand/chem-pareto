#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import json
import os

def main():
    os.makedirs('results/analysis', exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    
    # 1. Correlation Analysis (BNN vs Docking)
    print("Analyzing Correlation...")
    df_dock = pd.read_csv('results/docking_results_final.csv').dropna()
    
    if not df_dock.empty:
        plt.figure(figsize=(8, 6))
        sns.regplot(x='predicted_AR_pIC50', y='docking_score', data=df_dock, 
                    scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
        
        corr, _ = spearmanr(df_dock['predicted_AR_pIC50'], df_dock['docking_score'])
        plt.title(f'Correlation: BNN Prediction vs GNINA Docking\nSpearman Rho: {corr:.3f}')
        plt.xlabel('Predicted AR pIC50 (BNN)')
        plt.ylabel('Docking Score (kcal/mol)')
        plt.savefig('results/analysis/correlation_validation.png', dpi=300)
        print(f"  Spearman correlation: {corr:.3f}")
    
    # 2. Pareto Front Trade-off
    print("Analyzing Pareto Front...")
    with open('results/pareto_front_final.json', 'r') as f:
        data = json.load(f)
    
    # Convert front (negated objectives) back to positive
    front = np.array(data['front']) * -1.0
    # Objectives order: AR, AR_V7, logBB, HalfLife, hERG
    objs = ['AR_pIC50', 'AR_V7_pIC50', 'logBB', 'HalfLife', 'hERG']
    df_front = pd.DataFrame(front, columns=objs)
    
    # Plot Trade-off: AR Activity vs logBB (We want high AR, low logBB)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(df_front['AR_pIC50'], df_front['logBB'], 
                         c=df_front['hERG'], cmap='viridis', alpha=0.7)
    plt.colorbar(scatter, label='hERG Toxicity (Lower is better)')
    plt.xlabel('AR pIC50 (Potency)')
    plt.ylabel('logBB (CNS Permeability)')
    plt.title('Pareto Front: Potency vs CNS Permeability Trade-off')
    plt.savefig('results/analysis/pareto_tradeoff.png', dpi=300)
    
    # 3. Pairplot for all objectives
    g = sns.pairplot(df_front, corner=True, diag_kind="kde")
    g.fig.suptitle('Multi-Objective Pareto Landscape', y=1.02)
    plt.savefig('results/analysis/pareto_landscape.png', dpi=300)
    
    print("✅ Analysis plots saved to results/analysis/")

if __name__ == '__main__':
    main()
