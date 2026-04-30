#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def main():
    os.makedirs('results/analysis', exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    print("Aggregating results for comparison...")
    
    # Load Main Model
    df_moppo = pd.read_csv('results/docking_results_final.csv').dropna()
    df_moppo['Model'] = 'MO-PPO (Ours)'
    
    # Load Baselines
    df_flat = pd.read_csv('results/docking_flat_rl.csv').dropna()
    df_flat['Model'] = 'Flat RL'
    df_flat = df_flat.rename(columns={'score': 'docking_score'})
    
    df_weighted = pd.read_csv('results/docking_weighted_rl.csv').dropna()
    df_weighted['Model'] = 'Weighted RL'
    df_weighted = df_weighted.rename(columns={'score': 'docking_score'})
    
    # Combine
    df_all = pd.concat([df_moppo, df_flat, df_weighted])
    
    # Plot 1: Boxplot of Docking Scores
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Model', y='docking_score', data=df_all, palette='Set2')
    sns.stripplot(x='Model', y='docking_score', data=df_all, color='black', alpha=0.5)
    plt.title('Comparison of Binding Affinities (Vina Score)')
    plt.ylabel('Docking Score (kcal/mol)')
    plt.gca().invert_yaxis() # More negative is better
    plt.savefig('results/analysis/model_comparison_vina.png', dpi=300)
    
    # Stats Table
    summary = df_all.groupby('Model')['docking_score'].agg(['mean', 'std', 'min']).reset_index()
    summary.to_csv('results/analysis/comparison_stats.csv', index=False)
    
    print("\nComparison Summary:")
    print(summary)
    
    print("\n✅ Final comparison charts saved to results/analysis/")

if __name__ == '__main__':
    main()
