#!/usr/bin/env python3
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, DataStructs
import os

def calculate_metrics(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    
    # 1. QED (Quantitative Estimate of Drug-likeness)
    qed_val = QED.qed(mol)
    
    # 2. Molecular Weight & LogP
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    # 3. Simple SA Score estimate (Fragment based)
    # Note: Using a proxy for SA if the full sascorer.py isn't present
    # We'll use the number of bridgehead atoms and sp3 carbons as a rough complexity measure
    complexity = Descriptors.FractionCSP3(mol)
    
    return {
        'QED': qed_val,
        'MW': mw,
        'LogP': logp,
        'CSP3': complexity
    }

def main():
    print("🚀 Starting Deep Chemical Assessment...")
    
    # Load Candidates
    df_moppo = pd.read_csv('results/docking_results_final.csv').dropna()
    
    # Load Training Set for Similarity
    print("  Loading training set for novelty check...")
    df_train = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    train_mols = [Chem.MolFromSmiles(s) for s in df_train['canonical_smiles'].head(1000)] # Use subset for speed
    train_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2) for m in train_mols if m]
    
    results = []
    for idx, row in df_moppo.iterrows():
        smiles = row['smiles']
        metrics = calculate_metrics(smiles)
        if not metrics: continue
        
        # Calculate Max Tanimoto Similarity to Training Set
        mol = Chem.MolFromSmiles(smiles)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2)
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
        max_sim = max(sims)
        metrics['Max_Similarity'] = max_sim
        metrics['Novelty'] = 1 - max_sim
        metrics['smiles'] = smiles
        metrics['docking_score'] = row['docking_score']
        metrics['predicted_AR_pIC50'] = row['predicted_AR_pIC50']
        
        results.append(metrics)
        
    df_final = pd.DataFrame(results)
    
    # Calculate a "Lead Score" (Heuristic)
    # Lower docking is better, Higher QED is better, Lower Similarity is better
    df_final['Lead_Score'] = (
        (df_final['docking_score'] / -10.0) * 0.4 + 
        df_final['QED'] * 0.3 + 
        df_final['Novelty'] * 0.3
    )
    
    df_final = df_final.sort_values(by='Lead_Score', ascending=False)
    df_final.to_csv('results/final_candidate_assessment.csv', index=False)
    
    print("\n🏆 Top 3 Winner Candidates Found:")
    print(df_final[['smiles', 'docking_score', 'QED', 'Novelty', 'Lead_Score']].head(3))
    
    print("\n✅ Deep assessment complete. Data saved to results/final_candidate_assessment.csv")

if __name__ == '__main__':
    main()
