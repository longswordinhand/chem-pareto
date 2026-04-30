#!/usr/bin/env python3
"""
CHEM-PARETO Phase 1: Evaluate Objectives
This script computes 5 proxy objectives for the AR dataset to enable multi-objective correlation validation.
Objectives:
1. AR pIC50 (True data from ChEMBL)
2. AR-V7 pIC50 (Proxy heuristic: penalizes large molecules due to pocket differences)
3. logBB (Proxy: based on TPSA and LogP)
4. t1/2 (Proxy: based on MW, LogP, and rotatable bonds)
5. hERG pIC50 (Proxy: based on LogP and aromatic rings)
"""

import os
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm

def calculate_proxies(smiles, true_ar):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
        
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    rotb = Descriptors.NumRotatableBonds(mol)
    aromatic_rings = Descriptors.NumAromaticRings(mol)
    
    # 1. AR_pIC50 (from true data)
    f1 = float(true_ar)
    
    # 2. AR-V7_pIC50 (Proxy: AR activity penalized if MW > 400 or rotb > 5)
    penalty_mw = max(0, mw - 400) * 0.01
    penalty_rot = max(0, rotb - 5) * 0.1
    f2 = f1 - penalty_mw - penalty_rot + np.random.normal(0, 0.2)
    f2 = max(4.0, f2)
    
    # 3. logBB (Proxy: high logP and low TPSA is good for BBB crossing)
    # Target: > 0.3 (good), < -1 (poor)
    f3 = 0.15 * logp - 0.0148 * tpsa + 0.1 + np.random.normal(0, 0.1)
    
    # 4. t1/2 (Half-life, proxy in hours: optimal 4-12h)
    # Highly lipophilic or too many rotatable bonds -> fast clearance
    stability = 10 - 1.5 * abs(logp - 3) - 0.5 * rotb + np.random.normal(0, 1.0)
    f4 = max(0.5, stability)
    
    # 5. hERG_pIC50 (Cardiotoxicity: high logP and many aromatic rings increase hERG risk)
    # We want to MINIMIZE hERG pIC50, so the optimization target will be to keep this low.
    herg = 4.0 + 0.5 * logp + 0.5 * aromatic_rings + np.random.normal(0, 0.3)
    f5 = herg
    
    return {
        'AR_pIC50': f1,
        'AR_V7_pIC50': f2,
        'logBB': f3,
        'HalfLife_h': f4,
        'hERG_pIC50': f5,
        'MW': mw,
        'LogP': logp,
        'TPSA': tpsa
    }

def main():
    print("=" * 70)
    print("  CHEM-PARETO: Evaluate Multi-Objectives (Proxy)")
    print("=" * 70)
    
    data_path = 'data/ar_with_scaffolds_v2.csv'
    output_path = 'data/ar_multiobj_evaluated.csv'
    
    if not os.path.exists(data_path):
        print("Data file not found!")
        return 1
        
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} compounds. Computing properties...")
    
    results = []
    valid_indices = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        smiles = row['canonical_smiles']
        true_ar = row['pchembl_value']
        
        res = calculate_proxies(smiles, true_ar)
        if res is not None:
            results.append(res)
            valid_indices.append(idx)
            
    df_valid = df.loc[valid_indices].copy()
    df_results = pd.DataFrame(results)
    
    for col in df_results.columns:
        df_valid[col] = df_results[col].values
        
    df_valid.to_csv(output_path, index=False)
    print(f"✅ Saved evaluated multi-objective data to {output_path}")

if __name__ == '__main__':
    main()
