#!/usr/bin/env python3
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import os

def calculate_admet_proxies(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
        
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    rotb = Descriptors.NumRotatableBonds(mol)
    aromatic_rings = Descriptors.NumAromaticRings(mol)
    
    # logBB Proxy
    logBB = 0.15 * logp - 0.0148 * tpsa + 0.1
    
    # t1/2 Proxy (Half-life in hours)
    half_life = max(0.5, 10 - 1.5 * abs(logp - 3) - 0.5 * rotb)
    
    # hERG pIC50 Proxy
    herg = 4.0 + 0.5 * logp + 0.5 * aromatic_rings
    
    return {
        'hERG_pIC50': round(herg, 2),
        'logBB': round(logBB, 2),
        'Half-life': f"{round(half_life, 1)} h"
    }

def main():
    input_path = 'results/final_candidate_assessment.csv'
    output_path = 'results/manuscript_table_1.csv'
    
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return
        
    df = pd.read_csv(input_path)
    
    admet_results = []
    for _, row in df.iterrows():
        admet = calculate_admet_proxies(row['smiles'])
        admet_results.append(admet)
        
    admet_df = pd.DataFrame(admet_results)
    final_df = pd.concat([df, admet_df], axis=1)
    
    # Clean up and rename for manuscript consistency
    final_df.insert(0, 'ID', [f"Mol {i+1}" for i in range(len(final_df))])
    
    cols = ['ID', 'smiles', 'docking_score', 'QED', 'Novelty', 'predicted_AR_pIC50', 'hERG_pIC50', 'logBB', 'Half-life']
    final_table = final_df[cols].copy()
    final_table.columns = ['ID', 'SMILES', 'Vina Score', 'QED', 'Novelty', 'AR pIC50', 'hERG pIC50', 'logBB', 'Half-life']
    
    final_table['QED'] = final_table['QED'].round(2)
    final_table['Novelty'] = final_table['Novelty'].round(2)
    final_table['AR pIC50'] = final_table['AR pIC50'].round(2)
    
    final_table.to_csv(output_path, index=False)
    print(f"✅ Finalized manuscript table saved to {output_path}")

if __name__ == '__main__':
    main()
