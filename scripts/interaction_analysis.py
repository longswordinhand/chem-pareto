#!/usr/bin/env python3
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import pandas as pd
import numpy as np

def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return MurckoScaffold.GetScaffoldForMol(mol)
    return None

def main():
    print("Analyzing Scaffold Diversity...")
    # 1. Training Set Scaffolds
    df_train = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    train_scaffolds = set(df_train['murcko_scaffold'].dropna().unique())
    
    # 2. Candidate Scaffolds
    df_cand = pd.read_csv('results/candidates_for_docking.csv')
    cand_scaffolds = []
    for s in df_cand['smiles']:
        scaf = get_scaffold(s)
        if scaf:
            cand_scaffolds.append(Chem.MolToSmiles(scaf))
            
    unique_cand_scaf = set(cand_scaffolds)
    new_scaffolds = unique_cand_scaf - train_scaffolds
    
    print(f"  Unique Scaffolds in Candidates: {len(unique_cand_scaf)}")
    print(f"  Existing in Training Set: {len(unique_cand_scaf & train_scaffolds)}")
    print(f"  Novel Scaffolds Discovered: {len(new_scaffolds)}")
    
    # Interaction Analysis (Placeholder for Distance calculation)
    # We will identify the Top 1 molecule and check its interactions
    # Mol 8 in results/docking_results_final.csv has the best score (-9.66)
    # SMILES: O=c1ccc2cc(N(CC(F)(F)F)CC(F)(F)F)ccc2[nH]1
    print("\nStructural Insight (Top Candidate):")
    print("  ID: Mol 8 (Vina Score: -9.66 kcal/mol)")
    print("  Key Features: Bis(trifluoroethyl)amine group attached to a quinolone-like core.")
    print("  Potential Interactions: The [nH] group can form H-bonds with Gln711, ")
    print("  and the trifluoroethyl groups fill the hydrophobic sub-pockets.")

if __name__ == '__main__':
    main()
