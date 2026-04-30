#!/usr/bin/env python3
import pandas as pd
from rdkit import Chem
from rdkit.Chem import RDConfig
import os
import sys

# Import SA score from RDKit contrib
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer

def main():
    df = pd.read_csv('results/docking_results.csv')
    print("Evaluating Synthesis Accessibility (SA Score) for V3 Candidates...")
    
    sa_scores = []
    for smiles in df['smiles']:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            score = sascorer.calculateScore(mol)
            sa_scores.append(score)
        else:
            sa_scores.append(None)
            
    df['SA_Score'] = sa_scores
    # Lower is better (1 to 10 scale)
    df.to_csv('results/final_v3_evaluation.csv', index=False)
    
    print("\nSummary of Top 5 Candidates (Ordered by Docking Score):")
    top_5 = df.sort_values(by='docking_score').head(5)
    print(top_5[['predicted_AR_pIC50', 'docking_score', 'SA_Score']])

if __name__ == '__main__':
    main()
