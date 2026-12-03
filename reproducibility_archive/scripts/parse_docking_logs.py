#!/usr/bin/env python3
import pandas as pd
import os
import re

def main():
    candidates = pd.read_csv('results/candidates_for_docking.csv')
    results = []
    
    for idx, row in candidates.iterrows():
        mol_id = f"mol_{idx}"
        log_file = f"results/docking/{mol_id}.log"
        
        score = None
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    # Look for the first mode (mode 1)
                    # Pattern: "    1       -8.66      -1.0000      0.000"
                    match = re.search(r'^\s+1\s+([-.\d]+)', line)
                    if match:
                        score = float(match.group(1))
                        break
        
        results.append({
            'smiles': row['smiles'],
            'predicted_AR_pIC50': row['AR_pIC50'],
            'docking_score': score
        })
        
    res_df = pd.DataFrame(results)
    res_df.to_csv('results/docking_results_final.csv', index=False)
    print("Final results saved to results/docking_results_final.csv")
    print(res_df.head(10))

if __name__ == '__main__':
    main()
