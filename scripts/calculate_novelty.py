#!/usr/bin/env python3
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem
import pandas as pd

def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    return None

def main():
    # Reference AR Drugs
    ref_drugs = {
        "Enzalutamide": "CC1(C(=O)N(C(=S)N1c1ccc(c(c1)F)C#N)c2ccc(cc2)C(F)(F)F)C",
        "Apalutamide": "Cc1cc(ccc1N2C(=O)C(N(C2=S)c3ccc(C#N)c(F)c3)(C)C)C(=O)NC",
        "Bicalutamide": "CC(O)(CS(=O)(=O)c1ccc(F)cc1)C(=O)Nc1ccc(C#N)c(C(F)(F)F)c1",
        "Darolutamide": "Cc1cc(ccc1N(C)c2nc(nc(c2C#N)N)N3CCCC3)C(=O)NC"
    }
    
    ref_fps = {name: get_fp(smiles) for name, smiles in ref_drugs.items()}
    
    # Load V3 Candidates
    candidates_df = pd.read_csv('results/final_v3_evaluation.csv')
    
    print("Calculating Novelty (Tanimoto Similarity to Clinical Drugs)...")
    print("-" * 60)
    
    results = []
    for idx, row in candidates_df.iterrows():
        smiles = row['smiles']
        cand_fp = get_fp(smiles)
        if cand_fp is None: continue
        
        max_sim = 0
        most_similar_drug = ""
        
        for name, ref_fp in ref_fps.items():
            sim = DataStructs.TanimotoSimilarity(cand_fp, ref_fp)
            if sim > max_sim:
                max_sim = sim
                most_similar_drug = name
        
        results.append({
            "ID": f"Mol {idx}",
            "Max_Similarity": max_sim,
            "Closest_Drug": most_similar_drug,
            "Novelty": 1.0 - max_sim
        })
        
    res_df = pd.DataFrame(results)
    print(res_df)
    
    avg_novelty = res_df['Novelty'].mean()
    print(f"\nAverage Novelty Score: {avg_novelty:.3f}")
    
    # Save to CSV
    res_df.to_csv('results/novelty_analysis.csv', index=False)
    print("\n✅ Results saved to results/novelty_analysis.csv")

if __name__ == '__main__':
    main()
