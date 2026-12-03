#!/usr/bin/env python3
import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import subprocess
from tqdm import tqdm

def main():
    # 1. Load candidates
    candidates = pd.read_csv('results/candidates_for_docking.csv')
    
    os.makedirs('results/docking', exist_ok=True)
    results = []
    
    gnina_path = './data/docking/gnina_v1.0.3'
    receptor_path = './data/docking/receptor.pdb'
    autobox_ligand = './data/docking/reference_ligand.pdb'
    
    print(f"Starting GNINA docking for {len(candidates)} molecules...")
    
    for idx, row in tqdm(candidates.iterrows(), total=len(candidates)):
        smiles = row['smiles']
        mol_id = f"mol_{idx}"
        
        # SMILES to SDF
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: continue
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDG())
        
        ligand_sdf = f"results/docking/{mol_id}.sdf"
        writer = Chem.SDWriter(ligand_sdf)
        writer.write(mol)
        writer.close()
        
        # Run GNINA
        output_sdf = f"results/docking/{mol_id}_docked.sdf"
        log_file = f"results/docking/{mol_id}.log"
        
        cmd = [
            gnina_path,
            '-r', receptor_path,
            '-l', ligand_sdf,
            '--autobox_ligand', autobox_ligand,
            '-o', output_sdf,
            '--exhaustiveness', '8',
            '--cpu', '8',
            '--no_gpu',
            '--cnn_scoring', 'none'
        ]
        
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        
        try:
            with open(log_file, 'w') as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, env=env)
            
            # Extract Score
            # GNINA outputs "CNNscore" and "minimizedAffinity" in the SDF or log
            # We look for "minimizedAffinity" or "Affinity" in the log
            score = None
            with open(log_file, 'r') as f:
                lines = f.readlines()
                for i, line in enumerate(lines):
                    if "mode |  affinity" in line:
                        # The next line after the divider (-----+----) contains the best score
                        best_pose_line = lines[i+3] 
                        score = float(best_pose_line.split()[1])
                        break
            
            results.append({
                'smiles': smiles,
                'predicted_AR_pIC50': row['AR_pIC50'],
                'docking_score': score
            })
            
        except Exception as e:
            print(f"Error docking {mol_id}: {e}")
            
    # Save results
    res_df = pd.DataFrame(results)
    res_df.to_csv('results/docking_results.csv', index=False)
    print("\n✅ Docking complete. Results saved to results/docking_results.csv")

if __name__ == '__main__':
    main()
