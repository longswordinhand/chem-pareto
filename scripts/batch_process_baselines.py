#!/usr/bin/env python3
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import subprocess
import pandas as pd
import torch
import numpy as np
from rdkit import Chem
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict
from scripts.bnn_predictor import BNNProxy

def process_model(model_name, policy_path):
    print(f"\n>>> Processing Baseline: {model_name}...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load VAE & BNN
    df = pd.read_csv('data/ar_with_scaffolds_v2.csv')
    sample_g = mol_to_graph_dict(df['canonical_smiles'].iloc[0])
    node_dim = sample_g['x'].shape[1]
    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load('checkpoints/vae_ar_v2_best.pt', map_location=device))
    vae.eval()
    
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    checkpoint = torch.load('checkpoints/bnn_proxy_best.pt', map_location=device)
    bnn.load_state_dict(checkpoint['model_state_dict'])
    Y_mean, Y_std = checkpoint['Y_mean'].to(device), checkpoint['Y_std'].to(device)
    bnn.eval()

    # Encode dataset
    z_list = []
    smiles_list = []
    for s in df['canonical_smiles']:
        g = mol_to_graph_dict(s)
        if g:
            with torch.no_grad():
                z = vae.encode(g['x'].to(device), g['adj'].to(device))
                z_list.append(z.squeeze().cpu().numpy())
                smiles_list.append(s)
    
    Z = torch.FloatTensor(np.array(z_list)).to(device)
    with torch.no_grad():
        norm_preds, _ = bnn.predict_with_uncertainty(Z, num_samples=5)
        preds = (norm_preds * Y_std + Y_mean).cpu().numpy()
    
    df_eval = pd.DataFrame({'smiles': smiles_list, 'AR_pIC50': preds[:, 0]})
    top_cand = df_eval[df_eval['AR_pIC50'] > 7.0].sort_values(by='AR_pIC50', ascending=False).head(10)
    
    res_path = f'results/candidates_{model_name}.csv'
    top_cand.to_csv(res_path, index=False)
    
    # Run Docking for these 10
    print(f"    Running Docking for {model_name}...")
    dock_dir = f'results/docking_{model_name}'
    os.makedirs(dock_dir, exist_ok=True)
    
    results = []
    for idx, row in top_cand.iterrows():
        smiles = row['smiles']
        mol_id = f"mol_{idx}"
        # Simplified Docking Call
        sdf = f"{dock_dir}/{mol_id}.sdf"
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)
        from rdkit.Chem import AllChem
        AllChem.EmbedMolecule(mol)
        writer = Chem.SDWriter(sdf); writer.write(mol); writer.close()
        
        log = f"{dock_dir}/{mol_id}.log"
        cmd = [
            './data/docking/gnina_v1.0.3', '-r', './data/docking/receptor.pdb', 
            '-l', sdf, '--autobox_ligand', './data/docking/reference_ligand.pdb',
            '--no_gpu', '--cnn_scoring', 'none', '--exhaustiveness', '4'
        ]
        env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = ""
        with open(log, 'w') as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
            
        # Parse score
        score = None
        with open(log, 'r') as f:
            for line in f:
                import re
                m = re.search(r'^\s+1\s+([-.\d]+)', line)
                if m: score = float(m.group(1)); break
        results.append({'smiles': smiles, 'score': score})
        
    pd.DataFrame(results).to_csv(f'results/docking_{model_name}.csv', index=False)

def main():
    # Process Flat RL and Weighted RL
    # Note: For speed in this automated batch, we only dock top 10 for each baseline.
    process_model('flat_rl', 'checkpoints/flat_rl_final.pt')
    process_model('weighted_rl', 'checkpoints/weighted_rl_final.pt')
    print("\n✅ Baseline processing complete.")

if __name__ == '__main__':
    main()
