#!/usr/bin/env python3
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
import urllib.request
import json
import os
import warnings
warnings.filterwarnings('ignore')

def fetch_json(url, timeout=120):
    req = urllib.request.Request(url, headers={'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())

def fetch_molecule_data(url, cutoff=5):
    data = fetch_json(url)
    df = pd.DataFrame(data.get('activities', []))
    if len(df) == 0:
        return pd.DataFrame()
    mapping = {
        'molecule_chembl_id': 'molecule_chembl_id',
        'canonical_smiles': 'canonical_smiles',
        'standard_type': 'standard_type',
        'standard_value': 'standard_value',
        'standard_units': 'standard_units',
        'pchembl_value': 'pchembl_value',
        'assay_description': 'assay_description',
        'target_pref_name': 'target_pref_name'
    }
    df = df[[c for c in mapping if c in df.columns]].rename(columns=mapping)
    df['source'] = url.split('=')[1].split('&')[0]
    # Keep all data but flag or use pchembl_value directly. 
    # Even low activity (pchembl < 5) is useful for semi-supervised training.
    return df

def sanitize_smiles(smiles_list):
    result = []
    bad = 0
    for s in smiles_list:
        if pd.isna(s):
            result.append('')
            continue
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            bad += 1
            result.append('')
        else:
            mol = Chem.RemoveHs(mol)
            try:
                rdMolDescriptors.CalcMolFormula(mol)
                result.append(Chem.MolToSmiles(mol, isomericSmiles=False))
            except:
                result.append('')
    print(f'Removed {bad} invalid structures')
    return result

def normalize_activities(df):
    df = df.copy()
    df['value_nM'] = np.nan
    df['pIC50'] = np.nan
    for i, r in df.iterrows():
        try:
            v = float(r['standard_value'])
        except:
            continue
        u = str(r['standard_units']).lower()
        if u == 'nM':
            nm = v
        elif u in ('um', 'µm', 'micromolar'):
            nm = v * 1000
        elif u in ('pm', 'pM', 'pmol'):
            nm = v / 1000
        else:
            nm = v
        df.at[i, 'value_nM'] = nm
        t = str(r['standard_type']).upper()
        if t == 'IC50' and nm > 0:
            df.at[i, 'pIC50'] = -np.log10(nm / 1e9)
        elif nm > 0:
            df.at[i, 'pIC50'] = -np.log10(nm / 1e9)
    return df

def deduplicate(df):
    n0 = len(df)
    df = df.sort_values('pIC50', ascending=False).drop_duplicates('canonical_smiles', keep='first')
    print(f'Deduplicated: removed {n0 - len(df)} records')
    return df

def descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        'MW': Descriptors.MolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'HBD': Descriptors.NumHDonors(mol),
        'HBA': Descriptors.NumHAcceptors(mol),
        'TPSA': Descriptors.TPSA(mol),
        'RotBonds': Descriptors.NumRotatableBonds(mol)
    }

def main():
    os.makedirs('data', exist_ok=True)
    os.makedirs('docs', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    ar = fetch_molecule_data('https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL206&standard_type__in=IC50,Ki,Kd')
    psma = fetch_molecule_data('https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL2424&standard_type__in=IC50,Ki,Kd')

    for df in [ar, psma]:
        if len(df) == 0:
            continue
        df['canonical_smiles'] = sanitize_smiles(df['canonical_smiles'])
        df = df[df['canonical_smiles'] != '']
        df = normalize_activities(df)
        df = deduplicate(df)
        desc_df = pd.DataFrame([descriptors(s) for s in df['canonical_smiles']])
        df = pd.concat([df.reset_index(drop=True), desc_df], axis=1)
        df.to_csv(f'data/{df["source"].iloc[0].lower()}_clean.csv', index=False)

    merged = pd.concat([ar, psma], ignore_index=True)
    merged.to_csv('data/ar_merged.csv', index=False)

    print(f'AR: {len(ar)}, PSMA: {len(psma)}, Merged: {len(merged)}')

    lines = ['# Chemical Dataset Statistics Report\n', f'Generated: {pd.Timestamp.now()}\n']
    for src in ['ChEMBL_AR', 'ChEMBL_PSMA']:
        d = merged[merged['source'] == src] if 'source' in merged.columns else merged
        if len(d) == 0:
            continue
        lines.append(f'## {src}\n- Records: {len(d)}\n')
        p = d['pIC50'].dropna()
        if len(p) > 0:
            lines.append(f'- pIC50: min={p.min():.2f}, max={p.max():.2f}, mean={p.mean():.2f}, std={p.std():.2f}\n')
        for col in ['MW', 'LogP', 'HBD', 'HBA', 'TPSA', 'RotBonds']:
            if col in d.columns:
                lines.append(f'- {col}: [{d[col].min()}, {d[col].max()}]\n')
    try:
        from rdkit.Chem.Scaffolds import MurckoScaffold
        def sc(s):
            m = Chem.MolFromSmiles(s) if not pd.isna(s) else None
            return MurckoScaffold.GetScaffoldForMol(m) if m else None
        merged['scaffold'] = merged['canonical_smiles'].apply(sc)
        top = merged['scaffold'].value_counts().head(10)
        lines.append('## Top 10 Scaffolds\n')
        for smi, c in top.items():
            if smi:
                lines.append(f'- {Chem.MolToSmiles(smi)}: {c}\n')
    except:
        pass

    with open('docs/data_report.md', 'w') as f:
        f.writelines(lines)
    print('Report saved')

if __name__ == '__main__':
    main()