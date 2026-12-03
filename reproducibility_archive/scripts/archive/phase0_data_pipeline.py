#!/usr/bin/env python3
"""
CHEM-PARETO Phase 0: Data Pipeline
- Downloads correct AR (CHEMBL1871) and PSMA (CHEMBL2258) data.
- Cleans and standardizes the data.
- Extracts Murcko scaffolds.
"""
import requests
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import os
import sys
from tqdm import tqdm

def download_chembl_target(target_id, output_file):
    print(f"\n[1] Downloading CHEMBL target: {target_id}...")
    url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    
    all_activities = []
    limit = 1000
    offset = 0
    
    while True:
        params = {
            'target_chembl_id': target_id,
            'pchembl_value__isnull': 'false',
            'standard_type__in': 'IC50,Ki,Kd,EC50',
            'limit': limit,
            'offset': offset
        }
        headers = {'Accept': 'application/json'}
        try:
            response = requests.get(url, params=params, headers=headers, timeout=60)
            if response.status_code != 200:
                print(f"Error: HTTP {response.status_code}")
                break
            
            data = response.json()
            activities = data.get('activities', [])
            if not activities:
                break
                
            all_activities.extend(activities)
            
            page_meta = data.get('page_meta', {})
            total_count = page_meta.get('total_count', 0)
            
            offset += limit
            print(f"  Fetched {len(all_activities)} / {total_count} records...")
            
            if offset >= total_count:
                break
                
        except Exception as e:
            print(f"Exception during download: {e}")
            break

    if all_activities:
        df = pd.DataFrame(all_activities)
        df.to_csv(output_file, index=False)
        print(f"✅ Saved {len(df)} records to {output_file}")
        return df
    else:
        print("❌ No activities downloaded.")
        return None

def clean_and_extract_scaffolds(df, output_file):
    print(f"\n[2] Cleaning data and extracting scaffolds...")
    if df is None or len(df) == 0:
        return None
        
    df = df[df['canonical_smiles'].notna()].copy()
    
    # Fill missing pchembl_value using standard_value if relation is > or <
    # We treat > 10000 nM (weak binders) as pIC50 = 4.0 (negative samples)
    def calculate_proxy_pchembl(row):
        if pd.notna(row.get('pchembl_value')):
            return float(row['pchembl_value'])
        if pd.isna(row.get('standard_value')):
            return np.nan
            
        val = float(row['standard_value'])
        rel = row.get('standard_relation')
        unit = str(row.get('standard_units')).lower()
        
        # Convert to nM if it's M or uM
        if unit == 'm':
            val *= 1e9
        elif unit == 'um':
            val *= 1000
            
        if val <= 0:
            return np.nan
            
        pic50 = -np.log10(val * 1e-9)
        
        if rel == '>':
            # It's a weak binder, cap pIC50 at 4.0 or the calculated value
            return min(4.0, pic50)
        elif rel == '<':
            # Strong binder, just use the value
            return pic50
        elif rel == '=' or pd.isna(rel):
            return pic50
        return np.nan

    df['pchembl_value'] = df.apply(calculate_proxy_pchembl, axis=1)
    df = df[df['pchembl_value'].notna()]
    
    # Drop duplicates by SMILES, keeping the one with max pchembl_value
    df = df.sort_values('pchembl_value', ascending=False)
    df = df.drop_duplicates('canonical_smiles', keep='first')
    
    print(f"  Unique valid compounds: {len(df)}")
    
    scaffolds = []
    valid_indices = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Scaffolds"):
        smiles = row['canonical_smiles']
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold_smiles = Chem.MolToSmiles(scaffold_mol)
                scaffolds.append(scaffold_smiles)
                valid_indices.append(idx)
        except:
            pass
            
    df_clean = df.loc[valid_indices].copy()
    df_clean['murcko_scaffold'] = scaffolds
    
    # Filter out empty scaffolds (e.g. linear molecules with no rings)
    df_clean = df_clean[df_clean['murcko_scaffold'] != '']
    
    print(f"  Compounds with valid scaffolds: {len(df_clean)}")
    
    df_clean.to_csv(output_file, index=False)
    print(f"✅ Saved clean data to {output_file}")
    
    return df_clean

def analyze_scaffolds(df_clean, target_name):
    print(f"\n[3] Analyzing Scaffolds for {target_name}...")
    scaffold_counts = df_clean['murcko_scaffold'].value_counts()
    k = len(scaffold_counts)
    print(f"  Total unique scaffolds (k): {k}")
    
    top_10 = scaffold_counts.head(10)
    print("  Top 10 scaffolds:")
    for scaf, count in top_10.items():
        print(f"    {scaf}: {count}")
        
    return k

def main():
    os.makedirs('data', exist_ok=True)
    os.makedirs('docs', exist_ok=True)
    
    # 1. AR (Androgen Receptor) Data Pipeline
    ar_raw_file = 'data/chembl_ar_raw_v2.csv'
    if not os.path.exists(ar_raw_file):
        df_ar_raw = download_chembl_target('CHEMBL1871', ar_raw_file)
    else:
        df_ar_raw = pd.read_csv(ar_raw_file)
        
    ar_clean_file = 'data/ar_with_scaffolds_v2.csv'
    df_ar_clean = clean_and_extract_scaffolds(df_ar_raw, ar_clean_file)
    
    if df_ar_clean is not None:
        k_ar = analyze_scaffolds(df_ar_clean, "AR")
        
    # 2. PSMA Data Pipeline
    psma_raw_file = 'data/chembl_psma_raw_v2.csv'
    if not os.path.exists(psma_raw_file):
        df_psma_raw = download_chembl_target('CHEMBL2258', psma_raw_file)
    else:
        df_psma_raw = pd.read_csv(psma_raw_file)
        
    psma_clean_file = 'data/psma_with_scaffolds_v2.csv'
    df_psma_clean = clean_and_extract_scaffolds(df_psma_raw, psma_clean_file)
    
    if df_psma_clean is not None:
        k_psma = analyze_scaffolds(df_psma_clean, "PSMA")
        
    # Write to data status doc
    with open('docs/data_status_v2.md', 'w') as f:
        f.write("# CHEM-PARETO Data Status (Phase 0 Corrected)\n\n")
        f.write("## Targets\n")
        f.write(f"- AR (CHEMBL1871): {len(df_ar_clean)} valid compounds, {k_ar} unique scaffolds.\n")
        if df_psma_clean is not None:
            f.write(f"- PSMA (CHEMBL2258): {len(df_psma_clean)} valid compounds, {k_psma} unique scaffolds.\n")

if __name__ == '__main__':
    main()
