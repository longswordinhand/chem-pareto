#!/usr/bin/env python3
"""
手动下载 ChEMBL 数据（备用，如果 OpenCode 失败）
"""
import requests
import pandas as pd
from io import StringIO

def download_chembl(target_chembl_id, output_file):
    url = "https://www.ebi.ac.uk/chembl/api/data/activity.csv"
    params = {
        'target_chembl_id': target_chembl_id,
        'pchembl_value__gt': 5,
        'standard_type__in': 'IC50,Ki,Kd',
        'limit': 10000
    }
    
    print(f"Downloading {target_chembl_id}...")
    response = requests.get(url, params=params, timeout=300)
    
    if response.status_code == 200:
        df = pd.read_csv(StringIO(response.text))
        df.to_csv(output_file, index=False)
        print(f"Saved {len(df)} records to {output_file}")
        return df
    else:
        print(f"Failed: {response.status_code}")
        return None

# AR: CHEMBL206
download_chembl('CHEMBL206', 'data/chembl_ar_raw.csv')
# PSMA: CHEMBL2424  
download_chembl('CHEMBL2424', 'data/chembl_psma_raw.csv')

print("Done!")
