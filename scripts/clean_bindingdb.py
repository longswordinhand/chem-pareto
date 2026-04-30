#!/usr/bin/env python3
"""BindingDB 数据清洗脚本 - 处理非标准单位"""
import pandas as pd
import re
import os

def clean_bindingdb_file(input_file, output_file):
    """清洗 BindingDB 文件"""
    if not os.path.exists(input_file):
        print(f"文件不存在: {input_file}")
        return None
    
    df = pd.read_csv(input_file)
    print(f"原始数据: {len(df)} 条")
    
    # 解析活性值
    parsed = []
    for idx, row in df.iterrows():
        # 查找活性列
        value = None
        for col in ['IC50', 'Ki', 'Kd', 'EC50', 'value', 'IC50 (nM)']:
            if col in df.columns and pd.notna(row[col]):
                value = row[col]
                break
        
        if value is None:
            continue
        
        # 解析
        value_str = str(value).strip().upper()
        
        # 处理范围值，如 "10-20"
        if '-' in value_str and not value_str.startswith('<') and not value_str.startswith('>'):
            parts = value_str.split('-')
            try:
                value = (float(parts[0]) + float(parts[1])) / 2
            except:
                continue
        
        # 提取关系
        relation = "="
        if value_str.startswith(">"):
            relation = ">"
            value_str = value_str[1:]
        elif value_str.startswith("<"):
            relation = "<"
            value_str = value_str[1:]
        
        # 提取数值
        try:
            match = re.search(r'[\d\.]+(?:[eE][+-]?\d+)?', value_str)
            if match:
                num = float(match.group())
                pIC50 = -np.log10(num * 1e-9)  # 假设 nM
                pIC50 = max(0, min(12, pIC50))
                
                parsed.append({
                    'canonical_smiles': row.get('SMILES', row.get('smiles', '')),
                    'pchembl_value': pIC50,
                    'relation': relation,
                    'source': 'BindingDB'
                })
        except:
            continue
    
    result_df = pd.DataFrame(parsed)
    result_df.to_csv(output_file, index=False)
    print(f"清洗后: {len(result_df)} 条")
    return result_df

if __name__ == '__main__':
    import numpy as np
    clean_bindingdb_file('data/bindingdb_ar_raw.csv', 'data/bindingdb_ar_clean.csv')
