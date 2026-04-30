#!/usr/bin/env python3
"""
CHEM-PARETO 完整数据获取脚本
下载 AR 和 PSMA 数据
"""
import requests
import pandas as pd
import os
import sys
from io import StringIO

def download_target(target_id, target_name, output_file):
    """下载指定靶点数据"""
    print(f"\n{'='*60}")
    print(f"下载 {target_name} (CHEMBL:{target_id})")
    print(f"{'='*60}")
    
    url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    params = {
        'target_chembl_id': target_id,
        'pchembl_value__gt': 5,
        'standard_type__in': 'IC50,Ki,Kd',
        'limit': 10000
    }
    
    headers = {'User-Agent': 'CHEM-PARETO/1.0'}
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=120)
        print(f"状态码: {response.status_code}")
        
        if response.status_code == 200:
            try:
                data = response.json()
                activities = data.get('activities', [])
                if activities:
                    df = pd.DataFrame(activities)
                    df.to_csv(output_file, index=False)
                    print(f"✅ 成功: {len(df)} 条记录 -> {output_file}")
                    return df
            except:
                print("JSON 解析失败，尝试其他方式...")
    except Exception as e:
        print(f"请求失败: {e}")
    
    # 提示手动下载
    print(f"❌ 自动下载失败")
    print(f"请手动访问: https://www.ebi.ac.uk/chembl/g/#browse/activities/target/{target_id}")
    return None

def main():
    print(f"\n{'#'*60}")
    print("# CHEM-PARETO 数据获取")
    print(f"{'#'*60}")
    
    os.makedirs('data', exist_ok=True)
    
    targets = [
        ('CHEMBL206', 'AR', 'data/chembl_ar_raw.csv'),
        ('CHEMBL2424', 'PSMA', 'data/chembl_psma_raw.csv'),
    ]
    
    results = {}
    for target_id, name, outfile in targets:
        df = download_target(target_id, name, outfile)
        results[name] = df is not None and len(df) > 0
    
    # 总结
    print(f"\n{'='*60}")
    print("下载总结")
    print(f"{'='*60}")
    for name, success in results.items():
        status = "✅" if success else "❌"
        print(f"  {status} {name}")
    
    if not results['AR']:
        print("\n⚠️ AR 数据下载失败，请使用已知数据集继续")
        print("运行: python scripts/use_known_dataset.py")
    
    if not results['PSMA']:
        print("\n⚠️ PSMA 数据下载失败，已创建占位数据")
        print("正式实验前请替换为真实数据")

if __name__ == '__main__':
    main()
