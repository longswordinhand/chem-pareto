#!/usr/bin/env python3
"""
CHEM-PARETO Day 1: 数据获取与清洗（修复版）
ChEMBL API 返回 XML 问题修复
"""
import requests
import pandas as pd
import xml.etree.ElementTree as ET
from io import StringIO
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time

# 创建目录
for d in ['data', 'docs', 'figures', 'logs']:
    os.makedirs(d, exist_ok=True)

def download_chembl_json(target_id, target_name, output_file):
    """使用 JSON API 下载（更可靠）"""
    print(f"\n{'='*60}")
    print(f"下载 {target_name} (target_id={target_id})")
    print(f"{'='*60}")
    
    # ChEMBL JSON API
    url = f"https://www.ebi.ac.uk/chembl/api/data/activity.json"
    params = {
        'target_chembl_id': target_id,
        'pchembl_value__gt': 5,
        'limit': 10000
    }
    
    try:
        print(f"请求 URL: {url}")
        print(f"参数: {params}")
        
        headers = {
            'Accept': 'application/json',
            'User-Agent': 'CHEM-PARETO/1.0'
        }
        
        response = requests.get(url, params=params, headers=headers, timeout=300)
        print(f"状态码: {response.status_code}")
        print(f"Content-Type: {response.headers.get('content-type', 'unknown')}")
        
        if response.status_code == 200:
            data = response.json()
            activities = data.get('activities', [])
            print(f"✅ 下载成功: {len(activities)} 条记录")
            
            # 转换为 DataFrame
            df = pd.DataFrame(activities)
            print(f"列名: {df.columns.tolist()[:10]}...")
            
            df.to_csv(output_file, index=False)
            print(f"✅ 保存到: {output_file}")
            return df
        else:
            print(f"❌ 下载失败: HTTP {response.status_code}")
            print(f"响应: {response.text[:500]}")
            return None
    except Exception as e:
        print(f"❌ 异常: {e}")
        import traceback
        traceback.print_exc()
        return None

def download_chembl_alternative(target_id, target_name, output_file):
    """备选方案：直接下载完整数据集"""
    print(f"\n{'='*60}")
    print(f"备选下载 {target_name}")
    print(f"{'='*60}")
    
    # 备选 1：使用 ChEMBL 的 TSV 下载
    url = f"https://www.ebi.ac.uk/chembl/api/data/activity.tsv"
    params = {
        'target_chembl_id': target_id,
        'pchembl_value__gt': 5,
        'limit': 10000
    }
    
    try:
        response = requests.get(url, params=params, timeout=300)
        if response.status_code == 200:
            df = pd.read_csv(StringIO(response.text), sep='\t')
            print(f"✅ TSV 下载成功: {len(df)} 条记录")
            df.to_csv(output_file, index=False)
            return df
    except:
        pass
    
    # 备选 2：使用预编译的数据集（从 ChEMBL 官网下载）
    print("尝试从备用源下载...")
    backup_urls = [
        f"https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_33_chemreps.txt.gz",
    ]
    
    print("❌ 所有下载方式失败")
    print("请手动从 https://www.ebi.ac.uk/chembl/g/#browse/activities 下载数据")
    return None

def clean_data(df, source_name):
    """清洗数据"""
    print(f"\n{'='*60}")
    print(f"清洗 {source_name} 数据")
    print(f"{'='*60}")
    print(f"原始数量: {len(df)}")
    print(f"列名: {df.columns.tolist()}")
    
    # 找到 SMILES 列（可能有不同名称）
    smiles_col = None
    for col in ['canonical_smiles', 'smiles', 'canonicalSmiles', 'molecule_smiles']:
        if col in df.columns:
            smiles_col = col
            break
    
    if smiles_col is None:
        print("❌ 找不到 SMILES 列！")
        print("可用列:", df.columns.tolist())
        # 尝试从其他列构建
        return pd.DataFrame()
    
    print(f"使用 SMILES 列: {smiles_col}")
    df['canonical_smiles'] = df[smiles_col]
    
    # 找到活性列
    activity_col = None
    for col in ['pchembl_value', 'pchemblValue', 'activity_value', 'standard_value']:
        if col in df.columns:
            activity_col = col
            break
    
    if activity_col:
        print(f"使用活性列: {activity_col}")
        df['pchembl_value'] = pd.to_numeric(df[activity_col], errors='coerce')
    
    # 去除重复
    df = df.drop_duplicates(subset=['canonical_smiles'], keep='first')
    print(f"去重后: {len(df)}")
    
    # 去除无效 SMILES
    valid_mask = []
    for smi in df['canonical_smiles'].astype(str):
        try:
            mol = Chem.MolFromSmiles(smi)
            valid_mask.append(mol is not None)
        except:
            valid_mask.append(False)
    
    df = df[valid_mask].copy()
    print(f"去除无效后: {len(df)}")
    
    # 标准化
    canonical_smiles = []
    for smi in df['canonical_smiles'].astype(str):
        try:
            mol = Chem.MolFromSmiles(smi)
            canonical_smiles.append(Chem.MolToSmiles(mol, isomericSmiles=False))
        except:
            canonical_smiles.append(None)
    
    df['canonical_smiles'] = canonical_smiles
    df = df.dropna(subset=['canonical_smiles'])
    print(f"标准化后: {len(df)}")
    
    return df

def extract_scaffolds(df):
    """提取 Murcko 骨架"""
    print(f"\n{'='*60}")
    print("提取 Murcko 骨架")
    print(f"{'='*60}")
    
    scaffolds = []
    for smi in df['canonical_smiles']:
        try:
            mol = Chem.MolFromSmiles(smi)
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            scaffold_smi = Chem.MolToSmiles(scaffold)
            scaffolds.append(scaffold_smi)
        except:
            scaffolds.append(None)
    
    df['murcko_scaffold'] = scaffolds
    df = df.dropna(subset=['murcko_scaffold'])
    
    k = df['murcko_scaffold'].nunique()
    print(f"✅ 唯一骨架数量 k = {k}")
    print(f"\nTop-10 骨架:")
    print(df['murcko_scaffold'].value_counts().head(10))
    
    return df, k

def generate_report(df, k, output_file):
    """生成报告"""
    print(f"\n{'='*60}")
    print("生成数据报告")
    print(f"{'='*60}")
    
    # 计算分子属性
    mws = []
    logps = []
    hbds = []
    hbas = []
    for smi in df['canonical_smiles']:
        try:
            mol = Chem.MolFromSmiles(smi)
            mws.append(Descriptors.MolWt(mol))
            logps.append(Descriptors.MolLogP(mol))
            hbds.append(rdMolDescriptors.CalcNumHBD(mol))
            hbas.append(rdMolDescriptors.CalcNumHBA(mol))
        except:
            mws.append(None)
            logps.append(None)
            hbds.append(None)
            hbas.append(None)
    
    report = f"""# CHEM-PARETO Day 1 数据报告

## 数据集统计
- 化合物总数: {len(df)}
- 唯一骨架数 k: {k}
- 平均 pIC50: {df['pchembl_value'].mean():.2f}
- pIC50 中位数: {df['pchembl_value'].median():.2f}
- pIC50 范围: [{df['pchembl_value'].min():.2f}, {df['pchembl_value'].max():.2f}]

## 分子属性统计
- 平均分子量: {pd.Series(mws).mean():.1f}
- 平均 LogP: {pd.Series(logps).mean():.2f}
- 平均 HBD: {pd.Series(hbds).mean():.1f}
- 平均 HBA: {pd.Series(hbas).mean():.1f}

## 骨架分布 (Top-10)
{df['murcko_scaffold'].value_counts().head(10).to_string()}

## 关键参数（用于定理 2）
- d (隐空间维度): 64 (预设)
- k (骨架数量): {k}
- ε (目标精度): 0.1

## GPU 信息
- 设备: H100 NVL (MIG 3g.47gb)
- 有效显存: 47GB
- 需要调整: batch_size=2, gradient_accumulation=8

## 下一步
- Day 2: VAE 训练（需要配置 MIG CUDA）
"""
    
    with open(output_file, 'w') as f:
        f.write(report)
    print(f"✅ 报告已保存: {output_file}")

def plot_distributions(df):
    """绘制分布图"""
    print(f"\n{'='*60}")
    print("绘制分布图")
    print(f"{'='*60}")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # pIC50 分布
    axes[0,0].hist(df['pchembl_value'], bins=50, edgecolor='black', alpha=0.7)
    axes[0,0].set_xlabel('pIC50', fontsize=12)
    axes[0,0].set_ylabel('Count', fontsize=12)
    axes[0,0].set_title('pIC50 Distribution', fontsize=14)
    axes[0,0].axvline(df['pchembl_value'].mean(), color='r', linestyle='--', 
                      label=f'Mean={df["pchembl_value"].mean():.2f}')
    axes[0,0].legend()
    
    # MW 分布
    mws = [Descriptors.MolWt(Chem.MolFromSmiles(smi)) for smi in df['canonical_smiles']]
    axes[0,1].hist(mws, bins=50, edgecolor='black', alpha=0.7, color='green')
    axes[0,1].set_xlabel('Molecular Weight', fontsize=12)
    axes[0,1].set_ylabel('Count', fontsize=12)
    axes[0,1].set_title('Molecular Weight Distribution', fontsize=14)
    
    # LogP 分布
    logps = [Descriptors.MolLogP(Chem.MolFromSmiles(smi)) for smi in df['canonical_smiles']]
    axes[1,0].hist(logps, bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[1,0].set_xlabel('LogP', fontsize=12)
    axes[1,0].set_ylabel('Count', fontsize=12)
    axes[1,0].set_title('LogP Distribution', fontsize=14)
    
    # 骨架频率 Top-15
    scaffold_counts = df['murcko_scaffold'].value_counts().head(15)
    y_pos = range(len(scaffold_counts))
    axes[1,1].barh(y_pos, scaffold_counts.values, color='purple', alpha=0.7)
    axes[1,1].set_yticks(y_pos)
    axes[1,1].set_yticklabels([s[:25] + '...' if len(s) > 25 else s for s in scaffold_counts.index], fontsize=8)
    axes[1,1].set_xlabel('Count', fontsize=12)
    axes[1,1].set_title('Top-15 Scaffold Frequency', fontsize=14)
    axes[1,1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('figures/data_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✅ 图表已保存: figures/data_distribution.png")

# 主流程
if __name__ == '__main__':
    print(f"\n{'#'*60}")
    print("# CHEM-PARETO Day 1: 数据获取与清洗")
    print(f"{'#'*60}")
    print(f"时间: {pd.Timestamp.now()}")
    print(f"模式: 纯 CPU（无需 GPU）")
    print(f"GPU: H100 NVL (MIG 3g.47gb) - 47GB 显存")
    
    # 尝试 JSON API
    df_ar = download_chembl_json('CHEMBL206', 'AR (Androgen Receptor)', 'data/chembl_ar_raw.csv')
    
    # 如果失败，尝试备选
    if df_ar is None or len(df_ar) == 0:
        print("\nJSON API 失败，尝试备选方案...")
        df_ar = download_chembl_alternative('CHEMBL206', 'AR', 'data/chembl_ar_raw.csv')
    
    if df_ar is not None and len(df_ar) > 0:
        # 清洗
        df_clean = clean_data(df_ar, 'AR')
        
        if len(df_clean) > 0:
            # 提取骨架
            df_scaffold, k = extract_scaffolds(df_clean)
            
            # 保存
            df_scaffold.to_csv('data/ar_with_scaffolds.csv', index=False)
            print(f"\n✅ 数据已保存: data/ar_with_scaffolds.csv ({len(df_scaffold)} 行)")
            
            # 生成报告
            generate_report(df_scaffold, k, 'docs/data_report.md')
            
            # 绘图
            plot_distributions(df_scaffold)
            
            # 保存关键参数
            with open('scripts/env_vars.sh', 'w') as f:
                f.write(f'export SCAFFOLD_K={k}\\n')
                f.write(f'export LATENT_DIM=64\\n')
                f.write(f'export DATA_SIZE={len(df_scaffold)}\\n')
                f.write(f'export GPU_TYPE="H100_MIG_47GB"\\n')
            os.chmod('scripts/env_vars.sh', 0o755)
            print(f"\n✅ 环境变量已保存: scripts/env_vars.sh")
            
            print(f"\n{'#'*60}")
            print("# ?? Day 1 完成！关键数字:")
            print(f"#   k (骨架数量) = {k}")
            print(f"#   N (化合物数量) = {len(df_scaffold)}")
            print(f"#   平均 pIC50 = {df_scaffold['pchembl_value'].mean():.2f}")
            print(f"#   GPU: H100 MIG 47GB (batch_size 需调整为 2)")
            print(f"{'#'*60}")
        else:
            print("❌ 清洗后数据为空")
    else:
        print("❌ 所有下载方式失败")
        print("\n?? 备选方案:")
        print("1. 手动从 https://www.ebi.ac.uk/chembl/g/#browse/activities 下载")
        print("2. 使用 BindingDB: https://www.bindingdb.org/bind/index.jsp")
        print("3. 使用示例数据集开始（后续替换为真实数据）")
