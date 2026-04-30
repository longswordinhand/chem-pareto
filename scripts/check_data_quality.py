#!/usr/bin/env python3
"""
CHEM-PARETO 数据集质量检查脚本
检查 AR、PSMA 和 BindingDB 数据集的完整性和正确性
"""
import os
import sys
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from collections import Counter
import json
from datetime import datetime

def print_header(title):
    """打印格式化标题"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def check_file_exists(filepath, description):
    """检查文件是否存在"""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        print(f"  ✅ {description}: {filepath} ({size:,} bytes)")
        return True
    else:
        print(f"  ❌ {description}: {filepath} 不存在")
        return False

def check_dataframe_quality(df, name, expected_columns=None):
    """检查 DataFrame 质量"""
    issues = []
    warnings = []
    
    print(f"\n  ?? {name} 数据集统计:")
    print(f"     行数: {len(df):,}")
    print(f"     列数: {len(df.columns)}")
    print(f"     列名: {', '.join(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}")
    
    # 检查空值
    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0]
    if len(null_cols) > 0:
        warnings.append(f"发现 {len(null_cols)} 列有空值")
        for col, count in null_cols.items():
            print(f"     ⚠️ {col}: {count:,} 个空值 ({count/len(df)*100:.1f}%)")
    
    # 检查重复行
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        warnings.append(f"发现 {duplicates} 行重复")
        print(f"     ⚠️ 重复行: {duplicates}")
    
    # 检查 SMILES 列
    smiles_col = None
    for col in ['canonical_smiles', 'smiles', 'canonicalSmiles', 'molecule_smiles']:
        if col in df.columns:
            smiles_col = col
            break
    
    if smiles_col:
        # 测试 SMILES 有效性
        valid_count = 0
        invalid_smiles = []
        for idx, smi in enumerate(df[smiles_col].head(100)):
            if isinstance(smi, str):
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    valid_count += 1
                else:
                    invalid_smiles.append(smi[:50])
            else:
                invalid_smiles.append(str(smi)[:50])
        
        valid_rate = valid_count / min(100, len(df)) * 100
        if valid_rate < 95:
            issues.append(f"SMILES 有效率偏低: {valid_rate:.1f}%")
            print(f"     ❌ SMILES 有效率: {valid_rate:.1f}% (前100个)")
            if invalid_smiles:
                print(f"     无效示例: {invalid_smiles[:3]}")
        else:
            print(f"     ✅ SMILES 有效率: {valid_rate:.1f}% (前100个)")
    else:
        issues.append("未找到 SMILES 列")
        print(f"     ❌ 未找到 SMILES 列，可用列: {df.columns.tolist()}")
    
    # 检查活性列
    activity_col = None
    for col in ['pchembl_value', 'pchemblValue', 'standard_value', 'activity_value']:
        if col in df.columns:
            activity_col = col
            break
    
    if activity_col:
        activity_vals = pd.to_numeric(df[activity_col], errors='coerce')
        valid_activity = activity_vals.dropna()
        if len(valid_activity) > 0:
            print(f"     ?? {activity_col} 范围: [{valid_activity.min():.2f}, {valid_activity.max():.2f}]")
            print(f"     ?? 均值: {valid_activity.mean():.2f}, 中位数: {valid_activity.median():.2f}")
        else:
            warnings.append(f"活性列 {activity_col} 无有效数值")
    else:
        warnings.append("未找到活性列")
    
    return issues, warnings

def check_ar_data(filepath):
    """检查 AR 数据"""
    print_header("1. AR (Androgen Receptor) 数据集检查")
    
    if not os.path.exists(filepath):
        print(f"  ❌ 文件不存在: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    issues, warnings = check_dataframe_quality(df, "AR")
    
    # 检查骨架（如果有 SMILES）
    if 'canonical_smiles' in df.columns:
        print("\n  ?? 骨架分析:")
        scaffolds = []
        for smi in df['canonical_smiles'].dropna().head(500):
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    from rdkit.Chem.Scaffolds import MurckoScaffold
                    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
                    scaffolds.append(Chem.MolToSmiles(scaffold))
            except:
                continue
        
        if scaffolds:
            unique_scaffolds = len(set(scaffolds))
            print(f"     样本骨架数: {unique_scaffolds} (基于前500个)")
            # Top scaffold
            scaffold_counts = Counter(scaffolds)
            top_scaffold = scaffold_counts.most_common(1)[0]
            print(f"     最常见骨架: {top_scaffold[0][:50]}... ({top_scaffold[1]}次)")
    
    # 总结
    print(f"\n  ?? AR 数据总结:")
    print(f"     状态: {'✅ 通过' if not issues else '❌ 有问题'}")
    if warnings:
        print(f"     警告: {len(warnings)} 个")
    if issues:
        print(f"     问题: {', '.join(issues)}")
    
    return {'df': df, 'issues': issues, 'warnings': warnings}

def check_psma_data(filepath):
    """检查 PSMA 数据"""
    print_header("2. PSMA (Prostate Specific Membrane Antigen) 数据集检查")
    
    if not os.path.exists(filepath):
        print(f"  ❌ 文件不存在: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    issues, warnings = check_dataframe_quality(df, "PSMA")
    
    print(f"\n  ?? PSMA 数据总结:")
    print(f"     状态: {'✅ 通过' if not issues else '❌ 有问题'}")
    
    return {'df': df, 'issues': issues, 'warnings': warnings}

def check_bindingdb_data(filepath):
    """检查 BindingDB 数据"""
    print_header("3. BindingDB 补充数据集检查")
    
    if not os.path.exists(filepath):
        print(f"  ❌ 文件不存在: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    issues, warnings = check_dataframe_quality(df, "BindingDB")
    
    print(f"\n  ?? BindingDB 数据总结:")
    print(f"     状态: {'✅ 通过' if not issues else '❌ 有问题'}")
    
    return {'df': df, 'issues': issues, 'warnings': warnings}

def check_merged_data(filepath):
    """检查合并后的 AR 数据"""
    print_header("4. 合并 AR 数据集检查")
    
    if not os.path.exists(filepath):
        print(f"  ❌ 文件不存在: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    
    # 基本统计
    print(f"\n  ?? 合并数据集统计:")
    print(f"     总化合物数: {len(df):,}")
    
    # 检查是否包含骨架列
    if 'murcko_scaffold' in df.columns:
        n_scaffolds = df['murcko_scaffold'].nunique()
        print(f"     唯一骨架数: {n_scaffolds:,}")
        
        # 保存关键参数
        with open('docs/key_parameters.txt', 'w') as f:
            f.write(f"# CHEM-PARETO 关键参数\n")
            f.write(f"# 生成时间: {datetime.now()}\n\n")
            f.write(f"k (骨架数量) = {n_scaffolds}\n")
            f.write(f"N (化合物数量) = {len(df)}\n")
            f.write(f"latent_dim = 64 (预设)\n")
            f.write(f"epsilon = 0.1 (预设)\n")
        print(f"\n  ✅ 关键参数已保存到 docs/key_parameters.txt")
        print(f"     k = {n_scaffolds}")
    
    # 分子属性统计
    if 'canonical_smiles' in df.columns:
        print("\n  ?? 分子属性统计 (基于前1000个):")
        mws, logps, hbds, hbas = [], [], [], []
        
        for smi in df['canonical_smiles'].dropna().head(1000):
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    mws.append(Descriptors.MolWt(mol))
                    logps.append(Descriptors.MolLogP(mol))
                    hbds.append(rdMolDescriptors.CalcNumHBD(mol))
                    hbas.append(rdMolDescriptors.CalcNumHBA(mol))
            except:
                continue
        
        if mws:
            print(f"     分子量: mean={np.mean(mws):.1f}, std={np.std(mws):.1f}, range=[{np.min(mws):.1f}, {np.max(mws):.1f}]")
            print(f"     LogP: mean={np.mean(logps):.2f}, std={np.std(logps):.2f}")
            print(f"     HBD: mean={np.mean(hbds):.1f}, max={np.max(hbds)}")
            print(f"     HBA: mean={np.mean(hbas):.1f}, max={np.max(hbas)}")
    
    return df

def generate_report(results):
    """生成综合报告"""
    print_header("5. 综合评估报告")
    
    all_passed = True
    total_compounds = 0
    
    for name, result in results.items():
        if result and isinstance(result, dict):
            status = "✅ 通过" if not result.get('issues') else "❌ 有问题"
            print(f"  {status} {name}: {result.get('df', pd.DataFrame()).shape[0]:,} 条记录")
            if result.get('issues'):
                all_passed = False
                print(f"     问题: {', '.join(result['issues'])}")
            total_compounds += result.get('df', pd.DataFrame()).shape[0]
        elif result is not None and hasattr(result, 'shape'):
            print(f"  ?? 合并数据: {result.shape[0]:,} 条记录")
            total_compounds = result.shape[0]
    
    print(f"\n  ?? 总计化合物数: {total_compounds:,}")
    
    # 建议
    print("\n  ?? 建议:")
    if total_compounds < 1000:
        print("     ⚠️ 化合物数量较少 (<1000)，建议补充更多数据来源")
    elif total_compounds < 5000:
        print("     ✅ 数据量适中，可进行 VAE 训练")
    else:
        print("     ✅ 数据量充足，适合深度学习")
    
    if all_passed:
        print("     ✅ 所有检查通过，可以进入 Day 2")
    else:
        print("     ⚠️ 存在问题，请检查上述错误并修复")
    
    return all_passed

def main():
    print("=" * 70)
    print("  CHEM-PARETO 数据集质量检查")
    print(f"  执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 定义文件路径
    data_dir = "data"
    files = {
        'AR': os.path.join(data_dir, 'chembl_ar_raw.csv'),
        'AR_clean': os.path.join(data_dir, 'chembl_ar_clean.csv'),
        'PSMA': os.path.join(data_dir, 'chembl_psma_raw.csv'),
        'PSMA_clean': os.path.join(data_dir, 'chembl_psma_clean.csv'),
        'BindingDB': os.path.join(data_dir, 'bindingdb_ar_raw.csv'),
        'Merged': os.path.join(data_dir, 'ar_merged.csv'),
        'WithScaffolds': os.path.join(data_dir, 'ar_with_scaffolds.csv')
    }
    
    # 检查每个文件
    results = {}
    
    # AR 原始数据
    if os.path.exists(files['AR']):
        results['AR'] = check_ar_data(files['AR'])
    else:
        print(f"\n⚠️ AR 原始数据不存在，尝试检查清洗后数据...")
        if os.path.exists(files['AR_clean']):
            results['AR'] = check_ar_data(files['AR_clean'])
        else:
            print("❌ AR 数据完全缺失")
    
    # PSMA 数据
    if os.path.exists(files['PSMA']):
        results['PSMA'] = check_psma_data(files['PSMA'])
    elif os.path.exists(files['PSMA_clean']):
        results['PSMA'] = check_psma_data(files['PSMA_clean'])
    else:
        print("\n⚠️ PSMA 数据不存在")
    
    # BindingDB 数据（可选）
    if os.path.exists(files['BindingDB']):
        results['BindingDB'] = check_bindingdb_data(files['BindingDB'])
    
    # 合并数据
    if os.path.exists(files['WithScaffolds']):
        df_merged = check_merged_data(files['WithScaffolds'])
        results['WithScaffolds'] = df_merged
    elif os.path.exists(files['Merged']):
        df_merged = check_merged_data(files['Merged'])
        results['Merged'] = df_merged
    else:
        print("\n❌ 合并数据不存在")
    
    # 生成报告
    all_passed = generate_report(results)
    
    # 保存报告
    report = {
        'timestamp': datetime.now().isoformat(),
        'files_checked': list(files.keys()),
        'all_passed': all_passed,
        'results': {
            name: {
                'shape': list(result.get('df', pd.DataFrame()).shape) if isinstance(result, dict) and result.get('df') is not None else None,
                'issues': result.get('issues', []) if isinstance(result, dict) else []
            } for name, result in results.items() if result
        }
    }
    
    with open('docs/data_quality_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n  ?? 详细报告已保存: docs/data_quality_report.json")
    
    # 返回状态码
    return 0 if all_passed else 1

if __name__ == '__main__':
    sys.exit(main())
