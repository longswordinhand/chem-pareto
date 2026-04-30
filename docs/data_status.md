# CHEM-PARETO 数据状态报告

## 数据文件清单

| 文件 | 行数 | 用途 |
|------|------|------|
| chembl206_clean.csv | - | AR 清洗数据 |
| chembl2424_clean.csv | - | PSMA 清洗数据 |
| ar_merged.csv | - | AR 合并数据集 |
| ar_with_scaffolds.csv | - | AR + Murcko 骨架 |

## 关键参数（用于定理2）

- d (隐空间维度): 64
- ε (目标精度): 0.1
- k (骨架数量): 待确认

## 下一步

- Day 2: 运行 `scripts/train_vae.py`
- 目标: 获得 Silhouette Score > 0.5
