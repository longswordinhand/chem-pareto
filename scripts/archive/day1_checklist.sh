#!/bin/bash
echo "=== Day 1 Checkpoint ==="
echo "Date: $(date)"

echo ""
echo "1. H100 基准测试："
ls -lh docs/h100_benchmark.md 2>/dev/null && echo "   ✅ 完成" || echo "   ❌ 缺失"

echo ""
echo "2. 数据文件："
# 检查 AR 数据（接受多种文件名）
if [ -f data/ar_merged.csv ] || [ -f data/chembl_ar_clean.csv ] || [ -f data/chembl206_clean.csv ]; then
    echo "   ✅ AR 数据存在"
    ls -lh data/*ar* data/*206* 2>/dev/null | head -2
else
    echo "   ❌ AR 数据缺失"
fi

# 检查 PSMA 数据
if [ -f data/chembl_psma_clean.csv ] || [ -f data/chembl2424_clean.csv ] || [ -f data/chembl_psma_raw.csv ]; then
    echo "   ✅ PSMA 数据存在"
    ls -lh data/*psma* data/*2424* 2>/dev/null | head -2
else
    echo "   ❌ PSMA 数据缺失"
fi

echo ""
echo "3. 数据报告："
ls -lh docs/data_report.md 2>/dev/null && echo "   ✅ 完成" || echo "   ❌ 缺失"

echo ""
echo "4. 骨架分析："
if [ -f data/ar_with_scaffolds.csv ]; then
    size=$(ls -lh data/ar_with_scaffolds.csv | awk '{print $5}')
    echo "   ✅ 完成 ($size)"
    k=$(python -c "import pandas as pd; df=pd.read_csv('data/ar_with_scaffolds.csv'); print(df['murcko_scaffold'].nunique() if 'murcko_scaffold' in df.columns else 'N/A')" 2>/dev/null)
    echo "   k (骨架数量) = $k"
else
    echo "   ❌ 缺失"
fi

echo ""
echo "5. 关键数字："
if [ -f docs/key_parameters.txt ]; then
    echo "   ✅ 已记录"
    cat docs/key_parameters.txt
elif [ -f scripts/env_vars.sh ]; then
    echo "   ✅ 已记录 (env_vars.sh)"
    cat scripts/env_vars.sh
else
    echo "   ❌ 待记录"
fi

echo ""
echo "=== End Checkpoint ==="
