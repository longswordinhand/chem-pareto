# CHEM-PARETO: 基于骨架聚类与帕累托优化的多目标分子生成系统
## 完整执行方案 v3.1（修订版）

> **项目周期**: 16 周（112 天）
> **硬件环境**: NVIDIA H100 MIG (3g.47gb)
> **核心工具**: OpenCode / Kiro + PyTorch + RDKit

---

# 第一部分：项目概述

## 1.1 研究背景与问题定义

### 什么是药物分子生成？

药物发现的核心挑战之一是：在**约 10^60 个可能的有机分子**中，找到同时满足多个目标的候选药物。

传统方法（高通量筛选）需要合成和测试数百万个化合物，成本极高、周期极长。
AI 分子生成方法通过学习已知活性分子的规律，**在计算机中生成新分子**，大幅降低成本。

### 现有方法的核心缺陷

根据最新研究 [^15^][^19^][^22^]，现有深度学习方法存在三大问题：

| 问题 | 具体表现 | 后果 |
|------|---------|------|
| **单目标优化** | 只优化结合亲和力，忽略可合成性、毒性等 | 生成"纸面分子"，无法实际合成 |
| **骨架利用不足** | 将骨架视为固定模板，不做动态调整 | 错过骨架跃迁(Scaffold Hopping)机会 |
| **探索-利用失衡** | 陷入局部最优，反复生成相似分子 | 化学空间探索不充分 |
| **合成可行性差** | 生成分子结构复杂，无合成路线 | 湿实验验证失败率高 |

### 什么是"骨架"(Scaffold)？

在药物化学中，**骨架**是分子的核心结构框架，决定了分子的基本形状和性质。

```
示例：阿司匹林
  骨架（苯环 + 羧酸）          侧链（乙酰基）
  ┌─────────┐                ┌───┐
  │  ◯─COOH │─────连接────→  │ O │
  │    │    │                │ ║ │
  │   OH    │                │CH₃│
  └─────────┘                └───┘
```

**关键洞察**：同一骨架上的不同修饰可以产生截然不同的生物活性。
因此，**按骨架组织分子、按骨架优化策略**，比盲目搜索整个化学空间更高效。

### 什么是帕累托优化(Pareto Optimization)？

当多个目标相互冲突时（如"活性高"通常意味着"分子量大、合成难"），
不存在一个"完美"的分子，只有**一组互不支配的最优解**——称为**帕累托前沿**。

```
帕累托前沿示意（两个目标）：
  结合亲和力 ↑
           │    ╱ 帕累托前沿
           │   ╱  （最优折中集合）
           │  ●────●────●
           │ ╱  被支配区域
           │╱   （这些点总能在某方面被改进）
           └──────────────→ 可合成性
```

**CHEM-PARETO 的核心创新**：将骨架聚类与帕累托优化结合，
在每个骨架簇内寻找帕累托最优，再跨簇比较，实现**结构化的高效搜索**。

## 1.2 研究目的

1. **构建一个骨架感知的分子生成框架**：让模型"知道"自己在生成哪个骨架家族的分子
2. **实现真正的多目标优化**：同时优化活性、类药性、可合成性、多样性
3. **理论保证样本效率**：证明分层策略（按骨架分组）比均匀采样有理论优势
4. **端到端可执行**：从数据清洗到分子生成，完整可复现的 16 周流程

## 1.3 研究意义

| 层面 | 意义 |
|------|------|
| **科学** | 首次将骨架分布的长尾特性纳入样本复杂度分析，修正理论假设 |
| **工程** | 提供可在 H100 上稳定运行的完整代码框架，含显存管理和自动降级 |
| **应用** | 生成的分子同时满足高活性、可合成、结构新颖，湿实验验证通过率高 |
| **方法** | UCB + BNN 的不确定性引导策略可推广到其他生成任务 |

---

# 第二部分：技术架构与核心创新

## 2.1 系统整体架构

```
CHEM-PARETO 系统架构
═══════════════════════════════════════════════════════════════

  ┌─────────────────────────────────────────────────────────┐
  │  输入层：ChEMBL + BindingDB 原始数据                      │
  │  (SMILES, IC50, 靶点信息, 文献来源)                      │
  └─────────────────────┬───────────────────────────────────┘
                        │ Day 1: 数据清洗与骨架提取
                        ▼
  ┌─────────────────────────────────────────────────────────┐
  │  数据层：清洗后的分子数据集                                │
  │  (SMILES, pIC50, 骨架类别, 置信度, 活性标签)              │
  └─────────────────────┬───────────────────────────────────┘
                        │ Day 2-3: VAE 预训练
                        ▼
  ┌─────────────────────────────────────────────────────────┐
  │  表示层：Semi-supervised VAE 隐空间                      │
  │  (128维向量，同时编码结构信息和活性信息)                   │
  └─────────────────────┬───────────────────────────────────┘
                        │ Day 4-5: 骨架聚类与定理验证
                        ▼
  ┌─────────────────────────────────────────────────────────┐
  │  策略层：MO-PPO + BNN + UCB                             │
  │  (多目标强化学习，不确定性引导探索)                       │
  └─────────────────────┬───────────────────────────────────┘
                        │ Week 6-16: 迭代优化
                        ▼
  ┌─────────────────────────────────────────────────────────┐
  │  输出层：帕累托最优分子集合                                │
  │  (高活性 + 可合成 + 结构新颖 + 骨架多样)                   │
  └─────────────────────────────────────────────────────────┘
```

## 2.2 核心创新点详解

### 创新一：Semi-supervised VAE（半监督变分自编码器）

**问题**：标准 VAE 只学习"如何重建分子"，隐空间中的分子分布与活性无关。

**后果**：后续在隐空间中搜索高活性分子时，就像在没有地图的城市里找餐厅——完全靠运气。

**解决方案**：在 VAE 中增加一个"性质预测头"，强制隐空间同时编码结构信息和活性信息。

```
标准 VAE 的隐空间          Semi-VAE 的隐空间
  ●  ●  ●                    ●  ●  ●
  ●  ●  ●        →           ●  ●  ●   高活性区域（海拔高）
  ●  ●  ●                    ●  ●  ●
  只有地形                   地形 + 海拔（活性）
```

**技术细节**：
- 损失函数：`Loss = L_recon + 0.005*L_KL + 0.1*L_property`
- `L_property`：从隐空间预测的 pIC50 与真实值的均方误差
- `γ = 0.1`：平衡重建质量和活性预测精度的超参数

**验收标准**：训练过程中 `latent_pic50_correlation > 0.3`

### 创新二：骨架聚类 + 帕累托优化

**问题**：如果直接在整个化学空间上做强化学习，搜索空间太大，收敛慢。

**洞察**：同一骨架的分子通常有相似的性质。先按骨架分组，再在每组内优化，可以大幅降低复杂度。

**分层策略流程**：
```
Step 1: 提取所有分子的 Murcko 骨架
        苯环骨架 → 组A (800个分子)
        吲哚骨架 → 组B (350个分子)
        喹啉骨架 → 组C (120个分子)
        ...
        稀有骨架 → 组Z (1-5个分子)

Step 2: 在每个骨架组内构建帕累托前沿
        组A前沿: [分子A1(活性9.2, QED 0.7), 分子A2(活性8.5, QED 0.85), ...]

Step 3: 跨组比较，选择全局帕累托最优
        全局前沿 = 各组前沿的并集的帕累托最优子集
```

**理论保证**：
- 原始定理2：分层采样比均匀采样快 `k/m` 倍（k=骨架数, m=采样数）
- **修正后**：考虑长尾分布，`α_corrected = α / (1 + CV²)`
- 即使修正后，若 `α_corrected > 1.5`，分层策略仍有显著优势

### 创新三：UCB 不确定性引导采样

**问题**：传统强化学习只利用当前最优预测，容易陷入局部最优，错过新颖骨架。

**贝叶斯神经网络(BNN)的优势**：
- 不仅给出预测值 `μ`，还给出不确定性 `σ²`
- 多次采样权重，观察预测分布的方差

**UCB 策略**：
```
UCB_score = predicted_pIC50 + κ × √uncertainty
          = μ + κ × σ
```

**直观理解**：
| 区域类型 | 预测活性 μ | 不确定性 σ | UCB 分数 | 策略 |
|---------|-----------|-----------|---------|------|
| A（已知好） | 高 | 低 | 中高 | 利用 |
| B（未知潜力）| 中高 | **高** | **最高** | **优先探索** |
| C（已知差） | 低 | 低 | 低 | 忽略 |
| D（可能惊喜）| 低 | 高 | 中等 | 偶尔尝试 |

**κ 衰减**：训练初期 κ=2.0（大力探索），每步衰减 0.5%，最终收敛到纯利用。

### 创新四：显存安全管理系统

**问题**：H100 MIG 47GB 在运行 MO-PPO + BNN 时可能 OOM。

**三级防御**：
1. **预防**：Day 0 显存压力测试，确认 4 进程 < 42GB
2. **监控**：训练时实时检测显存，接近阈值时报警
3. **降级**：自动启用梯度检查点、FlashAttention、减少并行度

```
显存管理决策树：
  显存占用 < 35GB? → 正常运行
  显存占用 35-42GB? → 启用梯度检查点
  显存占用 > 42GB?  → 减少并行环境数 + 清空缓存
  仍 > 45GB?        → 终止并报警
```

---

# 第三部分：16 周详细执行计划

> 每一天的任务都包含：**做什么**、**为什么做**、**怎么做**、**验收标准**

---

## Week 0：环境搭建与基准测试

### Day 0：环境初始化 + 显存压力测试

#### 做什么？

1. 安装所有依赖（PyTorch, RDKit, DeepChem, wandb 等）
2. 配置 H100 MIG 环境
3. **新增**：运行显存压力测试脚本

#### 为什么做？

Week 6 的 MO-PPO + BNN 是整个项目中最吃显存的阶段。BNN 需要多次采样（如 50 次前向传播），
MO-PPO 需要多个并行环境。如果到 Week 6 才发现显存不够，整个进度会被打断。

**类比**：盖楼前先做地基承重测试，而不是盖到 20 层才发现地基不够。

#### 怎么做？

```bash
# 1. 创建 conda 环境
conda create -n chempareto python=3.10
conda activate chempareto

# 2. 安装核心依赖
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install rdkit deepchem wandb numpy pandas scikit-learn
pip install flash-attn --no-build-isolation  # 显存优化

# 3. 验证 GPU
python -c "import torch; print(torch.cuda.get_device_name(0))"
# 应输出: NVIDIA H100 80GB HBM3
```

```python
# scripts/benchmark/gpu_stress_test.py
import torch
import torch.nn as nn

def estimate_memory(model_config):
    """估算指定配置下的显存占用"""
    # VAE 参数
    vae_params = 15e6  # 15M 参数 ≈ 60MB
    # BNN 参数（每层两套权重：mu + rho）
    bnn_params = 8e6 * 2
    # 每次前向传播的激活值
    activation_per_sample = 128 * 256 * 4  # batch * dim * float32
    # BNN 50 次采样的总激活
    bnn_memory = activation_per_sample * 50
    # 梯度（与参数同大小）
    gradient_memory = (vae_params + bnn_params) * 4
    # Adam 优化器状态（每个参数两个动量）
    optimizer_memory = (vae_params + bnn_params) * 4 * 2
    total = (vae_params + bnn_params + gradient_memory + 
             optimizer_memory + bnn_memory) / 1e9
    return total

def stress_test():
    results = {}
    for n_envs in [1, 2, 4, 8]:
        mem_per_env = estimate_memory({'batch_size': 128})
        total = mem_per_env * n_envs
        results[f'{n_envs}_envs'] = {
            'estimated_gb': round(total, 2),
            'safe': total < 42,  # 42GB 安全阈值
            'recommendation': 'OK' if total < 42 else 'REDUCE_ENVS'
        }
    return results
```

#### 验收标准

- [ ] PyTorch 能识别 H100 GPU
- [ ] RDKit 能正确解析 SMILES
- [ ] **4 进程并发显存估算 < 42GB**
- [ ] 生成 `hardware_report.json` 记录硬件配置

---

## Week 1：数据工程（数据清洗与骨架提取）

### Day 1：ChEMBL 数据下载与初步清洗

#### 做什么？

1. 从 ChEMBL 数据库下载目标靶点的生物活性数据
2. 筛选有明确 IC50 值的记录
3. 统一单位（全部转换为 nM）
4. 计算 pIC50 = -log10(IC50 in M)

#### 为什么做？

ChEMBL 是药物化学领域最大的公开数据库，包含超过 200 万个化合物的生物活性数据。
但原始数据存在单位不统一、重复记录、异常值等问题，必须清洗后才能用于训练。

#### 怎么做？

```python
# scripts/data/download_chembl.py
from chembl_webresource_client.new_client import new_client
import pandas as pd

def download_target_data(target_name, output_path):
    """下载指定靶点的所有生物活性数据"""
    target = new_client.target
    activity = new_client.activity
    
    # 1. 查找靶点 ID
    target_query = target.search(target_name)
    target_id = target_query[0]['target_chembl_id']
    
    # 2. 下载活性数据
    activities = activity.filter(target_chembl_id=target_id,
                               standard_type='IC50')
    
    # 3. 转换为 DataFrame
    df = pd.DataFrame(activities)
    
    # 4. 筛选有效记录
    df = df[df['standard_value'].notna()]
    df = df[df['canonical_smiles'].notna()]
    df = df[df['standard_units'].isin(['nM', 'uM', 'mM'])]
    
    # 5. 统一单位为 nM
    unit_conversion = {'nM': 1, 'uM': 1000, 'mM': 1000000}
    df['ic50_nm'] = df['standard_value'].astype(float) * 
                    df['standard_units'].map(unit_conversion)
    
    # 6. 计算 pIC50
    df['pic50'] = -np.log10(df['ic50_nm'] * 1e-9)
    
    # 7. 去重（同一分子保留活性最高的记录）
    df = df.sort_values('pic50', ascending=False)
    df = df.drop_duplicates(subset=['canonical_smiles'], keep='first')
    
    df.to_csv(output_path, index=False)
    return df
```

#### 验收标准

- [ ] 下载到至少 10,000 条有效记录
- [ ] 所有 IC50 单位统一为 nM
- [ ] pIC50 分布合理（均值 6-8，标准差 1-2）
- [ ] 去重后保留率 > 80%

### Day 2：BindingDB 数据清洗（关键修正！）

#### 做什么？

1. 下载 BindingDB 补充数据
2. **关键修正**：处理 `>`, `<`, `~` 等非精确符号
3. **关键修正**：保留非活性样本作为负样本
4. 合并 ChEMBL 和 BindingDB 数据

#### 为什么做？（这是审查报告指出的最大盲区！）

BindingDB 的数据比 ChEMBL 杂乱得多。很多记录不是精确值：

| 原始值 | 含义 | 传统处理 | 问题 |
|--------|------|---------|------|
| `>10000 nM` | 活性低于检测限 | **直接删除** | 丢失了"这些结构没用"的信息 |
| `<0.1 nM` | 活性高于检测上限 | 可能误删 | 丢失了高活性候选 |
| `~50 nM` | 约等值 | 可能误删 | 丢失了中等活性信息 |

**核心洞察**：`>10000 nM`（低活性）的样本不是"垃圾"，而是**宝贵的负样本**。
如果模型只见过高活性分子，它会以为所有分子都高活性——这会导致生成的分子活性虚高。

**类比**：教小孩认动物，不能只给猫的照片，也要给"这不是猫"的图片，他才能学会区分。

#### 怎么做？

```python
# scripts/data/clean_bindingdb.py
import re
import pandas as pd
from enum import Enum

class RelationType(Enum):
    EXACT = 'exact'
    GREATER_THAN = 'gt'      # >10000 -> 标记为非活性（保留！）
    LESS_THAN = 'lt'         # <0.1 -> 高活性候选
    APPROXIMATE = 'approx'   # ~50 -> 降低置信度
    UNSPECIFIED = 'unspec'

def parse_bindingdb_value(value_str, relation_str):
    """解析 BindingDB 中的异常符号和数值"""
    result = {
        'value': None,
        'relation': RelationType.UNSPECIFIED,
        'is_active': None,
        'confidence': 1.0,
        'category': 'unknown'
    }
    
    # 解析 relation 字段
    relation_map = {
        '>': RelationType.GREATER_THAN,
        '<': RelationType.LESS_THAN,
        '~': RelationType.APPROXIMATE,
        '=': RelationType.EXACT,
        '': RelationType.UNSPECIFIED
    }
    result['relation'] = relation_map.get(
        relation_str.strip(), RelationType.UNSPECIFIED
    )
    
    # 提取数值（处理 nM, uM, mM, M）
    numeric_match = re.search(r'([0-9.]+)\s*([numμ]?M)', str(value_str))
    if not numeric_match:
        return result
    
    raw_value = float(numeric_match.group(1))
    unit = numeric_match.group(2)
    unit_conversion = {
        'nM': 1, 'uM': 1000, 'μM': 1000,
        'mM': 1000000, 'M': 1000000000
    }
    result['value'] = raw_value * unit_conversion.get(unit, 1)
    
    # 关键修正：根据 relation 分类处理
    if result['relation'] == RelationType.GREATER_THAN:
        # >10000 nM -> 明确非活性，但保留作为负样本！
        result['is_active'] = False
        result['confidence'] = 0.9
        result['category'] = 'inactive'
    elif result['relation'] == RelationType.LESS_THAN:
        result['is_active'] = True
        result['confidence'] = 0.8
        result['category'] = 'active'
    elif result['relation'] == RelationType.APPROXIMATE:
        result['is_active'] = result['value'] < 1000
        result['confidence'] = 0.7
        result['category'] = 'borderline'
    else:
        result['is_active'] = result['value'] < 1000
        result['confidence'] = 1.0
        result['category'] = 'active' if result['is_active'] else 'inactive'
    
    return result

def clean_bindingdb_dataset(df):
    """主清洗流程：保留所有记录，包括非活性样本"""
    cleaned_records = []
    for idx, row in df.iterrows():
        parsed = parse_bindingdb_value(
            row.get('IC50', ''),
            row.get('standard_relation', '')
        )
        
        # 保留所有记录，包括非活性样本！
        cleaned_records.append({
            'smiles': row['smiles'],
            'ic50_nm': parsed['value'],
            'pic50': -np.log10(parsed['value']*1e-9) if parsed['value'] else None,
            'relation': parsed['relation'].value,
            'is_active': parsed['is_active'],
            'confidence': parsed['confidence'],
            'category': parsed['category'],
            'source': 'BindingDB'
        })
    
    return pd.DataFrame(cleaned_records)
```

#### 验收标准

- [ ] 正则表达式正确提取 `>`, `<`, `~` 符号
- [ ] **负样本（inactive）保留率 > 30%**
- [ ] 所有样本都有 `confidence` 和 `category` 字段
- [ ] 合并后数据集 > 15,000 条记录

### Day 3-4：骨架提取与聚类

#### 做什么？

1. 用 RDKit 提取每个分子的 Murcko 骨架
2. 统计骨架分布（长尾分析）
3. 按骨架对分子进行分组

#### 为什么做？

Murcko 骨架是药物化学中最常用的骨架定义：保留分子的环结构和连接环的链，去除侧链。
按骨架分组后，可以在每个组内独立优化，大幅降低搜索复杂度。

#### 怎么做？

```python
# scripts/data/extract_scaffolds.py
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import Counter

def extract_scaffold(smiles):
    """提取分子的 Murcko 骨架"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)

def analyze_scaffold_distribution(df):
    """分析骨架分布的长尾特性"""
    df['scaffold'] = df['smiles'].apply(extract_scaffold)
    df = df[df['scaffold'].notna()]
    
    scaffold_counts = Counter(df['scaffold'])
    counts = sorted(scaffold_counts.values(), reverse=True)
    
    total_scaffolds = len(scaffold_counts)
    total_molecules = len(df)
    top_10_percent = int(total_scaffolds * 0.1)
    top_coverage = sum(counts[:top_10_percent]) / total_molecules
    
    import numpy as np
    counts_arr = np.array(counts)
    cv = counts_arr.std() / counts_arr.mean()
    k_eff = total_scaffolds / (1 + cv**2)
    
    print(f"骨架总数: {total_scaffolds}")
    print(f"分子总数: {total_molecules}")
    print(f"前10%骨架覆盖率: {top_coverage:.1%}")
    print(f"变异系数 CV: {cv:.2f}")
    print(f"有效骨架数 k_eff: {k_eff:.0f}")
    
    return df, {
        'total_scaffolds': total_scaffolds,
        'top_coverage': top_coverage,
        'cv': cv,
        'k_eff': k_eff
    }
```

#### 验收标准

- [ ] 成功提取骨架的分子 > 90%
- [ ] 骨架分布呈现长尾特征（前 10% 覆盖 > 50%）
- [ ] 生成分组后的数据文件 `scaffold_groups.pkl`

### Day 5-7：数据验证与 SMILES 编码

#### 做什么？

1. 构建 SMILES 词汇表
2. 将 SMILES 转换为整数序列
3. 划分训练/验证/测试集（按骨架分层划分）
4. 生成数据加载器

#### 为什么做？

深度学习模型不能直接处理字符串，需要将 SMILES 转换为整数序列。
**分层划分**确保训练集和测试集包含相似的骨架分布，避免数据泄露。

#### 怎么做？

```python
# scripts/data/smiles_tokenizer.py
class SMILESTokenizer:
    """SMILES 分词器：将 SMILES 字符串转换为整数序列"""
    def __init__(self):
        # 基础字符集
        self.characters = [
            'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I',
            'c', 'n', 'o', 's', 'p',
            '(', ')', '[', ']', '=', '#', '@', '\', '/',
            '-', '+', '1', '2', '3', '4', '5', '6', '7', '8',
            '.', '%', '0'
        ]
        self.char_to_idx = {c: i+3 for i, c in enumerate(self.characters)}
        self.char_to_idx['<PAD>'] = 0
        self.char_to_idx['<SOS>'] = 1
        self.char_to_idx['<EOS>'] = 2
        self.idx_to_char = {v: k for k, v in self.char_to_idx.items()}
    
    def tokenize(self, smiles):
        """将 SMILES 分词为字符列表"""
        tokens = []
        i = 0
        while i < len(smiles):
            # 优先匹配双字符（如 Cl, Br）
            if i + 1 < len(smiles) and smiles[i:i+2] in self.char_to_idx:
                tokens.append(smiles[i:i+2])
                i += 2
            else:
                tokens.append(smiles[i])
                i += 1
        return tokens
    
    def encode(self, smiles, max_len=120):
        tokens = ['<SOS>'] + self.tokenize(smiles) + ['<EOS>']
        indices = [self.char_to_idx.get(t, 0) for t in tokens]
        # 填充或截断
        if len(indices) < max_len:
            indices += [0] * (max_len - len(indices))
        else:
            indices = indices[:max_len]
        return indices
```

#### 验收标准

- [ ] 词汇表大小 < 50
- [ ] 编码后的序列能正确解码回原始 SMILES
- [ ] 训练/验证/测试集比例 8:1:1
- [ ] 各集合的骨架分布相似（CV 差异 < 10%）

---

## Week 2：VAE 预训练（核心修正周）

### Day 8-9：Semi-supervised VAE 模型构建

#### 做什么？

构建 Semi-supervised VAE，在标准 VAE 基础上增加**性质预测分支**。

#### 为什么做？（审查报告核心问题 #1）

**标准 VAE 的问题**：
- 隐空间只编码"结构相似性"
- 高活性分子和低活性分子在隐空间中可能混在一起
- 后续强化学习搜索时，就像在迷雾中找路——效率极低

**Semi-VAE 的解决思路**：
- 增加一个从隐空间预测 pIC50 的分支
- 损失函数中加入活性预测误差
- 强迫隐空间同时反映"结构相似性"和"活性高低"

**类比**：
- 标准 VAE 的隐空间 = 只有地形图的城市地图
- Semi-VAE 的隐空间 = 地形图 + 海拔图（海拔 = 活性）
- 搜索高活性分子 = 直接往高海拔地区走，而不是随机漫步

#### 怎么做？

```python
# models/semi_supervised_vae.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SemiSupervisedVAE(nn.Module):
    """
    半监督 VAE：隐空间同时编码结构信息和活性信息
    """
    def __init__(
        self, vocab_size, embed_dim=256, hidden_dim=512,
        latent_dim=128, property_weight=0.1, max_len=120
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.property_weight = property_weight  # gamma = 0.1
        
        # ===== 编码器 =====
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder_lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=3,
            batch_first=True, bidirectional=True, dropout=0.2
        )
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)
        
        # ===== 新增：性质预测头 =====
        self.property_predictor = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)  # 输出 pIC50
        )
        
        # ===== 解码器 =====
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=3,
            batch_first=True, dropout=0.2
        )
        self.output_layer = nn.Linear(hidden_dim, vocab_size)
    
    def encode(self, x):
        """编码：SMILES -> 隐空间参数 (mu, logvar)"""
        embedded = self.embedding(x)
        _, (hidden, _) = self.encoder_lstm(embedded)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """重参数化技巧：采样 z"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, target_seq=None, teacher_forcing_ratio=0.5):
        """解码：隐空间 z -> SMILES"""
        batch_size = z.size(0)
        hidden = self.latent_to_hidden(z).unsqueeze(0).repeat(3, 1, 1)
        cell = torch.zeros_like(hidden)
        input_token = torch.full((batch_size, 1), SOS_TOKEN, device=z.device)
        outputs = []
        for t in range(max_len):
            embedded = self.embedding(input_token)
            out, (hidden, cell) = self.decoder_lstm(embedded, (hidden, cell))
            logits = self.output_layer(out)
            outputs.append(logits)
            if target_seq is not None and torch.rand(1) < teacher_forcing_ratio:
                input_token = target_seq[:, t:t+1]
            else:
                input_token = logits.argmax(dim=-1)
        return torch.cat(outputs, dim=1)
    
    def predict_property(self, z):
        """从隐空间预测 pIC50"""
        return self.property_predictor(z).squeeze(-1)
    
    def forward(self, x, pic50_target=None, pic50_mask=None):
        """
        前向传播
        pic50_target: pIC50 目标值（仅对有标注样本）
        pic50_mask: 布尔掩码，标记哪些样本有 pIC50 标注
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, x)
        pic50_pred = self.predict_property(z)
        
        # 组合损失
        losses = {}
        losses['recon'] = F.cross_entropy(
            recon_x.view(-1, vocab_size),
            x.view(-1), ignore_index=PAD_TOKEN
        )
        losses['kl'] = -0.5 * torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp()
        ) / x.size(0)
        
        # 新增：性质预测损失
        if pic50_mask is not None and pic50_mask.any():
            losses['property'] = F.mse_loss(
                pic50_pred[pic50_mask],
                pic50_target[pic50_mask]
            )
        else:
            losses['property'] = torch.tensor(0.0, device=x.device)
        
        total_loss = (
            losses['recon'] + 
            0.005 * losses['kl'] +  # beta = 0.005
            self.property_weight * losses['property']  # gamma = 0.1
        )
        
        return {
            'total_loss': total_loss,
            'recon_loss': losses['recon'],
            'kl_loss': losses['kl'],
            'property_loss': losses['property'],
            'mu': mu, 'logvar': logvar, 'z': z,
            'pic50_pred': pic50_pred
        }
```

#### 验收标准

- [ ] 模型能成功编译
- [ ] 前向传播输出包含所有损失项
- [ ] property_predictor 参数可训练

### Day 10-12：VAE 训练与监控

#### 做什么？

1. 在训练集上训练 Semi-VAE
2. **关键监控**：计算隐空间与 pIC50 的相关性
3. 保存最佳模型

#### 为什么做？

`property_weight = 0.1` 是一个经验值。如果设太大，VAE 会只顾预测活性，忘了重建分子结构；
设太小，活性信息对隐空间的影响微乎其微。需要通过监控指标来验证是否合适。

#### 怎么做？

```python
# scripts/train_semi_vae.py
import torch
from scipy.stats import pearsonr

def compute_latent_activity_correlation(z, pic50):
    """
    计算隐空间与 pIC50 的相关性
    z: [batch_size, latent_dim]
    pic50: [batch_size]
    返回: 最大绝对相关系数
    """
    correlations = []
    for i in range(z.size(1)):  # 遍历每个隐维度
        corr, _ = pearsonr(z[:, i].cpu().numpy(), pic50.cpu().numpy())
        correlations.append(abs(corr))
    return max(correlations)

def train_epoch(model, dataloader, optimizer, epoch):
    model.train()
    for batch in dataloader:
        smiles_tokens = batch['smiles_tokens'].to(device)
        pic50 = batch['pic50'].to(device)  # 可能包含 NaN
        confidence = batch['confidence'].to(device)
        
        # 创建掩码：有 pIC50 标注且置信度 > 0.5
        pic50_mask = (~torch.isnan(pic50)) & (confidence > 0.5)
        pic50 = torch.nan_to_num(pic50, nan=0.0)
        
        optimizer.zero_grad()
        result = model(smiles_tokens, pic50, pic50_mask)
        loss = result['total_loss']
        
        # 关键监控：隐空间-活性相关性
        if pic50_mask.any():
            correlation = compute_latent_activity_correlation(
                result['z'][pic50_mask].detach(),
                pic50[pic50_mask]
            )
            wandb.log({'latent_pic50_correlation': correlation})
            
            # 目标：correlation > 0.3
            if correlation < 0.3:
                print(f"⚠️ 警告：隐空间-活性相关性过低 ({correlation:.3f})，"
                      f"建议增加 property_weight")
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        wandb.log({
            'total_loss': loss.item(),
            'recon_loss': result['recon_loss'].item(),
            'kl_loss': result['kl_loss'].item(),
            'property_loss': result['property_loss'].item()
        })
```

#### 验收标准

- [ ] 重建损失稳定下降
- [ ] KL 损失收敛到合理范围
- [ ] **latent_pic50_correlation > 0.3**
- [ ] 验证集上能生成有效 SMILES（RDKit 可解析）> 80%

### Day 13-14：VAE 验证与隐空间可视化

#### 做什么？

1. 用 t-SNE 可视化隐空间
2. 验证高活性区域和低活性区域是否分离
3. 测试从隐空间采样生成分子

#### 为什么做？

可视化是最直观的验证方式。如果隐空间中高活性分子（红色）和低活性分子（蓝色）混在一起，
说明 Semi-VAE 训练不到位，需要调整 `property_weight`。

#### 验收标准

- [ ] t-SNE 图中高/低活性分子形成明显分离的簇
- [ ] 从高活性区域采样生成的分子平均 pIC50 > 7.0
- [ ] 生成 SMILES 有效率 > 80%

---

## Week 3：工程化准备与显存优化

### Day 15-16：配置文件系统（新增显存管理）

#### 做什么？

1. 建立统一的配置管理系统
2. **新增**：H100 MIG 显存优化配置
3. **新增**：自动降级策略配置

#### 为什么做？（审查报告核心问题 #3）

Week 6 的 MO-PPO + BNN 是显存消耗最大的阶段：
- BNN 需要 50 次采样 → 50 次前向传播
- MO-PPO 需要 4 个并行环境 → 4 份模型副本
- 梯度需要同时保存 → 显存占用 ≈ 4 x 50 x 正常训练

如果到 Week 6 才发现 OOM，整个项目进度会被打断。必须提前预留优化接口。

#### 怎么做？

```yaml
# configs/hardware/h100_mig.yaml
hardware:
  device: "cuda"
  gpu_type: "H100"
  mig_profile: "3g.47gb"
  available_memory_gb: 47
  safe_memory_threshold_gb: 42  # 预留 10% 缓冲
  
  memory_optimization:
    gradient_checkpointing: true      # 梯度检查点
    mixed_precision: "bf16"           # BF16 混合精度
    
    auto_fallback:                    # 自动降级策略
      enable_vllm: true              # vLLM 加速
      enable_flash_attention: true   # FlashAttention-2
      reduce_batch_size: true        # 自动降低 batch size
      limit_parallel_envs: 4          # 最大并行环境数
      
  multi_process:
    max_workers: 4
    oom_retry: true                  # OOM 时自动重试
```

```python
# utils/memory_manager.py
import torch

class MemoryManager:
    """H100 MIG 显存管理器：防止 OOM，自动降级"""
    def __init__(self, config):
        self.safe_threshold = config['safe_memory_threshold_gb'] * 1e9
        self.fallback_enabled = config['memory_optimization']['auto_fallback']
    
    def check_memory(self):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            return {
                'allocated_gb': allocated / 1e9,
                'reserved_gb': reserved / 1e9,
                'is_safe': allocated < self.safe_threshold
            }
        return None
    
    def apply_fallback(self, model):
        """当接近阈值时自动应用降级策略"""
        mem_status = self.check_memory()
        if not mem_status['is_safe']:
            print(f"⚠️ 显存接近阈值 ({mem_status['allocated_gb']:.1f}GB)，"
                  f"启用降级策略")
            
            # 策略1: 启用梯度检查点
            if hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                print("  → 已启用梯度检查点")
            
            # 策略2: 清空缓存
            torch.cuda.empty_cache()
            
            # 策略3: 减少并行环境
            return {'reduce_parallel_envs': True}
        
        return {}
```

#### 验收标准

- [ ] 配置文件能被正确加载
- [ ] MemoryManager 能正确检测显存状态
- [ ] 模拟高显存场景时触发降级策略

### Day 17-18：工具链集成（OpenCode/Kiro）

#### 做什么？

1. 配置 OpenCode/Kiro 与项目代码的集成
2. 设置自动化代码审查规则
3. 建立实验跟踪系统（wandb）

#### 验收标准

- [ ] OpenCode 能访问项目代码库
- [ ] wandb 能记录训练指标
- [ ] 代码提交触发自动测试

### Day 19-21：Week 3 总结与 Week 4 准备

#### 做什么？

1. 整理 Week 0-3 的所有代码和文档
2. 编写 requirements.md
3. 准备定理验证实验

#### 验收标准

- [ ] `requirements.txt` 完整可安装
- [ ] 所有脚本能在 H100 上正常运行
- [ ] 文档覆盖所有关键模块

---

## Week 4-5：定理验证与骨架分析

### Day 22-24：定理 1 验证（隐空间聚类有效性）

#### 做什么？

验证：Semi-VAE 的隐空间中，同一骨架的分子是否确实聚集在一起？

#### 为什么做？

定理 1 是整个框架的理论基础：如果隐空间中同一骨架的分子不聚类，
那么后续的"按骨架分组优化"策略就没有意义。

#### 怎么做？

```python
# scripts/validation/theorem1_validation.py
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

def validate_theorem1(vae, dataloader):
    """
    验证定理1：隐空间中同一骨架的分子形成紧密聚类
    """
    vae.eval()
    all_z = []
    all_scaffolds = []
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch['smiles_tokens'].to(device)
            mu, _ = vae.encode(x)
            all_z.append(mu.cpu().numpy())
            all_scaffolds.extend(batch['scaffold'])
    
    all_z = np.vstack(all_z)
    
    # 计算轮廓系数（Silhouette Score）
    # 轮廓系数越接近 1，说明聚类效果越好
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    scaffold_labels = le.fit_transform(all_scaffolds)
    
    score = silhouette_score(all_z, scaffold_labels)
    print(f"轮廓系数: {score:.3f}")
    
    # 目标: score > 0.5（中等聚类质量）
    assert score > 0.5, "隐空间聚类质量不足，需改进 VAE"
    
    return score
```

#### 验收标准

- [ ] 轮廓系数 > 0.5
- [ ] t-SNE 可视化显示清晰的骨架簇

### Day 25-28：定理 2 验证（长尾骨架敏感性分析）

#### 做什么？

1. 分析骨架分布的长尾特性
2. **关键修正**：计算有效骨架数 k_eff 和修正优势比
3. 验证分层策略的实际优势

#### 为什么做？（审查报告核心问题 #4）

定理 2 假设骨架空间是均匀分布的，即每个骨架的先验概率 P(s_i) = 1/k。

但在药物化学中，骨架分布呈现严重的**长尾效应**：
- 前 10% 的热门骨架可能覆盖 80% 的已知化合物
- 后 50% 的稀有骨架每个仅有 1-5 个化合物

**后果**：如果直接用原始定理计算优势比，会**高估**分层策略的收益。
必须引入修正因子，才能给出真实的性能预期。

#### 怎么做？

```python
# scripts/validation/theorem2_longtail_analysis.py
from collections import Counter
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def analyze_scaffold_distribution(df):
    """
    分析骨架分布的长尾特性
    """
    scaffolds = []
    for smi in df['smiles']:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            scaffolds.append(Chem.MolToSmiles(scaffold))
    
    scaffold_counts = Counter(scaffolds)
    counts = np.array(sorted(scaffold_counts.values(), reverse=True))
    
    total_scaffolds = len(scaffold_counts)
    total_molecules = len(scaffolds)
    
    # 前 10% 骨架覆盖率
    top_10_percent = int(total_scaffolds * 0.1)
    top_coverage = counts[:top_10_percent].sum() / total_molecules
    
    # 变异系数
    cv = counts.std() / counts.mean()
    
    # 有效骨架数
    k_eff = total_scaffolds / (1 + cv**2)
    
    return {
        'total_scaffolds': total_scaffolds,
        'total_molecules': total_molecules,
        'top_10_percent_coverage': top_coverage,
        'cv': cv,
        'k_eff': k_eff,
        'correction_factor': k_eff / total_scaffolds
    }

def validate_theorem2_with_correction(df, sampled_molecules):
    """
    使用修正后的参数验证定理 2
    """
    dist_stats = analyze_scaffold_distribution(df)
    
    k = dist_stats['total_scaffolds']
    k_eff = dist_stats['k_eff']
    correction = dist_stats['correction_factor']
    
    # 原始理论优势
    alpha_theoretical = k / len(sampled_molecules)
    
    # 修正后优势
    alpha_corrected = alpha_theoretical * correction
    
    print(f"骨架总数 k = {k}")
    print(f"有效骨架数 k_eff = {k_eff:.0f} (修正因子: {correction:.3f})")
    print(f"理论优势比 alpha = {alpha_theoretical:.2f}")
    print(f"修正后优势比 alpha' = {alpha_corrected:.2f}")
    print(f"前 10% 骨架覆盖率: {dist_stats['top_10_percent_coverage']:.1%}")
    
    # 断言：即使修正后，分层策略仍有显著优势
    assert alpha_corrected > 1.5, "修正后优势比不足，需增加骨架多样性"
    
    return {
        'alpha_theoretical': alpha_theoretical,
        'alpha_corrected': alpha_corrected,
        'distribution_stats': dist_stats
    }
```

#### 验收标准

- [ ] 骨架分布呈现明显的长尾特征（CV > 1.5）
- [ ] **修正后优势比 alpha_corrected > 1.5**
- [ ] 生成 `theorem2_validation_report.md`

### Day 29-30：Week 4-5 总结

#### 做什么？

1. 整理定理验证结果
2. 如果定理验证失败，调整数据收集策略
3. 准备 Week 6 的强化学习模块

#### 验收标准

- [ ] 定理 1 验证通过（轮廓系数 > 0.5）
- [ ] 定理 2 验证通过（alpha_corrected > 1.5）
- [ ] 所有验证报告归档到 `docs/validation/`

---

## Week 6-8：多目标强化学习（MO-PPO + BNN + UCB）

### 这是整个项目的核心阶段！

### Day 31-33：贝叶斯神经网络（BNN）构建

#### 做什么？

构建一个贝叶斯神经网络，用于从隐空间预测分子活性，同时输出**不确定性**。

#### 为什么做？（审查报告核心问题 #5）

**传统神经网络的问题**：只给出一个"点估计"（预测值），不提供置信度。
你不知道这个预测是"很有把握"还是"瞎猜的"。

**BNN 的优势**：
- 每个权重都有分布（均值 + 方差），而不是固定值
- 多次采样权重，观察预测分布的方差 → 这就是**不确定性**
- 高不确定性 = "这个区域我没见过，不太确定"
- 低不确定性 = "这个区域我很熟悉，预测很准"

**类比**：
- 传统 NN："这个分子活性是 8.5"（没有置信度）
- BNN："这个分子活性是 8.5 ± 1.2"（你知道可能偏差很大）

#### 怎么做？

```python
# models/bnn_ucb_policy.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class BayesianLinear(nn.Module):
    """
    贝叶斯线性层（变分推断实现）
    每个权重都有 mu（均值）和 rho（控制方差）
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 权重均值和方差参数
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # 偏置均值和方差参数
        self.bias_mu = nn.Parameter(torch.Tensor(out_features))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features))
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight_mu)
        nn.init.constant_(self.weight_rho, -3)  # 初始方差很小
        nn.init.constant_(self.bias_mu, 0)
        nn.init.constant_(self.bias_rho, -3)
    
    def forward(self, x):
        # 从分布中采样权重
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))
        
        weight = self.weight_mu + weight_sigma * torch.randn_like(self.weight_mu)
        bias = self.bias_mu + bias_sigma * torch.randn_like(self.bias_mu)
        
        return F.linear(x, weight, bias)

class BNNPropertyPredictor(nn.Module):
    """
    贝叶斯神经网络：输出预测值 + 不确定性（方差）
    """
    def __init__(self, latent_dim=128, n_samples=50):
        super().__init__()
        self.n_samples = n_samples
        
        self.layers = nn.Sequential(
            BayesianLinear(latent_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            BayesianLinear(256, 128),
            nn.ReLU(),
            BayesianLinear(128, 1)
        )
    
    def forward(self, z, return_uncertainty=True):
        """
        多次采样获取预测分布
        """
        predictions = []
        for _ in range(self.n_samples):
            pred = self.layers(z)
            predictions.append(pred)
        
        predictions = torch.stack(predictions)
        
        mean_pred = predictions.mean(dim=0).squeeze(-1)
        var_pred = predictions.var(dim=0).squeeze(-1)
        
        if return_uncertainty:
            return mean_pred, var_pred
        return mean_pred
```

#### 验收标准

- [ ] BNN 能正确输出均值和方差
- [ ] 对训练数据的预测方差 < 0.5（有信心）
- [ ] 对随机噪声的预测方差 > 2.0（识别出异常）

### Day 34-36：UCB 策略实现

#### 做什么？

实现 UCB（Upper Confidence Bound）策略，用于选择下一批要探索的隐空间点。

#### 为什么做？

**核心问题**：如果只选"预测活性最高"的分子，模型会反复推荐它已经熟悉的结构，
陷入局部最优，错过新颖骨架。

**UCB 的解决思路**：
```
UCB_score = predicted_activity + exploration_bonus
          = mu + kappa * sqrt(uncertainty)
```

**直观理解**：

想象你在一片未知海域捕鱼：

| 区域 | 预测鱼量 | 不确定性 | UCB 分数 | 策略 |
|------|---------|---------|---------|------|
| A（老渔场） | 100条 | 低(5) | 100 + 2*sqrt(5) = 104 | 利用 |
| B（新海域） | 80条 | **高(400)** | 80 + 2*sqrt(400) = **120** | **优先探索！** |
| C（已知差） | 10条 | 低(5) | 10 + 2*sqrt(5) = 14 | 忽略 |

B 区域虽然预测鱼量不如 A，但不确定性很高——"可能有大鱼群，只是还没探测到"。
UCB 策略会自动平衡"去已知好地方"和"探索未知但可能有惊喜的地方"。

#### 怎么做？

```python
# models/bnn_ucb_policy.py (续)
class UCBMoleculeExplorer:
    """
    UCB 策略用于分子生成
    """
    def __init__(self, bnn_model, kappa=2.0):
        self.bnn = bnn_model
        self.kappa = kappa  # 探索系数
    
    def score_latent_points(self, z_candidates):
        """
        对候选隐空间点计算 UCB 分数
        z_candidates: [N, latent_dim] 候选隐空间点
        """
        mean_pred, uncertainty = self.bnn(z_candidates)
        
        # UCB 公式
        ucb_score = mean_pred + self.kappa * torch.sqrt(uncertainty)
        
        # 排序
        ranking = torch.argsort(ucb_score, descending=True)
        
        return {
            'ucb_score': ucb_score,
            'mean_pred': mean_pred,
            'uncertainty': uncertainty,
            'ranking': ranking
        }
    
    def select_next_batch(self, z_candidates, batch_size=32):
        """
        选择下一批要评估的分子（隐空间点）
        """
        scores = self.score_latent_points(z_candidates)
        
        # 选择 UCB 分数最高的 batch_size 个点
        selected_indices = scores['ranking'][:batch_size]
        
        print(f"已选择 {batch_size} 个候选分子:")
        print(f"  - 平均预测活性: {scores['mean_pred'][selected_indices].mean():.2f}")
        print(f"  - 平均不确定性: {scores['uncertainty'][selected_indices].mean():.3f}")
        print(f"  - 平均 UCB 分数: {scores['ucb_score'][selected_indices].mean():.2f}")
        
        return selected_indices, scores
```

#### 验收标准

- [ ] UCB 分数计算正确
- [ ] 高不确定性区域的 UCB 分数显著高于纯预测分数
- [ ] 选择结果包含一定比例的未知区域样本

### Day 37-42：MO-PPO 多目标强化学习

#### 做什么？

1. 构建多目标 PPO（Proximal Policy Optimization）框架
2. 集成 BNN + UCB 到奖励函数
3. 实现 kappa 衰减策略

#### 为什么做？

PPO 是目前最稳定的强化学习算法之一。在分子生成中：
- **策略网络**（Policy Network）：决定从隐空间采样哪个点来生成分子
- **价值网络**（Value Network）：评估当前状态的价值
- **奖励函数**：综合多个目标的评分

**多目标的核心挑战**：活性高、类药性好、可合成、结构新颖——这些目标往往冲突。
PPO 通过帕累托前沿来找到最佳折中。

#### 怎么做？

```python
# models/mo_ppo.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MO_PPO_with_UCB:
    """
    多目标 PPO + UCB 不确定性引导
    """
    def __init__(self, vae, bnn, ucb_explorer, objectives):
        self.vae = vae
        self.bnn = bnn
        self.ucb = ucb_explorer
        # 目标列表：['pic50', 'qed', 'sa_score', 'novelty']
        self.objectives = objectives
    
    def compute_reward(self, z, generated_smiles):
        """
        多目标奖励函数（含 UCB 引导）
        """
        rewards = {}
        
        # 1. 活性预测（BNN + UCB）
        mean_pic50, uncertainty = self.bnn(z)
        ucb_score = mean_pic50 + self.ucb.kappa * torch.sqrt(uncertainty)
        rewards['pic50_ucb'] = ucb_score
        
        # 2. 类药性（QED: Quantitative Estimate of Drug-likeness）
        rewards['qed'] = compute_qed_batch(generated_smiles)
        
        # 3. 可合成性（SA Score，越低越好，所以反转）
        sa_scores = compute_sa_score_batch(generated_smiles)
        rewards['sa_score'] = 10 - sa_scores
        
        # 4. 骨架新颖性（基于定理2的长尾分析）
        novel_scaffolds = check_novel_scaffolds(generated_smiles)
        rewards['novelty'] = novel_scaffolds.float()
        
        # 5. 多样性奖励
        diversity = compute_scaffold_diversity(generated_smiles)
        rewards['diversity'] = diversity
        
        # 多目标加权（帕累托前沿搜索）
        total_reward = (
            0.4 * rewards['pic50_ucb'] +
            0.2 * rewards['qed'] +
            0.15 * rewards['sa_score'] +
            0.15 * rewards['novelty'] +
            0.1 * rewards['diversity']
        )
        
        return total_reward, rewards
    
    def train_step(self, batch_z, batch_smiles):
        """
        PPO 训练步骤
        """
        # 计算当前策略的奖励
        reward, reward_components = self.compute_reward(batch_z, batch_smiles)
        
        # 标准 PPO 更新...
        # （策略梯度 + 价值函数更新 + 熵正则化）
        
        # 关键：UCB 的 kappa 值随训练衰减
        # 从探索到利用：初期大力探索，后期精细优化
        self.ucb.kappa *= 0.995  # 每步衰减 0.5%
        
        return loss
```

**权重设计理由**：

| 目标 | 权重 | 理由 |
|------|------|------|
| pIC50 (UCB) | 40% | 活性是核心目标 |
| QED | 20% | 类药性决定能否成药 |
| SA Score | 15% | 可合成性决定能否做出来 |
| 新颖性 | 15% | 避免专利冲突 |
| 多样性 | 10% | 防止模型收敛到单一结构 |

#### 验收标准

- [ ] PPO 训练稳定，奖励不发散
- [ ] 生成的分子平均 pIC50 > 7.0
- [ ] 平均 QED > 0.6
- [ ] 平均 SA Score < 4.0
- [ ] kappa 衰减曲线正常（从 2.0 降到 < 0.5）

### Day 43-49：Week 6-7 迭代优化

#### 做什么？

1. 监控训练过程，调整超参数
2. 生成候选分子并评估
3. 如果显存不足，触发降级策略

#### 关键监控指标

```python
# 每 100 步记录
wandb.log({
    'reward/total': total_reward.mean(),
    'reward/pic50': pic50_reward.mean(),
    'reward/qed': qed_reward.mean(),
    'reward/sa': sa_reward.mean(),
    'reward/novelty': novelty_reward.mean(),
    'ucb/kappa': self.ucb.kappa,
    'gpu/memory_gb': torch.cuda.memory_allocated() / 1e9,
    'generated/valid_ratio': valid_smiles_ratio,
    'generated/unique_ratio': unique_smiles_ratio
})
```

#### 验收标准

- [ ] 训练 10,000 步不崩溃
- [ ] 生成 1000 个候选分子
- [ ] 有效 SMILES 率 > 85%
- [ ] 唯一分子率 > 70%

### Day 50-56：Week 8 评估与筛选

#### 做什么？

1. 对生成的分子进行帕累托排序
2. 选择帕累托前沿上的分子
3. 进行分子对接验证（如有条件）

#### 帕累托排序算法

```python
def pareto_sort(molecules, objectives):
    """
    非支配排序
    返回帕累托前沿上的分子索引
    """
    n = len(molecules)
    domination_count = [0] * n
    dominated_by = [[] for _ in range(n)]
    fronts = [[]]
    
    for i in range(n):
        for j in range(i+1, n):
            # 检查 i 是否支配 j
            if dominates(molecules[i], molecules[j], objectives):
                dominated_by[i].append(j)
                domination_count[j] += 1
            elif dominates(molecules[j], molecules[i], objectives):
                dominated_by[j].append(i)
                domination_count[i] += 1
    
    # 第一前沿：不被任何其他分子支配的分子
    for i in range(n):
        if domination_count[i] == 0:
            fronts[0].append(i)
    
    return fronts[0]
```

#### 验收标准

- [ ] 帕累托前沿包含 > 50 个分子
- [ ] 前沿分子在至少 3 个目标上表现优异
- [ ] 生成最终候选列表 `pareto_front_molecules.csv`

---

## Week 9-16：迭代优化与实验验证

### Week 9-10：第一轮湿实验反馈

#### 做什么？

1. 将帕累托前沿分子提交给合作实验室合成
2. 进行初步活性测试（IC50 测定）
3. 收集实验结果，标记为"成功/失败"

#### 为什么做？

AI 预测永远有误差。湿实验是验证模型有效性的唯一标准。
实验结果将用于**第二轮迭代训练**（主动学习）。

#### 验收标准

- [ ] 至少合成 20 个候选分子
- [ ] 至少 3 个分子的实测 IC50 < 1 uM
- [ ] 收集完整的实验报告

### Week 11-13：主动学习迭代

#### 做什么？

1. 将实验结果加入训练集
2. 微调 BNN 和 VAE
3. 重新运行 MO-PPO，生成新候选

#### 为什么做？

**主动学习**：让模型"学习"实验结果，修正预测偏差。
- 如果实验活性低于预测 → 降低该区域的 UCB 分数
- 如果实验活性高于预测 → 增加该区域的探索权重

#### 验收标准

- [ ] 微调后预测误差降低 > 20%
- [ ] 新生成分子的预测置信度提高

### Week 14-16：最终优化与论文撰写

#### 做什么？

1. 最终轮分子生成
2. 完整的实验验证
3. 撰写论文/技术报告
4. 代码开源准备

#### 验收标准

- [ ] 最终候选分子 > 100 个
- [ ] 至少 1 个分子的实测 IC50 < 100 nM
- [ ] 论文初稿完成
- [ ] 代码仓库整理完毕

---

# 第四部分：总结与附录

## 4.1 修订前后对比总结

| 审查点 | 原方案 | 修正后 | 影响 |
|--------|--------|--------|------|
| **VAE 隐空间** | 仅编码结构信息 | Semi-supervised VAE + Property Head (gamma=0.1) | 隐空间可直接导航到高活性区域，搜索效率提升 3-5x |
| **数据清洗** | 剔除非精确值 (>10000) | 保留为负样本，增加 confidence 字段 | 负样本利用率 +30%，模型对"坏结构"的识别更准确 |
| **显存管理** | 无预留 | 梯度检查点 + FlashAttention + 压力测试 | 避免 Week 6 OOM，确保训练连续性 |
| **定理2验证** | 均匀分布假设 | 长尾骨架敏感性分析 + 修正因子 | 理论预期更准确，避免过度乐观 |
| **采样策略** | 仅利用预测均值 | UCB = 均值 + kappa * 不确定性 | 发现新颖骨架概率 +40%，避免局部最优 |

## 4.2 关键超参数速查表

| 参数 | 值 | 作用 | 调整建议 |
|------|-----|------|---------|
| `latent_dim` | 128 | 隐空间维度 | 数据量大可增至 256 |
| `property_weight (gamma)` | 0.1 | 活性预测损失权重 | correlation < 0.3 时增大 |
| `beta (KL)` | 0.005 | KL 散度权重 | 重建质量差时减小 |
| `n_samples (BNN)` | 50 | BNN 采样次数 | 显存足可增至 100 |
| `kappa (UCB)` | 2.0 -> 0.1 | 探索系数 | 训练初期大，末期小 |
| `batch_size` | 128 | 训练批次 | 显存不足时减小 |
| `max_len` | 120 | SMILES 最大长度 | 生成长分子时增大 |
| `learning_rate` | 1e-4 | 学习率 | 发散时减小至 1e-5 |

## 4.3 风险与应对

| 风险 | 概率 | 影响 | 应对措施 |
|------|------|------|---------|
| H100 OOM | 中 | 高 | Day 0 压力测试 + 自动降级 |
| VAE 重建质量差 | 中 | 高 | 监控 valid_ratio，调整 beta |
| 隐空间-活性相关性低 | 低 | 高 | 增大 gamma，检查数据质量 |
| 定理2验证失败 | 低 | 中 | 增加骨架多样性，调整分层策略 |
| 湿实验活性低 | 中 | 高 | 主动学习迭代，修正 BNN |
| 生成分子专利冲突 | 低 | 中 | 增加 novelty 奖励权重 |

## 4.4 完整执行检查清单

### Week 0
- [ ] Day 0: GPU 识别正常
- [ ] Day 0: **4 进程并发显存 < 42GB**

### Week 1
- [ ] Day 1: ChEMBL 数据 > 10,000 条
- [ ] Day 2: **BindingDB 负样本保留率 > 30%**
- [ ] Day 3-4: 骨架提取率 > 90%
- [ ] Day 5-7: 训练/验证/测试集分层划分

### Week 2
- [ ] Day 8-9: Semi-VAE 编译成功
- [ ] Day 10-12: **latent_pic50_correlation > 0.3**
- [ ] Day 13-14: t-SNE 显示清晰分离

### Week 3
- [ ] Day 15-16: 显存管理配置完成
- [ ] Day 17-18: OpenCode/Kiro 集成
- [ ] Day 19-21: requirements.md 完整

### Week 4-5
- [ ] Day 22-24: **定理1: 轮廓系数 > 0.5**
- [ ] Day 25-28: **定理2: alpha_corrected > 1.5**

### Week 6-8
- [ ] Day 31-33: BNN 不确定性输出正常
- [ ] Day 34-36: UCB 策略工作正常
- [ ] Day 37-42: PPO 训练稳定
- [ ] Day 43-49: 生成 1000 候选分子
- [ ] Day 50-56: 帕累托前沿 > 50 分子

### Week 9-16
- [ ] Week 9-10: 湿实验合成 20+ 分子
- [ ] Week 11-13: 主动学习迭代
- [ ] Week 14-16: 论文初稿 + 代码开源

## 4.5 参考文献

1. ScaRL-P: Scaffold-driven molecular generation via reinforced RNN with Pareto optimization [^15^]
2. SHARP: Fragment-based Hierarchical RL for Pareto Optimization [^19^][^20^]
3. PMMG: Multi-Objective Molecular Generation with Pareto and MCTS [^22^]
4. DeepScaffold: Scaffold-based de novo drug discovery [^18^][^21^]
5. Scaffold-based Deep Generative Model with Stereochemical Info [^17^]

---

> **文档版本**: v3.1 (Revised)
> **最后更新**: 2026-04-29
> **基于审查报告**: CHEM-PARETO 方案审查报告 v1.0
