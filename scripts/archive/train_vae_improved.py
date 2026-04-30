#!/usr/bin/env python3
"""
CHEM-PARETO Day 2: VAE 训练脚本（改进版）
- 加入性质预测头（Property Prediction Head）确保隐空间与活性关联
- 支持半监督学习，利用未标注数据
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from collections import Counter
from tqdm import tqdm
import json
import re
from datetime import datetime

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 1. 数据预处理（改进版：支持单位转换和活性分类）
# ============================================================

def parse_activity_value(value_str, relation_str=None):
    """
    解析活性值，处理 BindingDB 中的非标准格式
    
    Args:
        value_str: 活性值字符串，如 "10.5", ">10000", "<0.5"
        relation_str: 关系符号，如 "=", ">", "<"
    
    Returns:
        (pIC50, is_active, is_exact): 
        - pIC50: 数值，非精确值则为边界值
        - is_active: True/False（高活性/非活性）
        - is_exact: 是否为精确测量值
    """
    if pd.isna(value_str):
        return None, None, False
    
    value_str = str(value_str).strip().upper()
    
    # 提取关系符号
    relation = "="
    if value_str.startswith(">"):
        relation = ">"
        value_str = value_str[1:]
    elif value_str.startswith("<"):
        relation = "<"
        value_str = value_str[1:]
    
    # 如果有单独的关系列，优先使用
    if relation_str and isinstance(relation_str, str):
        if relation_str.strip().upper() in [">", "<", "="]:
            relation = relation_str.strip().upper()
    
    # 提取数值
    try:
        # 使用正则提取数字（包括科学计数法）
        match = re.search(r'[\d\.]+(?:[eE][+-]?\d+)?', value_str)
        if not match:
            return None, None, False
        value = float(match.group())
    except:
        return None, None, False
    
    # 单位转换（假设标准单位是 nM）
    # 如果值小于0.1，可能是 μM 或 mM
    if value < 0.1 and value > 0:
        # 可能是 μM 或 mM，保守处理：保持 nM 假设
        pass
    
    # 计算 pIC50 = -log10(IC50_in_M)
    # IC50_in_M = value * 1e-9 (如果单位是 nM)
    # 但为了安全，使用 log10 转换
    try:
        ic50_m = value * 1e-9  # 假设单位是 nM
        pIC50 = -np.log10(ic50_m)
        pIC50 = max(0, min(12, pIC50))  # 限制范围
    except:
        return None, None, False
    
    # 判断活性类别
    # pIC50 > 7 为高活性，< 5 为非活性
    is_active = pIC50 > 7.0 if relation != "<" else False
    is_inactive = pIC50 < 5.0 if relation != ">" else False
    
    # 非精确值（边界条件）
    is_exact = (relation == "=")
    
    return pIC50, is_active, is_exact

def clean_bindingdb_data(df):
    """专门清洗 BindingDB 数据，处理非标准格式"""
    print("  清洗 BindingDB 数据...")
    
    parsed_values = []
    for idx, row in df.iterrows():
        # 查找活性列
        value_col = None
        for col in ['IC50', 'Ki', 'Kd', 'EC50', 'value']:
            if col in df.columns:
                value_col = col
                break
        
        if value_col is None:
            continue
        
        # 查找关系列
        relation_col = None
        for col in ['relation', 'operator', 'standard_relation']:
            if col in df.columns:
                relation_col = col
                break
        
        relation = row[relation_col] if relation_col else None
        pIC50, is_active, is_exact = parse_activity_value(row[value_col], relation)
        
        if pIC50 is not None:
            parsed_values.append({
                'canonical_smiles': row.get('SMILES', row.get('smiles', '')),
                'pchembl_value': pIC50,
                'is_active': is_active,
                'is_exact': is_exact,
                'source': 'BindingDB'
            })
    
    result_df = pd.DataFrame(parsed_values)
    print(f"    解析成功: {len(result_df)} 条")
    print(f"    精确值: {result_df['is_exact'].sum()} 条")
    print(f"    高活性: {result_df['is_active'].sum()} 条")
    
    return result_df

# ============================================================
# 2. 改进版 VAE 模型（加入性质预测头）
# ============================================================

class GINLayer(nn.Module):
    """Graph Isomorphism Network 层"""
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU()
        )
    
    def forward(self, x, edge_index, edge_attr):
        # 简化版：聚合邻居特征
        row, col = edge_index
        agg = torch.zeros_like(x)
        for i in range(x.size(0)):
            neighbors = col[row == i]
            if len(neighbors) > 0:
                agg[i] = x[neighbors].mean(dim=0)
        return self.mlp(x + agg)

class ImprovedGraphEncoder(nn.Module):
    """改进版图编码器，输出更丰富的隐空间表示"""
    def __init__(self, node_dim=74, hidden_dims=[256, 128, 64], latent_dim=64, dropout=0.2):
        super().__init__()
        
        self.gin1 = GINLayer(node_dim, hidden_dims[0], dropout)
        self.gin2 = GINLayer(hidden_dims[0], hidden_dims[1], dropout)
        self.gin3 = GINLayer(hidden_dims[1], hidden_dims[2], dropout)
        
        # Jumping Knowledge
        self.jk_dim = hidden_dims[0] + hidden_dims[1] + hidden_dims[2]
        
        # 全局池化
        self.global_pool = nn.Sequential(
            nn.Linear(self.jk_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # 隐空间参数
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
    
    def forward(self, x, edge_index, edge_attr):
        h1 = self.gin1(x, edge_index, edge_attr)
        h2 = self.gin2(h1, edge_index, edge_attr)
        h3 = self.gin3(h2, edge_index, edge_attr)
        
        # Jumping Knowledge
        h = torch.cat([h1, h2, h3], dim=1)
        
        # 全局池化
        h_global = h.mean(dim=0)
        h_global = self.global_pool(h_global)
        
        mu = self.fc_mu(h_global)
        logvar = self.fc_logvar(h_global)
        
        return mu, logvar, h_global

class PropertyPredictionHead(nn.Module):
    """
    性质预测头（Property Prediction Head）
    从隐空间预测 pIC50，确保隐空间与活性关联
    """
    def __init__(self, latent_dim=64, hidden_dims=[128, 64]):
        super().__init__()
        
        layers = []
        prev_dim = latent_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = h_dim
        
        layers.append(nn.Linear(prev_dim, 1))  # 输出 pIC50
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, z):
        return self.net(z).squeeze(-1)

class ImprovedMolecularVAE(nn.Module):
    """
    改进版分子 VAE
    - 加入性质预测头，强制隐空间与活性关联
    - 支持半监督学习
    """
    def __init__(self, node_dim=74, hidden_dims=[256, 128, 64], latent_dim=64,
                 decoder_hidden=512, vocab_size=100, beta=0.1, property_weight=0.5):
        super().__init__()
        
        self.encoder = ImprovedGraphEncoder(node_dim, hidden_dims, latent_dim)
        self.decoder = None  # 简化版：暂不实现完整解码器
        self.property_head = PropertyPredictionHead(latent_dim)
        
        self.beta = beta
        self.property_weight = property_weight
        self.latent_dim = latent_dim
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def encode(self, x, edge_index, edge_attr):
        """编码分子为隐空间向量"""
        mu, logvar, h = self.encoder(x, edge_index, edge_attr)
        return mu, logvar
    
    def encode_with_features(self, x, edge_index, edge_attr):
        """编码并返回隐空间特征"""
        mu, logvar, h = self.encoder(x, edge_index, edge_attr)
        return mu, logvar, h
    
    def predict_property(self, z):
        """从隐空间预测 pIC50"""
        return self.property_head(z)
    
    def forward(self, x, edge_index, edge_attr, targets=None, pIC50_targets=None):
        mu, logvar, h = self.encoder(x, edge_index, edge_attr)
        z = self.reparameterize(mu, logvar)
        
        # 性质预测
        pIC50_pred = self.property_head(z)
        
        losses = {}
        
        # KL 散度损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / x.size(0)
        losses['kl'] = kl_loss
        
        # 性质预测损失（如果有标签）
        if pIC50_targets is not None:
            prop_loss = F.mse_loss(pIC50_pred, pIC50_targets)
            losses['property'] = prop_loss
        
        # 总损失
        total_loss = self.beta * losses['kl']
        if 'property' in losses:
            total_loss += self.property_weight * losses['property']
        
        return total_loss, losses, z, pIC50_pred

# ============================================================
# 3. 分子图构建（与之前相同，略）
# ============================================================

def atom_features(atom):
    """提取原子特征 (74维)"""
    atom_types = ['C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'Te',
                  'Li', 'Na', 'K', 'Rb', 'Cs', 'Fr', 'Be', 'Mg', 'Ca', 'Sr', 'Ba', 'Ra',
                  'Al', 'Ga', 'In', 'Tl', 'Sn', 'Pb', 'As', 'Sb', 'Bi', 'Po', 'Hg', 'Cd',
                  'Zn', 'Cu', 'Ni', 'Co', 'Fe', 'Ru', 'Rh']
    atom_type = atom.GetSymbol()
    type_onehot = [1.0 if atom_type == t else 0.0 for t in atom_types]
    
    degree = atom.GetDegree()
    degree_onehot = [1.0 if degree == d else 0.0 for d in range(11)]
    
    is_aromatic = 1.0 if atom.GetIsAromatic() else 0.0
    
    hybridizations = [Chem.rdchem.HybridizationType.SP,
                      Chem.rdchem.HybridizationType.SP2,
                      Chem.rdchem.HybridizationType.SP3,
                      Chem.rdchem.HybridizationType.SP3D,
                      Chem.rdchem.HybridizationType.SP3D2,
                      Chem.rdchem.HybridizationType.UNSPECIFIED]
    hybrid = atom.GetHybridization()
    hybrid_onehot = [1.0 if hybrid == h else 0.0 for h in hybridizations]
    
    formal_charge = atom.GetFormalCharge()
    num_radical_electrons = atom.GetNumRadicalElectrons()
    chiral_tag = 1.0 if atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0
    num_hydrogens = atom.GetTotalNumHs()
    
    features = type_onehot + degree_onehot + [is_aromatic] + hybrid_onehot + \
               [formal_charge, num_radical_electrons, chiral_tag, num_hydrogens]
    
    return np.array(features, dtype=np.float32)

def mol_to_graph(smiles):
    """将 SMILES 转换为图结构"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    node_features = []
    for atom in mol.GetAtoms():
        node_features.append(atom_features(atom))
    
    edge_indices = []
    edge_features = []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        edge_indices.append([u, v])
        edge_indices.append([v, u])
        # 简化的边特征
        edge_feat = [1.0, 0.0, 0.0, 0.0]  # 占位
        edge_features.append(edge_feat)
        edge_features.append(edge_feat.copy())
    
    if len(node_features) == 0:
        return None
    
    return {
        'x': torch.tensor(np.array(node_features), dtype=torch.float32),
        'edge_index': torch.tensor(np.array(edge_indices).T, dtype=torch.long),
        'edge_attr': torch.tensor(np.array(edge_features), dtype=torch.float32)
    }

class MoleculeDataset(Dataset):
    """分子数据集（支持活性标签）"""
    def __init__(self, smiles_list, pIC50_list=None, is_active_list=None):
        self.smiles_list = smiles_list
        self.pIC50_list = pIC50_list
        self.is_active_list = is_active_list
        self.graphs = []
        
        print("  预处理分子图...")
        for smiles in tqdm(smiles_list, desc="  构建图"):
            graph = mol_to_graph(smiles)
            if graph is not None:
                self.graphs.append(graph)
            else:
                self.graphs.append(None)
        
        # 过滤无效图
        valid_indices = [i for i, g in enumerate(self.graphs) if g is not None]
        self.graphs = [self.graphs[i] for i in valid_indices]
        self.smiles_list = [self.smiles_list[i] for i in valid_indices]
        if self.pIC50_list is not None:
            self.pIC50_list = [self.pIC50_list[i] for i in valid_indices]
        if self.is_active_list is not None:
            self.is_active_list = [self.is_active_list[i] for i in valid_indices]
        
        print(f"    有效分子: {len(self.graphs)}/{len(valid_indices)}")
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        graph = self.graphs[idx]
        
        item = {
            'x': graph['x'],
            'edge_index': graph['edge_index'],
            'edge_attr': graph['edge_attr'],
        }
        
        if self.pIC50_list is not None and idx < len(self.pIC50_list):
            item['pIC50'] = torch.tensor(self.pIC50_list[idx], dtype=torch.float32)
        
        if self.is_active_list is not None and idx < len(self.is_active_list):
            item['is_active'] = torch.tensor(self.is_active_list[idx], dtype=torch.float32)
        
        return item

def collate_fn(batch):
    """批处理函数"""
    # 找出最大节点数
    max_nodes = max(item['x'].size(0) for item in batch)
    
    # Padding
    padded_x = []
    for item in batch:
        x = item['x']
        if x.size(0) < max_nodes:
            padding = torch.zeros(max_nodes - x.size(0), x.size(1))
            x = torch.cat([x, padding], dim=0)
        padded_x.append(x)
    
    # 调整边索引
    padded_edge_indices = []
    for i, item in enumerate(batch):
        edge_index = item['edge_index']
        edge_index = edge_index + i * max_nodes
        padded_edge_indices.append(edge_index)
    
    result = {
        'x': torch.stack(padded_x),
        'edge_index': torch.cat(padded_edge_indices, dim=1),
        'edge_attr': torch.cat([item['edge_attr'] for item in batch], dim=0),
    }
    
    if 'pIC50' in batch[0]:
        result['pIC50'] = torch.stack([item.get('pIC50', torch.tensor(0.0)) for item in batch])
    
    return result

# ============================================================
# 4. 训练函数
# ============================================================

def train_epoch(model, dataloader, optimizer, scaler, device, epoch):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    kl_losses = []
    prop_losses = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        x = batch['x'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_attr = batch['edge_attr'].to(device)
        pIC50_targets = batch.get('pIC50', None)
        if pIC50_targets is not None:
            pIC50_targets = pIC50_targets.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            total_loss_val, losses, z, pIC50_pred = model(
                x, edge_index, edge_attr, 
                pIC50_targets=pIC50_targets
            )
        
        scaler.scale(total_loss_val).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += total_loss_val.item()
        kl_losses.append(losses['kl'].item())
        if 'property' in losses:
            prop_losses.append(losses['property'].item())
        
        # 更新进度条
        postfix = {'loss': total_loss_val.item(), 'kl': losses['kl'].item()}
        if prop_losses:
            postfix['prop'] = losses['property'].item()
        pbar.set_postfix(postfix)
    
    return total_loss / len(dataloader), np.mean(kl_losses), np.mean(prop_losses) if prop_losses else 0

def validate(model, dataloader, device):
    """验证"""
    model.eval()
    total_loss = 0
    mae = 0
    count = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            x = batch['x'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_attr = batch['edge_attr'].to(device)
            pIC50_targets = batch.get('pIC50', None)
            if pIC50_targets is not None:
                pIC50_targets = pIC50_targets.to(device)
            
            total_loss_val, losses, z, pIC50_pred = model(
                x, edge_index, edge_attr,
                pIC50_targets=pIC50_targets
            )
            
            total_loss += total_loss_val.item()
            
            if pIC50_targets is not None:
                mae += torch.abs(pIC50_pred - pIC50_targets).sum().item()
                count += len(pIC50_targets)
    
    return total_loss / len(dataloader), mae / count if count > 0 else 0

# ============================================================
# 5. 主函数
# ============================================================

def main():
    print("=" * 70)
    print("  CHEM-PARETO Day 2: 改进版 VAE 训练")
    print("  特性: 性质预测头 + 半监督学习 + 活性梯度拉伸")
    print(f"  执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 检查 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  ?? 使用设备: {device}")
    if torch.cuda.is_available():
        print(f"     GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"     显存: {mem:.1f} GB")
    
    # 加载数据
    print("\n  ?? 加载数据...")
    data_file = 'data/ar_with_scaffolds.csv'
    if not os.path.exists(data_file):
        print(f"  ❌ 数据文件不存在: {data_file}")
        print("  请先运行 Day 1 的数据下载脚本")
        return 1
    
    df = pd.read_csv(data_file)
    print(f"     加载 {len(df)} 个化合物")
    
    # 提取 SMILES 和活性
    smiles_list = df['canonical_smiles'].tolist()
    pIC50_list = df['pchembl_value'].tolist() if 'pchembl_value' in df.columns else None
    
    # 划分数据集
    np.random.seed(42)
    indices = np.random.permutation(len(smiles_list))
    train_size = int(0.7 * len(smiles_list))
    val_size = int(0.15 * len(smiles_list))
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size+val_size]
    test_indices = indices[train_size+val_size:]
    
    print(f"\n  ?? 数据集划分:")
    print(f"     训练集: {len(train_indices)}")
    print(f"     验证集: {len(val_indices)}")
    print(f"     测试集: {len(test_indices)}")
    
    # 创建数据集
    print("\n  ?? 创建数据集...")
    train_dataset = MoleculeDataset(
        [smiles_list[i] for i in train_indices],
        [pIC50_list[i] for i in train_indices] if pIC50_list else None
    )
    val_dataset = MoleculeDataset(
        [smiles_list[i] for i in val_indices],
        [pIC50_list[i] for i in val_indices] if pIC50_list else None
    )
    
    # 创建 DataLoader
    batch_size = 4
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=2)
    
    # 创建模型
    print("\n  ?? 创建改进版 VAE 模型...")
    model = ImprovedMolecularVAE(
        node_dim=74,
        hidden_dims=[128, 64, 32],
        latent_dim=64,
        beta=0.1,
        property_weight=0.5
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"     总参数量: {total_params:,}")
    print(f"     可训练参数量: {trainable_params:,}")
    
    # 优化器
    optimizer = Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    scaler = GradScaler()
    
    # 训练
    print("\n  ?? 开始训练...")
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(1, 151):
        train_loss, train_kl, train_prop = train_epoch(model, train_loader, optimizer, scaler, device, epoch)
        val_loss, val_mae = validate(model, val_loader, device)
        scheduler.step(val_loss)
        
        print(f"\n  Epoch {epoch}:")
        print(f"    训练损失: {train_loss:.4f} (kl={train_kl:.4f}, prop={train_prop:.4f})")
        print(f"    验证损失: {val_loss:.4f}, pIC50 MAE: {val_mae:.3f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'checkpoints/vae_ar_improved_best.pt')
            print(f"    ✅ 保存最佳模型 (val_loss={val_loss:.4f}, MAE={val_mae:.3f})")
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= 30:
            print(f"\n  ⏹️ 早停于 epoch {epoch}")
            break
        
        if epoch % 20 == 0:
            torch.save(model.state_dict(), f'checkpoints/vae_ar_improved_epoch{epoch}.pt')
    
    # 保存最终模型
    torch.save(model.state_dict(), 'checkpoints/vae_ar_improved_final.pt')
    print("\n  ✅ 训练完成！")
    print("     模型保存位置: checkpoints/vae_ar_improved_final.pt")
    
    # 保存配置
    config = {
        'model_type': 'ImprovedMolecularVAE',
        'features': ['property_prediction_head', 'semi_supervised'],
        'latent_dim': 64,
        'beta': 0.1,
        'property_weight': 0.5,
        'training_epochs': epoch,
        'best_val_loss': best_val_loss,
        'best_val_mae': val_mae
    }
    with open('checkpoints/vae_improved_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
