#!/usr/bin/env python3
"""
CHEM-PARETO Day 2: VAE 训练脚本（稳定版）
- 修复邻接矩阵维度问题
- 使用逐图处理而非批处理，避免 padding 问题
- 简化模型架构
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pandas as pd
import numpy as np
from rdkit import Chem
from tqdm import tqdm
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 1. 分子图构建
# ============================================================

def mol_to_graph_dict(smiles, max_nodes=50):
    """
    将 SMILES 转换为图表示
    返回节点特征和邻接矩阵
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    n_atoms = mol.GetNumAtoms()
    if n_atoms > max_nodes or n_atoms < 2:
        return None
    
    # 原子特征（12维）
    node_features = []
    for atom in mol.GetAtoms():
        # 原子类型 one-hot (C, N, O, F, P, S, Cl, Br, I, 其他)
        atomic_num = atom.GetAtomicNum()
        atom_types = [6, 7, 8, 9, 15, 16, 17, 35, 53]
        type_onehot = [1.0 if atomic_num == t else 0.0 for t in atom_types]
        # 其他原子
        if atomic_num not in atom_types:
            type_onehot = [0.0] * len(atom_types) + [1.0]
        else:
            type_onehot = type_onehot + [0.0]
        
        # 其他特征
        degree = min(atom.GetDegree(), 4) / 4.0
        is_aromatic = 1.0 if atom.GetIsAromatic() else 0.0
        is_in_ring = 1.0 if atom.IsInRing() else 0.0
        hybridization = 1.0 if atom.GetHybridization() == Chem.rdchem.HybridizationType.SP2 else 0.0
        formal_charge = atom.GetFormalCharge() / 2.0  # 归一化
        
        features = type_onehot + [degree, is_aromatic, is_in_ring, hybridization, formal_charge]
        node_features.append(features)
    
    # 邻接矩阵
    adj = np.zeros((n_atoms, n_atoms), dtype=np.float32)
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    
    # 添加自环
    adj = adj + np.eye(n_atoms, dtype=np.float32)
    
    return {
        'x': torch.tensor(node_features, dtype=torch.float32),
        'adj': torch.tensor(adj, dtype=torch.float32),
        'num_nodes': n_atoms
    }

# ============================================================
# 2. 简化的图卷积网络
# ============================================================

class SimpleGraphConv(nn.Module):
    """简化的图卷积层"""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
    
    def forward(self, x, adj):
        # x: [N, in_dim], adj: [N, N]
        # 归一化邻接矩阵
        deg = adj.sum(dim=1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        adj_norm = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)
        
        # 图卷积
        h = torch.mm(adj_norm, x)
        h = self.linear(h)
        h = F.relu(h)
        return h

class GraphEncoder(nn.Module):
    """图编码器"""
    def __init__(self, node_dim=18, hidden_dim=32, latent_dim=16):
        super().__init__()
        self.conv1 = SimpleGraphConv(node_dim, hidden_dim)
        self.conv2 = SimpleGraphConv(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x, adj):
        h = self.conv1(x, adj)
        h = self.conv2(h, adj)
        # 全局平均池化
        h_graph = h.mean(dim=0)
        mu = self.fc_mu(h_graph)
        logvar = self.fc_logvar(h_graph)
        return mu, logvar

class PropertyPredictor(nn.Module):
    """性质预测器"""
    def __init__(self, latent_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    
    def forward(self, z):
        return self.net(z).squeeze(-1)

class MolecularVAE(nn.Module):
    """分子 VAE (Semi-supervised V2)"""
    def __init__(self, node_dim=18, hidden_dim=32, latent_dim=16, beta=0.1, prop_weight=0.5):
        super().__init__()
        self.encoder = GraphEncoder(node_dim, hidden_dim, latent_dim)
        self.predictor = PropertyPredictor(latent_dim)
        self.beta = beta
        self.prop_weight = prop_weight
        self.use_grad_checkpointing = False

    def gradient_checkpointing_enable(self):
        self.use_grad_checkpointing = True
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, adj, target_pIC50=None, confidence=1.0):
        mu, logvar = self.encoder(x, adj)
        z = self.reparameterize(mu, logvar)
        
        # KL 损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # 性质预测
        pred_pIC50 = self.predictor(z)
        
        total_loss = self.beta * kl_loss
        
        if target_pIC50 is not None:
            # 加权性质损失
            prop_loss = confidence * F.mse_loss(pred_pIC50, target_pIC50)
            total_loss = total_loss + self.prop_weight * prop_loss
            return total_loss, kl_loss, prop_loss, pred_pIC50, z
        else:
            return total_loss, kl_loss, None, pred_pIC50, z
    
    def encode(self, x, adj):
        mu, _ = self.encoder(x, adj)
        return mu

# ============================================================
# 3. 数据集类（逐图处理，不批处理）
# ============================================================

class MoleculeDataset(Dataset):
    def __init__(self, smiles_list, pIC50_list=None):
        self.smiles_list = smiles_list
        self.pIC50_list = pIC50_list
        self.graphs = []
        self.valid_indices = []
        
        print("  构建分子图...")
        for idx, smiles in enumerate(tqdm(smiles_list, desc="  处理")):
            graph = mol_to_graph_dict(smiles)
            if graph is not None:
                self.graphs.append(graph)
                self.valid_indices.append(idx)
        
        # 更新列表
        self.smiles_list = [self.smiles_list[i] for i in self.valid_indices]
        if self.pIC50_list is not None:
            self.pIC50_list = [self.pIC50_list[i] for i in self.valid_indices]
        
        print(f"    有效分子: {len(self.graphs)}/{len(smiles_list)}")
        
        if self.pIC50_list:
            active = sum(1 for v in self.pIC50_list if v > 7)
            print(f"    高活性 (pIC50>7): {active}")
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        graph = self.graphs[idx]
        item = {
            'x': graph['x'],
            'adj': graph['adj'],
            'num_nodes': graph['num_nodes']
        }
        if self.pIC50_list is not None:
            item['pIC50'] = torch.tensor(self.pIC50_list[idx], dtype=torch.float32)
            # 增加置信度逻辑
            # 这里简单模拟：如果有 relation 且不为 '='，置信度降低
            item['confidence'] = torch.tensor(1.0, dtype=torch.float32)
        return item

def collate_graphs(batch):
    """批处理：将多个图堆叠成 batch"""
    # 由于每个图大小不同，返回列表而非堆叠
    return batch

# ============================================================
# 4. 训练函数（逐图处理）
# ============================================================

def train_epoch(model, dataloader, optimizer, device, epoch):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    total_kl = 0
    total_prop = 0
    count = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    all_z = []
    all_y = []
    
    for batch in pbar:
        for graph in batch:
            x = graph['x'].to(device)
            adj = graph['adj'].to(device)
            target = graph.get('pIC50', None)
            conf = graph.get('confidence', torch.tensor(1.0)).to(device)
            
            if target is not None:
                target = target.to(device)
            
            optimizer.zero_grad()
            
            if target is not None:
                loss, kl_loss, prop_loss, pred, z = model(x, adj, target, conf)
                total_prop += prop_loss.item()
                all_z.append(z.detach().cpu().numpy())
                all_y.append(target.detach().cpu().numpy())
            else:
                loss, kl_loss, _, _, z = model(x, adj)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_kl += kl_loss.item()
            count += 1
            
            pbar.set_postfix({'loss': loss.item(), 'kl': kl_loss.item()})
    
    # 计算潜空间与活性的相关性
    correlation = 0
    if len(all_z) > 10:
        all_z = np.stack(all_z)
        all_y = np.array(all_y)
        # 简单取潜空间第一维与活性的相关性作为监控指标
        correlation = np.corrcoef(all_z[:, 0], all_y)[0, 1]
    
    return total_loss / count, total_kl / count, total_prop / count if total_prop > 0 else 0, correlation

def validate(model, dataloader, device):
    """验证"""
    model.eval()
    total_loss = 0
    total_mae = 0
    count = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            for graph in batch:
                x = graph['x'].to(device)
                adj = graph['adj'].to(device)
                target = graph.get('pIC50', None)
                
                if target is not None:
                    target = target.to(device)
                    loss, kl_loss, prop_loss, pred, _ = model(x, adj, target)
                    total_loss += loss.item()
                    total_mae += torch.abs(pred - target).item()
                    count += 1
    
    return total_loss / count, total_mae / count

# ============================================================
# 5. 主函数
# ============================================================

def main():
    print("=" * 70)
    print("  CHEM-PARETO: VAE 训练（稳定版）")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 检查 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # 加载数据
    print("\n  加载数据...")
    data_file = 'data/ar_with_scaffolds_v2.csv'
    if not os.path.exists(data_file):
        print(f"  错误: 数据文件不存在 - {data_file}")
        return 1
    
    df = pd.read_csv(data_file)
    print(f"    原始数据: {len(df)} 个化合物")
    
    # 提取数据
    smiles_list = df['canonical_smiles'].tolist()
    pIC50_list = df['pchembl_value'].tolist() if 'pchembl_value' in df.columns else None
    
    if pIC50_list:
        valid = [i for i, v in enumerate(pIC50_list) if pd.notna(v)]
        smiles_list = [smiles_list[i] for i in valid]
        pIC50_list = [pIC50_list[i] for i in valid]
        print(f"    有效活性: {len(smiles_list)}")
    
    # 划分数据集
    np.random.seed(42)
    indices = np.random.permutation(len(smiles_list))
    train_size = int(0.7 * len(smiles_list))
    val_size = int(0.15 * len(smiles_list))
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size+val_size]
    test_indices = indices[train_size+val_size:]
    
    print(f"\n  数据集划分:")
    print(f"    训练: {len(train_indices)}")
    print(f"    验证: {len(val_indices)}")
    print(f"    测试: {len(test_indices)}")
    
    # 创建数据集
    print("\n  创建训练集...")
    train_dataset = MoleculeDataset(
        [smiles_list[i] for i in train_indices],
        [pIC50_list[i] for i in train_indices] if pIC50_list else None
    )
    
    print("\n  创建验证集...")
    val_dataset = MoleculeDataset(
        [smiles_list[i] for i in val_indices],
        [pIC50_list[i] for i in val_indices] if pIC50_list else None
    )
    
    if len(train_dataset) == 0:
        print("  错误: 训练集为空")
        return 1
    
    # DataLoader (batch_size=1 确保逐图处理)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_graphs)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_graphs)
    
    # 创建模型
    print("\n  创建模型...")
    node_dim = train_dataset.graphs[0]['x'].shape[1] if len(train_dataset.graphs) > 0 else 18
    print(f"    节点特征维度: {node_dim}")
    
    model = MolecularVAE(
        node_dim=node_dim,
        hidden_dim=32,
        latent_dim=16,
        beta=0.1,
        prop_weight=0.1
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    参数量: {total_params:,}")
    
    # 优化器
    optimizer = Adam(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # 训练
    print("\n  开始训练...")
    best_val_loss = float('inf')
    patience = 0
    
    for epoch in range(1, 21): # 缩短训练周期用于演示
        train_loss, train_kl, train_prop, latent_corr = train_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, val_mae = validate(model, val_loader, device)
        scheduler.step(val_loss)
        
        print(f"\n  Epoch {epoch}:")
        print(f"    训练: loss={train_loss:.4f}, kl={train_kl:.4f}, prop={train_prop:.4f}")
        print(f"    监控: Latent-Activity Correlation = {latent_corr:.3f}")
        print(f"    验证: loss={val_loss:.4f}, pIC50 MAE={val_mae:.3f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), 'checkpoints/vae_ar_v3_best.pt')
            print(f"    ✅ 保存最佳模型 (MAE={val_mae:.3f})")
            patience = 0
        else:
            patience += 1
        
        if patience >= 10:
            print(f"\n  早停于 epoch {epoch}")
            break
    
    # 保存最终模型
    torch.save(model.state_dict(), 'checkpoints/vae_ar_v2_final.pt')
    print("\n  ✅ 训练完成！")
    print("    模型: checkpoints/vae_ar_v2_final.pt")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
