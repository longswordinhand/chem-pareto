#!/usr/bin/env python3
"""
CHEM-PARETO Day 2: VAE 训练脚本（修复版）
- 修复 CUDA 边索引越界问题
- 简化图卷积实现，使用 PyTorch Geometric 风格
- 加入性质预测头
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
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
# 1. 分子图构建（简化版，避免边索引问题）
# ============================================================

def mol_to_graph_simple(smiles, max_nodes=50):
    """
    将 SMILES 转换为简单的图表示
    使用邻接矩阵而非边索引，避免索引越界
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    n_atoms = mol.GetNumAtoms()
    if n_atoms > max_nodes:
        return None
    
    # 原子特征（简化版：使用 ECFP 风格的简单特征）
    node_features = []
    for atom in mol.GetAtoms():
        # 简化的原子特征：原子类型 one-hot (10种常见原子)
        atomic_num = atom.GetAtomicNum()
        atom_types = [6, 7, 8, 9, 15, 16, 17, 35, 53, 0]  # C, N, O, F, P, S, Cl, Br, I, other
        type_onehot = [1.0 if atomic_num == t else 0.0 for t in atom_types]
        
        # 其他特征
        degree = min(atom.GetDegree(), 4) / 4.0
        is_aromatic = 1.0 if atom.GetIsAromatic() else 0.0
        hybridization = 1.0 if atom.GetHybridization() == Chem.rdchem.HybridizationType.SP2 else 0.0
        
        features = type_onehot + [degree, is_aromatic, hybridization]
        node_features.append(features)
    
    # 邻接矩阵
    adj_matrix = np.zeros((n_atoms, n_atoms), dtype=np.float32)
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        # 键类型权重
        bond_type = bond.GetBondType()
        if bond_type == Chem.rdchem.BondType.SINGLE:
            weight = 1.0
        elif bond_type == Chem.rdchem.BondType.DOUBLE:
            weight = 2.0
        elif bond_type == Chem.rdchem.BondType.TRIPLE:
            weight = 3.0
        elif bond_type == Chem.rdchem.BondType.AROMATIC:
            weight = 1.5
        else:
            weight = 1.0
        adj_matrix[u, v] = weight
        adj_matrix[v, u] = weight
    
    return {
        'x': torch.tensor(node_features, dtype=torch.float32),
        'adj': torch.tensor(adj_matrix, dtype=torch.float32),
        'num_nodes': n_atoms
    }

# ============================================================
# 2. 图卷积网络（使用邻接矩阵，更稳定）
# ============================================================

class GraphConvLayer(nn.Module):
    """简单的图卷积层"""
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, adj):
        # x: [num_nodes, in_dim]
        # adj: [num_nodes, num_nodes]
        
        # 归一化邻接矩阵
        deg = adj.sum(dim=1) + 1e-6
        deg_inv_sqrt = deg.pow(-0.5)
        adj_norm = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)
        
        # 图卷积: H = σ(Â @ X @ W)
        h = torch.mm(adj_norm, x)
        h = self.linear(h)
        h = self.bn(h)
        h = F.relu(h)
        h = self.dropout(h)
        
        return h

class GraphEncoder(nn.Module):
    """图编码器"""
    def __init__(self, node_dim=13, hidden_dims=[64, 32], latent_dim=32, dropout=0.2):
        super().__init__()
        
        self.conv1 = GraphConvLayer(node_dim, hidden_dims[0], dropout)
        self.conv2 = GraphConvLayer(hidden_dims[0], hidden_dims[1], dropout)
        
        # 全局池化后的输出
        self.fc_mu = nn.Linear(hidden_dims[1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[1], latent_dim)
    
    def forward(self, x, adj):
        h = self.conv1(x, adj)
        h = self.conv2(h, adj)
        
        # 全局平均池化
        h_graph = h.mean(dim=0)
        
        mu = self.fc_mu(h_graph)
        logvar = self.fc_logvar(h_graph)
        
        return mu, logvar

class PropertyPredictionHead(nn.Module):
    """性质预测头"""
    def __init__(self, latent_dim=32, hidden_dims=[64, 32]):
        super().__init__()
        layers = []
        prev_dim = latent_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)
    
    def forward(self, z):
        return self.net(z).squeeze(-1)

class MolecularVAE(nn.Module):
    """分子 VAE 模型"""
    def __init__(self, node_dim=13, hidden_dims=[64, 32], latent_dim=32, 
                 beta=0.1, property_weight=0.5):
        super().__init__()
        
        self.encoder = GraphEncoder(node_dim, hidden_dims, latent_dim)
        self.property_head = PropertyPredictionHead(latent_dim)
        
        self.beta = beta
        self.property_weight = property_weight
        self.latent_dim = latent_dim
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def encode(self, x, adj):
        mu, logvar = self.encoder(x, adj)
        return mu, logvar
    
    def predict_property(self, z):
        return self.property_head(z)
    
    def forward(self, x, adj, pIC50_targets=None):
        mu, logvar = self.encoder(x, adj)
        z = self.reparameterize(mu, logvar)
        
        # KL 散度损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / x.size(0) if x.size(0) > 0 else kl_loss
        
        losses = {'kl': kl_loss}
        
        # 性质预测
        pIC50_pred = self.property_head(z)
        
        if pIC50_targets is not None:
            prop_loss = F.mse_loss(pIC50_pred, pIC50_targets)
            losses['property'] = prop_loss
            total_loss = self.beta * kl_loss + self.property_weight * prop_loss
        else:
            total_loss = self.beta * kl_loss
        
        return total_loss, losses, z, pIC50_pred

# ============================================================
# 3. 数据集类
# ============================================================

class MoleculeDataset(Dataset):
    """分子数据集"""
    def __init__(self, smiles_list, pIC50_list=None, max_nodes=50):
        self.smiles_list = smiles_list
        self.pIC50_list = pIC50_list
        self.graphs = []
        self.valid_indices = []
        
        print("  预处理分子图...")
        for idx, smiles in enumerate(tqdm(smiles_list, desc="  构建图")):
            graph = mol_to_graph_simple(smiles, max_nodes)
            if graph is not None:
                self.graphs.append(graph)
                self.valid_indices.append(idx)
        
        # 更新列表
        self.smiles_list = [self.smiles_list[i] for i in self.valid_indices]
        if self.pIC50_list is not None:
            self.pIC50_list = [self.pIC50_list[i] for i in self.valid_indices]
        
        print(f"    有效分子: {len(self.graphs)}/{len(smiles_list)}")
        
        # 统计活性分布
        if self.pIC50_list:
            active_count = sum(1 for v in self.pIC50_list if v > 7)
            inactive_count = sum(1 for v in self.pIC50_list if v < 5)
            print(f"    高活性分子 (pIC50>7): {active_count}")
            print(f"    低活性分子 (pIC50<5): {inactive_count}")
    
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
        
        return item

def collate_fn(batch):
    """批处理函数：处理不同大小的图"""
    # 找出最大节点数
    max_nodes = max(item['num_nodes'] for item in batch)
    node_dim = batch[0]['x'].size(1)
    
    # Padding
    padded_x = []
    padded_adj = []
    
    for item in batch:
        x = item['x']
        adj = item['adj']
        num_nodes = item['num_nodes']
        
        if num_nodes < max_nodes:
            # 节点特征 padding
            padding = torch.zeros(max_nodes - num_nodes, node_dim)
            x_padded = torch.cat([x, padding], dim=0)
            
            # 邻接矩阵 padding
            adj_padded = torch.zeros(max_nodes, max_nodes)
            adj_padded[:num_nodes, :num_nodes] = adj
        else:
            x_padded = x
            adj_padded = adj
        
        padded_x.append(x_padded)
        padded_adj.append(adj_padded)
    
    result = {
        'x': torch.stack(padded_x),
        'adj': torch.stack(padded_adj),
    }
    
    if 'pIC50' in batch[0]:
        result['pIC50'] = torch.stack([item['pIC50'] for item in batch])
    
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
        adj = batch['adj'].to(device)
        pIC50_targets = batch.get('pIC50', None)
        if pIC50_targets is not None:
            pIC50_targets = pIC50_targets.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            total_loss_val, losses, z, pIC50_pred = model(x, adj, pIC50_targets)
        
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
    
    avg_loss = total_loss / len(dataloader)
    avg_kl = np.mean(kl_losses)
    avg_prop = np.mean(prop_losses) if prop_losses else 0
    
    return avg_loss, avg_kl, avg_prop

def validate(model, dataloader, device):
    """验证"""
    model.eval()
    total_loss = 0
    total_mae = 0
    count = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            x = batch['x'].to(device)
            adj = batch['adj'].to(device)
            pIC50_targets = batch.get('pIC50', None)
            if pIC50_targets is not None:
                pIC50_targets = pIC50_targets.to(device)
            
            total_loss_val, losses, z, pIC50_pred = model(x, adj, pIC50_targets)
            total_loss += total_loss_val.item()
            
            if pIC50_targets is not None:
                total_mae += torch.abs(pIC50_pred - pIC50_targets).sum().item()
                count += len(pIC50_targets)
    
    avg_loss = total_loss / len(dataloader)
    avg_mae = total_mae / count if count > 0 else 0
    
    return avg_loss, avg_mae

# ============================================================
# 5. 主函数
# ============================================================

def main():
    print("=" * 70)
    print("  CHEM-PARETO Day 2: VAE 训练（修复版）")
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
        return 1
    
    df = pd.read_csv(data_file)
    print(f"     加载 {len(df)} 个化合物")
    
    # 提取 SMILES 和活性
    smiles_list = df['canonical_smiles'].tolist()
    pIC50_list = df['pchembl_value'].tolist() if 'pchembl_value' in df.columns else None
    
    # 过滤无效值
    if pIC50_list:
        valid = [i for i, v in enumerate(pIC50_list) if pd.notna(v)]
        smiles_list = [smiles_list[i] for i in valid]
        pIC50_list = [pIC50_list[i] for i in valid]
        print(f"     有效活性值: {len(smiles_list)}")
    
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
    
    if len(train_dataset) == 0:
        print("  ❌ 训练集为空，请检查数据质量")
        return 1
    
    # 创建 DataLoader
    batch_size = 8  # 减小 batch size
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              collate_fn=collate_fn, num_workers=0)  # num_workers=0 避免多进程问题
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    
    # 创建模型
    print("\n  ?? 创建 VAE 模型...")
    model = MolecularVAE(
        node_dim=13,
        hidden_dims=[64, 32],
        latent_dim=32,
        beta=0.1,
        property_weight=0.5
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"     总参数量: {total_params:,}")
    print(f"     可训练参数量: {trainable_params:,}")
    
    # 优化器
    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    scaler = GradScaler()
    
    # 训练
    print("\n  ?? 开始训练...")
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(1, 101):
        train_loss, train_kl, train_prop = train_epoch(model, train_loader, optimizer, scaler, device, epoch)
        val_loss, val_mae = validate(model, val_loader, device)
        scheduler.step(val_loss)
        
        print(f"\n  Epoch {epoch}:")
        print(f"    训练损失: {train_loss:.4f} (kl={train_kl:.4f}, prop={train_prop:.4f})")
        print(f"    验证损失: {val_loss:.4f}, pIC50 MAE: {val_mae:.3f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), 'checkpoints/vae_ar_best.pt')
            print(f"    ✅ 保存最佳模型 (val_loss={val_loss:.4f}, MAE={val_mae:.3f})")
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= 20:
            print(f"\n  ⏹️ 早停于 epoch {epoch}")
            break
        
        if epoch % 20 == 0:
            torch.save(model.state_dict(), f'checkpoints/vae_ar_epoch{epoch}.pt')
    
    # 保存最终模型
    torch.save(model.state_dict(), 'checkpoints/vae_ar_final.pt')
    print("\n  ✅ 训练完成！")
    print("     模型保存位置: checkpoints/vae_ar_final.pt")
    
    # 保存配置
    config = {
        'model_type': 'MolecularVAE',
        'node_dim': 13,
        'hidden_dims': [64, 32],
        'latent_dim': 32,
        'beta': 0.1,
        'property_weight': 0.5,
        'training_epochs': epoch,
        'best_val_loss': best_val_loss,
        'best_val_mae': val_mae
    }
    with open('checkpoints/vae_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    return 0

if __name__ == '__main__':
    # 设置 CUDA 调试环境变量（可选）
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    sys.exit(main())
