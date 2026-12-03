#!/usr/bin/env python3
"""Train/evaluate BNN with Murcko scaffold hold-out split."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.bnn_predictor import BNNProxy, loss_fn
from scripts.mo_objectives import resolve_vae_checkpoint
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict

OBJECTIVES = ["AR_pIC50", "AR_V7_pIC50", "logBB", "HalfLife_h", "hERG_pIC50"]


def scaffold_split(df: pd.DataFrame, test_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, set[str], set[str]]:
    scaffolds = df["murcko_scaffold"].dropna().unique()
    rng = np.random.RandomState(seed)
    order = scaffolds.copy()
    rng.shuffle(order)
    n_test = max(1, int(round(len(order) * test_frac)))
    test_scaffolds = set(order[:n_test])
    train_scaffolds = set(order[n_test:])
    train_df = df[~df["murcko_scaffold"].isin(test_scaffolds)].copy()
    test_df = df[df["murcko_scaffold"].isin(test_scaffolds)].copy()
    return train_df, test_df, train_scaffolds, test_scaffolds


def encode_dataset(df: pd.DataFrame, vae: MolecularVAE, device: torch.device):
    z_list, y_list, scaffolds = [], [], []
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Extract z"):
            graph = mol_to_graph_dict(row["canonical_smiles"])
            if graph is None:
                continue
            x = graph["x"].to(device)
            adj = graph["adj"].to(device)
            z_list.append(vae.encode(x, adj).cpu().squeeze())
            y_list.append(torch.tensor([row[o] for o in OBJECTIVES], dtype=torch.float32))
            scaffolds.append(row["murcko_scaffold"])
    return torch.stack(z_list), torch.stack(y_list), scaffolds


def evaluate(model: BNNProxy, z: torch.Tensor, y_norm: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    with torch.no_grad():
        mu, logvar = model(z.to(device))
        nll = loss_fn(mu, logvar, y_norm.to(device)).item()
        mae = torch.mean(torch.abs(mu - y_norm.to(device)), dim=0).cpu().numpy()
    return {"nll": float(nll), "mae_per_objective": {o: float(v) for o, v in zip(OBJECTIVES, mae)}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ar_multiobj_evaluated.csv")
    parser.add_argument("--run-tag", default="bnn_scaffold_split_v1")
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir or f"results/runs/{args.run_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df = df.dropna(subset=["murcko_scaffold", "canonical_smiles"] + OBJECTIVES)
    train_df, test_df, train_scaffolds, test_scaffolds = scaffold_split(df, args.test_frac, args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_path = resolve_vae_checkpoint()
    if vae_path is None:
        print("No VAE checkpoint found.")
        return 1

    sample_g = mol_to_graph_dict(train_df["canonical_smiles"].iloc[0])
    vae = MolecularVAE(node_dim=sample_g["x"].shape[1], hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()

    z_train, y_train, _ = encode_dataset(train_df, vae, device)
    z_test, y_test, _ = encode_dataset(test_df, vae, device)

    y_mean = y_train.mean(dim=0)
    y_std = y_std_train = y_train.std(dim=0).clamp(min=1e-6)
    y_train_norm = (y_train - y_mean) / y_std_train
    y_test_norm = (y_test - y_mean) / y_std_train

    loader = DataLoader(TensorDataset(z_train, y_train_norm), batch_size=64, shuffle=True)
    model = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    model.train()
    train_losses = []
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        for z_batch, y_batch in loader:
            z_batch, y_batch = z_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            mu, logvar = model(z_batch)
            loss = loss_fn(mu, logvar, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses.append(epoch_loss / len(loader))
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{args.epochs} - train NLL: {train_losses[-1]:.4f}")

    train_metrics = evaluate(model, z_train, y_train_norm, device)
    test_metrics = evaluate(model, z_test, y_test_norm, device)

    ckpt_path = out_dir / "bnn_scaffold_split.pt"
    payload = {
        "model_state_dict": model.state_dict(),
        "Y_mean": y_mean,
        "Y_std": y_std_train,
        "run_tag": args.run_tag,
        "vae_checkpoint": vae_path,
        "data_path": args.data,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_train_nll": train_losses[-1],
        "split_seed": args.seed,
        "test_frac": args.test_frac,
        "n_train_molecules": int(len(train_df)),
        "n_test_molecules": int(len(test_df)),
        "n_train_scaffolds": len(train_scaffolds),
        "n_test_scaffolds": len(test_scaffolds),
    }
    torch.save(payload, ckpt_path)

    metrics = {
        **{k: v for k, v in payload.items() if k != "model_state_dict"},
        "train_metrics_normalized": train_metrics,
        "test_metrics_normalized": test_metrics,
        "test_scaffold_mae_mean": float(np.mean(list(test_metrics["mae_per_objective"].values()))),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))

    print(f"\n✅ Scaffold-split BNN complete.")
    print(f"   Train molecules: {len(train_df)} ({len(train_scaffolds)} scaffolds)")
    print(f"   Test molecules:  {len(test_df)} ({len(test_scaffolds)} scaffolds)")
    print(f"   Test NLL (norm): {test_metrics['nll']:.4f}")
    print(f"   Test MAE mean:   {metrics['test_scaffold_mae_mean']:.4f}")
    print(f"   Metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
