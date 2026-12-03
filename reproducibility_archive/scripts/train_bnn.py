#!/usr/bin/env python3
"""Train BNN with versioned checkpoint metadata."""

from __future__ import annotations

import argparse
import hashlib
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


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_bnn(
    data_path: str = "data/ar_multiobj_evaluated.csv",
    output_path: str = "checkpoints/bnn_proxy_best.pt",
    run_tag: str = "default",
    epochs: int = 100,
) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_path = resolve_vae_checkpoint()
    if vae_path is None or not Path(data_path).exists():
        print("Missing VAE checkpoint or multi-objective data.")
        return 1

    df = pd.read_csv(data_path)
    sample_g = mol_to_graph_dict(df["canonical_smiles"].iloc[0])
    node_dim = sample_g["x"].shape[1]

    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()

    z_list, y_list = [], []
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Extract z"):
            graph = mol_to_graph_dict(row["canonical_smiles"])
            if graph is None:
                continue
            x = graph["x"].to(device)
            adj = graph["adj"].to(device)
            z_list.append(vae.encode(x, adj).cpu().squeeze())
            y_list.append(torch.tensor([row[o] for o in OBJECTIVES], dtype=torch.float32))

    Z = torch.stack(z_list)
    Y = torch.stack(y_list)
    y_mean = Y.mean(dim=0)
    y_std = Y.std(dim=0)
    y_norm = (Y - y_mean) / y_std

    loader = DataLoader(TensorDataset(Z, y_norm), batch_size=64, shuffle=True)
    model = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    model.train()
    losses = []
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for z_batch, y_batch in loader:
            z_batch, y_batch = z_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            mu, logvar = model(z_batch)
            loss = loss_fn(mu, logvar, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        mean_loss = epoch_loss / len(loader)
        losses.append(mean_loss)
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} - NLL: {mean_loss:.4f}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "Y_mean": y_mean,
        "Y_std": y_std,
        "run_tag": run_tag,
        "vae_checkpoint": vae_path,
        "data_path": data_path,
        "data_sha256": file_sha256(data_path),
        "proxy_source": "scripts/evaluate_objectives.py (deterministic)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_nll": float(losses[-1]),
        "epochs": epochs,
    }
    torch.save(payload, out)

    manifest = out.with_suffix(".manifest.json")
    manifest.write_text(json.dumps({k: v for k, v in payload.items() if k != "model_state_dict"}, indent=2, default=str))
    print(f"✅ BNN saved to {out} (tag={run_tag}, final NLL={losses[-1]:.4f})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ar_multiobj_evaluated.csv")
    parser.add_argument("--output", default="checkpoints/bnn_proxy_best.pt")
    parser.add_argument("--run-tag", default="post_nds_v1")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    return train_bnn(args.data, args.output, args.run_tag, args.epochs)


if __name__ == "__main__":
    raise SystemExit(main())
