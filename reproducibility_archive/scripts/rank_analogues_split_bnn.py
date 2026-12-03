#!/usr/bin/env python3
"""Re-rank prospective analogues using scaffold-held-out BNN checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from scripts.revision_prepare_jcheminf import (
    canonicalize,
    descriptor_proxies,
    fingerprint,
    load_bnn,
    max_similarity,
    murcko_scaffold,
    predict_objectives,
)
from scripts.scaffold_hop_enumerator import murcko_scaffold_smiles


def load_split_bnn(device):
    ckpt_path = ROOT / "results" / "runs" / "bnn_scaffold_split_v1" / "bnn_scaffold_split.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Run train_bnn_scaffold_split.py first: {ckpt_path}")
    from scripts.bnn_predictor import BNNProxy

    ckpt = torch.load(ckpt_path, map_location=device)
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    bnn.load_state_dict(ckpt["model_state_dict"])
    bnn.eval()
    return bnn, ckpt["Y_mean"].cpu().numpy(), ckpt["Y_std"].cpu().numpy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="results/revision/prospective_analogues_scaffold_novel.csv",
    )
    parser.add_argument(
        "--output",
        default="results/revision/prospective_analogues_scaffold_novel_splitbnn.csv",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae, bnn_full, y_mean_full, y_std_full = load_bnn(device)
    bnn_split, y_mean, y_std = load_split_bnn(device)

    df = pd.read_csv(ROOT / args.input)
    train = pd.read_csv(ROOT / "data" / "ar_with_scaffolds_v2.csv")
    train_scaffolds = {canonicalize(s) for s in train["murcko_scaffold"].dropna()}
    train_fps = [fingerprint(s) for s in train["canonical_smiles"] if canonicalize(s)]
    train_fps = [fp for fp in train_fps if fp is not None]

    rows = []
    for _, row in df.iterrows():
        smiles = row["SMILES"]
        pred_full = predict_objectives(smiles, vae, bnn_full, y_mean_full, y_std_full, device)
        pred_split = predict_objectives(smiles, vae, bnn_split, y_mean, y_std, device)
        if pred_split is None:
            continue
        fp = fingerprint(smiles)
        sim = max_similarity(fp, train_fps)
        desc = descriptor_proxies(smiles)
        scaf = murcko_scaffold(smiles) or murcko_scaffold_smiles(smiles)
        out = dict(row)
        out.update(pred_split)
        out["AR_pIC50_BNN_full"] = pred_full["AR_pIC50_BNN"] if pred_full else None
        out["Revision_score_split_bnn"] = (
            0.35 * pred_split["AR_pIC50_BNN"]
            + 1.5 * desc["QED"]
            + 0.8 * (1.0 - sim)
            - 0.25 * desc["hERG_pIC50_proxy"]
            - 0.05 * max(0.0, desc["logBB_proxy"])
        )
        out["Murcko_scaffold"] = scaf
        out["train_scaffold_match"] = bool(scaf in train_scaffolds) if scaf else False
        rows.append(out)

    out_df = pd.DataFrame(rows).sort_values("Revision_score_split_bnn", ascending=False)
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    summary = {
        "n_input": int(len(df)),
        "n_scored": int(len(out_df)),
        "top5_split_bnn_AR": out_df.head(5)["AR_pIC50_BNN"].tolist(),
        "top5_full_bnn_AR": out_df.head(5)["AR_pIC50_BNN_full"].tolist(),
        "output": str(out_path.relative_to(ROOT)),
    }
    meta_path = out_path.with_suffix(".summary.json")
    meta_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
