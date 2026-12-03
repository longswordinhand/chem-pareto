#!/usr/bin/env python3
"""Generate SI figures: MO-PPO training curves (3 seeds) and scaffold-novel summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
RUNS = ROOT / "results" / "runs"


def plot_training_curves() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    seeds = [42, 43, 44]
    for seed in seeds:
        log_path = RUNS / f"post_nds_v3_seed{seed}" / "training_log.csv"
        if not log_path.exists():
            continue
        df = pd.read_csv(log_path)
        axes[0].plot(df["episode"], df["nd_front_size"], label=f"seed {seed}")
        if "delta_hv_nonzero_steps" in df.columns:
            axes[1].plot(df["episode"], df["delta_hv_nonzero_steps"], label=f"seed {seed}")
        else:
            axes[1].plot(df["episode"], (df["delta_hv_sum"] > 0).astype(int), label=f"seed {seed}")

    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Non-dominated archive size")
    axes[0].set_title("MO-PPO post_nds_v3")
    axes[0].legend()

    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Non-zero advantage steps / 100 ep")
    axes[1].set_title("Logged training signal")
    axes[1].legend()

    plt.tight_layout()
    out = OUT / "moppo_v3_training_curves.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def scaffold_novel_summary() -> dict:
    path = ROOT / "results" / "revision" / "prospective_analogues.csv"
    df = pd.read_csv(path)
    summary = {
        "n_total": int(len(df)),
        "n_scaffold_match": int(df["train_scaffold_match"].sum()) if "train_scaffold_match" in df.columns else None,
        "n_scaffold_novel": int((~df["train_scaffold_match"]).sum()) if "train_scaffold_match" in df.columns else None,
        "top8_scaffold_match": int(df.head(8)["train_scaffold_match"].sum()) if "train_scaffold_match" in df.columns else None,
    }
    (OUT / "scaffold_novel_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    curve_path = plot_training_curves()
    summary = scaffold_novel_summary()
    print(json.dumps(summary, indent=2))
    print(f"Wrote {curve_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
