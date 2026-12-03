#!/usr/bin/env python3
"""Combine Path-C RL baselines with external controls for docking comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUT = ROOT / "results" / "analysis"


def load_docking(path: Path, model: str, panel: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    col = "score" if "score" in df.columns else "docking_score"
    sub = df[[col]].dropna().rename(columns={col: "docking_score"})
    sub["Model"] = model
    sub["panel"] = panel
    return sub


def write_latex_table(stats: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "% Auto-generated: scripts/generate_external_comparison_v3.py",
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Control & $n$ & Mean dock & 95\\% CI low & 95\\% CI high \\\\",
        "\\midrule",
    ]
    for _, row in stats.iterrows():
        name = str(row["Model"]).replace(" (v3)", "").replace(" (audit)", "")
        lines.append(
            f"{name} & {int(row['n'])} & {row['mean']:.2f} & "
            f"{row['ci_lo']:.2f} & {row['ci_hi']:.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{center}", ""])
    out_path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    rl_map = [
        (ROOT / "results/docking_flat_rl_v3.csv", "Flat RL (v3)"),
        (ROOT / "results/docking_weighted_rl_v3.csv", "Weighted RL (v3)"),
        (ROOT / "results/docking_moppo_v3.csv", "MO-PPO (v3)"),
    ]
    ext_dir = ROOT / "results/runs/post_nds_v3_external"
    ext_map = [
        (ext_dir / "docking_random_latent_v3.csv", "Random latent (v3)"),
        (ext_dir / "docking_uniform_pool_v3.csv", "Uniform pool (v3)"),
        (ext_dir / "docking_halogen_enum_audit.csv", "Halogen enum (audit)"),
    ]

    for path, model in rl_map + ext_map:
        sub = load_docking(path, model, "Matched + external")
        if not sub.empty:
            sub = sub.head(args.top_n) if len(sub) > args.top_n else sub
            rows.append(sub)

    if not rows:
        raise FileNotFoundError("No docking CSVs found; run external + baselines scripts first.")

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(OUT / "comparison_with_external_v3.csv", index=False)

    stats_path = ext_dir / "comparison_stats_external_v3.csv"
    rl_stats = ROOT / "results/runs/post_nds_v3_baselines" / f"comparison_stats_v3_matched_top{args.top_n}.csv"
    parts = []
    if rl_stats.exists():
        parts.append(pd.read_csv(rl_stats))
    if stats_path.exists():
        parts.append(pd.read_csv(stats_path))
    if parts:
        stats = pd.concat(parts, ignore_index=True)
        stats.to_csv(OUT / "comparison_stats_with_external_v3.csv", index=False)
        ext_only = pd.read_csv(stats_path) if stats_path.exists() else pd.DataFrame()
        if not ext_only.empty and "ci_lo" in ext_only.columns:
            write_latex_table(ext_only, OUT / "external_baselines_docking_table.tex")

    order = [m for _, m in rl_map + ext_map if m in df["Model"].unique()]
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x="Model", y="docking_score", order=order, ax=ax, palette="Set3")
    sns.stripplot(data=df, x="Model", y="docking_score", order=order, ax=ax, color="black", alpha=0.45, size=4)
    if parts and "ci_lo" in stats.columns:
        for i, model in enumerate(order):
            row = stats[stats["Model"] == model]
            if row.empty or pd.isna(row["ci_lo"].iloc[0]):
                continue
            m = float(row["mean"].iloc[0])
            lo = float(row["ci_lo"].iloc[0])
            hi = float(row["ci_hi"].iloc[0])
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="D", color="0.15", capsize=3, zorder=5)
    ax.set_title(f"Matched RL vs external controls (top {args.top_n} dock)")
    ax.set_ylabel("GNINA/Vina score (kcal/mol)")
    ax.tick_params(axis="x", rotation=25)
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(OUT / "model_comparison_with_external_v3.png", dpi=300)
    plt.close(fig)
    print(f"Wrote {OUT / 'model_comparison_with_external_v3.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
