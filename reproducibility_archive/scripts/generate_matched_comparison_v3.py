#!/usr/bin/env python3
"""Generate matched-condition v3 docking comparison figure with bootstrap CIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
BASELINES_DIR = ROOT / "results" / "runs" / "post_nds_v3_baselines"


def load_legacy() -> pd.DataFrame:
    rows = []
    legacy_map = [
        ("results/docking_results_final.csv", "MO-PPO (legacy)", "score"),
        ("results/docking_flat_rl.csv", "Flat RL (legacy)", "score"),
        ("results/docking_weighted_rl.csv", "Weighted RL (legacy)", "score"),
    ]
    for path, model, col in legacy_map:
        p = ROOT / path
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if col not in df.columns:
            continue
        sub = df[[col]].dropna().rename(columns={col: "docking_score"})
        sub["Model"] = model
        sub["panel"] = "Legacy"
        rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_matched(top_n: int) -> pd.DataFrame:
    rows = []
    matched_map = [
        ("results/docking_moppo_v3.csv", "MO-PPO (v3)"),
        ("results/docking_flat_rl_v3.csv", "Flat RL (v3)"),
        ("results/docking_weighted_rl_v3.csv", "Weighted RL (v3)"),
    ]
    for path, model in matched_map:
        p = ROOT / path
        if not p.exists():
            continue
        df = pd.read_csv(p).head(top_n)
        sub = df[["score"]].dropna().rename(columns={"score": "docking_score"})
        sub["Model"] = model
        sub["panel"] = "Matched v3"
        rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_stats(top_n: int) -> pd.DataFrame:
    for name in (
        f"comparison_stats_v3_matched_top{top_n}.csv",
        "comparison_stats_v3_matched.csv",
    ):
        for base in (BASELINES_DIR, OUT):
            path = base / name
            if path.exists():
                return pd.read_csv(path)
    return pd.DataFrame()


def plot_matched_with_ci(matched: pd.DataFrame, stats: pd.DataFrame, top_n: int) -> None:
    order = ["Flat RL (v3)", "Weighted RL (v3)", "MO-PPO (v3)"]
    present = [m for m in order if m in matched["Model"].unique()]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(
        data=matched,
        x="Model",
        y="docking_score",
        order=present,
        ax=ax,
        palette="Set2",
        width=0.5,
    )
    sns.stripplot(
        data=matched,
        x="Model",
        y="docking_score",
        order=present,
        ax=ax,
        color="black",
        alpha=0.55,
        size=5,
        jitter=0.12,
    )
    if not stats.empty and {"ci_lo", "ci_hi", "mean"}.issubset(stats.columns):
        xpos = np.arange(len(present))
        means = []
        err_lo = []
        err_hi = []
        for model in present:
            row = stats[stats["Model"] == model]
            if row.empty:
                means.append(np.nan)
                err_lo.append(0)
                err_hi.append(0)
                continue
            m = float(row["mean"].iloc[0])
            lo = float(row["ci_lo"].iloc[0])
            hi = float(row["ci_hi"].iloc[0])
            means.append(m)
            err_lo.append(m - lo)
            err_hi.append(hi - m)
        ax.errorbar(
            xpos,
            means,
            yerr=[err_lo, err_hi],
            fmt="D",
            color="0.15",
            capsize=4,
            markersize=7,
            label="Bootstrap 95% CI (mean)",
            zorder=5,
        )
        ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"Matched v3 (policy decode, top {top_n})")
    ax.set_ylabel("GNINA/Vina score (kcal/mol)")
    ax.tick_params(axis="x", rotation=15)
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(OUT / f"model_comparison_vina_v3_matched_top{top_n}.png", dpi=300)
    fig.savefig(OUT / "model_comparison_vina_v3_matched.png", dpi=300)
    plt.close(fig)


def write_latex_table(stats: pd.DataFrame, top_n: int) -> None:
    if stats.empty:
        return
    lines = [
        "% Auto-generated: scripts/generate_matched_comparison_v3.py",
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Model & $n$ & Mean & 95\\% CI low & 95\\% CI high \\\\",
        "\\midrule",
    ]
    for _, row in stats.iterrows():
        name = str(row["Model"]).replace(" (v3)", "")
        lines.append(
            f"{name} & {int(row['n'])} & {row['mean']:.2f} & "
            f"{row['ci_lo']:.2f} & {row['ci_hi']:.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{center}", ""])
    (OUT / f"matched_docking_top{top_n}_table.tex").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    legacy = load_legacy()
    matched = load_matched(args.top_n)
    if matched.empty:
        raise FileNotFoundError(
            "Run: python scripts/run_baselines_v3.py --skip-train --top-n "
            f"{args.top_n}"
        )

    all_df = pd.concat([legacy, matched], ignore_index=True)
    all_df.to_csv(OUT / "comparison_all_panels.csv", index=False)

    stats = load_stats(args.top_n)
    if stats.empty:
        stats = (
            matched.groupby("Model")["docking_score"]
            .agg(["mean", "std", "min", "count"])
            .reset_index()
            .rename(columns={"count": "n"})
        )

    stats.to_csv(OUT / f"comparison_stats_v3_matched_top{args.top_n}.csv", index=False)
    write_latex_table(stats, args.top_n)

    sns.set_theme(style="whitegrid")
    if not legacy.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        sns.boxplot(data=legacy, x="Model", y="docking_score", ax=axes[0], palette="Pastel1")
        sns.stripplot(data=legacy, x="Model", y="docking_score", ax=axes[0], color="black", alpha=0.5, size=4)
        axes[0].set_title("Legacy candidate exports")
        plot_ax = axes[1]
    else:
        fig, plot_ax = plt.subplots(figsize=(7, 5))
        axes = [plot_ax]

    order = ["Flat RL (v3)", "Weighted RL (v3)", "MO-PPO (v3)"]
    present = [m for m in order if m in matched["Model"].unique()]
    sns.boxplot(data=matched, x="Model", y="docking_score", order=present, ax=plot_ax, palette="Set2")
    sns.stripplot(data=matched, x="Model", y="docking_score", order=present, ax=plot_ax, color="black", alpha=0.5, size=4)
    if not stats.empty and "ci_lo" in stats.columns:
        xpos = np.arange(len(present))
        for i, model in enumerate(present):
            row = stats[stats["Model"] == model]
            if row.empty:
                continue
            m = float(row["mean"].iloc[0])
            lo = float(row["ci_lo"].iloc[0])
            hi = float(row["ci_hi"].iloc[0])
            plot_ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="D", color="0.15", capsize=4, zorder=5)
    plot_ax.set_title(f"Matched v3 (policy decode, top {args.top_n})")
    for ax in axes:
        ax.set_ylabel("GNINA/Vina score (kcal/mol)")
        ax.tick_params(axis="x", rotation=20)
        ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(OUT / f"model_comparison_vina_top{args.top_n}.png", dpi=300)

    plot_matched_with_ci(matched, stats, args.top_n)
    print(stats)
    print(f"Wrote {OUT / f'model_comparison_vina_v3_matched_top{args.top_n}.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
