#!/usr/bin/env python3
# Summarize 3-seed MO-PPO Pareto fronts: hypervolume and objective ranges.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = ["AR_pIC50", "AR_V7_pIC50", "logBB", "HalfLife_h", "hERG_pIC50"]


def min_to_norm_ucb_max(f_min: np.ndarray) -> np.ndarray:
    # Invert pymoo minimization coords to normalized UCB maximization frame.
    f_min = np.asarray(f_min, dtype=float)
    out = -f_min.copy()
    out[..., 4] = f_min[..., 4]
    return out


def load_front(run_dir: Path) -> dict:
    path = run_dir / "pareto_front_final.json"
    data = json.loads(path.read_text())
    front_min = np.asarray(data["front"], dtype=float)
    ref = np.asarray(data["ref_point_min"], dtype=float)
    return {
        "seed": data.get("seed", run_dir.name.split("seed")[-1]),
        "episode": data["episode"],
        "front_min": front_min,
        "ref_point_min": ref,
        "front_size": int(data.get("front_size", len(front_min))),
    }


def std_or_zero(values, ddof: int = 1) -> float:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) <= ddof:
        return 0.0
    return float(np.std(arr, ddof=ddof))


def format_sci(value: float) -> str:
    if value == 0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10 ** exponent)
    return f"${mantissa:.2f}\\times 10^{{{exponent}}}$"


def format_sci_pm(mean: float, std: float) -> str:
    if mean == 0:
        return f"$(0.00 \\pm {std:.2f})$"
    exponent = int(np.floor(np.log10(abs(mean))))
    scale = 10 ** exponent
    return f"$({mean / scale:.2f} \\pm {std / scale:.2f})\\times 10^{{{exponent}}}$"


def write_latex_table(summary_df: pd.DataFrame, out_dir: Path) -> None:
    front_mean = float(summary_df["front_size"].mean())
    front_std = std_or_zero(summary_df["front_size"], ddof=0)
    hv_seed_mean = float(summary_df["hv_ref_seed"].mean())
    hv_seed_std = std_or_zero(summary_df["hv_ref_seed"], ddof=1)
    hv_unified_mean = float(summary_df["hv_ref_unified"].mean())
    hv_unified_std = std_or_zero(summary_df["hv_ref_unified"], ddof=1)

    lines = [
        "% Auto-generated from scripts/summarize_multiseed_pareto.py (post_nds_v3 seeds 42--44)",
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{@{}rrrr@{}}",
        "\\toprule",
        "Seed & $|F|$ & HV (seed ref) & HV (unified ref) \\\\",
        "\\midrule",
    ]
    for _, row in summary_df.iterrows():
        seed = int(row["seed"])
        front_size = int(row["front_size"])
        hv_seed = float(row["hv_ref_seed"])
        hv_unified = float(row["hv_ref_unified"])
        lines.append(
            f"{seed} & {front_size} & {format_sci(hv_seed)} & "
            f"{format_sci(hv_unified)} \\\\"
        )
    lines.extend(
        [
            "\\midrule",
            f"Mean $\\pm$ s.d. & ${front_mean:.1f} \\pm {front_std:.1f}$ & "
            f"{format_sci_pm(hv_seed_mean, hv_seed_std)} & "
            f"{format_sci_pm(hv_unified_mean, hv_unified_std)} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{center}",
            "",
        ]
    )
    (out_dir / "multiseed_pareto_table.tex").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag-prefix", default="post_nds_v3")
    parser.add_argument("--seeds", default="42,43,44")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    runs = []
    all_front_min = []
    for seed in seeds:
        run_dir = ROOT / "results" / "runs" / f"{args.tag_prefix}_seed{seed}"
        info = load_front(run_dir)
        info["seed"] = seed
        runs.append(info)
        all_front_min.append(info["front_min"])

    refs = np.stack([r["ref_point_min"] for r in runs], axis=0)
    ref_unified = np.max(refs, axis=0) + 0.01

    rows = []
    range_rows = []
    for info in runs:
        front = info["front_min"]
        ref_seed = info["ref_point_min"]
        hv_seed = float(HV(ref_point=ref_seed)(front))
        valid = np.all(front < ref_unified, axis=1)
        front_valid = front[valid] if np.any(valid) else front
        hv_unified = float(HV(ref_point=ref_unified)(front_valid))

        ucb_max = min_to_norm_ucb_max(front)

        rows.append(
            {
                "seed": info["seed"],
                "front_size": info["front_size"],
                "hv_ref_seed": hv_seed,
                "hv_ref_unified": hv_unified,
            }
        )

        for j, name in enumerate(OBJECTIVES):
            range_rows.append(
                {
                    "seed": info["seed"],
                    "objective": name,
                    "min_minimization": float(front[:, j].min()),
                    "max_minimization": float(front[:, j].max()),
                    "min_ucb_max_frame": float(ucb_max[:, j].min()),
                    "max_ucb_max_frame": float(ucb_max[:, j].max()),
                }
            )

    summary_df = pd.DataFrame(rows)
    ranges_df = pd.DataFrame(range_rows)

    out_dir = ROOT / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "multiseed_pareto_hv.csv", index=False)
    ranges_df.to_csv(out_dir / "multiseed_pareto_ranges.csv", index=False)
    write_latex_table(summary_df, out_dir)

    agg = {
        "tag_prefix": args.tag_prefix,
        "seeds": seeds,
        "ref_unified": ref_unified.tolist(),
        "front_size_mean": float(summary_df["front_size"].mean()),
        "front_size_std": std_or_zero(summary_df["front_size"], ddof=0),
        "hv_ref_seed_mean": float(summary_df["hv_ref_seed"].mean()),
        "hv_ref_seed_std": std_or_zero(summary_df["hv_ref_seed"], ddof=1),
        "hv_ref_unified_mean": float(summary_df["hv_ref_unified"].mean()),
        "hv_ref_unified_std": std_or_zero(summary_df["hv_ref_unified"], ddof=1),
        "per_seed": rows,
    }
    for name in OBJECTIVES:
        sub = ranges_df[ranges_df["objective"] == name]
        agg[f"{name}_ucb_max_pooled_min"] = float(sub["min_ucb_max_frame"].min())
        agg[f"{name}_ucb_max_pooled_max"] = float(sub["max_ucb_max_frame"].max())

    summary_path = out_dir / "multiseed_pareto_summary.json"
    summary_path.write_text(json.dumps(agg, indent=2))
    (out_dir / "post_nds_v3_seed_objective_summary.json").write_text(
        summary_path.read_text()
    )

    print(summary_df.to_string(index=False))
    print("\nPooled ranges (normalized UCB, maximization frame; higher is better):")
    for name in OBJECTIVES:
        sub = ranges_df[ranges_df["objective"] == name]
        lo = sub["min_ucb_max_frame"].min()
        hi = sub["max_ucb_max_frame"].max()
        print(f"  {name}: {lo:.2f} .. {hi:.2f}")
    print(f"\nWrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
