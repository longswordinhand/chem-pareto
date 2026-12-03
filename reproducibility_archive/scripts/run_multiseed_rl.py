#!/usr/bin/env python3
"""Run MO-PPO training sequentially for multiple seeds (no GPU contention)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def summarize(tag_prefix: str, seeds: list[int]) -> dict:
    rows = []
    for seed in seeds:
        run_dir = ROOT / "results" / "runs" / f"{tag_prefix}_seed{seed}"
        log_path = run_dir / "training_log.csv"
        front_path = run_dir / "pareto_front_final.json"
        if not log_path.exists() or not front_path.exists():
            continue
        import csv

        with log_path.open() as handle:
            lines = list(csv.DictReader(handle))
        final = lines[-1] if lines else {}
        front = json.loads(front_path.read_text())
        rows.append(
            {
                "seed": seed,
                "nd_front_size": int(final.get("nd_front_size", front.get("front_size", 0))),
                "final_delta_hv_sum": float(final.get("delta_hv_sum", 0)),
            }
        )

    sizes = [r["nd_front_size"] for r in rows]
    summary = {
        "tag_prefix": tag_prefix,
        "seeds": seeds,
        "completed_runs": len(rows),
        "nd_front_size_mean": float(np.mean(sizes)) if sizes else None,
        "nd_front_size_std": float(np.std(sizes)) if sizes else None,
        "runs": rows,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out = ROOT / "results" / "runs" / f"{tag_prefix}_multiseed_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag-prefix", default="post_nds_v3")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--bnn-path", default="checkpoints/bnn_proxy_best.pt")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    py = sys.executable

    if args.summarize_only:
        summarize(args.tag_prefix, seeds)
        return 0

    for seed in seeds:
        tag = f"{args.tag_prefix}_seed{seed}"
        run(
            [
                py,
                "scripts/train_rl.py",
                "--run-tag",
                tag,
                "--seed",
                str(seed),
                "--episodes",
                str(args.episodes),
                "--bnn-path",
                args.bnn_path,
                "--no-global-copy",
            ]
        )

    summarize(args.tag_prefix, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
