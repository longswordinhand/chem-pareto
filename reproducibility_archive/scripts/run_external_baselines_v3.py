#!/usr/bin/env python3
"""External baselines: random latent search, uniform decode pool, halogen enumeration.

All candidates are scored with the same BNN checkpoint as Path~C (post_nds_v3).
Optional GNINA/Vina docking uses the same top-N protocol as run_baselines_v3.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rl_env import LatentParetoEnv
from scripts.run_baselines_v3 import (
    bootstrap_mean_ci,
    build_decode_pool,
    dock_top,
    load_bnn,
)


def decode_and_score(
    z: np.ndarray,
    decode_z: torch.Tensor,
    decode_smiles: list[str],
    bnn,
    y_mean,
    y_std,
    device,
) -> dict:
    z_tensor = torch.as_tensor(z, dtype=torch.float32, device=device).unsqueeze(0)
    dist = torch.norm(decode_z - z_tensor.squeeze(0), dim=1)
    idx = int(torch.argmin(dist).item())
    smiles = decode_smiles[idx]
    mu, _ = bnn.predict_with_uncertainty(z_tensor, num_samples=5)
    pred = mu.squeeze().cpu().numpy() * y_std.cpu().numpy() + y_mean.cpu().numpy()
    return {
        "smiles": smiles,
        "AR_pIC50": float(pred[0]),
        "AR_V7_pIC50": float(pred[1]),
        "logBB": float(pred[2]),
        "HalfLife_h": float(pred[3]),
        "hERG_pIC50": float(pred[4]),
    }


def random_latent_candidates(
    decode_z,
    decode_smiles,
    bnn,
    y_mean,
    y_std,
    device,
    n_rollouts: int,
    max_steps: int,
    seed: int,
) -> pd.DataFrame:
    """Random actions in latent space + NN decode (no trained policy)."""
    rng = np.random.default_rng(seed)
    z_pool = [torch.randn(16, device=device) for _ in range(50)]
    env = LatentParetoEnv(
        bnn_proxy=bnn,
        initial_z_pool=z_pool,
        max_steps=max_steps,
        epsilon=0.5,
        beta_ucb=2.0,
    )
    rows = []
    for _ in range(n_rollouts):
        state = env.reset()
        for _ in range(env.max_steps):
            action = rng.uniform(-1.0, 1.0, size=env.latent_dim)
            next_state, _, done, _ = env.step(action)
            rows.append(
                decode_and_score(next_state, decode_z, decode_smiles, bnn, y_mean, y_std, device)
            )
            state = next_state
            if done:
                break
    return pd.DataFrame(rows).drop_duplicates("smiles").sort_values("AR_pIC50", ascending=False)


def uniform_pool_candidates(
    decode_z,
    decode_smiles,
    bnn,
    y_mean,
    y_std,
    device,
    n_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Uniform random draws from the matched NN decode pool (no latent dynamics)."""
    rng = np.random.default_rng(seed)
    rows = []
    n_pool = len(decode_smiles)
    for _ in range(n_samples):
        idx = int(rng.integers(0, n_pool))
        z = decode_z[idx].detach()
        rows.append(
            decode_and_score(
                z.cpu().numpy(),
                decode_z,
                decode_smiles,
                bnn,
                y_mean,
                y_std,
                device,
            )
        )
    return pd.DataFrame(rows).drop_duplicates("smiles").sort_values("AR_pIC50", ascending=False)


def halogen_enum_candidates(enum_csv: Path, top_rank: int = 200) -> pd.DataFrame:
    """Rank halogen-enumeration analogues by the same BNN AR channel used in revision."""
    df = pd.read_csv(enum_csv)
    smiles_col = "SMILES" if "SMILES" in df.columns else "smiles"
    ar_col = "AR_pIC50_BNN" if "AR_pIC50_BNN" in df.columns else "AR_pIC50"
    out = df[[smiles_col, ar_col]].rename(columns={smiles_col: "smiles", ar_col: "AR_pIC50"})
    out = out.drop_duplicates("smiles").sort_values("AR_pIC50", ascending=False).head(top_rank)
    return out.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-rollouts", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument(
        "--enum-csv",
        default=str(ROOT / "results/revision/prospective_analogues.csv"),
    )
    parser.add_argument("--skip-dock", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bnn, bnn_ckpt = load_bnn(device)
    y_mean, y_std = bnn_ckpt["Y_mean"], bnn_ckpt["Y_std"]
    decode_z, decode_smiles = build_decode_pool(device)

    out_dir = ROOT / "results" / "runs" / "post_nds_v3_external"
    out_dir.mkdir(parents=True, exist_ok=True)

    baselines = {
        "Random latent (v3)": random_latent_candidates(
            decode_z,
            decode_smiles,
            bnn,
            y_mean,
            y_std,
            device,
            args.n_rollouts,
            args.max_steps,
            args.seed,
        ),
        "Uniform pool (v3)": uniform_pool_candidates(
            decode_z,
            decode_smiles,
            bnn,
            y_mean,
            y_std,
            device,
            args.n_rollouts,
            args.seed + 1,
        ),
    }
    enum_path = Path(args.enum_csv)
    if enum_path.exists():
        baselines["Halogen enum (audit)"] = halogen_enum_candidates(enum_path)

    stats_rows = []
    for name, cand_df in baselines.items():
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        cand_df.to_csv(out_dir / f"{slug}_candidates.csv", index=False)

        if args.skip_dock:
            top = cand_df.head(args.top_n)
            stats_rows.append(
                {
                    "Model": name,
                    "mean": float(top["AR_pIC50"].mean()),
                    "std": float(top["AR_pIC50"].std()),
                    "ci_lo": np.nan,
                    "ci_hi": np.nan,
                    "min": float(top["AR_pIC50"].min()),
                    "n": int(len(top)),
                    "top_n": args.top_n,
                    "metric": "BNN_AR_pIC50",
                }
            )
            continue

        dock_dir = out_dir / f"docking_{slug}"
        dock_df = dock_top(cand_df, dock_dir, args.top_n)
        dock_df.to_csv(out_dir / f"docking_{slug}.csv", index=False)
        valid = dock_df["score"].dropna().to_numpy()
        mean, ci_lo, ci_hi = bootstrap_mean_ci(
            valid, n_boot=args.n_bootstrap, seed=args.seed
        )
        stats_rows.append(
            {
                "Model": name,
                "mean": mean,
                "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "min": float(np.min(valid)),
                "n": int(len(valid)),
                "top_n": args.top_n,
                "metric": "GNINA_Vina_kcal_mol",
            }
        )

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_dir / "comparison_stats_external_v3.csv", index=False)
    analysis = ROOT / "results" / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(analysis / "comparison_stats_external_v3.csv", index=False)

    manifest = {
        "protocol": "external_baselines_same_bnn",
        "seed": args.seed,
        "n_rollouts": args.n_rollouts,
        "max_steps": args.max_steps,
        "top_n": args.top_n,
        "decode_pool_size": len(decode_smiles),
        "bnn_checkpoint": str(ROOT / "checkpoints/bnn_proxy_best.pt"),
        "enum_csv": str(enum_path) if enum_path.exists() else None,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "stats": stats_rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(stats_df.to_string(index=False))
    print(f"✅ External baselines under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
