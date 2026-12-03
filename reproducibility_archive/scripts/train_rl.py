#!/usr/bin/env python3
"""
CHEM-PARETO Phase 2: Main RL Training Loop
Integrates LatentParetoEnv, MOPPO Agent, and BNN Proxy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch

from scripts.bnn_predictor import BNNProxy
from scripts.mo_objectives import raw_ucb_to_minimization, resolve_vae_checkpoint
from scripts.mo_ppo import MOPPO
from scripts.rl_env import LatentParetoEnv
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_bnn_data_fingerprint(bnn_checkpoint: dict) -> bool:
    data_path = bnn_checkpoint.get("data_path")
    expected = bnn_checkpoint.get("data_sha256")
    if not data_path or not expected:
        print("[warn] BNN checkpoint has no data fingerprint; retrain with scripts/train_bnn.py for audited runs.")
        return True

    data_file = Path(data_path)
    if not data_file.exists():
        print(f"[warn] BNN training data path is unavailable for hash check: {data_file}")
        return True

    current = file_sha256(data_file)
    if current != expected:
        print(f"BNN checkpoint/data mismatch: {data_file} hash differs from checkpoint metadata.")
        print("Re-run scripts/train_bnn.py after changing proxy labels before training MO-PPO.")
        return False
    return True


def load_hv_ref_samples(bnn_checkpoint: dict | None) -> np.ndarray | None:
    if bnn_checkpoint is None:
        return None

    data_path = bnn_checkpoint.get("data_path", "data/ar_multiobj_evaluated.csv")
    if not os.path.exists(data_path):
        return None

    objectives = ["AR_pIC50", "AR_V7_pIC50", "logBB", "HalfLife_h", "hERG_pIC50"]
    df = pd.read_csv(data_path)
    if not all(c in df.columns for c in objectives):
        return None

    y = df[objectives].astype(float).values
    y_mean = bnn_checkpoint["Y_mean"].cpu().numpy()
    y_std = bnn_checkpoint["Y_std"].cpu().numpy()
    y_norm = (y - y_mean) / np.clip(y_std, 1e-6, None)
    return np.stack([raw_ucb_to_minimization(row) for row in y_norm], axis=0)


def save_pareto_front(path: str, episode: int, agent: MOPPO, extra: dict | None = None):
    front = agent._current_front()
    payload = {
        "episode": episode,
        "ref_point_min": agent.ref_point_min.tolist(),
        "objective_order": [
            "AR_pIC50",
            "AR_V7_pIC50",
            "logBB",
            "HalfLife_h",
            "hERG_pIC50",
        ],
        "coordinate_system": "pymoo_minimization_after_hERG_sign_flip",
        "archive_method": "exact_nds_with_crowding_truncation",
        "front": front.tolist(),
        "front_size": int(len(front)),
    }
    if extra:
        payload.update(extra)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--run-tag", default="post_nds_v1")
    parser.add_argument("--bnn-path", default="checkpoints/bnn_proxy_best.pt")
    parser.add_argument("--output-dir", default=None, help="Defaults to results/runs/<run-tag>/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-global-copy", action="store_true", help="Disable copying local checkpoints/results to global paths")
    args = parser.parse_args()

    # Set random seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_dir = Path(args.output_dir or f"results/runs/{args.run_tag}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "training_log.csv"

    print("=" * 70)
    print(f"  CHEM-PARETO MO-PPO Training  [tag={args.run_tag}, seed={args.seed}]")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = datetime.now(timezone.utc).isoformat()

    df = pd.read_csv("data/ar_with_scaffolds_v2.csv")
    scaffolds = df["murcko_scaffold"].unique()[:50]
    sample_g = mol_to_graph_dict(scaffolds[0])
    node_dim = sample_g["x"].shape[1] if sample_g is not None else 18

    vae_path = resolve_vae_checkpoint()
    if vae_path is None:
        print("No VAE checkpoint found.")
        return 1

    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()

    z_pool = []
    for scaf in scaffolds:
        g = mol_to_graph_dict(scaf)
        if g is not None:
            x, adj = g["x"].to(device), g["adj"].to(device)
            z_pool.append(vae.encode(x, adj).squeeze())

    bnn_path = args.bnn_path
    if not os.path.exists(bnn_path):
        print(f"BNN checkpoint not found: {bnn_path}")
        return 1

    bnn_checkpoint = torch.load(bnn_path, map_location=device)
    if not validate_bnn_data_fingerprint(bnn_checkpoint):
        return 1

    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    bnn.load_state_dict(bnn_checkpoint["model_state_dict"])
    bnn.eval()

    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=z_pool, max_steps=5, epsilon=0.5, beta_ucb=2.0)
    hv_ref_samples = load_hv_ref_samples(bnn_checkpoint)
    agent = MOPPO(state_dim=16, action_dim=16, hv_ref_samples=hv_ref_samples)

    meta = {
        "run_tag": args.run_tag,
        "seed": args.seed,
        "started_at_utc": started,
        "episodes": args.episodes,
        "vae_checkpoint": vae_path,
        "bnn_checkpoint": bnn_path,
        "bnn_run_tag": bnn_checkpoint.get("run_tag", "unknown"),
        "hv_ref_min": agent.ref_point_min.tolist(),
        "hv_ref_method": "winsorized_max_99th_plus_margin",
        "archive_init": "empty",
        "archive_method": "exact_nds_with_crowding_truncation",
        "advantage": "hypervolume_increment",
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(meta, indent=2))

    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=[
                "episode",
                "delta_hv_sum",
                "delta_hv_nonzero_steps",
                "nd_front_size",
                "beta_ucb",
            ],
        )
        writer.writeheader()

        for episode in range(1, args.episodes + 1):
            state = env.reset()
            rollouts = {"states": [], "actions": [], "log_probs": [], "advantages": []}
            episode_rewards = []

            for _ in range(env.max_steps):
                action, log_prob, _value = agent.select_action(state)
                next_state, _, done, info = env.step(action)
                ucb = info["ucb_reward"]
                delta_hv = agent.calculate_hv_increment(ucb)
                agent.update_pareto_front(ucb)

                rollouts["states"].append(state)
                rollouts["actions"].append(action)
                rollouts["log_probs"].append(log_prob)
                rollouts["advantages"].append(delta_hv)
                episode_rewards.append(delta_hv)
                state = next_state
                if done:
                    break

            agent.update(rollouts)

            if episode % 100 == 0:
                env.set_beta_ucb(max(0.1, env.beta_ucb * 0.995))

            if episode % 100 == 0 or episode == 1 or episode == args.episodes:
                hv_sum = float(sum(episode_rewards))
                hv_nonzero_steps = int(sum(1 for r in episode_rewards if r > 0))
                writer.writerow(
                    {
                        "episode": episode,
                        "delta_hv_sum": hv_sum,
                        "delta_hv_nonzero_steps": hv_nonzero_steps,
                        "nd_front_size": agent.pareto_front_size,
                        "beta_ucb": env.beta_ucb,
                    }
                )
                log_file.flush()
                print(
                    f"  Episode {episode:6d} | Delta HV sum: {hv_sum:.4f} | "
                    f"ND front: {agent.pareto_front_size} | Beta: {env.beta_ucb:.2f}"
                )

            if args.save_interval > 0 and episode % args.save_interval == 0:
                ckpt = run_dir / f"moppo_ep{episode}.pt"
                torch.save(agent.policy.state_dict(), ckpt)
                save_pareto_front(
                    str(run_dir / f"pareto_front_ep{episode}.json"),
                    episode,
                    agent,
                    extra=meta,
                )

    policy_out = run_dir / "moppo_final.pt"
    torch.save(agent.policy.state_dict(), policy_out)
    save_pareto_front(
        str(run_dir / "pareto_front_final.json"),
        args.episodes,
        agent,
        extra={**meta, "status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()},
    )

    if not args.no_global_copy:
        # Compatibility copy for downstream scripts expecting default names.
        import shutil

        shutil.copy2(policy_out, "checkpoints/moppo_ar_final.pt")
        shutil.copy2(run_dir / "pareto_front_final.json", "results/pareto_front_final.json")

    print(f"\n✅ Training complete. Artifacts in {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
