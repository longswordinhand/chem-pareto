#!/usr/bin/env python3
"""Retrain Flat/Weighted RL baselines under post_nds_v3 conditions and dock top candidates."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from scripts.bnn_predictor import BNNProxy
from scripts.mo_objectives import resolve_vae_checkpoint
from scripts.mo_ppo import MOPPO
from scripts.rl_env import LatentParetoEnv
from scripts.rl_policy_base import HierarchicalPolicyNetwork
from scripts.train_rl import load_hv_ref_samples, save_pareto_front
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict


class WeightedPPO:
    def __init__(self, state_dim=16, action_dim=16, weights=None, lr=3e-4, epsilon_clip=0.2):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = HierarchicalPolicyNetwork(state_dim, action_dim, use_grad_checkpointing=True).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.epsilon_clip = epsilon_clip
        self.weights = np.array(weights if weights is not None else [0.4, 0.2, 0.15, 0.15, 0.1])

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_mean, value = self.policy(state)
            cov_mat = torch.diag(torch.ones(action_mean.shape[1])).to(self.device) * 0.1
            dist = torch.distributions.MultivariateNormal(action_mean, cov_mat)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.squeeze(0).cpu().numpy(), float(log_prob.squeeze().cpu().item()), value.item()

    def update(self, rollouts):
        states = torch.FloatTensor(np.array(rollouts["states"])).to(self.device)
        actions = torch.FloatTensor(np.array(rollouts["actions"])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(rollouts["log_probs"])).to(self.device)
        advantages = torch.FloatTensor(np.array(rollouts["advantages"])).to(self.device)
        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        for _ in range(4):
            action_mean, values = self.policy(states)
            cov_mat = torch.diag(torch.ones(action_mean.shape[1])).to(self.device) * 0.1
            dist = torch.distributions.MultivariateNormal(action_mean, cov_mat)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            ratios = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.epsilon_clip, 1 + self.epsilon_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(values, advantages)
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()


def build_decode_pool(device, max_molecules: int = 500):
    df = pd.read_csv(ROOT / "data" / "ar_with_scaffolds_v2.csv")
    sample_g = mol_to_graph_dict(df["canonical_smiles"].iloc[0])
    vae = MolecularVAE(node_dim=sample_g["x"].shape[1], hidden_dim=32, latent_dim=16).to(device)
    vae_path = resolve_vae_checkpoint()
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    z_list, smiles_list = [], []
    for smiles in df["canonical_smiles"].dropna().unique()[:max_molecules]:
        g = mol_to_graph_dict(smiles)
        if g is not None:
            z_list.append(vae.encode(g["x"].to(device), g["adj"].to(device)).squeeze())
            smiles_list.append(smiles)
    return torch.stack(z_list), smiles_list


def build_scaffold_pool(device):
    df = pd.read_csv(ROOT / "data" / "ar_with_scaffolds_v2.csv")
    scaffolds = df["murcko_scaffold"].unique()[:50]
    sample_g = mol_to_graph_dict(scaffolds[0])
    vae = MolecularVAE(node_dim=sample_g["x"].shape[1], hidden_dim=32, latent_dim=16).to(device)
    vae_path = resolve_vae_checkpoint()
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    z_pool, smiles_pool = [], []
    for scaf in scaffolds:
        g = mol_to_graph_dict(scaf)
        if g is not None:
            z_pool.append(vae.encode(g["x"].to(device), g["adj"].to(device)).squeeze())
            smiles_pool.append(scaf)
    return vae, z_pool, smiles_pool


def load_bnn(device):
    ckpt = torch.load(ROOT / "checkpoints/bnn_proxy_best.pt", map_location=device)
    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    bnn.load_state_dict(ckpt["model_state_dict"])
    bnn.eval()
    return bnn, ckpt


def train_flat(run_dir: Path, episodes: int, seed: int, bnn, bnn_ckpt, device) -> None:
    z_pool = [torch.randn(16).to(device) for _ in range(50)]
    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=z_pool, max_steps=5, epsilon=0.5, beta_ucb=2.0)
    agent = MOPPO(state_dim=16, action_dim=16, hv_ref_samples=load_hv_ref_samples(bnn_ckpt))
    _train_loop(run_dir, "flat", episodes, seed, env, agent, bnn_ckpt, scalarize=None)


def train_weighted(run_dir: Path, episodes: int, seed: int, bnn, bnn_ckpt, device) -> None:
    _, z_pool, _ = build_scaffold_pool(device)
    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=z_pool, max_steps=5, epsilon=0.5, beta_ucb=2.0)
    agent = WeightedPPO(state_dim=16, action_dim=16)
    _train_loop(run_dir, "weighted", episodes, seed, env, agent, bnn_ckpt, scalarize=agent.weights)


def _train_loop(run_dir, name, episodes, seed, env, agent, bnn_ckpt, scalarize):
    np.random.seed(seed)
    torch.manual_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "baseline": name,
        "seed": seed,
        "episodes": episodes,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "bnn_run_tag": bnn_ckpt.get("run_tag", "unknown"),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(meta, indent=2))
    log_path = run_dir / "training_log.csv"
    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=["episode", "reward_sum", "nd_front_size"])
        writer.writeheader()
        for episode in range(1, episodes + 1):
            state = env.reset()
            rollouts = {"states": [], "actions": [], "log_probs": [], "advantages": []}
            rewards = []
            for _ in range(env.max_steps):
                action, log_prob, _ = agent.select_action(state)
                next_state, _, done, info = env.step(action)
                ucb = info["ucb_reward"]
                if scalarize is None:
                    adv = agent.calculate_hv_increment(ucb)
                    agent.update_pareto_front(ucb)
                    nd_size = agent.pareto_front_size
                else:
                    adv = float(np.dot(scalarize, ucb))
                    nd_size = ""
                rollouts["states"].append(state)
                rollouts["actions"].append(action)
                rollouts["log_probs"].append(log_prob)
                rollouts["advantages"].append(adv)
                rewards.append(adv)
                state = next_state
                if done:
                    break
            agent.update(rollouts)
            if episode % 100 == 0:
                env.set_beta_ucb(max(0.1, env.beta_ucb * 0.995))
            if episode % 100 == 0 or episode == 1 or episode == episodes:
                row = {"episode": episode, "reward_sum": float(sum(rewards))}
                row["nd_front_size"] = nd_size if scalarize is None else ""
                writer.writerow(row)
                log_file.flush()
    policy_out = run_dir / f"{name}_final.pt"
    torch.save(agent.policy.state_dict(), policy_out)
    if scalarize is None:
        save_pareto_front(str(run_dir / "pareto_front_final.json"), episodes, agent, extra=meta)
    meta["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "run_manifest.json").write_text(json.dumps(meta, indent=2))


def extract_candidates(policy_path: Path, env_z_pool, decode_z, decode_smiles, bnn, y_mean, y_std, device, n_rollouts=200):
    policy = HierarchicalPolicyNetwork(16, 16).to(device)
    policy.load_state_dict(torch.load(policy_path, map_location=device))
    policy.eval()
    env = LatentParetoEnv(bnn_proxy=bnn, initial_z_pool=env_z_pool, max_steps=5, epsilon=0.5, beta_ucb=2.0)
    rows = []
    for _ in range(n_rollouts):
        state = env.reset()
        for _ in range(env.max_steps):
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action, _ = policy(state_t)
            next_state, _, done, info = env.step(action.squeeze().cpu().numpy())
            z_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
            dist = torch.norm(decode_z - z_tensor.squeeze(0), dim=1)
            idx = int(torch.argmin(dist).item())
            smiles = decode_smiles[idx]
            mu, _ = bnn.predict_with_uncertainty(z_tensor, num_samples=5)
            pred = (mu.squeeze().cpu().numpy() * y_std.cpu().numpy() + y_mean.cpu().numpy())
            rows.append({"smiles": smiles, "AR_pIC50": float(pred[0])})
            state = next_state
            if done:
                break
    df = pd.DataFrame(rows).drop_duplicates("smiles")
    return df.sort_values("AR_pIC50", ascending=False)


def bootstrap_mean_ci(
    scores: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for the mean (NaNs dropped)."""
    arr = np.asarray(scores, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(arr)
    boots = rng.choice(arr, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(arr.mean()), float(lo), float(hi)


def dock_top(df: pd.DataFrame, out_dir: Path, top_n=10):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    gnina = ROOT / "data" / "docking" / "gnina_v1.0.3"
    receptor = ROOT / "data" / "docking" / "receptor.pdb"
    ref_ligand = ROOT / "data" / "docking" / "reference_ligand.pdb"
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = []
    def parse_gnina_log(log_path: Path) -> float:
        if not log_path.exists():
            return np.nan
        for line in log_path.read_text().splitlines():
            m = re.search(r"^\s+1\s+([-.\d]+)", line)
            if m:
                return float(m.group(1))
        return np.nan

    for idx, row in df.head(top_n).iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            scores.append(np.nan)
            continue
        ligand = out_dir / f"mol_{idx}.sdf"
        log = out_dir / f"mol_{idx}.log"
        score = parse_gnina_log(log)
        if not np.isnan(score):
            scores.append(score)
            continue
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDG())
        Chem.SDWriter(str(ligand)).write(mol)
        cmd = [
            str(gnina), "-r", str(receptor), "-l", str(ligand),
            "--autobox_ligand", str(ref_ligand), "--no_gpu", "--cnn_scoring", "none", "--exhaustiveness", "4",
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        with log.open("w") as handle:
            subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, check=False, env=env)
        scores.append(parse_gnina_log(log))
    out = df.head(top_n).copy()
    out["score"] = scores
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag-prefix", default="post_nds_v3")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--moppo-policy", default=None, help="Path to MO-PPO policy .pt (default: results/runs/<tag>_seed<seed>/moppo_final.pt)")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-dock", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bnn, bnn_ckpt = load_bnn(device)
    _, z_pool, _ = build_scaffold_pool(device)
    decode_z, decode_smiles = build_decode_pool(device)
    flat_dir = ROOT / "results" / "runs" / f"{args.tag_prefix}_flat"
    weighted_dir = ROOT / "results" / "runs" / f"{args.tag_prefix}_weighted"
    moppo_policy = Path(
        args.moppo_policy
        or ROOT / "results" / "runs" / f"{args.tag_prefix}_seed{args.seed}" / "moppo_final.pt"
    )

    if not args.skip_train:
        print("Training Flat RL baseline...")
        train_flat(flat_dir, args.episodes, args.seed, bnn, bnn_ckpt, device)
        print("Training Weighted RL baseline...")
        train_weighted(weighted_dir, args.episodes, args.seed, bnn, bnn_ckpt, device)

    y_mean, y_std = bnn_ckpt["Y_mean"], bnn_ckpt["Y_std"]
    flat_z = [torch.randn(16).to(device) for _ in range(50)]
    flat_cands = extract_candidates(flat_dir / "flat_final.pt", flat_z, decode_z, decode_smiles, bnn, y_mean, y_std, device)
    weighted_cands = extract_candidates(weighted_dir / "weighted_final.pt", z_pool, decode_z, decode_smiles, bnn, y_mean, y_std, device)
    if not moppo_policy.exists():
        raise FileNotFoundError(f"MO-PPO policy not found: {moppo_policy}")
    moppo_cands = extract_candidates(moppo_policy, z_pool, decode_z, decode_smiles, bnn, y_mean, y_std, device)

    summary_dir = ROOT / "results" / "runs" / f"{args.tag_prefix}_baselines"
    summary_dir.mkdir(parents=True, exist_ok=True)
    save_n = max(args.top_n, 20)
    flat_cands.head(save_n).to_csv(summary_dir / "flat_candidates.csv", index=False)
    weighted_cands.head(save_n).to_csv(summary_dir / "weighted_candidates.csv", index=False)
    moppo_cands.head(save_n).to_csv(summary_dir / "moppo_candidates.csv", index=False)

    manifest = {
        "protocol": "matched_policy_decode_top_n_dock",
        "tag_prefix": args.tag_prefix,
        "seed": args.seed,
        "top_n": args.top_n,
        "bnn_checkpoint": str(ROOT / "checkpoints/bnn_proxy_best.pt"),
        "moppo_policy": str(moppo_policy),
        "decode_pool_size": len(decode_smiles),
        "n_rollouts": 200,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    stats_rows = []
    if not args.skip_dock:
        flat_dock = dock_top(flat_cands, summary_dir / "docking_flat", args.top_n)
        weighted_dock = dock_top(weighted_cands, summary_dir / "docking_weighted", args.top_n)
        moppo_dock = dock_top(moppo_cands, summary_dir / "docking_moppo", args.top_n)
        flat_dock.to_csv(ROOT / "results" / "docking_flat_rl_v3.csv", index=False)
        weighted_dock.to_csv(ROOT / "results" / "docking_weighted_rl_v3.csv", index=False)
        moppo_dock.to_csv(ROOT / "results" / "docking_moppo_v3.csv", index=False)
        for name, dock_df in [
            ("Flat RL (v3)", flat_dock),
            ("Weighted RL (v3)", weighted_dock),
            ("MO-PPO (v3)", moppo_dock),
        ]:
            valid = dock_df["score"].dropna().to_numpy()
            mean, ci_lo, ci_hi = bootstrap_mean_ci(valid, n_boot=args.n_bootstrap, seed=args.seed)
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
                    "n_bootstrap": args.n_bootstrap,
                }
            )
        stats_df = pd.DataFrame(stats_rows)
        stats_name = f"comparison_stats_v3_matched_top{args.top_n}.csv"
        stats_df.to_csv(summary_dir / stats_name, index=False)
        stats_df.to_csv(summary_dir / "comparison_stats_v3_matched.csv", index=False)
        analysis_dir = ROOT / "results" / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        stats_df.to_csv(analysis_dir / stats_name, index=False)
        manifest["comparison_stats"] = stats_rows
        manifest["comparison_stats_file"] = stats_name
        print(stats_df)
    (summary_dir / "comparison_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"✅ Matched comparison complete under {summary_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
