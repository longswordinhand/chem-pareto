#!/usr/bin/env python3
"""Prepare conservative revision artifacts for journal submission.

This script is intentionally conservative. It separates three categories that
were mixed in earlier drafts:

1. exact training-set molecules,
2. scaffold prototypes produced by nearest-neighbor latent decoding, and
3. prospective analogues that are not exact ChEMBL training-set entries.

The analogue generator uses simple medicinal-chemistry transformations
(halogen swaps and aromatic halogen additions) so the resulting candidates are
easy to audit. These structures are computational hypotheses, not experimental
lead compounds.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, QED
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.bnn_predictor import BNNProxy
from scripts.mo_objectives import resolve_vae_checkpoint
from scripts.scaffold_hop_enumerator import enumerate_scaffold_hops
from scripts.train_vae_v2 import MolecularVAE, mol_to_graph_dict


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "revision"

CLINICAL_AR_DRUGS = {
    "Enzalutamide": "CC1(C(=O)N(C(=S)N1c1ccc(c(c1)F)C#N)c2ccc(cc2)C(F)(F)F)C",
    "Apalutamide": "Cc1cc(ccc1N2C(=O)C(N(C2=S)c3ccc(C#N)c(F)c3)(C)C)C(=O)NC",
    "Bicalutamide": "CC(O)(CS(=O)(=O)c1ccc(F)cc1)C(=O)Nc1ccc(C#N)c(C(F)(F)F)c1",
    "Darolutamide": "Cc1cc(ccc1N(C)c2nc(nc(c2C#N)N)N3CCCC3)C(=O)NC",
}


def canonicalize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def max_similarity(fp, ref_fps):
    if fp is None or not ref_fps:
        return np.nan
    return max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))


def murcko_scaffold(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold, canonical=True)


def descriptor_proxies(smiles: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    rotb = Descriptors.NumRotatableBonds(mol)
    aromatic_rings = Descriptors.NumAromaticRings(mol)
    fsp3 = Descriptors.FractionCSP3(mol)
    hba = Descriptors.NumHAcceptors(mol)
    hbd = Descriptors.NumHDonors(mol)

    # Transparent descriptor-based proxies used only for prioritization.
    logbb = 0.15 * logp - 0.0148 * tpsa + 0.1
    half_life = max(0.5, 10.0 - 1.5 * abs(logp - 3.0) - 0.5 * rotb)
    herg = 4.0 + 0.5 * logp + 0.5 * aromatic_rings
    sa_proxy = 1.0 + 0.015 * mw + 0.25 * rotb + 0.35 * aromatic_rings - 1.2 * fsp3

    return {
        "MW": mw,
        "LogP": logp,
        "TPSA": tpsa,
        "RotB": rotb,
        "HBA": hba,
        "HBD": hbd,
        "Fsp3": fsp3,
        "QED": QED.qed(mol),
        "logBB_proxy": logbb,
        "HalfLife_h_proxy": half_life,
        "hERG_pIC50_proxy": herg,
        "SA_proxy": sa_proxy,
    }


def replace_atom(mol: Chem.Mol, atom_idx: int, atomic_num: int) -> str | None:
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(atom_idx).SetAtomicNum(atomic_num)
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None
    return Chem.MolToSmiles(rw, canonical=True, isomericSmiles=True)


def add_halogen_to_aromatic_c(mol: Chem.Mol, atom_idx: int, atomic_num: int) -> str | None:
    atom = mol.GetAtomWithIdx(atom_idx)
    if not atom.GetIsAromatic() or atom.GetAtomicNum() != 6:
        return None
    if atom.GetTotalNumHs() < 1:
        return None

    rw = Chem.RWMol(mol)
    new_idx = rw.AddAtom(Chem.Atom(atomic_num))
    rw.AddBond(atom_idx, new_idx, Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None
    return Chem.MolToSmiles(rw, canonical=True, isomericSmiles=True)


def enumerate_simple_analogues(smiles: str) -> set[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()

    analogues: set[str] = set()
    halogens = {9: "F", 17: "Cl", 35: "Br"}
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        atomic_num = atom.GetAtomicNum()

        if atomic_num in halogens:
            for new_atomic_num in halogens:
                if new_atomic_num != atomic_num:
                    new_smiles = replace_atom(mol, idx, new_atomic_num)
                    if new_smiles:
                        analogues.add(new_smiles)

        if atom.GetIsAromatic() and atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() > 0:
            for new_atomic_num in (9, 17):
                new_smiles = add_halogen_to_aromatic_c(mol, idx, new_atomic_num)
                if new_smiles:
                    analogues.add(new_smiles)

    return analogues


def load_bnn(device):
    ckpt_path = ROOT / "checkpoints" / "bnn_proxy_best.pt"
    vae_path_str = resolve_vae_checkpoint(str(ROOT))
    data_path = ROOT / "data" / "ar_with_scaffolds_v2.csv"
    if not ckpt_path.exists() or vae_path_str is None:
        return None, None, None, None
    vae_path = Path(vae_path_str)

    df = pd.read_csv(data_path)
    sample_graph = None
    for smiles in df["canonical_smiles"]:
        sample_graph = mol_to_graph_dict(smiles)
        if sample_graph is not None:
            break
    node_dim = sample_graph["x"].shape[1] if sample_graph is not None else 18

    vae = MolecularVAE(node_dim=node_dim, hidden_dim=32, latent_dim=16).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()

    bnn = BNNProxy(latent_dim=16, num_objectives=5).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    bnn.load_state_dict(ckpt["model_state_dict"])
    bnn.eval()
    return vae, bnn, ckpt["Y_mean"].cpu().numpy(), ckpt["Y_std"].cpu().numpy()


def predict_objectives(smiles: str, vae, bnn, y_mean, y_std, device) -> dict[str, float] | None:
    if vae is None or bnn is None:
        return None
    graph = mol_to_graph_dict(smiles)
    if graph is None:
        return None
    with torch.no_grad():
        z = vae.encode(graph["x"].to(device), graph["adj"].to(device)).unsqueeze(0)
        pred_norm, sigma = bnn.predict_with_uncertainty(z, num_samples=20)
        pred = pred_norm.squeeze(0).cpu().numpy() * y_std + y_mean
        sigma_np = sigma.squeeze(0).cpu().numpy() * y_std

    return {
        "AR_pIC50_BNN": float(pred[0]),
        "AR_V7_pIC50_proxy_BNN": float(pred[1]),
        "logBB_proxy_BNN": float(pred[2]),
        "HalfLife_h_proxy_BNN": float(pred[3]),
        "hERG_pIC50_proxy_BNN": float(pred[4]),
        "AR_pIC50_uncertainty": float(abs(sigma_np[0])),
    }


def parse_gnina_score(log_path: Path) -> float | None:
    if not log_path.exists():
        return None
    pattern = re.compile(r"^\s+1\s+(-?\d+(?:\.\d+)?)")
    with log_path.open() as handle:
        for line in handle:
            match = pattern.search(line)
            if match:
                return float(match.group(1))
    return None


def dock_candidates(df: pd.DataFrame, dock_top: int) -> pd.DataFrame:
    if dock_top <= 0:
        df["Vina_score"] = np.nan
        return df

    dock_dir = OUT_DIR / "docking_prospective_analogues"
    dock_dir.mkdir(parents=True, exist_ok=True)
    gnina = ROOT / "data" / "docking" / "gnina_v1.0.3"
    receptor = ROOT / "data" / "docking" / "receptor.pdb"
    ref_ligand = ROOT / "data" / "docking" / "reference_ligand.pdb"

    scores = []
    for rank, (_, row) in enumerate(df.head(dock_top).iterrows(), start=1):
        smiles = row["SMILES"]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            scores.append(np.nan)
            continue
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42 + rank
        if AllChem.EmbedMolecule(mol, params) != 0:
            AllChem.EmbedMolecule(mol, randomSeed=42 + rank, useRandomCoords=True)
        AllChem.UFFOptimizeMolecule(mol, maxIters=200)

        ligand = dock_dir / f"rev_mol_{rank}.sdf"
        output = dock_dir / f"rev_mol_{rank}_docked.sdf"
        log = dock_dir / f"rev_mol_{rank}.log"
        writer = Chem.SDWriter(str(ligand))
        writer.write(mol)
        writer.close()

        cmd = [
            str(gnina),
            "-r",
            str(receptor),
            "-l",
            str(ligand),
            "--autobox_ligand",
            str(ref_ligand),
            "-o",
            str(output),
            "--exhaustiveness",
            "8",
            "--cpu",
            "8",
            "--no_gpu",
            "--cnn_scoring",
            "none",
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        with log.open("w") as handle:
            subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, check=False, env=env)
        scores.append(parse_gnina_score(log))

    df = df.copy()
    df["Vina_score"] = np.nan
    df.loc[df.index[: len(scores)], "Vina_score"] = scores
    return df


def write_latex_table(df: pd.DataFrame, path: Path, n_rows: int = 8) -> None:
    cols = [
        "ID",
        "SMILES",
        "AR_pIC50_BNN",
        "Vina_score",
        "Novelty_vs_training",
        "QED",
        "logBB_proxy",
        "HalfLife_h_proxy",
        "hERG_pIC50_proxy",
    ]
    table = df.head(n_rows)[cols].copy()
    formats = {
        "AR_pIC50_BNN": "{:.2f}",
        "Vina_score": "{:.2f}",
        "Novelty_vs_training": "{:.2f}",
        "QED": "{:.2f}",
        "logBB_proxy": "{:.2f}",
        "HalfLife_h_proxy": "{:.1f}",
        "hERG_pIC50_proxy": "{:.2f}",
    }
    for col, fmt in formats.items():
        table[col] = table[col].map(lambda x: "" if pd.isna(x) else fmt.format(x))

    with path.open("w") as handle:
        handle.write("% Auto-generated by scripts/revision_prepare_jcheminf.py\n")
        handle.write("\\begin{table}[!ht]\n\\centering\n\\scriptsize\n")
        handle.write("\\caption{Prospective analogue candidates after filtering exact training-set SMILES. Values are computational prioritization metrics; AR-V7, logBB, half-life, and hERG are proxy endpoints.}\\label{tab:prospective}\n")
        handle.write("\\begin{tabular}{@{}lllllllll@{}}\n\\toprule\n")
        handle.write("ID & SMILES & AR & Vina & Novelty & QED & logBB & $t_{1/2}$ & hERG \\\\\n")
        handle.write("\\midrule\n")
        for row in table.to_dict("records"):
            smiles = str(row["SMILES"]).replace("#", "\\#")
            handle.write(
                f"{row['ID']} & {smiles} & {row['AR_pIC50_BNN']} & {row['Vina_score']} & "
                f"{row['Novelty_vs_training']} & {row['QED']} & {row['logBB_proxy']} & "
                f"{row['HalfLife_h_proxy']} & {row['hERG_pIC50_proxy']} \\\\\n"
            )
        handle.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def collect_diverse_scaffold_seeds(train: pd.DataFrame, max_seeds: int) -> list[str]:
    """One representative SMILES per Murcko scaffold (diversity expansion)."""
    reps: list[str] = []
    grouped = train.dropna(subset=["murcko_scaffold", "canonical_smiles"]).groupby("murcko_scaffold")
    for _, grp in grouped:
        canon = canonicalize(grp["canonical_smiles"].iloc[0])
        if canon:
            reps.append(canon)
    reps = list(dict.fromkeys(reps))
    return reps[:max_seeds]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dock-top", type=int, default=0, help="Run GNINA for the top N analogues.")
    parser.add_argument("--max-seeds", type=int, default=25)
    parser.add_argument(
        "--scaffold-hop",
        action="store_true",
        help="Include bioisosteric scaffold-hop enumerations (aza/pyridine/thiophene).",
    )
    parser.add_argument(
        "--dock-scaffold-novel-top",
        type=int,
        default=0,
        help="Run GNINA for the top N scaffold-novel analogues.",
    )
    parser.add_argument(
        "--max-diverse-scaffold-seeds",
        type=int,
        default=40,
        help="Add one training representative per Murcko scaffold (cap).",
    )
    args = parser.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data" / "ar_with_scaffolds_v2.csv")
    train_smiles = {canonicalize(s) for s in train["canonical_smiles"]}
    train_smiles.discard(None)
    train_scaffolds = {canonicalize(s) for s in train["murcko_scaffold"].dropna()}
    train_scaffolds.discard(None)
    train_fps = [fingerprint(s) for s in train_smiles]
    train_fps = [fp for fp in train_fps if fp is not None]
    clinical_fps = {name: fingerprint(s) for name, s in CLINICAL_AR_DRUGS.items()}
    clinical_fps = {name: fp for name, fp in clinical_fps.items() if fp is not None}

    audit_rows = []
    for source in [
        ROOT / "results" / "top_candidates.csv",
        ROOT / "results" / "final_v3_evaluation.csv",
        ROOT / "results" / "docking_results_final.csv",
        ROOT / "results" / "final_candidate_assessment.csv",
        ROOT / "results" / "manuscript_table_1.csv",
    ]:
        if not source.exists():
            continue
        df = pd.read_csv(source)
        col = "SMILES" if "SMILES" in df.columns else "smiles"
        values = {canonicalize(v) for v in df[col].dropna()}
        values.discard(None)
        audit_rows.append(
            {
                "file": str(source.relative_to(ROOT)),
                "n_unique": len(values),
                "exact_training_smiles_overlap": len(values & train_smiles),
                "training_scaffold_overlap": len(values & train_scaffolds),
            }
        )
    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "training_overlap_audit.csv", index=False)

    seed_frames = []
    for source in [
        ROOT / "results" / "docking_results_final.csv",
        ROOT / "results" / "final_v3_evaluation.csv",
        ROOT / "results" / "manuscript_table_1.csv",
    ]:
        if not source.exists():
            continue
        df = pd.read_csv(source)
        col = "SMILES" if "SMILES" in df.columns else "smiles"
        seed_frames.append(df[[col]].rename(columns={col: "SMILES"}))

    seeds = pd.concat(seed_frames, ignore_index=True)["SMILES"].dropna().map(canonicalize).dropna()
    seeds = list(dict.fromkeys(seeds.tolist()))[: args.max_seeds]
    seeds.extend(collect_diverse_scaffold_seeds(train, args.max_diverse_scaffold_seeds))
    seeds = list(dict.fromkeys(seeds))

    analogue_smiles: set[str] = set()
    for smiles in seeds:
        analogue_smiles.update(enumerate_simple_analogues(smiles))
        if args.scaffold_hop:
            analogue_smiles.update(enumerate_scaffold_hops(smiles))
    analogue_smiles = {canonicalize(s) for s in analogue_smiles}
    analogue_smiles.discard(None)
    analogue_smiles = analogue_smiles - train_smiles

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae, bnn, y_mean, y_std = load_bnn(device)

    rows = []
    for smiles in sorted(analogue_smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() < 10 or mol.GetNumAtoms() > 55:
            continue
        descriptors = descriptor_proxies(smiles)
        if not (150 <= descriptors["MW"] <= 550 and descriptors["QED"] >= 0.35):
            continue

        pred = predict_objectives(smiles, vae, bnn, y_mean, y_std, device)
        if pred is None:
            continue

        fp = fingerprint(smiles)
        scaf = murcko_scaffold(smiles)
        clinical_sims = {
            name: DataStructs.TanimotoSimilarity(fp, ref_fp)
            for name, ref_fp in clinical_fps.items()
        }
        closest_drug = max(clinical_sims, key=clinical_sims.get)
        sim_training = max_similarity(fp, train_fps)
        row = {
            "SMILES": smiles,
            "Murcko_scaffold": scaf,
            "train_scaffold_match": bool(scaf in train_scaffolds) if scaf else False,
            "MaxSim_training": sim_training,
            "Novelty_vs_training": 1.0 - sim_training,
            "Closest_AR_drug": closest_drug,
            "MaxSim_AR_drug": clinical_sims[closest_drug],
            "Novelty_vs_AR_drugs": 1.0 - clinical_sims[closest_drug],
        }
        row.update(descriptors)
        row.update(pred)

        # Higher AR/QED/novelty and lower hERG risk are preferred.
        row["Revision_score"] = (
            0.35 * row["AR_pIC50_BNN"]
            + 1.5 * row["QED"]
            + 0.8 * row["Novelty_vs_training"]
            - 0.25 * row["hERG_pIC50_proxy"]
            - 0.05 * max(0.0, row["logBB_proxy"])
        )
        rows.append(row)

    candidates = pd.DataFrame(rows)
    if candidates.empty:
        raise RuntimeError("No prospective analogues were generated.")

    candidates = candidates.sort_values("Revision_score", ascending=False).reset_index(drop=True)
    candidates.insert(0, "ID", [f"Rev-{i + 1}" for i in range(len(candidates))])
    candidates = dock_candidates(candidates, args.dock_top)

    candidates.to_csv(OUT_DIR / "prospective_analogues.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    write_latex_table(candidates, OUT_DIR / "prospective_analogues_table.tex")

    novel = candidates[~candidates["train_scaffold_match"]].copy()
    novel = novel.sort_values("Revision_score", ascending=False).reset_index(drop=True)
    if "ID" in novel.columns:
        novel = novel.drop(columns=["ID"])
    if len(novel) > 0:
        novel.insert(0, "ID", [f"RevN-{i + 1}" for i in range(len(novel))])
    novel.to_csv(OUT_DIR / "prospective_analogues_scaffold_novel.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    if args.dock_scaffold_novel_top > 0 and len(novel) > 0:
        novel = dock_candidates(novel, args.dock_scaffold_novel_top)
        novel.to_csv(OUT_DIR / "prospective_analogues_scaffold_novel.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    import json

    summary = {
        "n_total": int(len(candidates)),
        "n_scaffold_match": int(candidates["train_scaffold_match"].sum()),
        "n_scaffold_novel": int((~candidates["train_scaffold_match"]).sum()),
        "top8_scaffold_match": int(candidates.head(8)["train_scaffold_match"].sum()),
        "enumeration": "halogen" + ("+scaffold_hop" if args.scaffold_hop else ""),
        "n_seeds": len(seeds),
    }
    (ROOT / "results" / "analysis" / "scaffold_novel_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    prototype = pd.read_csv(ROOT / "results" / "final_v3_evaluation.csv")
    prototype["canonical"] = prototype["smiles"].map(canonicalize)
    prototype["exact_training_smiles"] = prototype["canonical"].isin(train_smiles)
    prototype["training_scaffold"] = prototype["canonical"].isin(train_scaffolds)
    prototype.to_csv(OUT_DIR / "scaffold_prototype_audit.csv", index=False)

    print(f"Wrote {len(candidates)} prospective analogues to {OUT_DIR / 'prospective_analogues.csv'}")
    print(f"Scaffold-novel subset: {len(novel)} -> {OUT_DIR / 'prospective_analogues_scaffold_novel.csv'}")
    print(f"Docked top {args.dock_top} candidates" if args.dock_top else "Docking skipped")
    print(f"Audit written to {OUT_DIR / 'training_overlap_audit.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
