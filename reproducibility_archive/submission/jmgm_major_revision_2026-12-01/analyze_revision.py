"""Read archived Paper 1 data and generate revision checks and figures."""
import json
import re
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr, ttest_ind

here = Path(__file__).resolve().parent
root = here.parents[1]
data = pd.read_csv(root / "data/ar_multiobj_evaluated.csv")
cols = ["AR_pIC50", "AR_V7_pIC50", "logBB", "HalfLife_h", "hERG_pIC50"]
rank = pd.read_csv(root / "results/revision/prospective_analogues_scaffold_novel_splitbnn.csv")
analogs = pd.read_csv(root / "results/revision/prospective_analogues.csv")
top = analogs.head(8)
print(top[["ID", "MaxSim_training", "train_scaffold_match", "Vina_score"]])
print(rank.columns.tolist())
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
groups = {}
summary = {}
for label, path in {
    "Flat RL": "results/docking_flat_rl_v3.csv",
    "Weighted RL": "results/docking_weighted_rl_v3.csv",
    "MO-PPO": "results/docking_moppo_v3.csv",
    "Random latent": "results/runs/post_nds_v3_external/docking_random_latent_v3.csv",
    "Uniform pool": "results/runs/post_nds_v3_external/docking_uniform_pool_v3.csv",
    "Halogen enumeration": "results/runs/post_nds_v3_external/docking_halogen_enum_audit.csv",
}.items():
    frame = pd.read_csv(root / path).head(20)
    assert len(frame) == 20 and frame.score.notna().all()
    groups[label] = frame
    mols = [Chem.MolFromSmiles(s) for s in frame.smiles]
    fps = [gen.GetFingerprint(m) for m in mols]
    summary[label] = {
        "mean": frame.score.mean(),
        "top10_mean": frame.score.head(10).mean(),
        "unique_smiles": len({Chem.MolToSmiles(m) for m in mols}),
        "scaffolds": len({MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols}),
        "mean_pairwise_distance": float(np.mean([1 - DataStructs.TanimotoSimilarity(a, b) for a, b in combinations(fps, 2)])),
    }

log_root = root / "results/runs"
log_folders = {
    "Flat RL": "post_nds_v3_baselines/docking_flat",
    "Weighted RL": "post_nds_v3_baselines/docking_weighted",
    "MO-PPO": "post_nds_v3_baselines/docking_moppo",
    "Random latent": "post_nds_v3_external/docking_random_latent_v3",
    "Uniform pool": "post_nds_v3_external/docking_uniform_pool_v3",
    "Halogen enumeration": "post_nds_v3_external/docking_halogen_enum_audit",
}
for label, folder in log_folders.items():
    scores = []
    for path in sorted((log_root / folder).glob("mol_*.log")):
        match = re.search(r"^\s+1\s+(-?\d+(?:\.\d+)?)", path.read_text(), re.M)
        if match:
            scores.append(float(match.group(1)))
    summary[label]["score_multiset_matches_logs"] = sorted(scores) == sorted(groups[label].score)
    summary[label]["number_of_parseable_docking_logs"] = len(scores)

rng = np.random.default_rng(42)
comparisons = {}
for label in ["Flat RL", "Weighted RL"]:
    a = groups["MO-PPO"].score.to_numpy()
    b = groups[label].score.to_numpy()
    delta = rng.choice(a, (10000, len(a))).mean(axis=1) - rng.choice(b, (10000, len(b))).mean(axis=1)
    shared = set(groups["MO-PPO"].smiles) & set(groups[label].smiles)
    a_unique = groups["MO-PPO"].loc[~groups["MO-PPO"].smiles.isin(shared), "score"]
    b_unique = groups[label].loc[~groups[label].smiles.isin(shared), "score"]
    comparisons[label] = {
        "difference_excluding_shared_smiles": a_unique.mean() - b_unique.mean(),
        "welch_p_excluding_shared_smiles_unadjusted": ttest_ind(a_unique, b_unique, equal_var=False).pvalue,
        "difference": a.mean() - b.mean(),
        "bootstrap_ci": np.quantile(delta, [.025, .975]).tolist(),
        "welch_p_unadjusted": ttest_ind(a, b, equal_var=False).pvalue,
        "shared_smiles": len(shared),
    }
train = {}
for seed in (42, 43, 44):
    frame = pd.read_csv(root / f"results/runs/post_nds_v3_seed{seed}/training_log.csv")
    train[seed] = {
        "logged_episodes": len(frame),
        "nonzero_episodes": int(frame.delta_hv_nonzero_steps.gt(0).sum()),
        "last_nonzero_episode": int(frame.loc[frame.delta_hv_nonzero_steps.gt(0), "episode"].max()),
        "final_archive_size": int(frame.nd_front_size.iloc[-1]),
    }
ranking = {}
for key, a, b in [
    ("AR", "AR_pIC50_BNN_full", "AR_pIC50_BNN"),
    ("composite", "Revision_score", "Revision_score_split_bnn"),
]:
    ranking[key] = {
        "spearman": spearmanr(rank[a], rank[b]).statistic,
        "top8_overlap": len(set(rank.nlargest(8, a).ID) & set(rank.nlargest(8, b).ID)),
        "full_top8": rank.nlargest(8, a).ID.tolist(),
        "split_top8": rank.nlargest(8, b).ID.tolist(),
    }
out = {
    "activity_types": data.standard_type.value_counts().to_dict(),
    "assay_types": data.assay_type.value_counts().to_dict(),
    "target_ids": data.target_chembl_id.value_counts().to_dict(),
    "relations": data.standard_relation.value_counts().to_dict(),
    "assay_variants": data.assay_variant_mutation.value_counts().to_dict(),
    "objective_spearman": data[cols].corr(method="spearman").to_dict(),
    "ranking": ranking,
    "top8": top[["ID", "MaxSim_training", "train_scaffold_match", "Vina_score", "AR_pIC50_uncertainty"]].to_dict("records"),
    "split_ar_sd_median": rank.AR_pIC50_uncertainty.median(),
    "docking": summary,
    "docking_comparisons": comparisons,
    "training": train,
}
(here / "revision_evidence.json").write_text(json.dumps(out, indent=2) + "\n")
figs = here / "main/figures"
figs.mkdir(parents=True, exist_ok=True)
image = Draw.MolsToGridImage(
    [Chem.MolFromSmiles(s) for s in top.SMILES],
    legends=top.ID.tolist(),
    molsPerRow=4,
    subImgSize=(320, 250),
)
image.save(figs / "top8_structures.png")
for count, name in [(3, "model_comparison_vina_v3_matched.png"), (6, "model_comparison_with_external_v3.png")]:
    subset = list(groups.items())[:count]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (label, frame) in enumerate(subset, 1):
        scores = frame.score.to_numpy()
        ax.scatter(i + rng.uniform(-.10, .10, len(scores)), scores, alpha=.6, s=16)
        lo, hi = np.quantile(rng.choice(scores, (10000, len(scores))).mean(axis=1), [.025, .975])
        avg = scores.mean()
        ax.errorbar(i, avg, yerr=[[avg-lo], [hi-avg]], fmt="D", color="black", capsize=4)
    ax.set_xticks(range(1, len(subset)+1), [label + "\n(n=20)" for label, _ in subset], rotation=15 if count == 6 else 0)
    ax.set_ylabel("GNINA/Vina score (kcal/mol)")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(figs / name, dpi=250)
    plt.close(fig)
