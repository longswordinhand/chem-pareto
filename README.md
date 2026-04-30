# Chem-Pareto V3: Hierarchical Multi-Objective Reinforcement Learning for Drug Discovery

Chem-Pareto is a state-of-the-art framework for automated molecular design, specifically optimized for the discovery of potent and ADMET-balanced Androgen Receptor (AR) antagonists. 

## 🚀 Key Features (V3 Updates)
- **Semi-supervised VAE**: Latent space aligned with biological activity ($pIC_{50}$) through a property-aware encoder.
- **Uncertainty-Aware RL**: Integration of Bayesian Neural Networks (BNN) and UCB (Upper Confidence Bound) exploration to discover novel chemical scaffolds.
- **Hierarchical MORL**: Preference-conditioned PPO agent operating on structure-preserving manifolds.
- **Theoretical Grounding**: Formally verified sample complexity reduction via Theorem 1 & 2 (with long-tail corrections).

## 🧬 Breakthrough Results
- **Lead Candidate (Mol 0)**: Predicted AR $pIC_{50} = 8.58$, AR-V7 $pIC_{50} = 8.95$.
- **High Affinity**: GNINA docking scores as low as **-10.75 kcal/mol**.
- **Extreme Novelty**: Average Tanimoto similarity to clinical drugs < 0.12 (Novelty > 0.88).
- **Synthetic Feasibility**: Average SA Score of 3.5 (Highly practical).

## 🛠️ Installation
```bash
conda create -n chem-pareto python=3.10
conda activate chem-pareto
pip install -r requirements.txt
```

## 🏃 Quick Start
1. **Data Preparation**: `python scripts/process_chembl_data.py`
2. **VAE Training**: `python scripts/train_vae_v2.py`
3. **RL Optimization**: `python scripts/train_rl.py`
4. **Validation**: `python scripts/run_docking.py`

## 📊 Citation
If you use this work, please cite our manuscript:
*Principles of Hierarchical Multi-Objective Reinforcement Learning on Structure-Preserving Latent Manifolds for the Accelerated Discovery of Potent and ADMET-Balanced Androgen Receptor Antagonists.*
 
