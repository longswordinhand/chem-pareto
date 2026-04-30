# CHEM-PARETO Ultimate Execution Plan v3.1 (Revised)
## Based on Review Report - 5 Critical Blind Spots Fixed

---

## Revision Summary

This version systematically addresses **5 critical blind spots** from the review:
1. VAE -> Semi-supervised VAE (with Property Prediction Head)
2. Enhanced BindingDB data cleaning (handling non-numeric symbols)
3. H100 VRAM pre-check and gradient checkpointing reservation
4. Theorem 2 long-tail scaffold sensitivity analysis
5. UCB uncertainty-guided sampling introduction

---

## Week 0: Environment Setup & Benchmark (Day 0)

### NEW: VRAM Stress Test Baseline

Add Multi-process concurrent VRAM stress test to Day 0 benchmarks:

```python
# scripts/benchmark/gpu_stress_test.py
import torch

def stress_test_vae_bnn_concurrent():
    results = {}
    for n_envs in [1, 2, 4, 8]:
        torch.cuda.empty_cache()
        mem_per_env = estimate_memory(
            model='vae_bnn_combo',
            batch_size=128,
            latent_dim=128,
            bnn_samples=50
        )
        total_mem = mem_per_env * n_envs
        results[f'{n_envs}_envs'] = {
            'estimated_gb': total_mem,
            'h100_mig_47gb_safe': total_mem < 42
        }
    return results
```

**Key Metric**: 4-process concurrency must be < 42GB (H100 MIG 3g.47gb safety threshold).
If exceeded, trigger auto-fallback: reduce parallel envs or enable gradient checkpointing.

---

## Week 1: Data Engineering (Day 1)

### FIXED: Enhanced BindingDB Data Cleaning

**Original**: Unify units, drop outliers.
**Revised**: Retain non-exact values as negative samples, add confidence scoring.

```python
# scripts/data/clean_bindingdb.py
import re
import pandas as pd
from enum import Enum

class RelationType(Enum):
    EXACT = 'exact'
    GREATER_THAN = 'gt'     # >10000 -> inactive (KEEP!)
    LESS_THAN = 'lt'        # <0.1 -> high-activity candidate
    APPROXIMATE = 'approx'  # ~50 -> lower confidence
    UNSPECIFIED = 'unspec'

def parse_bindingdb_value(value_str, relation_str):
    result = {
        'value': None,
        'relation': RelationType.UNSPECIFIED,
        'is_active': None,
        'confidence': 1.0,
        'category': 'unknown'
    }

    relation_map = {
        '>': RelationType.GREATER_THAN,
        '<': RelationType.LESS_THAN,
        '~': RelationType.APPROXIMATE,
        '=': RelationType.EXACT,
        '': RelationType.UNSPECIFIED
    }
    result['relation'] = relation_map.get(relation_str.strip(), RelationType.UNSPECIFIED)

    numeric_match = re.search(r'([0-9.]+)\s*([numμ]?M)', str(value_str))
    if not numeric_match:
        return result

    raw_value = float(numeric_match.group(1))
    unit = numeric_match.group(2)
    unit_conversion = {'nM': 1, 'uM': 1000, 'μM': 1000, 'mM': 1000000, 'M': 1000000000}
    result['value'] = raw_value * unit_conversion.get(unit, 1)

    if result['relation'] == RelationType.GREATER_THAN:
        result['is_active'] = False
        result['confidence'] = 0.9
        result['category'] = 'inactive'  # KEEP as negative sample!
    elif result['relation'] == RelationType.LESS_THAN:
        result['is_active'] = True
        result['confidence'] = 0.8
        result['category'] = 'active'
    elif result['relation'] == RelationType.APPROXIMATE:
        result['is_active'] = result['value'] < 1000
        result['confidence'] = 0.7
        result['category'] = 'borderline'
    else:
        result['is_active'] = result['value'] < 1000
        result['confidence'] = 1.0
        result['category'] = 'active' if result['is_active'] else 'inactive'

    return result
```

**Key Changes**:
- Original: Non-exact values (e.g. >10000) were dropped.
- Revised: Marked as inactive and RETAINED - negative samples are critical for learning which structures do not work.
- Added confidence field for sample-weighted training.
- Added category field (active/inactive/borderline) for stratified sampling.

---

## Week 2: VAE Training (Day 2)

### FIXED: Semi-supervised VAE (with Property Prediction Head)

**Original**: Standard VAE, loss = L_recon + beta * L_KL
**Revised**: Semi-supervised VAE, loss = L_recon + beta * L_KL + gamma * L_property

```python
# models/semi_supervised_vae.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SemiSupervisedVAE(nn.Module):
    def __init__(
        self, vocab_size, embed_dim=256, hidden_dim=512,
        latent_dim=128, property_weight=0.1, max_len=120
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.property_weight = property_weight

        # Encoder
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder_lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=3,
            batch_first=True, bidirectional=True, dropout=0.2
        )
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)

        # NEW: Property Prediction Head
        self.property_predictor = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)  # Output pIC50
        )

        # Decoder
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=3,
            batch_first=True, dropout=0.2
        )
        self.output_layer = nn.Linear(hidden_dim, vocab_size)

    def encode(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.encoder_lstm(embedded)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def predict_property(self, z):
        return self.property_predictor(z).squeeze(-1)

    def forward(self, x, pic50_target=None, pic50_mask=None):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, x)
        pic50_pred = self.predict_property(z)

        losses = {}
        losses['recon'] = F.cross_entropy(
            recon_x.view(-1, vocab_size),
            x.view(-1), ignore_index=PAD_TOKEN
        )
        losses['kl'] = -0.5 * torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp()
        ) / x.size(0)

        # NEW: Property prediction loss
        if pic50_mask is not None and pic50_mask.any():
            losses['property'] = F.mse_loss(
                pic50_pred[pic50_mask],
                pic50_target[pic50_mask]
            )
        else:
            losses['property'] = torch.tensor(0.0, device=x.device)

        total_loss = (
            losses['recon'] +
            0.005 * losses['kl'] +  # beta = 0.005
            self.property_weight * losses['property']  # gamma = 0.1
        )

        return {
            'total_loss': total_loss,
            'recon_loss': losses['recon'],
            'kl_loss': losses['kl'],
            'property_loss': losses['property'],
            'mu': mu, 'logvar': logvar, 'z': z,
            'pic50_pred': pic50_pred
        }
```

**Training with monitoring**:

```python
# Monitor latent-activity correlation during training
if pic50_mask.any():
    correlation = compute_latent_activity_correlation(
        result['z'][pic50_mask], pic50[pic50_mask]
    )
    wandb.log({'latent_pic50_correlation': correlation})
    if correlation < 0.3:
        print('WARNING: Low latent-activity correlation. '\
              'Consider increasing property_weight.')
```

**Key Changes**:
- Added Property Prediction Head predicting pIC50 from latent space.
- Loss includes gamma * L_property (gamma = 0.1).
- Latent space stretched to reflect activity gradients.
- Monitors latent_pic50_correlation; alerts if < 0.3.

---

## Week 3: Engineering Prep (Day 3)

### NEW: Gradient Checkpointing Configuration

```yaml
# configs/hardware/h100_mig.yaml
hardware:
  device: cuda
  gpu_type: H100
  mig_profile: 3g.47gb
  available_memory_gb: 47
  safe_memory_threshold_gb: 42  # 10% buffer

  memory_optimization:
    gradient_checkpointing: true
    mixed_precision: bf16
    auto_fallback:
      enable_vllm: true
      enable_flash_attention: true
      reduce_batch_size: true
      limit_parallel_envs: 4

  multi_process:
    max_workers: 4
    oom_retry: true
```

```python
# utils/memory_manager.py
import torch

class MemoryManager:
    def __init__(self, config):
        self.safe_threshold = config['safe_memory_threshold_gb'] * 1e9

    def check_memory(self):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated()
            return {
                'allocated_gb': allocated / 1e9,
                'is_safe': allocated < self.safe_threshold
            }
        return None

    def apply_fallback(self, model):
        mem_status = self.check_memory()
        if not mem_status['is_safe']:
            print(f'WARNING: VRAM near threshold '\
                  f'({mem_status["allocated_gb"]:.1f}GB). Enabling fallback.')
            if hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                print('  -> Gradient checkpointing enabled')
            torch.cuda.empty_cache()
            return {'reduce_parallel_envs': True}
        return {}
```

---

## Week 4-5: Theorem Validation

### FIXED: Theorem 2 Long-tail Scaffold Sensitivity Analysis

**NEW Document**: docs/theorem2_validation.md

Theorem 2 assumes uniform scaffold distribution. In reality, drug chemistry shows severe long-tail effects:
- Top 10% popular scaffolds may cover 80% of compounds
- Bottom 50% rare scaffolds have only 1-5 compounds each

**Corrected Analysis**:

Let scaffold distribution follow power law: P(s_i) ~ i^(-alpha), alpha ~ 1.5-2.0

Effective scaffold count: k_eff = k / (1 + CV^2)
where CV is coefficient of variation.

Corrected advantage ratio: alpha_corrected = alpha / (1 + CV^2)

Example: k=1000, CV=2.0 -> k_eff=200, actual advantage is only 20% of theoretical.

```python
# scripts/validation/theorem2_longtail_analysis.py
from collections import Counter
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def analyze_scaffold_distribution(df):
    scaffolds = []
    for smi in df['smiles']:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            scaffolds.append(Chem.MolToSmiles(scaffold))

    scaffold_counts = Counter(scaffolds)
    counts = np.array(sorted(scaffold_counts.values(), reverse=True))

    total_scaffolds = len(scaffold_counts)
    total_molecules = len(scaffolds)
    top_10_percent = int(total_scaffolds * 0.1)
    top_coverage = counts[:top_10_percent].sum() / total_molecules
    cv = counts.std() / counts.mean()
    k_eff = total_scaffolds / (1 + cv**2)

    return {
        'total_scaffolds': total_scaffolds,
        'top_10_percent_coverage': top_coverage,
        'cv': cv,
        'k_eff': k_eff,
        'correction_factor': k_eff / total_scaffolds
    }

def validate_theorem2_with_correction(df, sampled_molecules):
    dist_stats = analyze_scaffold_distribution(df)
    k = dist_stats['total_scaffolds']
    k_eff = dist_stats['k_eff']
    correction = dist_stats['correction_factor']

    alpha_theoretical = k / len(sampled_molecules)
    alpha_corrected = alpha_theoretical * correction

    print(f'Total scaffolds k = {k}')
    print(f'Effective scaffolds k_eff = {k_eff:.0f} '\
          f'(correction: {correction:.3f})')
    print(f'Theoretical advantage alpha = {alpha_theoretical:.2f}')
    print(f'Corrected advantage alpha' = {alpha_corrected:.2f}')

    assert alpha_corrected > 1.5, 'Insufficient advantage, increase diversity'

    return {
        'alpha_theoretical': alpha_theoretical,
        'alpha_corrected': alpha_corrected,
        'distribution_stats': dist_stats
    }
```

---

## Week 6-8: Multi-objective Optimization (MO-PPO + BNN)

### FIXED: UCB Uncertainty-guided Sampling

**Original**: BNN used only for prediction, uncertainty not utilized.
**Revised**: BNN + UCB strategy, prioritizing high predicted activity + high uncertainty regions.

```python
# models/bnn_ucb_policy.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.Tensor(out_features))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight_mu)
        nn.init.constant_(self.weight_rho, -3)
        nn.init.constant_(self.bias_mu, 0)
        nn.init.constant_(self.bias_rho, -3)

    def forward(self, x):
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))
        weight = self.weight_mu + weight_sigma * torch.randn_like(self.weight_mu)
        bias = self.bias_mu + bias_sigma * torch.randn_like(self.bias_mu)
        return F.linear(x, weight, bias)

class BNNPropertyPredictor(nn.Module):
    def __init__(self, latent_dim=128, n_samples=50):
        super().__init__()
        self.n_samples = n_samples
        self.layers = nn.Sequential(
            BayesianLinear(latent_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            BayesianLinear(256, 128), nn.ReLU(),
            BayesianLinear(128, 1)
        )

    def forward(self, z, return_uncertainty=True):
        predictions = []
        for _ in range(self.n_samples):
            pred = self.layers(z)
            predictions.append(pred)
        predictions = torch.stack(predictions)
        mean_pred = predictions.mean(dim=0).squeeze(-1)
        var_pred = predictions.var(dim=0).squeeze(-1)  # Uncertainty!
        if return_uncertainty:
            return mean_pred, var_pred
        return mean_pred

class UCBMoleculeExplorer:
    """
    UCB = mu_pred + kappa * sigma_pred
    - mu_pred: predicted activity (exploitation)
    - sigma_pred: uncertainty (exploration)
    - kappa: exploration coefficient
    """
    def __init__(self, bnn_model, kappa=2.0):
        self.bnn = bnn_model
        self.kappa = kappa

    def score_latent_points(self, z_candidates):
        mean_pred, uncertainty = self.bnn(z_candidates)
        ucb_score = mean_pred + self.kappa * torch.sqrt(uncertainty)
        ranking = torch.argsort(ucb_score, descending=True)
        return {
            'ucb_score': ucb_score,
            'mean_pred': mean_pred,
            'uncertainty': uncertainty,
            'ranking': ranking
        }

    def select_next_batch(self, z_candidates, batch_size=32):
        scores = self.score_latent_points(z_candidates)
        selected = scores['ranking'][:batch_size]
        print(f'Selected {batch_size} candidates:')
        print(f'  Avg predicted activity: {scores["mean_pred"][selected].mean():.2f}')
        print(f'  Avg uncertainty: {scores["uncertainty"][selected].mean():.3f}')
        return selected, scores
```

**UCB Strategy Benefits**:
1. Avoids local optima: doesn't just chase current highest predictions.
2. Discovers novel scaffolds: high-uncertainty regions = unexplored chemical space.
3. Adaptive exploration: kappa decays during training (0.5% per step).

---

## Revision Summary Table

| Review Point | Original | Revised |
|-------------|----------|---------|
| VAE latent space | Structure-only encoding | Semi-supervised VAE + Property Head (gamma=0.1) |
| Data cleaning | Drop non-exact values | Retain as negative samples, add confidence field |
| VRAM management | No reservation | Gradient checkpointing + FlashAttention + stress test |
| Theorem 2 validation | Uniform distribution assumption | Long-tail scaffold sensitivity + correction factor |
| Sampling strategy | Use prediction mean only | UCB = mean + kappa * uncertainty |

---

## Execution Checklist

- [ ] Day 0: Run gpu_stress_test.py, confirm 4-process < 42GB
- [ ] Day 1: Run enhanced BindingDB cleaning, verify negative sample retention > 30%
- [ ] Day 2: Train Semi-VAE, confirm latent_pic50_correlation > 0.3
- [ ] Day 3: Run Theorem 2 long-tail analysis, confirm alpha_corrected > 1.5
- [ ] Week 6: Integrate BNN+UCB, monitor kappa decay curve
