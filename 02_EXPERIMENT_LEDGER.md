---
memory_schema: experiment-ledger/v1
project: Chem-Pareto
---

# Experiment Ledger

| Date | Run or Job ID | Purpose | Commit | Environment and hardware | Outputs and logs | State |
|---|---|---|---|---|---|---|
| 2026-06-02 | `bnn_scaffold_split_v1` | Evaluate Bayesian surrogate generalization under a Murcko-scaffold hold-out split. | Not recorded in the opened metrics artifact. | Repository records `chem-pareto` environment; exact host/GPU not encoded in the opened metrics file. | `results/runs/bnn_scaffold_split_v1/metrics.json` | completed; artifact verified |

## Verified metrics for `bnn_scaffold_split_v1`

- Split seed: 42.
- Test fraction: 0.2.
- Train molecules: 2,265; test molecules: 560.
- Train scaffolds: 763; test scaffolds: 191.
- Normalized test NLL: 0.29628974199295044.
- Mean scaffold test MAE: 0.6536559820175171.

## Interpretation boundary

This run supports a scaffold-held-out surrogate validation claim only. It does not establish experimental AR/AR-V7 efficacy or validate descriptor proxy endpoints as biological measurements.

## Runs requiring provenance reconciliation

`PIPELINE.md` references post-revision MO-PPO/multiseed runs and revision-audit outputs. They are not promoted to verified canonical experiment entries here until their exact output files/configs are opened and reconciled against the manuscript.
