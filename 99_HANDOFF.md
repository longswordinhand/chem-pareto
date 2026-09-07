---
memory_schema: handoff/v1
last_verified: 2026-09-07
project: Chem-Pareto
---

# Project Handoff

## Project and canonical directory

- Project: Chem-Pareto
- Program: AR/AR-V7 multi-objective molecular prioritization
- Directory: `/home/yguo56/projects/chem-pareto/`

## Verified state

The active repository is a JChemInf-oriented revision of an audited multi-objective AR molecular-prioritization workflow. The implementation uses a graph latent encoder, Bayesian surrogate/UCB machinery, MO-PPO/archive logic, overlap auditing, analogue enumeration, and docking/proxy prioritization. It is explicitly not framed as a fully generative de novo VAE or experimentally validated drug-discovery system.

## Most recent completed work verified here

Canonical memory bootstrap completed from `AGENTS.md`, `PIPELINE.md`, `submission/jcheminf_revised/main.tex`, and the verified `bnn_scaffold_split_v1` metrics artifact.

## Active blockers

- Current journal manuscript identifier/editorial state is not verified locally.
- Final manuscript-number-to-artifact reconciliation is incomplete.

## Exact next action

Audit the active revision manuscript against `results/` artifacts and verify the current JChemInf administrative state from primary correspondence/portal evidence.

## Read first

- `AGENTS.md`
- `00_PROJECT_STATE.md`
- `01_DECISIONS.md`
- `02_EXPERIMENT_LEDGER.md`
- `03_ARTIFACT_INDEX.md`
- `04_SUBMISSION_STATUS.md`
- `PIPELINE.md`
- `submission/jcheminf_revised/main.tex`

## Warnings

- Do not fabricate new docking benchmarks.
- Do not treat proxy endpoints as experimental measurements.
- Do not describe the encoder as a complete de novo generator.
- Do not treat chat recollection as submission evidence.
