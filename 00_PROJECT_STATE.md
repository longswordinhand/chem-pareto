---
memory_schema: project-state/v1
last_verified: 2026-09-07
project: Chem-Pareto
program: AR/AR-V7 multi-objective molecular prioritization
---

# Project State

## Objective and scope

Chem-Pareto is an audited multi-objective latent-space prioritization workflow for androgen-receptor molecular design. The implemented scope is prioritization and audit, not a fully generative de novo molecular VAE and not an experimentally validated drug-discovery claim.

Canonical directory: `/home/yguo56/projects/chem-pareto/`.

## Current status

A JChemInf-oriented revision package exists under `submission/jcheminf_revised/`. The current repository defines a graph latent encoder, Bayesian surrogate/UCB objective handling, MO-PPO with exact non-dominated archive bookkeeping, overlap auditing, prospective analogue enumeration, and docking/proxy-based prioritization. The exact external editorial/portal state was not verified during this bootstrap.

## Completed milestones

- Current sequential implementation is documented in `PIPELINE.md`.
- The manuscript explicitly separates exact training-set molecules, scaffold prototypes, and prospective analogues.
- The manuscript explicitly limits AR-V7, logBB, metabolic half-life, and hERG values to computational proxy endpoints rather than experimental measurements.
- A scaffold-held-out BNN run `bnn_scaffold_split_v1` is backed by `results/runs/bnn_scaffold_split_v1/metrics.json`: split seed 42, 560 test molecules, 191 test scaffolds, normalized test NLL 0.29628974199295044, mean scaffold test MAE 0.6536559820175171.

## Active blockers

- External submission/editorial state and manuscript identifier are not verified in the repository evidence inspected here.
- Manuscript numbers beyond the explicitly opened scaffold-split metrics still require artifact-by-artifact provenance checks before a final submission freeze.
- Retrospective docking numbers must continue to come from saved result files; they must not be regenerated or replaced casually.

## Next actions

1. Reconcile every manuscript table/number against `results/` artifacts and source scripts.
2. Verify the exact JChemInf submission/revision administrative state from correspondence or portal evidence.
3. Run final reproducibility/integrity QA on the active revision package before declaring it frozen.
4. Use DiffDock/Boltz only as additional computational evidence with clear pose/affinity boundaries; do not reinterpret model confidence as experimental binding.

## Unresolved questions

- What is the current journal manuscript identifier and editorial status?
- Which post-revision runs are canonical for the final manuscript beyond `bnn_scaffold_split_v1`?
- Has the full revised package already undergone a submission-stage integrity freeze?

## Authoritative artifacts

- `AGENTS.md`
- `PIPELINE.md`
- `submission/jcheminf_revised/main.tex`
- `results/runs/bnn_scaffold_split_v1/metrics.json`
