---
memory_schema: decisions/v1
project: Chem-Pareto
---

# Decisions

| Date | Decision | Status | Rationale | Evidence | Supersedes |
|---|---|---|---|---|---|
| 2026-09-07 | Treat the implemented latent model as an encoder/prioritization workflow, not a complete de novo molecular VAE generator. | user-approved | The repository lacks a trained molecular decoder and the manuscript explicitly narrows the claim. | `AGENTS.md`; `submission/jcheminf_revised/main.tex` | Earlier generative-VAE framing, where applicable |
| 2026-09-07 | Keep exact training-set molecules, scaffold prototypes, and prospective analogues as separate categories. | user-approved | Prevents training-set rediscovery from being presented as prospective molecular generation. | `submission/jcheminf_revised/main.tex` | Earlier candidate-table framing |
| 2026-09-07 | Treat AR-V7, logBB, metabolic half-life, and hERG as computational proxy endpoints rather than experimental measurements. | user-approved | These endpoints are descriptor/surrogate-derived in the current implementation. | `submission/jcheminf_revised/main.tex` | None |
| 2026-09-07 | Do not overwrite historical retrospective docking baselines when running post-revision experiments. | user-approved | Historical baseline means are preserved for auditability and manuscript consistency. | `PIPELINE.md` | None |
| 2026-09-07 | Do not use `scripts/archive/` for the active pipeline and do not commit large `checkpoints/` or `results/` trees. | user-approved | Repository-level operating rule. | `AGENTS.md` | None |
