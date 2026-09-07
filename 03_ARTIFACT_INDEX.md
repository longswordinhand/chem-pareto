---
memory_schema: artifact-index/v1
project: Chem-Pareto
---

# Artifact Index

| Artifact | Role | Path or link | Version or commit | Verification | Date |
|---|---|---|---|---|---|
| Project operating rules | Scope, environment, canonical manuscript path, active-pipeline warnings | `AGENTS.md` | current checkout | opened and verified | 2026-09-07 |
| Active pipeline | Sequential data/encoder/surrogate/RL/revision commands and output paths | `PIPELINE.md` | current checkout | opened and verified | 2026-09-07 |
| JChemInf revision manuscript | Current scientific framing and reported claims | `submission/jcheminf_revised/main.tex` | current checkout | opened and verified | 2026-09-07 |
| Scaffold-held-out BNN metrics | Machine-readable validation artifact | `results/runs/bnn_scaffold_split_v1/metrics.json` | run tag `bnn_scaffold_split_v1` | opened and verified | 2026-09-07 |
| Revision audit outputs | Prospective analogue/audit artifacts referenced by active workflow | `results/revision/` | not recorded | referenced by `AGENTS.md`/`PIPELINE.md`; contents not individually verified in this bootstrap | 2026-09-07 |

## Verification rule

An artifact is not to be called final solely because its path exists or the manuscript cites it. Final status requires content-level verification and, for a submission freeze, cross-checking against the exact manuscript/table/figure that consumes it.
