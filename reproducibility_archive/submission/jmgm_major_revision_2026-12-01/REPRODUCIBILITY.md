# Paper 1 reproducibility supplement

Run from the extracted project root with the chemistry Python environment specified in environment_versions.txt:

    sha256sum -c SHA256SUMS
    mkdir -p submission/jmgm_major_revision_2026-12-01/main/figures
    python submission/jmgm_major_revision_2026-12-01/analyze_revision.py
    python tests/test_mo_objectives.py

The analysis script reads fixed inputs and recomputes assay counts, proxy associations,
ranking agreement, structural diversity, the archived docking sensitivity statistics,
and the revision figures. Historical CSV fields such as AR_pIC50 are legacy names for
mixed AR pChEMBL values or predictions. The reviewed manuscript explains the endpoints.

The exact legacy policy code and ChEMBL release identifier were not recovered. The
historical run directories preserve the reported checkpoints, archives, manifests and
logs. scripts/mo_ppo.py and scripts/train_rl.py implement the currently available
pure-hypervolume variant. Run it under a fresh tag to avoid overwriting frozen evidence:

    python scripts/run_multiseed_rl.py --tag-prefix independent_purehv --seeds 42,43,44 --episodes 10000

The original BNN checkpoint predates embedded dataset hash tracking. Preserve the
provided checkpoint and input snapshot. Current archive checksums identify the bytes
used for the revision, without establishing their original upstream provenance.

Receptor and reference ligand PDBs, individual conformer SDFs and GNINA logs are
archived. GNINA build e9cb230+ was used. The platform binary is excluded. The arguments
and per-compound random seeds are in the logs. GNINA inferred the grid from the fixed
crystallographic ligand coordinates. Exact original conformers should be used for any
attempt to rerun docking. The revision figures are reproducible from saved scores.

The revision also checked all six comparative panel CSVs against their 120 original
top-pose log scores. A seeded rerun of the legacy MO-PPO mol_0 archived conformer
returned the original top-pose score of -4.62 kcal/mol. The saved spot-check log
includes the used seed and arguments. This is one reproduced docking instance.
