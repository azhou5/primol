# Precomputed Results

Raw per-seed metrics, summary tables, and anonymized ROC arrays used to generate the figures in `figures/`. All model checkpoints (`.pt`) are excluded from git.

- `rule_steering/`: 40-configuration steering benchmark (D-MPNN and MiniMol rule-following and held-out AUROC summaries), Rashomon unanimous-consensus metrics, BBB CNS group multiplicity, and unseen basic aliphatic heterocycle / fluorine-only halogen specificity audits.
- `admet_llm/`: Unified 4-dataset (`AMES`, `BBB`, `HIA`, `PAMPA`) single-linkage `T > 0.40` CC30 Low-OOD vs. matched High-Random 20-seed results (`Base`, `PRIMOL-Random`, `PRIMOL-LLM` Claude Opus 5.5).
- `cyp/`: CYP2D6 and CYP2C9 double-dissociation (`35/25/40` Taylor-Butina OOD) 20-seed AUROC and single-group ionizable-amine grafting audit summaries.
- `peg_shortcut/`: BBB synthetic PEG shortcut 20-seed AUROC and PEG-grafting logit/probability shifts (direct PEG suppression and indirect low-TPSA prior).
- `ampc/`: AmpC beta-lactamase MLSMR (`AID 485341 -> AID 485294`, `balanced_ood`, `9,030 / 18,114 / 4,961`, `21` test dual-actives, `97.6%` contrastive pool coverage): 20-seed per-seed metrics & summary (`PRIMOL 0.783 +/- 0.054` vs. `Base 0.659 +/- 0.023`, `p = 2.1e-8`; hits-vs-aggregators `0.655` vs. `0.384`), zero-ML baselines, 20-seed ROC curves, and 20-replicate Layer Expected Gradients (`EG`) across all `4,961` test molecules (`111,943` organic atoms, `11` motif classes including boronic acids, and 3 spot-molecule subgroup summaries for CIDs `230812`, `54117`, and `44543597`).
- `cross_assay/`: EGFR -> A-431 (`egfr_a431_per_seed_auroc.csv`), anonymized ReFRAME EGFR-CC30 (`reframe_egfr_cc30_summary.csv`, `reframe_egfr_cc30_per_seed.csv`), and anonymized 20-seed ROC curves (`cross_assay_roc_curves.npz`).
