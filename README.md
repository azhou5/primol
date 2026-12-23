# PRIMOL

Code, data splits, offline LLM annotation caches, and plotting scripts for **PRIMOL** (Prior-Informed Molecular Representation Learning), a substructure-level contrastive regularization framework for steering molecular graph neural networks with chemical rules or LLM-derived domain priors.

- **Authors:** Andrew Z. Zhou, Lia R. Serrano, Yasha Ektefaie, and Maha R. Farhat
- **Contact:** azhou@hms.harvard.edu
- **Repository:** `https://github.com/azhou5/primol`
- **Manuscript:** *Prior-informed molecular representation learning (PRIMOL) for generalizable drug discovery*
- **License:** MIT ([LICENSE](LICENSE))

## Overview

<p align="center">
  <img src="assets/overview.png" alt="Overview of the PRIMOL framework" width="820">
</p>
<p align="center">
  <em><strong>Overview of PRIMOL.</strong> (a) Prior-informed regularization steers training away from shortcut valleys in the Rashomon set toward domain-consistent solutions that generalize out of distribution. (b) End-to-end training jointly optimizes supervised BCE loss on parent molecules with an intramolecular multi-positive InfoNCE loss over rule- or LLM-annotated substructures.</em>
</p>

Given a training molecule with binary endpoint label $Y \in \{0, 1\}$, PRIMOL decomposes the molecule into chemically meaningful substructures (BRICS, RECAP, MMPA cuts, ring assemblies, and Bemis-Murcko scaffolds), assigns each substructure a domain-prior polarity ($+1$ favorable, $-1$ unfavorable, or $0$ neutral) using either an explicit SMARTS/physicochemical rule (`PRIMOL-Rules`) or multi-pass label-blind LLM consensus (`PRIMOL-LLM`), and adds a multi-positive InfoNCE loss in a projected D-MPNN embedding space alongside standard binary cross-entropy:

$$\mathcal{L} = \mathcal{L}_{\text{BCE}} + \alpha \, \mathcal{L}_{\text{InfoNCE}}$$

On inactive anchors ($Y = 0$), substructure polarity is inverted so both classes contribute directional supervision.

## Installation

Python 3.10+ with PyTorch, PyTorch Lightning, RDKit, and Chemprop v2 (`>=2.0, <3.0`):

```bash
git clone https://github.com/azhou5/primol.git
cd primol
conda env create -f environment.yml
conda activate primol
pip install -e ".[dev]"
```

On CPU-only machines or clusters with an existing PyTorch/RDKit environment, install directly via `pip install -e .`.

## Quickstart (CPU Smoke Test)

Run the self-contained CPU smoke test on a subsampled BBB scaffold split (~1–2 min on CPU; trains 1 seed each of Base D-MPNN and PRIMOL-Rules with `Amplify Carbonyl` for a short epoch budget, then verifies held-out AUROC and counterfactual acetyl `+C=O` grafting adherence—use `experiments/` for full 20-seed paper benchmarks):

```bash
python demo/run_demo.py
```

## CLI Usage

The `primol` entry point exposes four subcommands:

```bash
# Train a model with the default paper 8-config D-MPNN sweep (projection_dim=512, 1 layer)
primol train \
  --data data/admet_steering/bbb_peg_shortcut.csv \
  --branch contrastive \
  --rule peg --direction suppress \
  --out-dir runs/bbb_peg

# Train PRIMOL-LLM directly from a precomputed offline cache (no API key required)
primol train \
  --data data/admet_slcc30/ames_low_ood.csv \
  --branch contrastive \
  --plausibility-json caches/admet_slcc30/ames_low_ood_dirflip_opus_paired.json \
  --all-entered-json caches/admet_slcc30/ames_low_ood_dirflip_opus_all_entered.json \
  --grid llm_softtau \
  --out-dir runs/ames_llm

# Generate a new label-blind OOD split (single-linkage T > 0.40 or Taylor-Butina)
primol split --input raw.csv --method single_linkage --tanimoto 0.40 --output split.csv

# Build a fresh offline LLM cache (Claude CLI or any OpenAI-compatible endpoint)
primol cache-llm --data split.csv --preset bbb --passes 3 --out-dir caches/custom --run-name bbb_custom
```

## Reproducing Paper Experiments

All final manuscript experiments are scripted under `experiments/` using the exact frozen splits shipped directly in `data/` (including all TDC ADMET and CYP2D6/CYP2C9 splits — no TDC downloads or `PyTDC` dependency are used) and precomputed Claude Opus 5.5 caches in `caches/`.

| Script | Experiment | Split / Evaluation |
| --- | --- | --- |
| `experiments/01_rule_steering.py` | 40-config bidirectional D-MPNN rule steering (AMES, BBB, HIA, PAMPA x 5 rules x +/-; MiniMol & multi-prior audit outputs also in `results/rule_steering/`) | 70/10/20 scaffold split, 20 seeds |
| `experiments/02_admet_primol_llm.py` | `PRIMOL-LLM` on ADMET Low-OOD vs. matched High-Random | Single-linkage `T > 0.40` CC30, 20 seeds |
| `experiments/03_cyp_double_dissociation.py` | CYP2D6 vs. CYP2C9 ionizable-amine double dissociation (`Rules`, raw-count `Descriptor`, `LLM`, matched `Random`) | `35/25/40` Taylor-Butina `T <= 0.40`, 20 seeds |
| `experiments/04_bbb_peg_shortcut.py` | Synthetic BBB-PEG shortcut mitigation (direct PEG suppression & indirect low TPSA; `max_frags=30`) | Confounded train / clean test, 20 seeds |
| `experiments/05_ampc_aggregation_eg.py` | AmpC beta-lactamase MLSMR (`AID 485341 -> 485294`) non-aggregator OOD (`Rules`, raw-TPSA `Descriptor`) + Layer Expected Gradients (`EG`) | Taylor-Butina `T <= 0.40` (`9,030/18,114/4,961`; `21` test dual-actives), 20 seeds |
| `experiments/06_egfr_cross_assay.py` | EGFR biochemical -> A-431 cellular OOD (`LLM` reported in manuscript; optional `Rules` & `Descriptor` modes included) | Single-linkage `T > 0.40` CC30, 20 seeds |
| `experiments/07_reframe_cross_assay.py` | ReFRAME *M. tuberculosis* `A00095 -> A00191` OOD (`LLM` reported in manuscript; optional `Rules` & `Descriptor` modes included) | Single-linkage `T > 0.40` CC30, 20 seeds |

### ReFRAME Data Access Policy

In accordance with the ReFRAME Data Access Terms (`https://reframedb.org/terms`), no ReFRAME chemical structures, compound names, or assay records are redistributed in this repository. Only anonymized split manifests (`inchikey_prefix -> origin`) and aggregate evaluation metrics are tracked. To reproduce `experiments/07_reframe_cross_assay.py`:

1. Download the ReFRAME screening dataset (`A00095` and `A00191`) from `https://reframedb.org` after accepting the portal terms.
2. Reconstruct the exact split locally using `data/reframe/prepare_reframe.py`:

```bash
python data/reframe/prepare_reframe.py \
  --a00095 /path/to/a00095.csv \
  --a00191 /path/to/a00191.csv \
  --manifest data/reframe/reframe_egfr_cc30_split_manifest.csv \
  --output data/reframe/reframe_a00095_to_a00191_egfr_cc30.csv
```

3. Run `experiments/07_reframe_cross_assay.py`.

## Regenerating Figures

All manuscript figures can be regenerated directly from the curated per-seed CSVs and anonymized ROC arrays in `results/` without retraining models or accessing ReFRAME raw files:

```bash
python figures/generate_all_figures.py
```

Vector PDFs and 300-DPI PNGs are written to `figures/output/`.

## Repository Layout

```text
primol/
  assets/           README overview graphic
  src/primol/       Core library (fragmentation, rules, splits, losses, D-MPNN, training, LLM cache, audit, Layer EG)
  data/             Frozen public dataset splits and ReFRAME anonymized manifest + preparation script
  caches/           Precomputed offline Claude Opus 5.5 substructure caches for public splits
  results/          Curated per-seed metrics, summary tables, and anonymized ROC curves for plotting
  experiments/      End-to-end training scripts for the 7 manuscript experiments
  figures/          Standalone publication figure scripts reading from results/
  demo/             Fast CPU walkthrough script
  tests/            Unit and smoke tests (pytest)
```

Model checkpoints (`.pt` / `.ckpt`) are intentionally omitted from git; running `primol train --save-checkpoints` (or the scripts in `experiments/`) writes checkpoints locally.

## Testing

```bash
pytest tests/ -v
```

## Citation

```bibtex
@article{zhou2026primol,
  title   = {Prior-informed molecular representation learning (PRIMOL) for generalizable drug discovery},
  author  = {Zhou, Andrew Z. and Serrano, Lia R. and Ektefaie, Yasha and Farhat, Maha R.},
  year    = {2026},
  url     = {https://github.com/azhou5/primol}
}
```
