# Datasets

All frozen benchmark splits used in the paper are included directly as CSV files with schema `SMILES,Y,origin` (`origin` in `{train, val, test}`). No TDC downloads or `PyTDC` dependency are required.

- `admet_steering/`: Frozen 70/10/20 scaffold splits for AMES, BBB (Martins), HIA (Hou), and PAMPA (NCATS) used in the 40-configuration rule-steering benchmark (`*_scaffold_split.csv`), plus `bbb_peg_shortcut.csv` (synthetic PEG confound benchmark).
- `admet_slcc30/`: Frozen single-linkage (`T > 0.40`, `len > 80` + 30% test cap) low-similarity OOD splits and size-matched stratified random splits for AMES, BBB, HIA, and PAMPA (`PRIMOL-LLM` benchmark).
- `cyp_35_25_40/`: Frozen Taylor-Butina (`T <= 0.40`, 35/25/40) OOD splits for CYP2D6 (`235/163/266`) and CYP2C9 (`236/164/266`) substrate selectivity.
- `egfr_a431/`: Frozen single-linkage (`T > 0.40`) OOD split for ChEMBL EGFR biochemical (`CHEMBL203`, `<= 200 nM`) to A-431 cellular (`CHEMBL614069`, `<= 500 nM`) cross-assay transfer.
- `ampc/`: Frozen non-chaining Taylor-Butina (`T <= 0.40`) balanced OOD split for the NIH MLSMR AmpC beta-lactamase qHTS campaign (**PubChem `AID 485341`** no-detergent `0.0001%` Triton X-100 -> **`AID 485294`** confirmatory `+0.01%` Triton X-100; curated to `265,543` desalted organic compounds with `43` confirmed dual-actives):
  - `ampc_485341_485294_balanced_ood_tvds10_testfull.csv` (`SMILES,Y,origin`): 10% uniformly downsampled primary-inactives in train/val (`9,030` train / `18,114` val, `Y = aid485341_Y`) paired with the full un-downsampled OOD test set (`4,961` test molecules, `21` confirmed dual-actives, `30` detergent-sensitive aggregators; test-to-train MMTS `0.310`, max Tanimoto `0.398`, `100.0% <= 0.40`).
  - `ampc_485341_485294_balanced_ood_tvds10_testfull_raw.csv`: full assay metadata (`CID`, `aid485341_Y`, `aid485294_Y`, `both_Y`, `Fit_CurveClass_*`, `Potency_*`) used by summary and Layer Expected Gradients scripts.
  - `ampc_485341_485294_balanced_ood_summary.json` & `graph_audit_report.json`: exact split statistics and single-linkage `T > 0.40` percolation audit (`98.93%` giant component). Raw 131 MB PubChem datatables (`AID 485341` and `AID 485294`) are not redistributed in git and can be downloaded directly from [PubChem BioAssay](https://pubchem.ncbi.nlm.nih.gov/bioassay/485341) (`AID 485341` and `AID 485294`).
- `reframe/`: Per the [ReFRAME Portal terms](https://reframedb.org/terms), raw compound structures and assay records are not redistributed here. Download `A00095` and `A00191` from `reframedb.org` and reconstruct the exact split locally:

```bash
python data/reframe/prepare_reframe.py --a00095 path/to/a00095.csv --a00191 path/to/a00191.csv
```
