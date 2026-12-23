#!/usr/bin/env python3
"""AmpC beta-lactamase MLSMR aggregation suppression benchmark (PubChem AID 485341 -> AID 485294,
non-chaining Taylor-Butina T <= 0.40 balanced OOD split) + Layer Expected Gradients."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from primol.attribution import compute_layer_expected_gradients, summarize_lipophilicity_alignment
from primol.models import ChempropDMPNNTripletModule, ChempropMolGraphCache
from primol.train import TrainConfig, run_benchmark

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", choices=["base", "descriptor", "contrastive", "random"], default="contrastive")
    ap.add_argument("--out-dir", default=str(REPO / "runs/ampc"))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--run-eg", action="store_true", help="Compute Layer Expected Gradients on saved checkpoints")
    args = ap.parse_args()

    data_csv = REPO / "data/ampc/ampc_485341_485294_balanced_ood_tvds10_testfull.csv"
    run_dir = Path(args.out_dir) / args.branch

    cfg = TrainConfig(
        branch=args.branch,
        grid_preset="base" if args.branch in {"base", "descriptor"} else "rules",
        descriptor_name="raw_molecule_tpsa" if args.branch == "descriptor" else None,
        eval_seeds=args.seeds,
        save_checkpoints=True,
    )
    seeds_df, best = run_benchmark(
        data_csv=data_csv,
        out_dir=run_dir,
        cfg=cfg,
        rule="tpsa_low" if args.branch in {"contrastive", "random"} else None,
        direction="suppress",
        tpsa_threshold=2.0,
    )
    print(f"ampc [{args.branch}]: "
          f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f} | {best}")

    if args.run_eg and args.branch != "descriptor":
        df = pd.read_csv(data_csv)
        train_df = df[df["origin"] == "train"].reset_index(drop=True)
        test_smis = df.loc[df["origin"] == "test", "SMILES"].astype(str).tolist()
        # Label-stratified K = 128 training background matching primary-screen prevalence (seed = 42)
        pos_df = train_df[train_df["Y"].astype(int) == 1]
        neg_df = train_df[train_df["Y"].astype(int) == 0]
        k_bg = min(128, len(train_df))
        n_pos_bg = min(len(pos_df), int(round(k_bg * len(pos_df) / max(1, len(train_df)))))
        n_neg_bg = min(len(neg_df), k_bg - n_pos_bg)
        bg_smis = (
            pos_df.sample(n=n_pos_bg, random_state=42)["SMILES"].astype(str).tolist()
            + neg_df.sample(n=n_neg_bg, random_state=42)["SMILES"].astype(str).tolist()
        )
        cache = ChempropMolGraphCache()
        eg_rows = []
        for ckpt_p in sorted((run_dir / "checkpoints").glob("seed_*.pt")):
            blob = torch.load(ckpt_p, map_location="cpu")
            model = ChempropDMPNNTripletModule(**blob["hparams"])
            model.load_state_dict(blob["state_dict"], strict=True)
            attrs, logits = compute_layer_expected_gradients(model, test_smis, bg_smis, cache)
            metrics = summarize_lipophilicity_alignment(test_smis, attrs, logits)
            metrics["seed"] = int(blob["seed"])
            eg_rows.append(metrics)
        pd.DataFrame(eg_rows).to_csv(run_dir / "eg_lipophilicity_alignment.csv", index=False)
        print(json.dumps(pd.DataFrame(eg_rows).mean(numeric_only=True).to_dict(), indent=2))


if __name__ == "__main__":
    main()
