#!/usr/bin/env python3
"""Quickstart CPU/GPU smoke test for PRIMOL.

NOTE: This script is a fast end-to-end smoke test and API walkthrough on a small
subsampled split with a short epoch budget (~1-2 minutes on CPU). It verifies that
fragmentation, rule annotation, D-MPNN contrastive training, and counterfactual
functional-group grafting all run cleanly, and demonstrates directional steering
(Base D-MPNN vs. PRIMOL-Rules with `Amplify Carbonyl` on BBB). To reproduce full
20-seed paper benchmarks, run the scripts under `experiments/`.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from primol.audit import evaluate_grafting_adherence
from primol.models import ChempropMolGraphCache
from primol.rules import build_rule_pool
from primol.train import TrainConfig, train_single_run

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("PRIMOL Quickstart Smoke Test (small subsampled split, short CPU budget)")
    print("For full 20-seed paper benchmarks, see `experiments/`.")
    print("=" * 72)

    df = pd.read_csv(REPO / "data/admet_steering/bbb_scaffold_split.csv")
    train_df = df[df["origin"] == "train"].sample(n=250, random_state=42).reset_index(drop=True)
    val_df = df[df["origin"] == "val"].sample(n=80, random_state=42).reset_index(drop=True)
    test_df = df[df["origin"] == "test"].sample(n=120, random_state=42).reset_index(drop=True)

    paired, _ = build_rule_pool(train_df, rule="carbonyl", direction="amplify", two_sided=True)
    print(f"Fragmented & paired {len(paired)}/{len(train_df)} training molecules for `Amplify Carbonyl`.")

    cache = ChempropMolGraphCache()
    all_smis = list(train_df["SMILES"]) + list(val_df["SMILES"]) + list(test_df["SMILES"])
    for entry in paired.values():
        all_smis.extend(entry["Rationales"])
    cache.prime(all_smis)

    hp_base = {"hidden_dim": 300, "depth": 2, "use_batch_norm": True, "triplet_weight": 0.0, "temperature": 0.05}
    hp_primol = {"hidden_dim": 300, "depth": 2, "use_batch_norm": True, "triplet_weight": 2.0, "temperature": 0.05}

    # Short smoke-test training budget (higher lr than the 500-epoch paper sweep for fast CPU convergence)
    cfg_base = TrainConfig(branch="base", lr=1e-3, max_epochs=40, patience=20, warm_start_epochs=5, batch_size=64)
    cfg_primol = TrainConfig(
        branch="contrastive", lr=1e-3, max_epochs=40, patience=20, warm_start_epochs=5, batch_size=64
    )

    r_base = train_single_run(train_df, val_df, test_df, cache, hp_base, cfg_base, seed=1, return_model=True)
    r_primol = train_single_run(
        train_df, val_df, test_df, cache, hp_primol, cfg_primol, seed=1,
        plausibility_map=paired, return_model=True,
    )

    # Counterfactual audit: graft an acetyl carbonyl (-C(=O)CH3) onto held-out test molecules
    test_sample = test_df["SMILES"].head(60).tolist()
    print("\nSmoke-test results (1 seed, subsampled BBB scaffold split):")
    for label, res in [("Base D-MPNN", r_base), ("PRIMOL-Rules", r_primol)]:
        audit = evaluate_grafting_adherence(
            res["model"], test_sample, "C(=O)C", direction="amplify", graph_cache=cache
        )
        print(
            f"  {label:14s} | test AUROC = {res['test_auroc']:.4f} | "
            f"acetyl (+C=O) amplify adherence = {audit['adherence']:.3f} "
            f"(mean dp = {audit['mean_delta_p']:+.4f}, n={audit['n_pairs']} edits)"
        )
    print(f"\nSmoke test passed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
