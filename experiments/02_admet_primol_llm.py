#!/usr/bin/env python3
"""ADMET Single-Linkage T > 0.40 CC30 Low-OOD vs. matched High-Random PRIMOL-LLM benchmark."""
from __future__ import annotations

import argparse
from pathlib import Path

from primol.train import TrainConfig, run_benchmark

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ames", "bbb", "hia", "pampa"], default="ames")
    ap.add_argument("--regime", choices=["low_ood", "high_random"], default="low_ood")
    ap.add_argument("--branch", choices=["base", "contrastive", "random"], default="contrastive")
    ap.add_argument("--out-dir", default=str(REPO / "runs/admet_slcc30"))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    data_csv = REPO / f"data/admet_slcc30/{args.dataset}_{args.regime}.csv"
    cache_dir = REPO / "caches/admet_slcc30"
    paired = cache_dir / f"{args.dataset}_{args.regime}_dirflip_opus_paired.json"
    entered = cache_dir / f"{args.dataset}_{args.regime}_dirflip_opus_all_entered.json"

    cfg = TrainConfig(
        branch=args.branch,
        grid_preset="base" if args.branch == "base" else "llm_softtau",
        eval_seeds=args.seeds,
    )
    seeds_df, best = run_benchmark(
        data_csv=data_csv,
        out_dir=Path(args.out_dir) / f"{args.dataset}_{args.regime}" / args.branch,
        cfg=cfg,
        plausibility_json=paired if args.branch != "base" else None,
        all_entered_json=entered if args.branch != "base" else None,
    )
    print(f"{args.dataset}_{args.regime} [{args.branch}]: "
          f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f} | {best}")


if __name__ == "__main__":
    main()
