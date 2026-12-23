#!/usr/bin/env python3
"""CYP2D6 / CYP2C9 double-dissociation benchmark (35/25/40 Taylor-Butina T <= 0.40 OOD)."""
from __future__ import annotations

import argparse
from pathlib import Path

from primol.train import TrainConfig, run_benchmark

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isoform", choices=["cyp2d6", "cyp2c9"], default="cyp2d6")
    ap.add_argument(
        "--mode",
        choices=[
            "base",
            "descriptor",
            "rules_amplify_ia",
            "rules_suppress_ia",
            "rules_random_amplify",
            "rules_random_suppress",
            "rules_random",
            "llm_opus",
            "llm_random",
        ],
        default="llm_opus",
    )
    ap.add_argument("--out-dir", default=str(REPO / "runs/cyp_35_25_40"))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    data_csv = REPO / f"data/cyp_35_25_40/{args.isoform}_low_tanimoto_ood.csv"
    cache_dir = REPO / "caches/cyp_35_25_40"

    if args.mode == "base":
        cfg = TrainConfig(branch="base", grid_preset="base", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {}
    elif args.mode == "descriptor":
        cfg = TrainConfig(
            branch="descriptor",
            grid_preset="base",
            descriptor_name="raw_ionizable_amine_count",
            eval_seeds=args.seeds,
            save_checkpoints=True,
        )
        kw = {}
    elif args.mode in {
        "rules_amplify_ia",
        "rules_suppress_ia",
        "rules_random_amplify",
        "rules_random_suppress",
        "rules_random",
    }:
        branch = "random" if "random" in args.mode else "contrastive"
        direction = "amplify" if "amplify" in args.mode else "suppress"
        cfg = TrainConfig(branch=branch, grid_preset="rules", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {"rule": "ionizable_amine", "direction": direction}
    else:
        branch = "contrastive" if args.mode == "llm_opus" else "random"
        cfg = TrainConfig(branch=branch, grid_preset="llm_softtau", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {
            "plausibility_json": cache_dir / f"{args.isoform}_dirflip_opus_paired.json",
            "all_entered_json": cache_dir / f"{args.isoform}_dirflip_opus_all_entered.json",
        }

    seeds_df, best = run_benchmark(
        data_csv=data_csv, out_dir=Path(args.out_dir) / args.isoform / args.mode, cfg=cfg, **kw
    )
    print(f"{args.isoform} [{args.mode}]: "
          f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f} | {best}")


if __name__ == "__main__":
    main()
