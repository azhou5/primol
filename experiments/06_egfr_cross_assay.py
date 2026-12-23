#!/usr/bin/env python3
"""EGFR biochemical -> A-431 cellular oncology transfer (single-linkage T > 0.40 CC30 OOD)."""
from __future__ import annotations

import argparse
from pathlib import Path

from primol.train import TrainConfig, run_benchmark

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["base", "descriptor", "rules_suppress_hbd", "rules_random", "llm_opus", "llm_random"],
        default="llm_opus",
    )
    ap.add_argument("--out-dir", default=str(REPO / "runs/egfr_a431"))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    data_csv = REPO / "data/egfr_a431/egfr_a431_slcc30_ood.csv"
    cache_dir = REPO / "caches/egfr_a431"

    if args.mode == "base":
        cfg = TrainConfig(branch="base", grid_preset="base", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {}
    elif args.mode == "descriptor":
        cfg = TrainConfig(
            branch="descriptor", grid_preset="base", descriptor_name="raw_hbd_count",
            eval_seeds=args.seeds, save_checkpoints=True,
        )
        kw = {}
    elif args.mode in {"rules_suppress_hbd", "rules_random"}:
        branch = "contrastive" if args.mode == "rules_suppress_hbd" else "random"
        cfg = TrainConfig(branch=branch, grid_preset="rules", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {"rule": "hbd_frag2", "direction": "suppress"}
    else:
        branch = "contrastive" if args.mode == "llm_opus" else "random"
        cfg = TrainConfig(branch=branch, grid_preset="llm_softtau", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {
            "plausibility_json": cache_dir / "egfr_a431_dirflip_opus_paired.json",
            "all_entered_json": cache_dir / "egfr_a431_dirflip_opus_all_entered.json",
        }

    seeds_df, best = run_benchmark(
        data_csv=data_csv, out_dir=Path(args.out_dir) / args.mode, cfg=cfg, **kw
    )
    print(f"egfr_a431 [{args.mode}]: "
          f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f} | {best}")


if __name__ == "__main__":
    main()
