#!/usr/bin/env python3
"""40-configuration ADMET rule-steering benchmark (4 datasets x 5 rules x 2 directions)."""
from __future__ import annotations

import argparse
from pathlib import Path

from primol.train import TrainConfig, run_benchmark

REPO = Path(__file__).resolve().parents[1]
DATASETS = {
    "ames": REPO / "data/admet_steering/ames_scaffold_split.csv",
    "bbb": REPO / "data/admet_steering/bbb_scaffold_split.csv",
    "hia": REPO / "data/admet_steering/hia_scaffold_split.csv",
    "pampa": REPO / "data/admet_steering/pampa_scaffold_split.csv",
}
RULES = ["basic_aliphatic_heterocycle", "carbonyl", "fluorine_only", "tpsa_low", "nuisance_substructure"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="bbb")
    ap.add_argument("--rule", choices=RULES, default="tpsa_low")
    ap.add_argument("--direction", choices=["amplify", "suppress"], default="amplify")
    ap.add_argument("--branch", choices=["base", "contrastive", "random"], default="contrastive")
    ap.add_argument("--out-dir", default=str(REPO / "runs/rule_steering"))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    out_root = Path(args.out_dir) / f"{args.dataset}_{args.rule}_{args.direction}"
    cfg = TrainConfig(
        branch=args.branch,
        grid_preset="base" if args.branch == "base" else "rules",
        eval_seeds=args.seeds,
        save_checkpoints=True,
    )
    seeds_df, best = run_benchmark(
        data_csv=DATASETS[args.dataset],
        out_dir=out_root / args.branch,
        cfg=cfg,
        rule=args.rule if args.branch != "base" else None,
        direction=args.direction,
    )
    print(f"{args.dataset} {args.rule} ({args.direction}) [{args.branch}]: "
          f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f} | {best}")


if __name__ == "__main__":
    main()
