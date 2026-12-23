#!/usr/bin/env python3
"""BBB synthetic PEG shortcut benchmark (direct PEG suppression and indirect low-TPSA prior)."""
from __future__ import annotations

import argparse
from pathlib import Path

from primol.train import TrainConfig, run_benchmark

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", choices=["direct_peg", "indirect_low_tpsa"], default="direct_peg")
    ap.add_argument("--branch", choices=["base", "contrastive", "random"], default="contrastive")
    ap.add_argument("--out-dir", default=str(REPO / "runs/bbb_peg_shortcut"))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--max-frags", type=int, default=30, help="Max candidate substructures per molecule (30 in paper)")
    args = ap.parse_args()

    rule = "peg" if args.prior == "direct_peg" else "tpsa_low"
    direction = "suppress" if args.prior == "direct_peg" else "amplify"
    cfg = TrainConfig(
        branch=args.branch,
        grid_preset="base" if args.branch == "base" else "rules",
        max_frags=args.max_frags,
        eval_seeds=args.seeds,
        save_checkpoints=True,
    )
    seeds_df, best = run_benchmark(
        data_csv=REPO / "data/admet_steering/bbb_peg_shortcut.csv",
        out_dir=Path(args.out_dir) / args.prior / args.branch,
        cfg=cfg,
        rule=rule if args.branch != "base" else None,
        direction=direction,
    )
    print(f"bbb_peg ({args.prior}) [{args.branch}]: "
          f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f} | {best}")


if __name__ == "__main__":
    main()
