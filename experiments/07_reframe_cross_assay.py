#!/usr/bin/env python3
"""ReFRAME A00095 -> A00191 cross-assay transfer (single-linkage T > 0.40 CC30 OOD).

Requires building data/reframe/reframe_a00095_to_a00191_egfr_cc30.csv locally via
data/reframe/prepare_reframe.py from datasets downloaded at reframedb.org.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from primol.train import TrainConfig, run_benchmark

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        default=str(REPO / "data/reframe/reframe_a00095_to_a00191_egfr_cc30.csv"),
    )
    ap.add_argument(
        "--mode",
        choices=["base", "descriptor", "rules_suppress_aromatic", "rules_random", "llm_opus", "llm_random"],
        default="rules_suppress_aromatic",
    )
    ap.add_argument("--plausibility-json", default=None, help="Required for llm_opus / llm_random")
    ap.add_argument("--all-entered-json", default=None, help="Required for llm_random")
    ap.add_argument("--out-dir", default=str(REPO / "runs/reframe_egfr_cc30"))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    data_csv = Path(args.data)
    if not data_csv.is_file():
        raise SystemExit(
            f"Missing {data_csv}. Download A00095 & A00191 from https://reframedb.org and run "
            "data/reframe/prepare_reframe.py first."
        )

    if args.mode == "base":
        cfg = TrainConfig(branch="base", grid_preset="base", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {}
    elif args.mode == "descriptor":
        cfg = TrainConfig(
            branch="descriptor", grid_preset="base", descriptor_name="raw_num_aromatic_rings",
            eval_seeds=args.seeds, save_checkpoints=True,
        )
        kw = {}
    elif args.mode in {"rules_suppress_aromatic", "rules_random"}:
        branch = "contrastive" if args.mode == "rules_suppress_aromatic" else "random"
        cfg = TrainConfig(branch=branch, grid_preset="rules", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {"rule": "aromatic", "direction": "suppress"}
    else:
        if not args.plausibility_json:
            raise SystemExit("Pass --plausibility-json built via `primol cache-llm --preset reframe_macrophage ...`")
        branch = "contrastive" if args.mode == "llm_opus" else "random"
        cfg = TrainConfig(branch=branch, grid_preset="llm_softtau", eval_seeds=args.seeds, save_checkpoints=True)
        kw = {
            "plausibility_json": Path(args.plausibility_json),
            "all_entered_json": Path(args.all_entered_json) if args.all_entered_json else None,
        }

    seeds_df, best = run_benchmark(
        data_csv=data_csv, out_dir=Path(args.out_dir) / args.mode, cfg=cfg, **kw
    )
    print(f"reframe_egfr_cc30 [{args.mode}]: "
          f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f} | {best}")


if __name__ == "__main__":
    main()
