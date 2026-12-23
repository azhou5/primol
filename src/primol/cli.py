from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .fragmentation import canonical_smiles, fragment_molecule
from .llm_cache import ENDPOINT_PRESETS, build_offline_cache
from .rules import RULES
from .splits import matched_stratified_random_split, single_linkage_ood_split, taylor_butina_ood_split
from .train import TrainConfig, run_benchmark


def _cmd_split(args) -> None:
    df = pd.read_csv(args.input).dropna(subset=["SMILES", "Y"]).copy()
    df["SMILES"] = df["SMILES"].map(canonical_smiles)
    df = df.dropna(subset=["SMILES"]).drop_duplicates(subset=["SMILES"]).reset_index(drop=True)
    df["Y"] = df["Y"].astype(float).round().astype(int)

    if args.method == "single_linkage":
        out, stats = single_linkage_ood_split(
            df,
            sim_thresh=args.tanimoto,
            test_cap_frac=args.test_frac,
            large_component_thresh=args.large_comp,
            seed=args.seed,
            target_train=args.target_train,
            target_val=args.target_val,
        )
    elif args.method == "butina":
        out, stats = taylor_butina_ood_split(
            df,
            sim_thresh=args.tanimoto,
            target_test_frac=args.test_frac,
            target_train=args.target_train,
            target_val=args.target_val,
            seed=args.seed,
        )
    else:
        n = len(df)
        n_te = int(round(args.test_frac * n))
        n_tr = args.target_train or int(round(0.7 * (n - n_te)))
        n_va = args.target_val or (n - n_te - n_tr)
        out = matched_stratified_random_split(df, n_tr, n_va, n_te, seed=args.seed)
        stats = {"n_train": n_tr, "n_val": n_va, "n_test": n_te}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out[["SMILES", "Y", "origin"]].to_csv(out_path, index=False)
    print(json.dumps(stats, indent=2))


def _cmd_fragment(args) -> None:
    df = pd.read_csv(args.input)
    if "origin" in df.columns and not args.all_splits:
        df = df[df["origin"] == "train"]
    out = {}
    for smi in df["SMILES"].astype(str).str.strip().unique():
        frags = fragment_molecule(smi, max_frags=args.max_frags)
        if len(frags) >= 2:
            out[smi] = frags
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Fragmented {len(out)} / {df['SMILES'].nunique()} molecules -> {out_path}")


def _cmd_cache_llm(args) -> None:
    preset = ENDPOINT_PRESETS.get(args.preset, {}) if args.preset else {}
    task_desc = args.task_description or preset.get("task")
    ds_desc = args.dataset_description or preset.get("dataset", "")
    if not task_desc:
        raise SystemExit("Provide --preset or --task-description")
    stats = build_offline_cache(
        data_csv=Path(args.data),
        out_dir=Path(args.out_dir),
        run_name=args.run_name,
        task_description=task_desc,
        dataset_description=ds_desc,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        passes=args.passes,
        workers=args.workers,
    )
    print(json.dumps(stats, indent=2))


def _cmd_train(args) -> None:
    cfg = TrainConfig(
        branch=args.branch,
        lr=args.lr,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        projection_dim=args.projection_dim,
        projection_layers=args.projection_layers,
        warm_start_epochs=args.warm_start,
        max_frags=args.max_frags,
        sweep_replicates=args.sweep_reps,
        eval_seeds=args.seeds,
        save_checkpoints=args.save_checkpoints,
        grid_preset=args.grid,
        descriptor_name=args.descriptor,
    )
    seeds_df, best = run_benchmark(
        data_csv=Path(args.data),
        out_dir=Path(args.out_dir),
        cfg=cfg,
        plausibility_json=Path(args.plausibility_json) if args.plausibility_json else None,
        all_entered_json=Path(args.all_entered_json) if args.all_entered_json else None,
        rule=args.rule,
        direction=args.direction,
        tpsa_threshold=args.tpsa_threshold,
    )
    print(f"Selected hparams: {best}")
    print(
        f"Test AUROC ({len(seeds_df)} seeds): "
        f"{seeds_df['test_auroc'].mean():.4f} +/- {seeds_df['test_auroc'].std(ddof=1):.4f}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="primol", description="PRIMOL molecular representation steering CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split", help="Build a low-Tanimoto OOD or stratified random split")
    sp.add_argument("--input", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--method", choices=["single_linkage", "butina", "random"], default="single_linkage")
    sp.add_argument("--tanimoto", type=float, default=0.40)
    sp.add_argument("--test-frac", type=float, default=0.30)
    sp.add_argument("--large-comp", type=int, default=80)
    sp.add_argument("--target-train", type=int, default=None)
    sp.add_argument("--target-val", type=int, default=None)
    sp.add_argument("--seed", type=int, default=2026)
    sp.set_defaults(func=_cmd_split)

    fp = sub.add_parser("fragment", help="Generate diverse covering substructures")
    fp.add_argument("--input", required=True)
    fp.add_argument("--output", required=True)
    fp.add_argument("--max-frags", type=int, default=10)
    fp.add_argument("--all-splits", action="store_true")
    fp.set_defaults(func=_cmd_fragment)

    cp = sub.add_parser("cache-llm", help="Build offline label-blind LLM substructure cache")
    cp.add_argument("--data", required=True)
    cp.add_argument("--out-dir", required=True)
    cp.add_argument("--run-name", required=True)
    cp.add_argument("--preset", choices=sorted(ENDPOINT_PRESETS.keys()), default=None)
    cp.add_argument("--task-description", default=None)
    cp.add_argument("--dataset-description", default="")
    cp.add_argument("--provider", choices=["claude_cli", "openai_compat"], default="claude_cli")
    cp.add_argument("--model", default="claude-opus-5-5")
    cp.add_argument("--base-url", default="https://api.openai.com/v1")
    cp.add_argument("--api-key-env", default="OPENAI_API_KEY")
    cp.add_argument("--passes", type=int, default=3)
    cp.add_argument("--workers", type=int, default=4)
    cp.set_defaults(func=_cmd_cache_llm)

    tp = sub.add_parser("train", help="Run paper-default D-MPNN sweep and multi-seed evaluation")
    tp.add_argument("--data", required=True)
    tp.add_argument("--out-dir", required=True)
    tp.add_argument("--branch", choices=["base", "descriptor", "contrastive", "random"], default="contrastive")
    tp.add_argument("--grid", choices=["base", "rules", "llm_softtau"], default="rules")
    tp.add_argument("--rule", choices=sorted(RULES), default=None)
    tp.add_argument("--direction", choices=["suppress", "amplify"], default="suppress")
    tp.add_argument("--tpsa-threshold", type=float, default=2.0)
    tp.add_argument("--descriptor", default=None)
    tp.add_argument("--plausibility-json", default=None)
    tp.add_argument("--all-entered-json", default=None)
    tp.add_argument("--lr", type=float, default=1e-4)
    tp.add_argument("--epochs", type=int, default=500)
    tp.add_argument("--batch-size", type=int, default=256)
    tp.add_argument("--patience", type=int, default=75)
    tp.add_argument("--warm-start", type=int, default=25)
    tp.add_argument("--max-frags", type=int, default=10)
    tp.add_argument("--projection-dim", type=int, default=512)
    tp.add_argument("--projection-layers", type=int, default=1)
    tp.add_argument("--sweep-reps", type=int, default=3)
    tp.add_argument("--seeds", type=int, default=20)
    tp.add_argument("--save-checkpoints", action="store_true")
    tp.set_defaults(func=_cmd_train)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
