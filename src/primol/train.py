from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from sklearn.metrics import roc_auc_score

from .models import (
    ChempropDMPNNTripletModule,
    ChempropMolGraphCache,
    build_dataloaders,
    cuda_ready,
)
from .rules import build_random_pool, build_rule_pool, compute_whole_molecule_descriptor

# Default paper D-MPNN sweep grids
BASE_GRID = [
    {"hidden_dim": h, "depth": d, "use_batch_norm": bn, "triplet_weight": 0.0, "temperature": 0.6}
    for h in (300, 500)
    for d in (1, 2)
    for bn in (False, True)
]
RULES_GRID = [
    {"hidden_dim": 300, "depth": 2, "use_batch_norm": True, "triplet_weight": a, "temperature": t}
    for a in (2.0, 20.0)
    for t in (0.05, 0.2, 0.45, 0.75)
]
LLM_SOFTTAU_GRID = [
    {"hidden_dim": 300, "depth": 2, "use_batch_norm": True, "triplet_weight": a, "temperature": t}
    for a in (2.0, 20.0)
    for t in (0.3, 0.6, 0.9, 0.95)
]


@dataclass
class TrainConfig:
    branch: str = "contrastive"  # base | descriptor | contrastive | random
    lr: float = 1e-4
    max_epochs: int = 500
    batch_size: int = 256
    patience: int = 75
    dropout: float = 0.0
    projection_dim: int = 512
    projection_layers: int = 1
    alpha_schedule: str = "constant"
    warm_start_epochs: int = 25
    ramp_epochs: int = 25
    chemprop_hidden_dim: int = 300
    chemprop_depth: int = 3
    max_frags: int = 10
    sweep_replicates: int = 3
    eval_seeds: int = 20
    save_checkpoints: bool = False
    grid_preset: str = "rules"  # base | rules | llm_softtau
    descriptor_name: Optional[str] = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=False)


def _scrub_api_keys() -> None:
    for key in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        os.environ.pop(key, None)


def build_descriptor_features(
    df: pd.DataFrame, descriptor_name: str
) -> Dict[str, List[float]]:
    """Compute scalar whole-molecule RDKit descriptor features for D-MPNN + Descriptor.

    Names prefixed with ``raw_`` (used by all manuscript descriptor baselines:
    ``raw_molecule_tpsa``, ``raw_ionizable_amine_count``, ``raw_hbd_count``,
    ``raw_num_aromatic_rings``, ``raw_primary_amine_count``) are passed as raw
    unnormalized scalars matching the experimental runner; non-``raw_`` names
    are z-score standardized using the training split mean and std.
    """
    raw = {str(s).strip(): compute_whole_molecule_descriptor(str(s), descriptor_name) for s in df["SMILES"].unique()}
    if descriptor_name.startswith("raw_"):
        return {s: [float(v)] for s, v in raw.items()}
    train_vals = np.array([raw[str(s).strip()] for s in df.loc[df["origin"] == "train", "SMILES"]], dtype=float)
    mu = float(train_vals.mean())
    sd = float(train_vals.std()) or 1.0
    return {s: [(v - mu) / sd] for s, v in raw.items()}


_standardize_descriptor = build_descriptor_features


@torch.no_grad()
def predict_logits(
    model: ChempropDMPNNTripletModule,
    smiles: List[str],
    graph_cache: ChempropMolGraphCache,
    extra_features: Optional[Dict[str, List[float]]] = None,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    device = torch.device("cuda" if cuda_ready() else "cpu")
    model.to(device)
    preds = []
    for i in range(0, len(smiles), batch_size):
        chunk = smiles[i : i + batch_size]
        bmg = graph_cache.batch_from_smiles(chunk)
        ef = None
        if extra_features is not None:
            ef = torch.tensor([extra_features[s] for s in chunk], dtype=torch.float32, device=device)
        out = model(bmg, extra_features=ef)
        preds.append(out.detach().cpu().numpy().reshape(-1))
    return np.concatenate(preds, axis=0) if preds else np.array([], dtype=float)


def predict_proba(
    model: ChempropDMPNNTripletModule,
    smiles: List[str],
    graph_cache: ChempropMolGraphCache,
    extra_features: Optional[Dict[str, List[float]]] = None,
    batch_size: int = 256,
) -> np.ndarray:
    logits = predict_logits(model, smiles, graph_cache, extra_features=extra_features, batch_size=batch_size)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def train_single_run(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    graph_cache: ChempropMolGraphCache,
    hparams: Dict[str, Any],
    cfg: TrainConfig,
    seed: int,
    plausibility_map: Optional[Dict[str, Dict[str, List]]] = None,
    extra_features: Optional[Dict[str, List[float]]] = None,
    checkpoint_path: Optional[Path] = None,
    return_model: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    use_proj = cfg.branch in {"contrastive", "random"}
    extra_dim = 1 if (cfg.branch == "descriptor" and extra_features is not None) else 0

    model = ChempropDMPNNTripletModule(
        is_regression=False,
        triplet_weight=float(hparams["triplet_weight"]) if use_proj else 0.0,
        temperature=float(hparams["temperature"]),
        init_lr=cfg.lr,
        hidden_dim=int(hparams["hidden_dim"]),
        depth=int(hparams["depth"]),
        use_batch_norm=bool(hparams["use_batch_norm"]),
        dropout=cfg.dropout,
        use_projection_head=use_proj,
        projection_dim=cfg.projection_dim,
        projection_layers=cfg.projection_layers,
        alpha_schedule=cfg.alpha_schedule,
        triplet_warm_start_epochs=cfg.warm_start_epochs,
        triplet_ramp_epochs=cfg.ramp_epochs,
        chemprop_hidden_dim=cfg.chemprop_hidden_dim,
        chemprop_message_passing_depth=cfg.chemprop_depth,
        extra_features_dim=extra_dim,
    )

    train_loader, val_loader = build_dataloaders(
        train_df,
        val_df,
        graph_cache,
        plausibility_map=plausibility_map if use_proj else None,
        extra_features=extra_features if extra_dim > 0 else None,
        batch_size=cfg.batch_size,
        is_regression=False,
        weighted_sampler=True,
    )

    callbacks = [EarlyStopping(monitor="val_loss", patience=cfg.patience, mode="min")] if cfg.patience > 0 else []
    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        accelerator="gpu" if cuda_ready() else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=callbacks,
    )
    trainer.fit(model, train_loader, val_loader)

    val_smiles = [str(s).strip() for s in val_df["SMILES"]]
    test_smiles = [str(s).strip() for s in test_df["SMILES"]]
    ef = extra_features if extra_dim > 0 else None
    val_prob = predict_proba(model, val_smiles, graph_cache, extra_features=ef, batch_size=cfg.batch_size)
    test_prob = predict_proba(model, test_smiles, graph_cache, extra_features=ef, batch_size=cfg.batch_size)

    val_auc = float(roc_auc_score(val_df["Y"].astype(int), val_prob))
    test_auc = float(roc_auc_score(test_df["Y"].astype(int), test_prob))

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hparams": dict(model.hparams),
                "seed": seed,
                "val_auroc": val_auc,
                "test_auroc": test_auc,
            },
            checkpoint_path,
        )

    out = {
        "seed": seed,
        "hidden_dim": int(hparams["hidden_dim"]),
        "depth": int(hparams["depth"]),
        "use_batch_norm": bool(hparams["use_batch_norm"]),
        "triplet_weight": float(hparams["triplet_weight"]) if use_proj else 0.0,
        "temperature": float(hparams["temperature"]),
        "projection_dim": cfg.projection_dim,
        "projection_layers": cfg.projection_layers,
        "epochs_trained": trainer.current_epoch + 1,
        "val_auroc": val_auc,
        "test_auroc": test_auc,
    }
    if return_model:
        out["model"] = model
    return out


def _select_grid(cfg: TrainConfig, custom_grid: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if custom_grid is not None:
        return custom_grid
    if cfg.branch in {"base", "descriptor"} or cfg.grid_preset == "base":
        return BASE_GRID
    if cfg.grid_preset == "llm_softtau":
        return LLM_SOFTTAU_GRID
    return RULES_GRID


def run_benchmark(
    data_csv: Path,
    out_dir: Path,
    cfg: TrainConfig,
    plausibility_json: Optional[Path] = None,
    all_entered_json: Optional[Path] = None,
    rule: Optional[str] = None,
    direction: str = "suppress",
    tpsa_threshold: float = 2.0,
    custom_grid: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run paper-default 8-config sweep (3 reps) followed by 20-seed evaluation."""
    _scrub_api_keys()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_csv)
    df["SMILES"] = df["SMILES"].astype(str).str.strip()
    train_df = df[df["origin"] == "train"].reset_index(drop=True)
    val_df = df[df["origin"] == "val"].reset_index(drop=True)
    test_df = df[df["origin"] == "test"].reset_index(drop=True)

    extra_features = None
    if cfg.branch == "descriptor":
        if not cfg.descriptor_name:
            raise ValueError("descriptor branch requires cfg.descriptor_name")
        extra_features = build_descriptor_features(df, cfg.descriptor_name)

    paired_pool: Optional[Dict[str, Dict[str, List]]] = None
    entered_pool: Optional[Dict[str, Dict[str, List]]] = None
    if cfg.branch in {"contrastive", "random"}:
        if plausibility_json is not None:
            paired_pool = json.loads(Path(plausibility_json).read_text(encoding="utf-8"))
            entered_pool = (
                json.loads(Path(all_entered_json).read_text(encoding="utf-8"))
                if all_entered_json is not None
                else paired_pool
            )
        elif rule is not None:
            paired_pool, entered_pool = build_rule_pool(
                train_df,
                rule=rule,
                direction=direction,
                two_sided=True,
                max_frags=cfg.max_frags,
                tpsa_threshold=tpsa_threshold,
            )
        else:
            raise ValueError("Specify either plausibility_json or rule for contrastive/random branches")

    graph_cache = ChempropMolGraphCache()
    all_smiles = list(df["SMILES"].unique())
    if entered_pool:
        for entry in entered_pool.values():
            all_smiles.extend(entry.get("Rationales", []))
    graph_cache.prime(all_smiles)

    grid = _select_grid(cfg, custom_grid)
    sweep_rows = []
    for hp in grid:
        for rep in range(1, cfg.sweep_replicates + 1):
            pmap = paired_pool
            if cfg.branch == "random":
                pmap = build_random_pool(entered_pool, paired_pool, seed=1000 + rep)
            row = train_single_run(
                train_df, val_df, test_df, graph_cache, hp, cfg, seed=rep,
                plausibility_map=pmap, extra_features=extra_features,
            )
            sweep_rows.append(row)

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "sweep_results.csv", index=False)

    gcols = ["hidden_dim", "depth", "use_batch_norm", "triplet_weight", "temperature"]
    grouped = sweep_df.groupby(gcols, as_index=False)["val_auroc"].mean().sort_values("val_auroc", ascending=False)
    best = grouped.iloc[0].to_dict()
    (out_dir / "best_hparams.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")

    seed_rows = []
    ckpt_dir = out_dir / "checkpoints"
    for seed in range(1, cfg.eval_seeds + 1):
        pmap = paired_pool
        if cfg.branch == "random":
            pmap = build_random_pool(entered_pool, paired_pool, seed=seed)
        ckpt_path = (ckpt_dir / f"seed_{seed:02d}.pt") if cfg.save_checkpoints else None
        row = train_single_run(
            train_df, val_df, test_df, graph_cache, best, cfg, seed=seed,
            plausibility_map=pmap, extra_features=extra_features, checkpoint_path=ckpt_path,
        )
        seed_rows.append(row)

    seeds_df = pd.DataFrame(seed_rows)
    seeds_df.to_csv(out_dir / "seed_results.csv", index=False)
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    return seeds_df, best
