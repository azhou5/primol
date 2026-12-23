from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import pytorch as pl
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset

from .losses import InfoNCELoss, scheduled_alpha


def cuda_ready() -> bool:
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            return False
        _ = torch.cuda.current_device()
        return True
    except Exception:
        return False


def _load_chemprop() -> Dict[str, Any]:
    last_err: Optional[Exception] = None
    for pkg in ("chemprop", "chemprop_custom"):
        try:
            data_mod = __import__(f"{pkg}.data", fromlist=["BatchMolGraph"])
            nn_mod = __import__(
                f"{pkg}.nn",
                fromlist=["BondMessagePassing", "MeanAggregation", "BinaryClassificationFFN", "RegressionFFN"],
            )
            feat_mod = __import__(
                f"{pkg}.featurizers",
                fromlist=["MultiHotAtomFeaturizer", "SimpleMoleculeMolGraphFeaturizer"],
            )
            return {
                "backend": pkg,
                "BatchMolGraph": data_mod.BatchMolGraph,
                "BondMessagePassing": nn_mod.BondMessagePassing,
                "MeanAggregation": nn_mod.MeanAggregation,
                "BinaryClassificationFFN": nn_mod.BinaryClassificationFFN,
                "RegressionFFN": nn_mod.RegressionFFN,
                "MultiHotAtomFeaturizer": feat_mod.MultiHotAtomFeaturizer,
                "SimpleMoleculeMolGraphFeaturizer": feat_mod.SimpleMoleculeMolGraphFeaturizer,
            }
        except Exception as exc:
            last_err = exc
    raise ImportError(
        "Chemprop v2 is required for D-MPNN training (`pip install chemprop>=2.0`). "
        f"Original error: {last_err!r}"
    ) from last_err


def _safe_bn1d(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(layer, nn.BatchNorm1d) and layer.training and x.ndim >= 2 and x.shape[0] < 2:
        if layer.running_mean is None or layer.running_var is None:
            return x
        return F.batch_norm(
            x, layer.running_mean, layer.running_var, layer.weight, layer.bias,
            training=False, momentum=0.0, eps=layer.eps,
        )
    return layer(x)


def _forward_safe_bn(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if not isinstance(module, nn.Sequential):
        return _safe_bn1d(module, x)
    out = x
    for layer in module:
        out = _safe_bn1d(layer, out)
    return out


class ChempropMolGraphCache:
    """In-memory cache of Chemprop v2 MolGraphs keyed by SMILES."""

    def __init__(self):
        mods = _load_chemprop()
        self._batch_cls = mods["BatchMolGraph"]
        atom_f = mods["MultiHotAtomFeaturizer"]
        mol_f = mods["SimpleMoleculeMolGraphFeaturizer"]
        try:
            self.featurizer = mol_f(atom_featurizer=atom_f.v2())
        except Exception:
            self.featurizer = mol_f()
        self.cache: Dict[str, Any] = {}

    def get(self, smiles: str):
        key = str(smiles).strip()
        mg = self.cache.get(key)
        if mg is not None:
            return mg
        mol = Chem.MolFromSmiles(key)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {key}")
        mg = self.featurizer(mol)
        self.cache[key] = mg
        return mg

    def prime(self, smiles_iter: Iterable[str]) -> int:
        added = 0
        for s in smiles_iter:
            key = str(s).strip()
            if key and key not in self.cache:
                self.get(key)
                added += 1
        return added

    def batch_from_smiles(self, smiles_list: List[str]):
        if not smiles_list:
            return None
        return self._batch_cls([self.get(s) for s in smiles_list])


class PrimolDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        plausibility_map: Optional[Dict[str, Dict[str, List]]] = None,
        extra_features: Optional[Dict[str, List[float]]] = None,
    ):
        self.rows: List[Tuple[str, float, List[str], List[str], Optional[List[float]]]] = []
        pmap = plausibility_map or {}
        has_y = "Y" in df.columns

        for _, row in df.iterrows():
            smi = str(row["SMILES"]).strip()
            if not smi or smi.lower() in {"nan", "none", "null"}:
                continue
            y = float(row["Y"]) if has_y else float("nan")
            if has_y and np.isnan(y):
                continue

            pos_list, neg_list = [], []
            entry = pmap.get(smi)
            if entry and "Rationales" in entry and "plausibility" in entry:
                rats = entry["Rationales"]
                pl = entry["plausibility"]
                pos_list = [rats[i] for i, v in enumerate(pl) if v == 1]
                neg_list = [rats[i] for i, v in enumerate(pl) if v == -1]

            feat = extra_features.get(smi) if extra_features is not None else None
            self.rows.append((smi, y, pos_list, neg_list, feat))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        return self.rows[idx]


def make_chemprop_collate(graph_cache: ChempropMolGraphCache):
    def _collate(batch):
        anchors = [b[0] for b in batch]
        ys = [b[1] for b in batch]
        pos_lists = [b[2] for b in batch]
        neg_lists = [b[3] for b in batch]

        max_pos = max((len(p) for p in pos_lists), default=0)
        max_neg = max((len(n) for n in neg_lists), default=0)
        has_triplet = torch.tensor([bool(p and n) for p, n in zip(pos_lists, neg_lists)], dtype=torch.bool)

        flat_pos, pos_bi, pos_si = [], [], []
        flat_neg, neg_bi, neg_si = [], [], []
        pos_mask = torch.zeros((len(batch), max_pos), dtype=torch.bool)
        neg_mask = torch.zeros((len(batch), max_neg), dtype=torch.bool)

        for bi, plist in enumerate(pos_lists):
            for si, smi in enumerate(plist):
                flat_pos.append(smi)
                pos_bi.append(bi)
                pos_si.append(si)
                pos_mask[bi, si] = True
        for bi, nlist in enumerate(neg_lists):
            for si, smi in enumerate(nlist):
                flat_neg.append(smi)
                neg_bi.append(bi)
                neg_si.append(si)
                neg_mask[bi, si] = True

        out = {
            "anchor_bmg": graph_cache.batch_from_smiles(anchors),
            "y": torch.tensor(ys, dtype=torch.float32),
            "pos_bmg": graph_cache.batch_from_smiles(flat_pos),
            "neg_bmg": graph_cache.batch_from_smiles(flat_neg),
            "pos_batch_index": torch.tensor(pos_bi, dtype=torch.long),
            "pos_slot_index": torch.tensor(pos_si, dtype=torch.long),
            "neg_batch_index": torch.tensor(neg_bi, dtype=torch.long),
            "neg_slot_index": torch.tensor(neg_si, dtype=torch.long),
            "batch_size": len(batch),
            "max_pos": max_pos,
            "max_neg": max_neg,
            "pos_mask": pos_mask,
            "neg_mask": neg_mask,
            "has_triplet": has_triplet,
        }
        if batch and batch[0][4] is not None:
            out["extra_features"] = torch.tensor([b[4] for b in batch], dtype=torch.float32)
        return out

    return _collate


class ChempropDMPNNTripletNet(nn.Module):
    def __init__(
        self,
        is_regression: bool = False,
        hidden_dim: int = 300,
        depth: int = 2,
        use_batch_norm: bool = True,
        dropout: float = 0.0,
        use_projection_head: bool = True,
        projection_dim: int = 512,
        projection_layers: int = 1,
        chemprop_hidden_dim: int = 300,
        chemprop_message_passing_depth: int = 3,
        extra_features_dim: int = 0,
    ):
        super().__init__()
        mods = _load_chemprop()
        self.message_passing = mods["BondMessagePassing"](
            d_h=int(chemprop_hidden_dim),
            depth=int(chemprop_message_passing_depth),
            dropout=float(dropout),
        )
        self.agg = mods["MeanAggregation"]()
        self.graph_bn = nn.BatchNorm1d(int(self.message_passing.output_dim)) if use_batch_norm else nn.Identity()

        self.extra_features_dim = int(extra_features_dim)
        pred_in = int(self.message_passing.output_dim) + self.extra_features_dim
        ffn_cls = mods["RegressionFFN"] if is_regression else mods["BinaryClassificationFFN"]
        self.prediction_head = ffn_cls(
            input_dim=pred_in, n_tasks=1, hidden_dim=int(hidden_dim), n_layers=int(depth), dropout=float(dropout),
        )

        self.use_predictor_hidden = int(depth) > 1
        feat_dim = int(hidden_dim) if self.use_predictor_hidden else int(self.message_passing.output_dim)
        self.use_projection_head = bool(use_projection_head)

        if self.use_projection_head:
            if projection_layers == 0:
                self.projector = nn.Identity()
            elif projection_layers == 1:
                layers: List[nn.Module] = [nn.Linear(feat_dim, int(projection_dim))]
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(int(projection_dim)))
                self.projector = nn.Sequential(*layers)
            elif projection_layers == 2:
                mid = max(feat_dim, int(projection_dim))
                layers = [nn.Linear(feat_dim, mid)]
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(mid))
                layers.extend([nn.ReLU(), nn.Linear(mid, int(projection_dim))])
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(int(projection_dim)))
                self.projector = nn.Sequential(*layers)
            else:
                raise ValueError("projection_layers must be 0, 1, or 2")

    def fingerprints(self, bmg, extra_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        h_v = self.message_passing(bmg, None)
        h = _safe_bn1d(self.graph_bn, self.agg(h_v, bmg.batch))
        if self.extra_features_dim > 0 and extra_features is not None:
            if extra_features.dim() == 1:
                extra_features = extra_features.unsqueeze(-1)
            h = torch.cat([h, extra_features], dim=-1)
        return h

    def forward(self, bmg, extra_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.prediction_head.train_step(self.fingerprints(bmg, extra_features)).squeeze(-1)

    def contrastive_embeddings(self, bmg) -> torch.Tensor:
        h = self.fingerprints(bmg)
        feat = self.prediction_head.encode(h, -1) if self.use_predictor_hidden else h
        if self.use_projection_head:
            feat = _forward_safe_bn(self.projector, feat)
        return feat


class ChempropDMPNNTripletModule(pl.LightningModule):
    def __init__(
        self,
        is_regression: bool = False,
        triplet_weight: float = 2.0,
        temperature: float = 0.3,
        init_lr: float = 1e-4,
        hidden_dim: int = 300,
        depth: int = 2,
        use_batch_norm: bool = True,
        dropout: float = 0.0,
        use_projection_head: bool = True,
        projection_dim: int = 512,
        projection_layers: int = 1,
        alpha_schedule: str = "constant",
        triplet_warm_start_epochs: int = 25,
        triplet_ramp_epochs: int = 25,
        chemprop_hidden_dim: int = 300,
        chemprop_message_passing_depth: int = 3,
        extra_features_dim: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.net = ChempropDMPNNTripletNet(
            is_regression=is_regression,
            hidden_dim=hidden_dim,
            depth=depth,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
            use_projection_head=use_projection_head,
            projection_dim=projection_dim,
            projection_layers=projection_layers,
            chemprop_hidden_dim=chemprop_hidden_dim,
            chemprop_message_passing_depth=chemprop_message_passing_depth,
            extra_features_dim=extra_features_dim,
        )
        self.is_regression = bool(is_regression)
        self.triplet_weight = float(triplet_weight)
        self.init_lr = float(init_lr)
        self.alpha_schedule = alpha_schedule
        self.warm_start = max(0, int(triplet_warm_start_epochs))
        self.ramp_epochs = max(0, int(triplet_ramp_epochs))
        self.current_alpha = float(triplet_weight)
        self.contrastive_loss = InfoNCELoss(temperature=temperature)

    def _to_dev(self, bmg):
        if bmg is not None:
            bmg.to(self.device)
        return bmg

    def forward(self, bmg, extra_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        ef = extra_features.to(self.device) if extra_features is not None else None
        return self.net(self._to_dev(bmg), extra_features=ef)

    def on_train_epoch_start(self):
        self.current_alpha = scheduled_alpha(
            epoch=self.current_epoch,
            max_epochs=int(self.trainer.max_epochs or 1),
            alpha=self.triplet_weight,
            schedule=self.alpha_schedule,
            warm_start_epochs=self.warm_start,
            ramp_epochs=self.ramp_epochs,
        )
        self.log("alpha", self.current_alpha, on_epoch=True, prog_bar=False)

    def _task_loss(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.is_regression:
            return F.mse_loss(pred, y.float())
        return F.binary_cross_entropy_with_logits(pred, y.float())

    def _pack(self, flat: torch.Tensor, bi: torch.Tensor, si: torch.Tensor, bsz: int, m: int) -> torch.Tensor:
        out = flat.new_zeros((bsz, m, flat.shape[-1]))
        if m > 0 and flat.numel() > 0:
            out[bi, si] = flat
        return out

    def _contrastive(self, batch: Dict[str, Any]) -> torch.Tensor:
        if self.current_alpha == 0.0 or batch["has_triplet"].sum().item() == 0:
            return torch.tensor(0.0, device=self.device)
        anchor = self.net.contrastive_embeddings(self._to_dev(batch["anchor_bmg"]))
        pos_bmg = self._to_dev(batch["pos_bmg"])
        neg_bmg = self._to_dev(batch["neg_bmg"])
        pos_flat = self.net.contrastive_embeddings(pos_bmg) if pos_bmg is not None else anchor.new_zeros((0, anchor.shape[-1]))
        neg_flat = self.net.contrastive_embeddings(neg_bmg) if neg_bmg is not None else anchor.new_zeros((0, anchor.shape[-1]))
        pos = self._pack(pos_flat, batch["pos_batch_index"].to(self.device), batch["pos_slot_index"].to(self.device), batch["batch_size"], batch["max_pos"])
        neg = self._pack(neg_flat, batch["neg_batch_index"].to(self.device), batch["neg_slot_index"].to(self.device), batch["batch_size"], batch["max_neg"])
        return self.contrastive_loss(anchor, pos, neg, batch["pos_mask"].to(self.device), batch["neg_mask"].to(self.device))

    def training_step(self, batch, batch_idx):
        y = batch["y"].to(self.device)
        pred = self(batch["anchor_bmg"], extra_features=batch.get("extra_features"))
        main = self._task_loss(pred.reshape(-1), y)
        rep = self._contrastive(batch)
        loss = main + self.current_alpha * rep
        self.log("train_loss", loss, on_epoch=True, prog_bar=False, batch_size=int(batch["batch_size"]))
        return loss

    def validation_step(self, batch, batch_idx):
        y = batch["y"].to(self.device)
        pred = self(batch["anchor_bmg"], extra_features=batch.get("extra_features"))
        loss = self._task_loss(pred.reshape(-1), y)
        self.log("val_loss", loss, on_epoch=True, prog_bar=False, batch_size=int(batch["batch_size"]))
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.init_lr)


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    graph_cache: ChempropMolGraphCache,
    plausibility_map: Optional[Dict[str, Dict[str, List]]] = None,
    extra_features: Optional[Dict[str, List[float]]] = None,
    batch_size: int = 256,
    is_regression: bool = False,
    weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = PrimolDataset(train_df, plausibility_map=plausibility_map, extra_features=extra_features)
    val_ds = PrimolDataset(val_df, plausibility_map=None, extra_features=extra_features)
    collate = make_chemprop_collate(graph_cache)

    sampler = None
    if weighted_sampler and not is_regression and len(train_ds) > 0:
        ys = [r[1] for r in train_ds.rows]
        n_pos = sum(1 for y in ys if y == 1.0)
        n_neg = len(ys) - n_pos
        if n_pos > 0 and n_neg > 0:
            w = torch.tensor([0.5 / n_pos if y == 1.0 else 0.5 / n_neg for y in ys], dtype=torch.double)
            sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(w), replacement=True)

    pin = cuda_ready()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate,
        num_workers=0,
        pin_memory=pin,
        drop_last=(len(train_ds) >= batch_size),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=pin,
    )
    return train_loader, val_loader
