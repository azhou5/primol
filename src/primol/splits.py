from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def morgan_fps(smiles_list: List[str], radius: int = 2, n_bits: int = 2048) -> list:
    return [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(str(s)), radius, nBits=n_bits)
        for s in smiles_list
    ]


def butina_clusters(fps: list, sim_thresh: float = 0.40) -> List[Tuple[int, ...]]:
    n = len(fps)
    nbrs: List[List[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]), dtype=np.float32)
        for j in np.flatnonzero(sims >= sim_thresh).tolist():
            nbrs[i].append(j)
            nbrs[j].append(i)
    order = sorted(range(n), key=lambda idx: len(nbrs[idx]), reverse=True)
    seen = [False] * n
    clusters: List[Tuple[int, ...]] = []
    for c in order:
        if seen[c]:
            continue
        mem = [c]
        seen[c] = True
        for nb in nbrs[c]:
            if not seen[nb]:
                seen[nb] = True
                mem.append(nb)
        clusters.append(tuple(mem))
    return clusters


def _connected_components(fps: list, sim_thresh: float = 0.40) -> List[List[int]]:
    n = len(fps)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(1, n):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]), dtype=np.float32)
        for j in np.flatnonzero(sims > sim_thresh).tolist():
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def _pick_clusters_to_size(
    clusters: List[Tuple[int, ...]],
    target_train: int,
    target_val: int,
    seed: int = 42,
    max_cluster_size: int = 80,
    tol: int = 3,
) -> Tuple[List[int], List[int]]:
    eligible = [c for c in clusters if len(c) <= max_cluster_size]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(eligible)).tolist()
    tr_idx: List[int] = []
    va_idx: List[int] = []
    unused: List[Tuple[int, ...]] = []
    for k in order:
        cl = eligible[k]
        if len(tr_idx) < target_train and (
            len(tr_idx) + len(cl) <= target_train + tol
            or (
                len(tr_idx) + len(cl) - target_train < target_train - len(tr_idx)
                and len(tr_idx) + len(cl) <= target_train + 5
            )
        ):
            tr_idx.extend(cl)
        else:
            unused.append(cl)
    for cl in unused:
        if len(va_idx) < target_val and (
            len(va_idx) + len(cl) <= target_val + tol
            or (
                len(va_idx) + len(cl) - target_val < target_val - len(va_idx)
                and len(va_idx) + len(cl) <= target_val + 5
            )
        ):
            va_idx.extend(cl)
    return tr_idx, va_idx


def single_linkage_ood_split(
    df: pd.DataFrame,
    sim_thresh: float = 0.40,
    test_cap_frac: float = 0.30,
    large_component_thresh: int = 80,
    seed: int = 2026,
    target_train: Optional[int] = None,
    target_val: Optional[int] = None,
    cluster_sample_seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Label-blind single-linkage T > sim_thresh connected-component OOD split."""
    work = df.reset_index(drop=True).copy()
    fps = morgan_fps(work["SMILES"].tolist())
    n = len(work)
    comps = _connected_components(fps, sim_thresh=sim_thresh)

    small_med = [c for c in comps if len(c) <= large_component_thresh]
    large = [c for c in comps if len(c) > large_component_thresh]
    rng = random.Random(seed)
    rng.shuffle(small_med)

    te_idx: List[int] = []
    tv_pool: List[int] = []
    for c in large:
        tv_pool.extend(c)
    for c in small_med:
        if len(te_idx) < int(test_cap_frac * n):
            te_idx.extend(c)
        else:
            tv_pool.extend(c)

    tv_fps = [fps[i] for i in tv_pool]
    tv_clusters_local = butina_clusters(tv_fps, sim_thresh=sim_thresh)
    tv_clusters = [tuple(tv_pool[k] for k in cl) for cl in tv_clusters_local]

    if target_train is not None and target_val is not None:
        tr_idx, va_idx = _pick_clusters_to_size(
            tv_clusters, target_train=target_train, target_val=target_val, seed=cluster_sample_seed
        )
    else:
        tr_idx, va_idx = [], []
        for idx_c, cl in enumerate(tv_clusters):
            if idx_c % 10 < 7:
                tr_idx.extend(cl)
            else:
                va_idx.extend(cl)

    parts = []
    for orig, idxs in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        sub = work.iloc[idxs].copy()
        sub["origin"] = orig
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    stats = compute_mmts(fps, tr_idx, va_idx, te_idx, sim_thresh=sim_thresh)
    return out, stats


def taylor_butina_ood_split(
    df: pd.DataFrame,
    sim_thresh: float = 0.40,
    target_test_frac: float = 0.40,
    max_test_cluster_size: int = 30,
    target_train: Optional[int] = None,
    target_val: Optional[int] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Non-chaining Taylor-Butina low-similarity cluster holdout with max T <= sim_thresh."""
    work = df.reset_index(drop=True).copy()
    fps = morgan_fps(work["SMILES"].tolist())
    n = len(work)
    clusters = butina_clusters(fps, sim_thresh=sim_thresh)
    n_c = len(clusters)

    mol_to_cid = np.empty(n, dtype=np.int32)
    for cid, cl in enumerate(clusters):
        for i in cl:
            mol_to_cid[i] = cid

    c_max_sim = np.zeros((n_c, n_c), dtype=np.float32)
    for i in range(1, n):
        ci = mol_to_cid[i]
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]), dtype=np.float32)
        np.maximum.at(c_max_sim[ci], mol_to_cid[:i], sims)
    c_max_sim = np.maximum(c_max_sim, c_max_sim.T)
    np.fill_diagonal(c_max_sim, 0.0)

    rem_mask = np.ones(n_c, dtype=bool)
    test_ids: List[int] = []
    target_test = int(round(target_test_frac * n))
    cur_test = 0
    while cur_test < target_test:
        best_cid = None
        best_score = 999.0
        for cid in np.flatnonzero(rem_mask):
            clen = len(clusters[cid])
            if clen > max_test_cluster_size:
                continue
            if cur_test + clen > target_test + max(6, max_test_cluster_size // 2):
                continue
            rem_mask[cid] = False
            max_s = float(c_max_sim[cid, rem_mask].max()) if rem_mask.any() else 0.0
            rem_mask[cid] = True
            if max_s <= sim_thresh and max_s < best_score:
                best_score = max_s
                best_cid = int(cid)
        if best_cid is None:
            break
        rem_mask[best_cid] = False
        test_ids.append(best_cid)
        cur_test += len(clusters[best_cid])

    te_idx = [i for cid in test_ids for i in clusters[cid]]
    core_clusters = [clusters[cid] for cid in np.flatnonzero(rem_mask)]

    if target_train is not None and target_val is not None:
        tr_idx, va_idx = _pick_clusters_to_size(
            core_clusters, target_train=target_train, target_val=target_val, seed=seed
        )
    else:
        tr_idx, va_idx = [], []
        for idx_c, cl in enumerate(core_clusters):
            if idx_c % 10 < 7:
                tr_idx.extend(cl)
            else:
                va_idx.extend(cl)

    parts = []
    for orig, idxs in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        sub = work.iloc[idxs].copy()
        sub["origin"] = orig
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    stats = compute_mmts(fps, tr_idx, va_idx, te_idx, sim_thresh=sim_thresh)
    return out, stats


def matched_stratified_random_split(
    df: pd.DataFrame,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int = 42,
) -> pd.DataFrame:
    work = df.reset_index(drop=True).copy()
    rng = np.random.default_rng(seed)
    pos = np.where(work["Y"].values == 1)[0]
    neg = np.where(work["Y"].values == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    p = len(pos) / len(work)
    pos_tr = int(round(n_train * p))
    pos_va = int(round(n_val * p))
    pos_te = (len(pos) - pos_tr - pos_va) if (n_train + n_val + n_test == len(work)) else int(round(n_test * p))
    neg_tr = n_train - pos_tr
    neg_va = n_val - pos_va
    neg_te = n_test - pos_te

    tr = np.concatenate([pos[:pos_tr], neg[:neg_tr]]).tolist()
    va = np.concatenate([pos[pos_tr : pos_tr + pos_va], neg[neg_tr : neg_tr + neg_va]]).tolist()
    te = np.concatenate(
        [pos[pos_tr + pos_va : pos_tr + pos_va + pos_te], neg[neg_tr + neg_va : neg_tr + neg_va + neg_te]]
    ).tolist()
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)

    parts = []
    for orig, idxs in (("train", tr), ("val", va), ("test", te)):
        sub = work.iloc[idxs].copy()
        sub["origin"] = orig
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def compute_mmts(
    fps: list,
    train_idx: List[int],
    val_idx: List[int],
    test_idx: List[int],
    sim_thresh: float = 0.40,
) -> Dict[str, float]:
    tr_fps = [fps[i] for i in train_idx]
    tv_fps = [fps[i] for i in train_idx + val_idx]
    s_tr = np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], tr_fps)) for i in test_idx], dtype=float)
    s_tv = np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], tv_fps)) for i in test_idx], dtype=float)
    return {
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "mmts_test_to_train": float(s_tr.mean()),
        "max_sim_test_to_train": float(s_tr.max()),
        "frac_le_thresh_train": float((s_tr <= sim_thresh).mean()),
        "mmts_test_to_tv": float(s_tv.mean()),
        "max_sim_test_to_tv": float(s_tv.max()),
        "frac_le_thresh_tv": float((s_tv <= sim_thresh).mean()),
    }
