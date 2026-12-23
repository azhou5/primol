import pandas as pd

from primol.splits import (
    compute_mmts,
    matched_stratified_random_split,
    morgan_fps,
    single_linkage_ood_split,
    taylor_butina_ood_split,
)

SMILES_POOL = [
    "c1ccccc1O",
    "c1ccccc1OC",
    "c1ccccc1OCC",
    "c1ccncc1C(=O)N",
    "c1ccncc1C(=O)NC",
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "O=C(O)c1ccccc1OC(=O)C",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1",
    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1",
    "FC(F)(F)c1ccc(NC(=O)c2ccccc2)cc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "O=C1NC(=O)C(c2ccccc2)(CC)C(=O)N1",
    "Cc1ccc(S(=O)(=O)N)cc1",
    "NCCc1ccc(O)c(O)c1",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "C1CCNCC1",
    "C1COCCN1",
    "C1CNCCN1",
    "CCCCCCCC(=O)O",
    "CCCCCCCCC(=O)OC",
    "c1ccc2c(c1)ccc3ccccc23",
    "c1ccc2[nH]ccc2c1",
    "O=[N+]([O-])c1ccc(Cl)cc1",
    "Brc1ccc(F)cc1",
    "CC(N)Cc1ccccc1",
    "O=C(Nc1ccccc1)c1cccs1",
]


def _sample_df():
    return pd.DataFrame({
        "SMILES": SMILES_POOL,
        "Y": [i % 2 for i in range(len(SMILES_POOL))],
    })


def test_single_linkage_ood_enforces_threshold():
    df = _sample_df()
    split_df, stats = single_linkage_ood_split(df, sim_thresh=0.40, test_cap_frac=0.30, seed=2026)
    assert set(split_df["origin"]) == {"train", "val", "test"}
    assert stats["max_sim_test_to_train"] <= 0.40 + 1e-6
    assert stats["frac_le_thresh_train"] == 1.0
    assert stats["frac_le_thresh_tv"] == 1.0


def test_single_linkage_ood_is_deterministic():
    df = _sample_df()
    s1, _ = single_linkage_ood_split(df, sim_thresh=0.40, seed=2026)
    s2, _ = single_linkage_ood_split(df, sim_thresh=0.40, seed=2026)
    assert list(s1["SMILES"]) == list(s2["SMILES"])
    assert list(s1["origin"]) == list(s2["origin"])


def test_taylor_butina_ood_enforces_threshold():
    df = _sample_df()
    split_df, stats = taylor_butina_ood_split(df, sim_thresh=0.40, seed=42)
    assert set(split_df["origin"]) == {"train", "val", "test"}
    assert stats["max_sim_test_to_train"] <= 0.40 + 1e-6


def test_matched_stratified_random_preserves_counts():
    df = _sample_df()
    ref, _ = single_linkage_ood_split(df, sim_thresh=0.40, seed=2026)
    n_tr = int((ref["origin"] == "train").sum())
    n_va = int((ref["origin"] == "val").sum())
    n_te = int((ref["origin"] == "test").sum())
    rand_df = matched_stratified_random_split(df, n_train=n_tr, n_val=n_va, n_test=n_te, seed=42)
    assert (rand_df["origin"] == "train").sum() == n_tr
    assert (rand_df["origin"] == "val").sum() == n_va
    assert (rand_df["origin"] == "test").sum() == n_te


def test_compute_mmts_self_similarity():
    fps = morgan_fps(SMILES_POOL[:6])
    stats = compute_mmts(fps, [0, 1], [2, 3], [0, 1], sim_thresh=0.40)
    assert stats["max_sim_test_to_train"] == 1.0
