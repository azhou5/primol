import numpy as np
import pandas as pd

from primol.attribution import compute_layer_expected_gradients, summarize_lipophilicity_alignment
from primol.models import ChempropMolGraphCache
from primol.rules import build_random_pool, build_rule_pool
from primol.train import TrainConfig, _standardize_descriptor, train_single_run


def _tiny_dataset():
    mols = [
        ("c1ccccc1O", 1),
        ("c1ccccc1OC", 1),
        ("CC(=O)Nc1ccc(O)cc1", 0),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 1),
        ("O=C(O)c1ccccc1OC(=O)C", 0),
        ("CCN(CC)CCOC(=O)c1ccc(N)cc1", 1),
        ("Cc1ccc(S(=O)(=O)N)cc1", 0),
        ("NCCc1ccc(O)c(O)c1", 0),
        ("CC(C)NCC(O)COc1cccc2ccccc12", 1),
        ("FC(F)(F)c1ccc(NC(=O)c2ccccc2)cc1", 1),
        ("O=C(Nc1ccccc1)c1cccs1", 0),
        ("CC(N)Cc1ccccc1", 1),
        ("O=[N+]([O-])c1ccc(Cl)cc1", 0),
        ("COc1ccc(CC(=O)O)cc1", 0),
        ("CN1CCN(c2ccccc2)CC1", 1),
        ("O=C(O)c1ccc(N)cc1", 0),
        ("CCc1ccc(OCC)cc1", 1),
        ("O=C(N)c1ccc(O)cc1", 0),
    ]
    rows = []
    for i, (smi, y) in enumerate(mols):
        origin = "train" if i < 10 else ("val" if i < 14 else "test")
        rows.append({"SMILES": smi, "Y": y, "origin": origin})
    return pd.DataFrame(rows)


def test_smoke_train_all_branches_and_expected_gradients():
    df = _tiny_dataset()
    tr = df[df["origin"] == "train"].reset_index(drop=True)
    va = df[df["origin"] == "val"].reset_index(drop=True)
    te = df[df["origin"] == "test"].reset_index(drop=True)

    paired, all_entered = build_rule_pool(tr, rule="tpsa_low", direction="amplify", two_sided=True)
    rand_pool = build_random_pool(all_entered, paired, seed=1)
    desc = _standardize_descriptor(df, "raw_molecule_tpsa")

    cache = ChempropMolGraphCache()
    hparams = {"hidden_dim": 64, "depth": 1, "use_batch_norm": True, "triplet_weight": 2.0, "temperature": 0.45}

    for branch, pool, ef in [
        ("base", None, None),
        ("descriptor", None, desc),
        ("contrastive", paired, None),
        ("random", rand_pool, None),
    ]:
        cfg = TrainConfig(
            branch=branch,
            max_epochs=2,
            patience=2,
            batch_size=8,
            chemprop_hidden_dim=64,
            chemprop_depth=2,
            projection_dim=64,
            descriptor_name="raw_molecule_tpsa" if branch == "descriptor" else None,
        )
        res = train_single_run(
            tr, va, te, cache, hparams, cfg, seed=1, plausibility_map=pool, extra_features=ef, return_model=(branch == "contrastive")
        )
        assert 0.0 <= res["val_auroc"] <= 1.0
        assert 0.0 <= res["test_auroc"] <= 1.0

        if branch == "contrastive":
            eg_attrs, logits = compute_layer_expected_gradients(
                res["model"],
                test_smiles=te["SMILES"].tolist(),
                background_smiles=tr["SMILES"].tolist()[:6],
                graph_cache=cache,
                n_steps=8,
            )
            assert len(eg_attrs) == len(te)
            assert len(logits) == len(te)
            for arr in eg_attrs:
                assert np.all(np.isfinite(arr))
            summary = summarize_lipophilicity_alignment(te["SMILES"].tolist(), eg_attrs, logits)
            assert "atom_spearman_crippen" in summary
