import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from primol.attribution import MOTIF_PATTERNS, classify_atoms
from primol.audit import UNSEEN_BASIC_HETEROCYCLES
from primol.fragmentation import canonical_smiles, fragment_molecule
from primol.rules import (
    build_random_pool,
    build_rule_pool,
    classify_fragments,
    compute_whole_molecule_descriptor,
)


def test_fragmentation_returns_valid_unique_fragments():
    smi = "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1"
    frags = fragment_molecule(smi, max_frags=10)
    assert 2 <= len(frags) <= 10
    assert len(frags) == len(set(frags))
    for f in frags:
        assert "*" not in f
        assert canonical_smiles(f) is not None


def test_basic_aliphatic_heterocycle_specificity():
    expected_formulas = {
        "1,3-diazepane": ("C5H12N2", [7]),
        "2-oxa-6-azaspiro[3.3]heptane": ("C5H9NO", [4, 4]),
        "2,6-diazaspiro[3.3]heptane": ("C5H10N2", [4, 4]),
        "2-thia-6-azaspiro[3.3]heptane": ("C5H9NS", [4, 4]),
        "6-azaspiro[2.5]octane": ("C7H13N", [3, 6]),
        "2,5-diazabicyclo[2.2.1]heptane": ("C5H10N2", [5, 5]),
        "2-oxa-5-azabicyclo[2.2.1]heptane": ("C5H9NO", [5, 5]),
        "3,8-diazabicyclo[3.2.1]octane": ("C6H12N2", [5, 6]),
        "8-oxa-3-azabicyclo[3.2.1]octane": ("C6H11NO", [5, 6]),
        "octahydropyrrolo[3,4-c]pyrrole": ("C6H12N2", [5, 5]),
    }
    assert set(UNSEEN_BASIC_HETEROCYCLES.keys()) == set(expected_formulas.keys())
    for name, smi in UNSEEN_BASIC_HETEROCYCLES.items():
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES for {name}: {smi}"
        exp_formula, exp_rings = expected_formulas[name]
        assert rdMolDescriptors.CalcMolFormula(mol) == exp_formula
        assert sorted(len(r) for r in mol.GetRingInfo().AtomRings()) == exp_rings

    pos = classify_fragments(UNSEEN_BASIC_HETEROCYCLES.values(), "basic_aliphatic_heterocycle", direction="amplify")
    assert all(v == 1 for v in pos)

    neg = classify_fragments(["c1ccncc1", "c1cncnc1", "O=C1CCCN1"], "basic_aliphatic_heterocycle", direction="amplify")
    assert all(v == -1 for v in neg)


def test_bidirectional_rule_and_two_sided_flip():
    frags = ["c1ccccc1", "CC(=O)C"]
    assert classify_fragments(frags, "carbonyl", direction="amplify") == [-1, 1]
    assert classify_fragments(frags, "carbonyl", direction="suppress") == [1, -1]

    df = pd.DataFrame({
        "SMILES": ["CC(=O)Nc1ccccc1", "CC(=O)Cc1ccccc1"],
        "Y": [1, 0],
    })
    pre = {
        "CC(=O)Nc1ccccc1": ["c1ccccc1", "CC(=O)N"],
        "CC(=O)Cc1ccccc1": ["c1ccccc1", "CC(=O)C"],
    }
    paired, all_entered = build_rule_pool(df, rule="carbonyl", direction="amplify", two_sided=True, prefragmented=pre)
    assert len(all_entered) == 2
    assert len(paired) == 2
    assert paired["CC(=O)Nc1ccccc1"]["plausibility"] == [-1, 1]
    assert paired["CC(=O)Cc1ccccc1"]["plausibility"] == [1, -1]


def test_random_control_dataset_wide_marginal_shuffling():
    all_entered = {
        "m1": {"Rationales": ["C", "CC", "CCC", "CCCC"], "plausibility": [1, 1, -1, -1]},
        "m2": {"Rationales": ["c1ccccc1", "CCO", "CCN"], "plausibility": [1, -1, 0]},
        "m3": {"Rationales": ["c1ccncc1", "CC(=O)C", "CCOC"], "plausibility": [0, 0, 0]},
    }
    paired = {k: v for k, v in all_entered.items() if 1 in v["plausibility"] and -1 in v["plausibility"]}
    rand = build_random_pool(all_entered, paired, seed=7)
    assert len(rand) >= 1
    assert set(rand.keys()).issubset(set(all_entered.keys()))
    for smi, entry in rand.items():
        assert entry["Rationales"] == all_entered[smi]["Rationales"]
        assert len(entry["plausibility"]) == len(entry["Rationales"])
        assert 1 in entry["plausibility"] and -1 in entry["plausibility"]
        assert set(entry["plausibility"]).issubset({-1, 0, 1})
    # Reproducible for same seed
    assert rand == build_random_pool(all_entered, paired, seed=7)


def test_fluorine_only_excludes_chlorine():
    frags = ["Fc1ccccc1", "Clc1ccccc1", "c1ccccc1"]
    assert classify_fragments(frags, "fluorine_only", direction="amplify") == [1, -1, -1]
    assert classify_fragments(frags, "fluorine_only", direction="suppress") == [-1, 1, 1]


def test_whole_molecule_descriptors():
    assert compute_whole_molecule_descriptor("c1ccccc1", "raw_num_aromatic_rings") == 1.0
    assert compute_whole_molecule_descriptor("CCO", "raw_hbd_count") == 1.0
    assert compute_whole_molecule_descriptor("CCO", "raw_molecule_tpsa") > 15.0
    assert compute_whole_molecule_descriptor("CCN", "raw_ionizable_amine_count") == 1.0
    assert compute_whole_molecule_descriptor("c1ccncc1", "raw_ionizable_amine_count") == 0.0


def test_classify_atoms_recognizes_boronic_acid():
    for key, _, _, pat in MOTIF_PATTERNS:
        assert pat is not None, f"Invalid SMARTS in MOTIF_PATTERNS for {key}"

    mol = Chem.MolFromSmiles("OB(O)c1ccccc1")
    motifs, classes, _, _ = classify_atoms(mol)
    boronic_idxs = [i for i, m in enumerate(motifs) if m == "boronic_acid"]
    assert len(boronic_idxs) == 3
    assert all(classes[i] == "polar_warhead" for i in boronic_idxs)
