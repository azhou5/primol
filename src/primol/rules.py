from __future__ import annotations

import random
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import FilterCatalog, rdMolDescriptors

from .fragmentation import canonical_smiles, fragment_molecule

_SMARTS = {
    "carbonyl": [Chem.MolFromSmarts("[CX3]=[OX1]")],
    "peg": [Chem.MolFromSmarts("[OX2][CH2][CH2][OX2][CH2][CH2][OX2]")],
    "primary_amine": [Chem.MolFromSmarts("[$([NX3;H2;!$(NC=O)]),$([NX4+;H3;$([N+]-[#6])])]")] ,
    "ionizable_amine": [
        Chem.MolFromSmarts(
            "[$([NX3;H2,H1,H0;!$([n]);!$(N[a]);!$(N[#7]);!$(N[CX3]=[OX1,SX1,NX2]);"
            "!$(N[SX4](=O)=O);!$(N[NX3+](=O)[O-]);!$(N=*);!$(N#*)]),"
            "$([NX4+;H3,H2,H1;!$([n+]);!$([N+][a]);!$([N+][#7])]),"
            "$([NX3,NX2;+0,+1;$(N=C(N)N),$(NC(=N)N)])]"
        )
    ],
    "basic_aliphatic_heterocycle": [
        Chem.MolFromSmarts("[NX3;R;H1;!$(NC=O);!$([nX3])]"),
        Chem.MolFromSmarts("[NX3;R;H0;!$(NC=O);!$([nX3])]"),
        Chem.MolFromSmarts("[NX3;R;H2;!$(NC=O);!$([nX3])]"),
    ],
}


@lru_cache(maxsize=1)
def _nuisance_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    cats = FilterCatalog.FilterCatalogParams.FilterCatalogs
    for name in ("PAINS", "PAINS_A", "PAINS_B", "PAINS_C", "BRENK", "NIH", "ZINC"):
        cat = getattr(cats, name, None)
        if cat is not None:
            try:
                params.AddCatalog(cat)
            except Exception:
                pass
    return FilterCatalog.FilterCatalog(params)


def _matches_any(mol: Chem.Mol, patterns: List[Chem.Mol]) -> bool:
    return any(p is not None and mol.HasSubstructMatch(p) for p in patterns)


def _match_rule(mol: Chem.Mol, rule: str, tpsa_threshold: float = 2.0) -> bool:
    if rule in _SMARTS:
        return _matches_any(mol, _SMARTS[rule])
    if rule == "fluorinated":
        return any(a.GetAtomicNum() in (9, 17) for a in mol.GetAtoms())
    if rule == "fluorine_only":
        return any(a.GetAtomicNum() == 9 for a in mol.GetAtoms())
    if rule == "aromatic":
        return any(a.GetIsAromatic() for a in mol.GetAtoms())
    if rule == "tpsa_low":
        ha = mol.GetNumHeavyAtoms()
        tpsa_per_ha = (float(rdMolDescriptors.CalcTPSA(mol)) / ha) if ha > 0 else 0.0
        return tpsa_per_ha <= float(tpsa_threshold)
    if rule == "nuisance_substructure":
        return bool(_nuisance_catalog().HasMatch(mol))
    if rule == "hbd_frag2":
        return int(rdMolDescriptors.CalcNumHBD(mol)) >= 2
    raise ValueError(f"Unknown rule '{rule}'. Choose from: {sorted(RULES)}")


RULES = {
    "basic_aliphatic_heterocycle",
    "carbonyl",
    "fluorinated",
    "fluorine_only",
    "tpsa_low",
    "nuisance_substructure",
    "ionizable_amine",
    "primary_amine",
    "peg",
    "aromatic",
    "hbd_frag2",
}


def classify_fragments(
    fragments: Iterable[str],
    rule: str,
    direction: str = "suppress",
    tpsa_threshold: float = 2.0,
) -> List[int]:
    """Return +1 (plausible) or -1 (implausible) per fragment for a Y=1 anchor."""
    if direction not in {"suppress", "amplify"}:
        raise ValueError("direction must be 'suppress' or 'amplify'")
    pos_if_match = direction == "amplify"
    labels: List[int] = []
    for smi in fragments:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid fragment SMILES: {smi}")
        hit = _match_rule(mol, rule, tpsa_threshold=tpsa_threshold)
        labels.append((1 if hit else -1) if pos_if_match else (-1 if hit else 1))
    return labels


def compute_whole_molecule_descriptor(smiles: str, name: str) -> float:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return 0.0
    if name == "raw_molecule_tpsa":
        return float(rdMolDescriptors.CalcTPSA(mol))
    if name == "raw_num_aromatic_rings":
        return float(rdMolDescriptors.CalcNumAromaticRings(mol))
    if name == "raw_hbd_count":
        return float(rdMolDescriptors.CalcNumHBD(mol))
    if name == "raw_ionizable_amine_count":
        return float(len(mol.GetSubstructMatches(_SMARTS["ionizable_amine"][0])))
    if name == "raw_primary_amine_count":
        return float(len(mol.GetSubstructMatches(_SMARTS["primary_amine"][0])))
    raise ValueError(f"Unknown descriptor '{name}'")


def build_rule_pool(
    train_df: pd.DataFrame,
    rule: str,
    direction: str = "suppress",
    two_sided: bool = True,
    max_frags: int = 10,
    tpsa_threshold: float = 2.0,
    prefragmented: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, Dict[str, List]], Dict[str, Dict[str, List]]]:
    """Build (paired_pool, all_entered_pool) for training molecules.

    For Y=0 anchors when `two_sided=True`, fragment polarity is inverted so
    inactive anchors pull toward opposite substructures.
    """
    paired: Dict[str, Dict[str, List]] = {}
    all_entered: Dict[str, Dict[str, List]] = {}

    for _, row in train_df.iterrows():
        raw_smi = str(row["SMILES"]).strip()
        csmi = canonical_smiles(raw_smi) or raw_smi
        y = int(round(float(row["Y"])))

        if prefragmented is not None:
            frags = list(prefragmented.get(raw_smi) or prefragmented.get(csmi) or [])[:max_frags]
        else:
            frags = fragment_molecule(csmi, max_frags=max_frags)
        if len(frags) < 2:
            continue

        if y == 1:
            pl = classify_fragments(frags, rule, direction=direction, tpsa_threshold=tpsa_threshold)
        elif two_sided:
            opp = "amplify" if direction == "suppress" else "suppress"
            pl = classify_fragments(frags, rule, direction=opp, tpsa_threshold=tpsa_threshold)
        else:
            continue

        entry = {"Rationales": frags, "plausibility": pl}
        all_entered[raw_smi] = entry
        if 1 in pl and -1 in pl:
            paired[raw_smi] = entry

    return paired, all_entered


def build_random_pool(
    all_entered: Dict[str, Dict[str, List]],
    paired: Optional[Dict[str, Dict[str, List]]] = None,
    seed: int = 42,
) -> Dict[str, Dict[str, List]]:
    """Dataset-wide marginal-matched random control (PRIMOL-Random).

    Pools post-inversion candidate substructure labels ``{+1, -1, 0}`` across all
    fragmented training molecules (``>= 2`` substructures) in ``all_entered``,
    randomly permutes them dataset-wide, slices them back according to each
    molecule's fragment count, and retains molecules containing at least one
    ``+1`` and one ``-1`` substructure. Preserves exact dataset-wide marginal
    ``(+1, -1, 0)`` label frequencies while breaking both anchor-selection
    leakage and within-molecule rationale alignment.
    """
    source = all_entered if all_entered else (paired or {})
    if not source:
        return {}

    mol_rats: List[Tuple[str, List[str]]] = []
    pooled: List[int] = []
    for smi, entry in source.items():
        rats = list(entry.get("Rationales", []))
        labs = [int(v) for v in entry.get("plausibility", [])]
        m = min(len(rats), len(labs))
        if m < 2:
            continue
        mol_rats.append((smi, rats[:m]))
        pooled.extend(labs[:m])

    if not pooled:
        return {}

    rng = random.Random(int(seed))
    has_both = (1 in pooled) and (-1 in pooled)
    out: Dict[str, Dict[str, List]] = {}
    for _ in range(10):
        shuf_pool = list(pooled)
        rng.shuffle(shuf_pool)
        out = {}
        offset = 0
        for smi, rats in mol_rats:
            m = len(rats)
            sl = shuf_pool[offset : offset + m]
            offset += m
            if (1 in sl) and (-1 in sl):
                out[smi] = {"Rationales": rats, "plausibility": sl}
        if out or (not has_both):
            break
    return out
