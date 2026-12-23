from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem

from .models import ChempropDMPNNTripletModule, ChempropMolGraphCache
from .train import predict_proba

# Ten medicinal-chemistry basic aliphatic heterocycles with zero occurrences
# in the ADMET training/validation sets (used for chemical specificity audits).
UNSEEN_BASIC_HETEROCYCLES: Dict[str, str] = {
    "1,3-diazepane": "C1CCNCNC1",
    "2-oxa-6-azaspiro[3.3]heptane": "C1NCC12COC2",
    "2,6-diazaspiro[3.3]heptane": "C1NCC12CNC2",
    "2-thia-6-azaspiro[3.3]heptane": "C1NCC12CSC2",
    "6-azaspiro[2.5]octane": "C1CC12CCNCC2",
    "2,5-diazabicyclo[2.2.1]heptane": "C1NC2CNC1C2",
    "2-oxa-5-azabicyclo[2.2.1]heptane": "C1OC2CNC1C2",
    "3,8-diazabicyclo[3.2.1]octane": "C1CC2CNCC1N2",
    "8-oxa-3-azabicyclo[3.2.1]octane": "C1CC2CNCC1O2",
    "octahydropyrrolo[3,4-c]pyrrole": "C1NCC2CNCC12",
}

AROMATIC_N_CONTROLS: Dict[str, str] = {
    "pyridine": "c1ccncc1",
    "pyrimidine": "c1cncnc1",
}

DEFAULT_GRAFT_GROUPS: Dict[str, str] = {
    "fluoro": "F",
    "methyl": "C",
    "acetyl": "C(=O)C",
    "dimethylamine": "N(C)C",
    "piperidine": "N1CCCCC1",
    "hydroxyl": "O",
    "carboxyl": "C(=O)O",
}


def graft_group(parent_smiles: str, group_smiles: str, max_sites: int = 3) -> List[str]:
    """Attach `group_smiles` onto up to `max_sites` unsubstituted C-H atoms."""
    parent = Chem.MolFromSmiles(parent_smiles)
    group = Chem.MolFromSmiles(group_smiles)
    if parent is None or group is None:
        return []

    attach_sites = [
        a.GetIdx()
        for a in parent.GetAtoms()
        if a.GetAtomicNum() == 6 and a.GetTotalNumHs() > 0
    ]
    if not attach_sites:
        return []

    grp_attach = next(
        (a.GetIdx() for a in group.GetAtoms() if a.GetTotalNumHs() > 0),
        0,
    )
    edited: List[str] = []
    seen = set()
    for site in attach_sites[:max_sites]:
        combo = Chem.CombineMols(parent, group)
        rw = Chem.RWMol(combo)
        offset = parent.GetNumAtoms()
        rw.AddBond(site, offset + grp_attach, Chem.BondType.SINGLE)
        try:
            mol = rw.GetMol()
            Chem.SanitizeMol(mol)
            smi = Chem.MolToSmiles(mol, canonical=True)
            if smi not in seen:
                seen.add(smi)
                edited.append(smi)
        except Exception:
            continue
    return edited


def evaluate_grafting_adherence(
    model: ChempropDMPNNTripletModule,
    base_smiles: List[str],
    group_smiles: str,
    direction: str = "amplify",
    graph_cache: Optional[ChempropMolGraphCache] = None,
    max_sites: int = 1,
) -> Dict[str, float]:
    """Compute fraction of grafted edits moving predicted probability in `direction`."""
    if direction not in {"amplify", "suppress"}:
        raise ValueError("direction must be 'amplify' or 'suppress'")
    cache = graph_cache or ChempropMolGraphCache()

    pairs: List[Tuple[str, str]] = []
    for smi in base_smiles:
        edits = graft_group(smi, group_smiles, max_sites=max_sites)
        for ed in edits:
            pairs.append((smi, ed))
    if not pairs:
        return {"n_pairs": 0, "adherence": float("nan"), "mean_delta_p": float("nan")}

    unique_smis = list(dict.fromkeys([p[0] for p in pairs] + [p[1] for p in pairs]))
    cache.prime(unique_smis)
    probs = predict_proba(model, unique_smis, cache)
    p_map = dict(zip(unique_smis, probs))

    deltas = np.array([p_map[ed] - p_map[orig] for orig, ed in pairs], dtype=float)
    adherence = float((deltas > 0).mean()) if direction == "amplify" else float((deltas < 0).mean())
    return {
        "n_pairs": len(pairs),
        "adherence": adherence,
        "mean_delta_p": float(deltas.mean()),
    }


def unanimous_consensus_rate(seed_mean_deltas: np.ndarray) -> float:
    """Fraction of functional groups whose sign agrees across all seeds.

    `seed_mean_deltas`: shape (n_seeds, n_groups).
    """
    arr = np.asarray(seed_mean_deltas, dtype=float)
    all_pos = np.all(arr > 0, axis=0)
    all_neg = np.all(arr < 0, axis=0)
    return float(np.mean(all_pos | all_neg))
