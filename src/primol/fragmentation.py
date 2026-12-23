from __future__ import annotations

import math
import os
import re
import unicodedata
from typing import Iterable, List, Optional, Set, Tuple

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, Crippen, Recap, rdMMPA, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

MAX_HEAVY_ATOMS = int(os.environ.get("PRIMOL_MAX_HEAVY_ATOMS", "70"))

_STAR_CHARS = r"\*\u2217\u22C6\u2731\u204E\uFE61\uFF0A\u2605\u2606"
_BRACKETED_DUMMY = [
    r"\[\d+[" + _STAR_CHARS + r"]\]",
    r"\[\*:\d+\]",
    r"\[\d+\]",
    r"\[\*\]",
    r"\(\s*[" + _STAR_CHARS + r"]\s*\)",
    r"\(\)",
]


def canonical_smiles(smiles: object) -> Optional[str]:
    if smiles is None:
        return None
    text = str(smiles).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _strip_dummies(smiles: str) -> str:
    s = unicodedata.normalize("NFKC", smiles)
    s = s.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    for pat in _BRACKETED_DUMMY:
        s = re.sub(pat, "", s)
    s = re.sub("[" + _STAR_CHARS + "]", "", s)

    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return s
    try:
        rw = Chem.RWMol(mol)
        dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        for idx in sorted(dummies, reverse=True):
            rw.RemoveAtom(idx)
        cleaned = rw.GetMol()
        # Removing dummy atoms can leave stale ring/aromatic flags; re-sanitize before canonicalizing.
        Chem.SanitizeMol(cleaned)
        return Chem.MolToSmiles(cleaned, canonical=True)
    except Exception:
        return s


def _dedupe(items: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _components(mol: Chem.Mol) -> List[str]:
    out = []
    for frag in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True):
        if frag.GetNumAtoms() > 0:
            out.append(Chem.MolToSmiles(frag, canonical=True))
    return out


def _clean_fragment(smi: str) -> List[str]:
    try:
        mol = Chem.MolFromSmiles(_strip_dummies(smi))
        return _components(mol) if mol is not None else []
    except Exception:
        return []


def _ring_fragments(mol: Chem.Mol) -> List[str]:
    frags: List[str] = []
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    for r in rings:
        frags.append(Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(r), canonical=True))
        expanded = set(r)
        for idx in r:
            for nbr in mol.GetAtomWithIdx(idx).GetNeighbors():
                expanded.add(nbr.GetIdx())
        frags.append(Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(expanded), canonical=True))

    # Fused / bridged ring systems
    merged: List[Set[int]] = []
    for r in rings:
        hits = [i for i, existing in enumerate(merged) if existing & r]
        if not hits:
            merged.append(set(r))
            continue
        union = set(r)
        for i in reversed(hits):
            union.update(merged.pop(i))
        merged.append(union)
    for atoms in merged:
        frags.append(Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), canonical=True))
    return frags


def _scaffold_fragments(mol: Chem.Mol) -> List[str]:
    out: List[str] = []
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and scaf.GetNumAtoms() > 0:
            out.append(Chem.MolToSmiles(scaf, canonical=True))
            gen = MurckoScaffold.MakeScaffoldGeneric(scaf)
            if gen is not None and gen.GetNumAtoms() > 0:
                out.append(Chem.MolToSmiles(gen, canonical=True))
    except Exception:
        pass
    return out


def _mmpa_fragments(mol: Chem.Mol) -> List[str]:
    out: List[str] = []
    try:
        cuts = rdMMPA.FragmentMol(mol, minCuts=1, maxCuts=2, maxCutBonds=40, resultsAsMols=True)
    except Exception:
        return out
    for core, chains in cuts:
        for part in (core, chains):
            if part is not None:
                out.extend(_components(part))
    return out


def _priority_key(smi: str) -> Tuple[float, ...]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return (-1.0, -1.0, -1.0, -1.0, -1.0)
    ha = mol.GetNumHeavyAtoms()
    n_rings = rdMolDescriptors.CalcNumRings(mol)
    n_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    n_het = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
    return (float(n_rings > 0), float(n_arom), float(ha), float(n_het), float(Crippen.MolLogP(mol)))


def _near_duplicate(a: str, b: str, max_ha_diff: int = 1, sim_thresh: float = 0.95) -> bool:
    if a == b:
        return True
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return False
    if abs(ma.GetNumHeavyAtoms() - mb.GetNumHeavyAtoms()) <= max_ha_diff:
        if ma.HasSubstructMatch(mb) or mb.HasSubstructMatch(ma):
            return True
    fpa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, nBits=2048)
    fpb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, nBits=2048)
    return DataStructs.TanimotoSimilarity(fpa, fpb) >= sim_thresh


def _filter_by_size(
    parent: Chem.Mol,
    candidates: Iterable[str],
    min_heavy_atoms: int = 5,
    max_heavy_atoms: int = 18,
    max_parent_frac: float = 0.75,
) -> List[str]:
    parent_ha = parent.GetNumHeavyAtoms()
    hi = max_heavy_atoms
    if parent_ha > 0:
        hi = min(max_heavy_atoms, max(min_heavy_atoms, int(math.floor(parent_ha * max_parent_frac))))
    kept = []
    for smi in candidates:
        m = Chem.MolFromSmiles(smi)
        if m is not None and min_heavy_atoms <= m.GetNumHeavyAtoms() <= hi:
            kept.append(Chem.MolToSmiles(m, canonical=True))
    return _dedupe(kept)


def _best_match_atoms(parent: Chem.Mol, frag_smi: str, uncovered: Set[int]) -> Set[int]:
    frag = Chem.MolFromSmiles(frag_smi)
    if frag is None:
        return set()
    matches = parent.GetSubstructMatches(frag, uniquify=True)
    if not matches:
        return set()
    best_set: Optional[Set[int]] = None
    best_score: Optional[Tuple[int, float, int]] = None
    for m in matches:
        s = set(m)
        cov = len(s & uncovered)
        score = (cov, cov / max(1, len(s)), len(s))
        if best_score is None or score > best_score:
            best_score = score
            best_set = s
    return best_set or set(matches[0])


def _select_diverse_cover(
    parent: Chem.Mol,
    candidates: List[str],
    max_frags: int = 10,
    sim_thresh: float = 0.95,
    max_ha_diff: int = 1,
) -> List[str]:
    uncovered = {a.GetIdx() for a in parent.GetAtoms() if a.GetAtomicNum() > 1}
    fps = {}
    for smi in candidates:
        m = Chem.MolFromSmiles(smi)
        fps[smi] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m else None

    selected: List[str] = []
    remaining = list(candidates)
    limit = len(candidates) if max_frags <= 0 else int(max_frags)

    while remaining and len(selected) < limit:
        best_smi = None
        best_score = None
        for smi in remaining:
            if any(_near_duplicate(smi, s, max_ha_diff, sim_thresh) for s in selected):
                continue
            atoms = _best_match_atoms(parent, smi, uncovered)
            new_cov = len(atoms & uncovered)
            ratio = new_cov / max(1, len(atoms))
            max_sim = 0.0
            mean_sim = 0.0
            fp = fps.get(smi)
            if fp is not None and selected:
                sims = [
                    float(DataStructs.TanimotoSimilarity(fp, fps[s]))
                    for s in selected
                    if fps.get(s) is not None
                ]
                if sims:
                    max_sim = max(sims)
                    mean_sim = sum(sims) / len(sims)
            score = (
                1 if new_cov > 0 else 0,
                new_cov,
                ratio,
                -max_sim,
                -mean_sim,
                _priority_key(smi),
                smi,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_smi = smi

        if best_smi is None:
            break
        selected.append(best_smi)
        uncovered -= _best_match_atoms(parent, best_smi, uncovered)
        remaining.remove(best_smi)

    return selected


def fragment_molecule(
    smiles: str,
    max_frags: int = 10,
    min_heavy_atoms: int = 5,
    max_heavy_atoms: int = 18,
    max_parent_frac: float = 0.75,
    sim_thresh: float = 0.95,
) -> List[str]:
    """Generate up to `max_frags` diverse substructures covering `smiles`."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        return []

    raw: List[str] = []
    try:
        raw.extend(BRICS.BRICSDecompose(mol, keepNonLeafNodes=True, minFragmentSize=min_heavy_atoms))
        raw.extend(BRICS.BRICSDecompose(mol, keepNonLeafNodes=False, minFragmentSize=min_heavy_atoms))
    except Exception:
        pass
    raw.extend(_scaffold_fragments(mol))
    raw.extend(_ring_fragments(mol))
    raw.extend(_mmpa_fragments(mol))
    try:
        tree = Recap.RecapDecompose(mol)
        if tree:
            raw.extend(tree.GetAllChildren().keys())
            raw.extend(tree.GetLeaves().keys())
    except Exception:
        pass

    cleaned = [c for frag in _dedupe(raw) for c in _clean_fragment(frag)]
    valid = _filter_by_size(
        mol,
        cleaned,
        min_heavy_atoms=min_heavy_atoms,
        max_heavy_atoms=max_heavy_atoms,
        max_parent_frac=max_parent_frac,
    )
    ranked = sorted(valid, key=_priority_key, reverse=True)
    return _select_diverse_cover(mol, ranked, max_frags=max_frags, sim_thresh=sim_thresh)
