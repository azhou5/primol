from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy import stats

from .models import ChempropDMPNNTripletModule, ChempropMolGraphCache, cuda_ready

MOTIF_PATTERNS: List[Tuple[str, str, str, Chem.Mol]] = [
    ("boronic_acid", "Boronic acid (-B(OH)2)", "polar_warhead", Chem.MolFromSmarts("[BX3]([OX2H1])[OX2H1]")),
    ("carboxylate", "Carboxylate / -COOH", "polar_warhead", Chem.MolFromSmarts("[CX3](=[OX1])[OX1H0-,OX2H1]")),
    ("sulfonate", "Sulfonate / -SO3H", "polar_warhead", Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[OX1H0-,OX2H1]")),
    ("sulfone_sulfonamide", "Sulfone / Sulfonamide", "polar_warhead", Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[#6,#7]")),
    ("primary_basic_amine", "Primary / Basic Amine", "polar_warhead", Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O);!$(NS=O);!$([n])]")),
    ("phenol_hydroxyl", "Phenol / Hydroxyl (-OH)", "polar_warhead", Chem.MolFromSmarts("[OX2H1]")),
    ("xanthate_thiocarbonyl", "Thiocarbonyl / Xanthate", "polar_warhead", Chem.MolFromSmarts("[#6](=[SX1])[#8,#16,#7]")),
    ("amide_carbonyl", "Amide / Carbonyl (C=O)", "polar_warhead", Chem.MolFromSmarts("[CX3](=[OX1])[#6,#7,#8]")),
    ("halogen_cf3", "Halogen / -CF3", "lipophilic", Chem.MolFromSmarts("[F,Cl,Br,I]")),
]


def classify_atoms(mol: Chem.Mol) -> Tuple[List[str], List[str], List[float], List[float]]:
    n = mol.GetNumAtoms()
    crippen = [float(c[0]) for c in rdMolDescriptors._CalcCrippenContribs(mol)]
    tpsa = [float(x) for x in rdMolDescriptors._CalcTPSAContribs(mol)]
    motifs = [""] * n
    classes = [""] * n

    for key, _, macro, pat in MOTIF_PATTERNS:
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            for idx in match:
                if not motifs[idx]:
                    motifs[idx] = key
                    classes[idx] = macro

    for i in range(n):
        if motifs[i]:
            continue
        atom = mol.GetAtomWithIdx(i)
        z = atom.GetAtomicNum()
        if z in (7, 8):
            motifs[i], classes[i] = "other_n_o", "polar_other"
        elif z == 6 and atom.GetIsAromatic():
            motifs[i], classes[i] = "nonpolar_aromatic_c", "lipophilic"
        elif z == 6:
            motifs[i], classes[i] = "aliphatic_hydrocarbon_c", "lipophilic"
        elif z in (16, 15):
            motifs[i] = "thioether_other_s_p"
            classes[i] = "lipophilic" if crippen[i] > 0 else "polar_other"
        else:
            motifs[i], classes[i] = "counterion_inorganic", "counterion"

    return motifs, classes, crippen, tpsa


def _readout_from_pooled(net, h_pooled: torch.Tensor) -> torch.Tensor:
    h = net.graph_bn(h_pooled) if net.graph_bn is not None else h_pooled
    return net.prediction_head.train_step(h).squeeze(-1)


def compute_layer_expected_gradients(
    model: ChempropDMPNNTripletModule,
    test_smiles: List[str],
    background_smiles: List[str],
    graph_cache: ChempropMolGraphCache,
    n_steps: int = 32,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Post-message-passing Layer Expected Gradients (Erion et al., Nat Mach Intell 2021).

    Returns (atom_attributions_per_mol, predicted_logits).
    """
    device = torch.device("cuda" if cuda_ready() else "cpu")
    model.eval()
    model.to(device)
    net = model.net

    graph_cache.prime(list(test_smiles) + list(background_smiles))

    with torch.no_grad():
        bg_bmg = graph_cache.batch_from_smiles(list(background_smiles))
        bg_bmg.to(device)
        bg_hv = net.message_passing(bg_bmg, None)
        bg_h = net.agg(bg_hv, bg_bmg.batch)  # (K, D)

    alphas = torch.linspace(0.5 / n_steps, 1.0 - 0.5 / n_steps, n_steps, device=device)
    K, D = bg_h.shape

    attributions: List[np.ndarray] = []
    logits_out: List[float] = []

    for smi in test_smiles:
        bmg = graph_cache.batch_from_smiles([smi])
        bmg.to(device)
        with torch.no_grad():
            hv = net.message_passing(bmg, None)  # (N_atoms, D)
            h_g = hv.mean(dim=0, keepdim=True)  # (1, D)
            logit = float(_readout_from_pooled(net, h_g).item())
            logits_out.append(logit)

        # Interpolate pooled embedding against all K real background molecules
        diff = h_g - bg_h  # (K, D)
        interp = bg_h.unsqueeze(1) + alphas.view(1, n_steps, 1) * diff.unsqueeze(1)
        flat_h = interp.reshape(K * n_steps, D).detach().requires_grad_(True)
        out = _readout_from_pooled(net, flat_h)
        grads = torch.autograd.grad(out.sum(), flat_h)[0].reshape(K, n_steps, D)
        mean_grad_per_bg = grads.mean(dim=1)  # (K, D)

        # EG(v) = (1/|V|) * E_{bg}[ (H_v - h_bg) . E_alpha[grad_h f] ]
        n_atoms = hv.shape[0]
        eg_v = (
            (hv @ mean_grad_per_bg.mean(dim=0))
            - (bg_h * mean_grad_per_bg).sum(dim=1).mean()
        ) / float(n_atoms)
        attributions.append(eg_v.detach().cpu().numpy())

    return attributions, np.array(logits_out, dtype=float)


def summarize_lipophilicity_alignment(
    smiles_list: List[str],
    atom_attributions: List[np.ndarray],
    logits: np.ndarray,
) -> Dict[str, float]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    clogps = []
    all_eg, all_crippen, all_tpsa = [], [], []
    polar_eg, lipo_eg = [], []

    for smi, eg in zip(smiles_list, atom_attributions):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(eg) != mol.GetNumAtoms():
            clogps.append(np.nan)
            continue
        clogps.append(float(Descriptors.MolLogP(mol)))
        _, classes, crippen, tpsa = classify_atoms(mol)
        for val, cls, cp, tp in zip(eg, classes, crippen, tpsa):
            if cls == "counterion":
                continue
            all_eg.append(float(val))
            all_crippen.append(cp)
            all_tpsa.append(tp)
            if cls == "polar_warhead":
                polar_eg.append(float(val))
            elif cls == "lipophilic":
                lipo_eg.append(float(val))

    clogp_arr = np.array(clogps, dtype=float)
    mask = ~np.isnan(clogp_arr)
    return {
        "mol_prob_spearman_clogp": float(stats.spearmanr(probs[mask], clogp_arr[mask]).statistic),
        "atom_spearman_crippen": float(stats.spearmanr(all_eg, all_crippen).statistic),
        "atom_spearman_tpsa": float(stats.spearmanr(all_eg, all_tpsa).statistic),
        "polar_minus_lipophilic_eg": float(np.mean(polar_eg) - np.mean(lipo_eg)),
    }
