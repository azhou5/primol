import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLORS, RESULTS_DIR, apply_style, save_figure


def plot_ampc_eg():
    roc_npz = np.load(RESULTS_DIR / "ampc/ampc485_balanced_ood_roc_curves.npz")
    align = pd.read_csv(RESULTS_DIR / "ampc/ampc485_balanced_ood_lipophilicity_alignment_20reps.csv")
    motif = pd.read_csv(RESULTS_DIR / "ampc/ampc485_balanced_ood_motif_attribution_20reps.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.5), gridspec_kw={"width_ratios": [1.0, 0.95, 1.45]})

    # Panel A: 20-seed confirmatory OOD ROC curves (AID 485341 -> AID 485294, n = 4,961 test, 21 dual-actives)
    ax1.plot([0, 1], [0, 1], color="#cbd5e1", lw=0.8, ls="--")
    roc_specs = [
        ("descriptor", "D-MPNN + TPSA", COLORS["descriptor"], "--"),
        ("random", "PRIMOL-Random", COLORS["random"], ":"),
        ("base", "Base D-MPNN", COLORS["base"], "-"),
        ("primol", "PRIMOL (-Low TPSA)", COLORS["primol"], "-"),
    ]
    for key, label, color, ls in roc_specs:
        grid = roc_npz[f"{key}__grid"]
        tprs = roc_npz[f"{key}__tprs"]
        aucs = roc_npz[f"{key}__aucs"]
        mean_tpr = tprs.mean(axis=0)
        sd_tpr = tprs.std(axis=0, ddof=1)
        ax1.plot(
            grid,
            mean_tpr,
            color=color,
            lw=1.6,
            ls=ls,
            label=f"{label} ({aucs.mean():.3f} +/- {aucs.std(ddof=1):.3f})",
        )
        ax1.fill_between(
            grid,
            np.clip(mean_tpr - sd_tpr, 0, 1),
            np.clip(mean_tpr + sd_tpr, 0, 1),
            color=color,
            alpha=0.13,
        )
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title("A. AmpC MLSMR OOD (AID 485341 -> 485294)")
    ax1.legend(frameon=False, loc="lower right", fontsize=6.8)

    # Panel B: Global lipophilicity vs. polarity coupling across 4,961 test molecules (20 seeds)
    metrics = [
        ("mol_prob_spearman_clogp", "Whole-mol\np vs. cLogP"),
        ("atom_spearman_tpsa_all", "All-atom EG\nvs. atom TPSA"),
    ]
    branches = [
        ("no_triplet", "Base D-MPNN", COLORS["base"], -0.25),
        ("random", "PRIMOL-Random", COLORS["random"], 0.0),
        ("contrastive", "PRIMOL", COLORS["primol"], 0.25),
    ]
    x2 = np.arange(len(metrics))
    w = 0.24
    ax2.axhline(0.0, color="#334155", lw=0.8)
    for bkey, label, color, offset in branches:
        sub = align[align["branch"] == bkey]
        means = [sub[col].mean() for col, _ in metrics]
        sds = [sub[col].std(ddof=1) for col, _ in metrics]
        ax2.bar(x2 + offset, means, width=w * 0.92, yerr=sds, capsize=2.2, color=color, label=label, error_kw={"lw": 0.8})
        for j, (col, _) in enumerate(metrics):
            vals = sub[col].values
            jitter = np.linspace(-0.05, 0.05, len(vals))
            ax2.scatter(np.full(len(vals), x2[j] + offset) + jitter, vals, s=8, color="#1e293b", alpha=0.5, zorder=4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in metrics], fontsize=7.8)
    ax2.set_ylim(-0.48, 0.70)
    ax2.set_ylabel("Spearman rank correlation (rho)")
    ax2.set_title("B. Lipophilicity vs. polarity coupling")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Panel C: 11-motif Layer Expected Gradients attribution shift (including boronic acids)
    motif_sorted = motif.sort_values("delta_primol_vs_base", ascending=True).reset_index(drop=True)
    y = np.arange(len(motif_sorted))
    h = 0.36
    ax3.axvline(0.0, color="#334155", lw=0.8)
    ax3.barh(y - h / 2, motif_sorted["base_mean"], height=h, xerr=motif_sorted["base_sd"], color=COLORS["base"], label="Base D-MPNN", error_kw={"lw": 0.6})
    ax3.barh(y + h / 2, motif_sorted["primol_mean"], height=h, xerr=motif_sorted["primol_sd"], color=COLORS["primol"], label="PRIMOL", error_kw={"lw": 0.6})
    ax3.set_yticks(y)
    ax3.set_yticklabels(motif_sorted["motif_label"], fontsize=7.3)
    ax3.set_xlabel("Mean atom Layer Expected Gradients attribution (logit)")
    ax3.set_title("C. 11-motif attribution shift (4,961 mols, 20 seeds)")
    ax3.legend(frameon=False, loc="lower right", fontsize=7.5)

    fig.tight_layout()
    return save_figure(fig, "ampc_expected_gradients")


def main():
    apply_style()
    print(plot_ampc_eg())


if __name__ == "__main__":
    main()
