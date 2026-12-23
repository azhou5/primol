import numpy as np
import matplotlib.pyplot as plt

from style import COLORS, RESULTS_DIR, apply_style, save_figure


def _draw_roc_panel(ax, npz, prefix: str, specs: list[tuple[str, str, str, str]], title: str):
    ax.plot([0, 1], [0, 1], color="#cbd5e1", lw=0.8, ls="--")
    for key, label, color, ls in specs:
        grid = npz[f"{prefix}_{key}__grid"]
        tprs = npz[f"{prefix}_{key}__tprs"]
        aucs = npz[f"{prefix}_{key}__aucs"]
        mean_tpr = tprs.mean(axis=0)
        sd_tpr = tprs.std(axis=0, ddof=1)
        ax.plot(grid, mean_tpr, color=color, lw=1.6, ls=ls, label=f"{label} ({aucs.mean():.3f} +/- {aucs.std(ddof=1):.3f})")
        ax.fill_between(grid, np.clip(mean_tpr - sd_tpr, 0, 1), np.clip(mean_tpr + sd_tpr, 0, 1), color=color, alpha=0.12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)


def plot_cross_assay_transfer():
    npz = np.load(RESULTS_DIR / "cross_assay/cross_assay_roc_curves.npz")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))

    egfr_rules = [
        ("rules_primol", "PRIMOL-Rules (-HBD)", COLORS["primol"], "-"),
        ("base", "Base D-MPNN", COLORS["base"], "-"),
        ("desc", "D-MPNN + Raw HBD", COLORS["descriptor"], "--"),
        ("rules_random", "PRIMOL-Random", COLORS["random"], ":"),
    ]
    egfr_llm = [
        ("llm_primol", "PRIMOL-LLM (Opus)", COLORS["primol_llm"], "-"),
        ("base", "Base D-MPNN", COLORS["base"], "-"),
        ("llm_random", "PRIMOL-Random", COLORS["random"], ":"),
    ]
    reframe_rules = [
        ("rules_primol", "PRIMOL-Rules (-Aromatic)", COLORS["primol"], "-"),
        ("base", "Base D-MPNN", COLORS["base"], "-"),
        ("desc", "D-MPNN + Raw Arom.", COLORS["descriptor"], "--"),
        ("rules_random", "PRIMOL-Random", COLORS["random"], ":"),
    ]
    reframe_llm = [
        ("llm_primol", "PRIMOL-LLM (Opus)", COLORS["primol_llm"], "-"),
        ("base", "Base D-MPNN", COLORS["base"], "-"),
        ("llm_random", "PRIMOL-Random", COLORS["random"], ":"),
    ]

    _draw_roc_panel(axes[0, 0], npz, "egfr", egfr_rules, "A. EGFR -> A-431 cellular OOD (PRIMOL-Rules)")
    _draw_roc_panel(axes[0, 1], npz, "egfr", egfr_llm, "B. EGFR -> A-431 cellular OOD (PRIMOL-LLM)")
    _draw_roc_panel(axes[1, 0], npz, "reframe", reframe_rules, "C. ReFRAME A00095 -> A00191 OOD (PRIMOL-Rules)")
    _draw_roc_panel(axes[1, 1], npz, "reframe", reframe_llm, "D. ReFRAME A00095 -> A00191 OOD (PRIMOL-LLM)")

    fig.tight_layout()
    return save_figure(fig, "cross_assay_transfer")


def main():
    apply_style()
    print(plot_cross_assay_transfer())


if __name__ == "__main__":
    main()
