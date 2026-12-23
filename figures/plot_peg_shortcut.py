import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLORS, RESULTS_DIR, apply_style, save_figure


def plot_peg_shortcut():
    auroc = pd.read_csv(RESULTS_DIR / "peg_shortcut/bbb_peg_shortcut_per_seed_auroc.csv")
    shift = pd.read_csv(RESULTS_DIR / "peg_shortcut/bbb_peg_addition_shift.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    exps = [("direct_peg_suppress", "Direct: suppress PEG"), ("indirect_low_tpsa", "Indirect: amplify low TPSA")]
    branches = [
        ("base", "Base D-MPNN", COLORS["base"]),
        ("primol_random", "PRIMOL-Random", COLORS["random"]),
        ("primol_rules", "PRIMOL", COLORS["primol"]),
    ]

    x = np.arange(len(exps))
    w = 0.24
    for idx, (bkey, label, color) in enumerate(branches):
        offset = (idx - 1) * w
        means, sds = [], []
        for ekey, _ in exps:
            vals = auroc[(auroc["experiment"] == ekey) & (auroc["branch"] == bkey)]["test_auroc"].values
            means.append(vals.mean())
            sds.append(vals.std(ddof=1))
        ax1.bar(x + offset, means, width=w * 0.92, yerr=sds, capsize=2.5, color=color, label=label, error_kw={"lw": 0.8})

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in exps])
    ax1.set_ylim(0.65, 0.96)
    ax1.set_ylabel("Unconfounded test AUROC (20 seeds)")
    ax1.set_title("A. Synthetic BBB-PEG shortcut mitigation")
    ax1.legend(frameon=False, loc="upper right")

    w2 = 0.30
    ax2.axhline(0.0, color="#334155", lw=0.8)
    for idx, (bkey, label, color) in enumerate([("base", "Base D-MPNN", COLORS["base"]), ("primol_rules", "PRIMOL", COLORS["primol"])]):
        offset = (idx - 0.5) * w2
        means, sds = [], []
        for ekey, _ in exps:
            vals = shift[(shift["experiment"] == ekey) & (shift["branch"] == bkey)]["mean_delta_logit"].values
            means.append(vals.mean())
            sds.append(vals.std(ddof=1))
        ax2.bar(x + offset, means, width=w2 * 0.92, yerr=sds, capsize=2.5, color=color, label=label, error_kw={"lw": 0.8})

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in exps])
    ax2.set_ylim(-1.25, 1.65)
    ax2.set_ylabel("Mean logit shift upon PEG grafting")
    ax2.set_title("B. Counterfactual PEG-grafting sensitivity")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    return save_figure(fig, "bbb_peg_shortcut")


def main():
    apply_style()
    print(plot_peg_shortcut())


if __name__ == "__main__":
    main()
