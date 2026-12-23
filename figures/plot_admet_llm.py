import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLORS, RESULTS_DIR, apply_style, p_stars, save_figure

DATASETS = ["AMES", "BBB", "HIA", "PAMPA"]


def plot_admet_llm():
    per_seed = pd.read_csv(RESULTS_DIR / "admet_llm/admet_slcc30_per_seed.csv")
    summary = pd.read_csv(RESULTS_DIR / "admet_llm/admet_slcc30_unified_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(DATASETS))
    w = 0.25
    branches = [
        ("base", "Base D-MPNN", COLORS["base"], -w),
        ("random", "PRIMOL-Random", COLORS["random"], 0.0),
        ("contrastive", "PRIMOL-LLM", COLORS["primol_llm"], w),
    ]

    low_df = per_seed[per_seed["regime"] == "low_ood"]
    for bkey, label, color, offset in branches:
        means, sds = [], []
        for ds in DATASETS:
            vals = low_df[(low_df["dataset"] == ds) & (low_df["branch"] == bkey)]["test_auroc"].values
            means.append(vals.mean())
            sds.append(vals.std(ddof=1))
        ax1.bar(x + offset, means, width=w, yerr=sds, capsize=2.5, color=color, label=label, error_kw={"lw": 0.8})

    for i, ds in enumerate(DATASETS):
        row = summary[(summary["dataset"] == ds) & (summary["regime"] == "low_ood")].iloc[0]
        top = max(row["base_test_mean"] + row["base_test_sd"], row["llm_test_mean"] + row["llm_test_sd"])
        ax1.text(i + w, top + 0.015, p_stars(row["p_llm_vs_base_ttest"]), ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(DATASETS)
    ax1.set_ylim(0.45, 1.03)
    ax1.set_ylabel("Held-out test AUROC (20 seeds)")
    ax1.set_title("A. Low-similarity OOD splits (T <= 0.40)")
    ax1.legend(frameon=False, loc="upper left")

    w2 = 0.34
    low_deltas, high_deltas = [], []
    for ds in DATASETS:
        r_low = summary[(summary["dataset"] == ds) & (summary["regime"] == "low_ood")].iloc[0]
        r_high = summary[(summary["dataset"] == ds) & (summary["regime"] == "high_random")].iloc[0]
        low_deltas.append(r_low["delta_llm_vs_base"])
        high_deltas.append(r_high["delta_llm_vs_base"])

    ax2.axhline(0.0, color="#334155", lw=0.8)
    ax2.bar(x - w2 / 2, high_deltas, width=w2, color="#93c5fd", label="Matched High-Random")
    ax2.bar(x + w2 / 2, low_deltas, width=w2, color=COLORS["primol_llm"], label="Low-OOD (T <= 0.40)")
    for i, (dh, dl) in enumerate(zip(high_deltas, low_deltas)):
        ax2.text(i - w2 / 2, dh + 0.0015, f"{dh:+.3f}", ha="center", va="bottom", fontsize=7.0)
        ax2.text(i + w2 / 2, dl + 0.0015, f"{dl:+.3f}", ha="center", va="bottom", fontsize=7.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels(DATASETS)
    ax2.set_ylim(-0.005, max(low_deltas) + 0.012)
    ax2.set_ylabel("Test AUROC gain (PRIMOL-LLM - Base)")
    ax2.set_title("B. Gain amplification under scaffold shift")
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    return save_figure(fig, "admet_slcc30_llm")


def main():
    apply_style()
    print(plot_admet_llm())


if __name__ == "__main__":
    main()
