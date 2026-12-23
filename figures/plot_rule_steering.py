import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLORS, RESULTS_DIR, apply_style, save_figure

FEATURE_LABELS = {
    "basic_aliphatic_heterocycle": "Basic aliph. het.",
    "carbonyl": "Carbonyl",
    "fluorinated": "Fluorinated",
    "nuisance_substructure": "Nuisance motif",
    "tpsa_low": "Low TPSA",
}

DATASET_ORDER = ["ames", "bbb", "hia", "pampa"]
FEATURE_ORDER = [
    "basic_aliphatic_heterocycle",
    "carbonyl",
    "fluorinated",
    "nuisance_substructure",
    "tpsa_low",
]


def _order_configs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ds_rank"] = df["dataset_group"].map({d: i for i, d in enumerate(DATASET_ORDER)})
    df["feat_rank"] = df["analysis_feature"].map({f: i for i, f in enumerate(FEATURE_ORDER)})
    df["mode_rank"] = df["rule_mode"].map({"amplify": 0, "suppress": 1})
    return df.sort_values(["ds_rank", "feat_rank", "mode_rank"]).reset_index(drop=True)


def plot_dmpnn_rules():
    headline = _order_configs(pd.read_csv(RESULTS_DIR / "rule_steering/dmpnn_40config_headline.csv"))
    auroc = pd.read_csv(RESULTS_DIR / "rule_steering/dmpnn_40config_auroc.csv")
    df = headline.merge(
        auroc[["task", "base_auroc_mean", "primol_auroc_mean", "delta_auroc_vs_base"]],
        on="task",
        how="left",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(df))
    ax1.axhline(0.5, color="#cbd5e1", lw=0.8, ls="--", zorder=1)
    ax1.scatter(x, df["base_concordance"], s=20, color=COLORS["base"], label="Base D-MPNN", zorder=3)
    ax1.scatter(x, df["random_concordance"], s=18, marker="s", color=COLORS["random"], label="PRIMOL-Random", zorder=3)
    ax1.errorbar(
        x,
        df["primol_concordance"],
        yerr=df["independent_concordance_sd"],
        fmt="o",
        ms=4.5,
        lw=0.8,
        color=COLORS["primol"],
        label="PRIMOL",
        zorder=4,
    )

    for b in (10, 20, 30):
        ax1.axvline(b - 0.5, color="#e2e8f0", lw=0.8)
    for idx, ds in enumerate(DATASET_ORDER):
        ax1.text(idx * 10 + 4.5, 1.03, ds.upper(), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xlim(-0.8, len(df) - 0.2)
    ax1.set_ylim(0.04, 1.08)
    ax1.set_xticks(x)
    labels = [
        f"{FEATURE_LABELS[r.analysis_feature]} ({'+' if r.rule_mode == 'amplify' else '-'})"
        for r in df.itertuples()
    ]
    ax1.set_xticklabels(labels, rotation=90, fontsize=6.5)
    ax1.set_ylabel("Rule-following adherence")
    ax1.set_title("A. 40-configuration rule steering (D-MPNN)")
    ax1.legend(frameon=False, loc="lower left", ncol=3, fontsize=7.5)

    deltas = df["delta_auroc_vs_base"].values
    order = np.argsort(deltas)
    y = np.arange(len(df))
    bar_colors = [COLORS["suppress"] if v < -0.04 else COLORS["primol"] if v > 0 else COLORS["base"] for v in deltas[order]]
    ax2.axvline(0.0, color="#334155", lw=0.8)
    ax2.axvline(-0.04, color="#cbd5e1", lw=0.8, ls=":")
    ax2.axvline(0.04, color="#cbd5e1", lw=0.8, ls=":")
    ax2.barh(y, deltas[order], color=bar_colors, height=0.72)
    ax2.set_yticks([])
    ax2.set_xlabel("Held-out test AUROC change (PRIMOL - Base)")
    ax2.set_ylabel("40 rule configurations (sorted)")
    med = float(np.median(deltas))
    ax2.set_title(f"B. Held-out accuracy preservation (median {med:+.3f})")

    fig.tight_layout()
    return save_figure(fig, "rule_steering_dmpnn")


def plot_minimol_rules():
    dm = _order_configs(pd.read_csv(RESULTS_DIR / "rule_steering/dmpnn_40config_headline.csv"))
    mm = _order_configs(pd.read_csv(RESULTS_DIR / "rule_steering/minimol_40config_headline.csv"))
    mm_au = pd.read_csv(RESULTS_DIR / "rule_steering/minimol_40config_auroc.csv")
    merged = dm[["task", "dataset_group", "analysis_feature", "rule_mode", "primol_concordance"]].merge(
        mm[["task", "base_concordance", "random_concordance", "primol_concordance", "independent_concordance_sd"]],
        on="task",
        suffixes=("_dmpnn", "_minimol"),
    ).merge(mm_au[["task", "delta_auroc_vs_base"]], on="task", how="left")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))

    x = np.arange(len(merged))
    ax1.axhline(0.5, color="#cbd5e1", lw=0.8, ls="--")
    ax1.scatter(x, merged["base_concordance"], s=18, color=COLORS["base"], label="Base MiniMol")
    ax1.scatter(x, merged["random_concordance"], s=16, marker="s", color=COLORS["random"], label="PRIMOL-Random")
    ax1.errorbar(
        x,
        merged["primol_concordance_minimol"],
        yerr=merged["independent_concordance_sd"],
        fmt="o",
        ms=4.0,
        lw=0.8,
        color=COLORS["primol_llm"],
        label="PRIMOL (MiniMol)",
    )
    for b in (10, 20, 30):
        ax1.axvline(b - 0.5, color="#e2e8f0", lw=0.8)
    for idx, ds in enumerate(DATASET_ORDER):
        ax1.text(idx * 10 + 4.5, 1.03, ds.upper(), ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0.06, 1.08)
    ax1.set_xlabel("Rule configuration index")
    ax1.set_ylabel("Rule-following adherence")
    ax1.set_title("A. MiniMol backbone steering (40 configs)")
    ax1.legend(frameon=False, loc="lower left", fontsize=7.5)

    ax2.plot([0.2, 1.0], [0.2, 1.0], color="#cbd5e1", lw=0.9, ls="--")
    ax2.scatter(
        merged["primol_concordance_dmpnn"],
        merged["primol_concordance_minimol"],
        s=28,
        color=COLORS["primol"],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.4,
    )
    r = np.corrcoef(merged["primol_concordance_dmpnn"], merged["primol_concordance_minimol"])[0, 1]
    ax2.set_xlim(0.2, 1.02)
    ax2.set_ylim(0.2, 1.02)
    ax2.set_xlabel("D-MPNN rule-following adherence")
    ax2.set_ylabel("MiniMol rule-following adherence")
    ax2.set_title(f"B. Cross-architecture agreement (r = {r:.2f})")

    fig.tight_layout()
    return save_figure(fig, "rule_steering_minimol")


def main():
    apply_style()
    print(plot_dmpnn_rules())
    print(plot_minimol_rules())


if __name__ == "__main__":
    main()
