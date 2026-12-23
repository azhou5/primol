import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLORS, RESULTS_DIR, apply_style, save_figure


def _clean_group_name(name: str) -> str:
    pretty = {
        "1_3_diazepane": "1,3-Diazepane",
        "2_5_diazabicyclo_2_2_1_heptane": "2,5-Diazabicyclo[2.2.1]heptane",
        "2_6_diazaspiro_3_3_heptane": "2,6-Diazaspiro[3.3]heptane",
        "2_oxa_5_azabicyclo_2_2_1_heptane": "2-Oxa-5-azabicyclo[2.2.1]heptane",
        "2_oxa_6_azaspiro_3_3_heptane": "2-Oxa-6-azaspiro[3.3]heptane",
        "2_thia_6_azaspiro_3_3_heptane": "2-Thia-6-azaspiro[3.3]heptane",
        "3_8_diazabicyclo_3_2_1_octane": "3,8-Diazabicyclo[3.2.1]octane",
        "6_azaspiro_2_5_octane": "6-Azaspiro[2.5]octane",
        "8_oxa_3_azabicyclo_3_2_1_octane": "8-Oxa-3-azabicyclo[3.2.1]octane",
        "octahydropyrrolo_3_4_c_pyrrole": "Octahydropyrrolo[3,4-c]pyrrole",
        "pyridine": "Pyridine (arom. N)",
        "pyrimidine": "Pyrimidine (arom. N)",
    }
    return pretty.get(name, name.replace("_", " "))


def plot_rashomon_collapse():
    cns = pd.read_csv(RESULTS_DIR / "rule_steering/bbb_cns_20seed_group_multiplicity.csv")
    rash = pd.read_csv(RESULTS_DIR / "rule_steering/rashomon_collapse_by_config.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4))

    branches = [
        ("Base D-MPNN", "base_unanimous", "base_pairwise_sign_disagreement", COLORS["base"]),
        ("PRIMOL-Random", "random_unanimous", "random_pairwise_sign_disagreement", COLORS["random"]),
        ("PRIMOL (Low TPSA)", "primol_unanimous", "primol_pairwise_sign_disagreement", COLORS["primol"]),
    ]
    unanimous_pct = [100.0 * cns[col].mean() for _, col, _, _ in branches]
    x = np.arange(len(branches))
    bars = ax1.bar(x, unanimous_pct, color=[b[3] for b in branches], width=0.55)
    for bar, val in zip(bars, unanimous_pct):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in branches])
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Unanimous functional groups across 20 seeds (%)")
    ax1.set_title("A. BBB CNS panel consensus (36 groups)")

    piv = rash.pivot_table(
        index=["dataset_group", "task"],
        columns="variant",
        values="group_pairwise_sign_disagreement",
    ).dropna()
    ax2.plot([0, 0.5], [0, 0.5], color="#cbd5e1", lw=0.9, ls="--")
    ax2.scatter(
        piv["base"],
        piv["primol"],
        s=30,
        color=COLORS["primol"],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.4,
    )
    ax2.set_xlim(-0.01, 0.45)
    ax2.set_ylim(-0.01, 0.45)
    ax2.set_xlabel("Base D-MPNN pairwise sign disagreement")
    ax2.set_ylabel("PRIMOL pairwise sign disagreement")
    ax2.set_title(f"B. Rashomon collapse across 40 configs ({(piv['primol'] < piv['base']).sum()}/{len(piv)} lower)")

    fig.tight_layout()
    return save_figure(fig, "rashomon_collapse_bbb")


def plot_chemical_specificity():
    unseen = pd.read_csv(RESULTS_DIR / "rule_steering/unseen_basic_het_group_summary.csv")
    spec = pd.read_csv(RESULTS_DIR / "rule_steering/specificity_group_summary.csv")
    hal = pd.read_csv(RESULTS_DIR / "rule_steering/fluorine_only_halogen_transfer_summary.csv")

    basic_unseen = unseen[unseen["category"] == "unseen_target_basic_het"].sort_values("primol", ascending=True)
    arom_ctrl = spec[(spec["analysis_feature"] == "basic_aliphatic_heterocycle") & (spec["group"].isin(["pyridine", "pyrimidine"]))]
    panel_a = pd.concat([arom_ctrl[["group", "base", "primol", "random"]], basic_unseen[["group", "base", "primol", "random"]]], ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    y = np.arange(len(panel_a))
    ax1.axvline(0.5, color="#cbd5e1", lw=0.8, ls="--")
    ax1.axhline(1.5, color="#94a3b8", lw=0.8, ls=":")
    ax1.scatter(panel_a["base"], y, s=26, color=COLORS["base"], label="Base D-MPNN", zorder=3)
    ax1.scatter(panel_a["random"], y, s=22, marker="s", color=COLORS["random"], label="PRIMOL-Random", zorder=3)
    ax1.scatter(panel_a["primol"], y, s=34, color=COLORS["primol"], label="PRIMOL", zorder=4)
    for idx, row in panel_a.iterrows():
        ax1.plot([row["base"], row["primol"]], [idx, idx], color="#99f6e4", lw=1.6, zorder=2)

    ax1.set_yticks(y)
    ax1.set_yticklabels([_clean_group_name(g) for g in panel_a["group"]], fontsize=7.8)
    ax1.set_xlim(0.4, 1.02)
    ax1.set_xlabel("Rule-following adherence")
    ax1.set_title("A. Unseen basic aliphatic heterocycles vs. aromatic N")
    ax1.legend(frameon=False, loc="lower right")

    cat_order = [
        ("neutral_control", "Neutral controls"),
        ("heavy_halogen_unseen", "Unseen Br / I"),
        ("chlorine_unseen", "Unseen Cl"),
        ("fluorine_trained", "Trained F motifs"),
    ]
    hal_ordered = pd.concat(
        [hal[hal["category"] == c].sort_values("primol", ascending=True) for c, _ in cat_order],
        ignore_index=True,
    )
    y2 = np.arange(len(hal_ordered))
    ax2.axvline(0.5, color="#cbd5e1", lw=0.8, ls="--")
    ax2.scatter(hal_ordered["base"], y2, s=24, color=COLORS["base"], label="Base D-MPNN", zorder=3)
    ax2.scatter(hal_ordered["random"], y2, s=20, marker="s", color=COLORS["random"], label="PRIMOL-Random", zorder=3)
    ax2.scatter(hal_ordered["primol"], y2, s=32, color=COLORS["primol_llm"], label="PRIMOL (F-only)", zorder=4)
    for idx, row in hal_ordered.iterrows():
        ax2.plot([row["base"], row["primol"]], [idx, idx], color="#bfdbfe", lw=1.4, zorder=2)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([g.replace("_", " ") for g in hal_ordered["group"]], fontsize=7.8)
    ax2.set_xlim(0.4, 0.85)
    ax2.set_xlabel("Rule-following adherence")
    ax2.set_title("B. Fluorine-only steering: halogen transfer")
    ax2.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    return save_figure(fig, "chemical_specificity")


def main():
    apply_style()
    print(plot_rashomon_collapse())
    print(plot_chemical_specificity())


if __name__ == "__main__":
    main()
