import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLORS, RESULTS_DIR, apply_style, save_figure


def plot_cyp_double_dissociation():
    auroc = pd.read_csv(RESULTS_DIR / "cyp/cyp_35_25_40_per_seed_auroc.csv")
    audit = pd.read_csv(RESULTS_DIR / "cyp/cyp_35_25_40_ia_grafting_audit.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0]})

    branch_specs = [
        ("rules_amplify_ia", "+Ionizable amine", COLORS["amplify"]),
        ("rules_suppress_ia", "-Ionizable amine", COLORS["suppress"]),
        ("descriptor_raw_ia", "+Raw IA descriptor", COLORS["descriptor"]),
        ("llm_opus", "PRIMOL-LLM (Opus)", COLORS["primol_llm"]),
        ("llm_random", "PRIMOL-Random", COLORS["random"]),
    ]

    datasets = ["CYP2D6", "CYP2C9"]
    x = np.arange(len(datasets))
    w = 0.15

    ax1.axhline(0.0, color="#334155", lw=0.8)
    for idx, (bkey, label, color) in enumerate(branch_specs):
        offset = (idx - (len(branch_specs) - 1) / 2) * w
        means, sds = [], []
        for ds in datasets:
            base = auroc[(auroc["dataset"] == ds) & (auroc["branch"] == "base")].set_index("seed")["test_auroc"]
            sub = auroc[(auroc["dataset"] == ds) & (auroc["branch"] == bkey)].set_index("seed")["test_auroc"]
            diff = (sub - base).dropna().values
            means.append(diff.mean())
            sds.append(diff.std(ddof=1))
        ax1.bar(x + offset, means, width=w * 0.92, yerr=sds, capsize=2.0, color=color, label=label, error_kw={"lw": 0.7})

    ax1.set_xticks(x)
    ax1.set_xticklabels(["CYP2D6 (basic amine +)", "CYP2C9 (basic amine -)"])
    ax1.set_ylabel("Test AUROC change vs. Base D-MPNN")
    ax1.set_title("A. CYP2D6 / CYP2C9 mechanistic double dissociation")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.5)

    # Panel B: single-group IA amplification adherence across models
    def _get_conc(ds: str, src_prefix: str, variant: str) -> float:
        sub = audit[(audit["dataset"] == ds) & (audit["source"] == f"{src_prefix}__ionizable_amine_amplify_rule_summary") & (audit["variant"] == variant)]
        return float(sub["independent_concordance_mean"].iloc[0]) if len(sub) else np.nan

    audit_models = [
        ("Base", lambda ds: _get_conc(ds, "cyp2d6_ia_amp" if ds == "CYP2D6" else "cyp2c9_ia_amp", "base"), COLORS["base"]),
        ("+IA rule", lambda ds: _get_conc(ds, "cyp2d6_ia_amp" if ds == "CYP2D6" else "cyp2c9_ia_amp", "primol"), COLORS["amplify"]),
        ("-IA rule", lambda ds: 1.0 - float(audit[(audit["dataset"] == ds) & (audit["source"] == f"{'cyp2d6' if ds == 'CYP2D6' else 'cyp2c9'}_ia_sup__ionizable_amine_suppress_rule_summary") & (audit["variant"] == "primol")]["independent_concordance_mean"].iloc[0]), COLORS["suppress"]),
        ("PRIMOL-LLM", lambda ds: _get_conc(ds, f"{'cyp2d6' if ds == 'CYP2D6' else 'cyp2c9'}_dirflip_opus_softtau", "primol"), COLORS["primol_llm"]),
    ]
    w2 = 0.18
    ax2.axhline(0.5, color="#cbd5e1", lw=0.8, ls="--")
    for idx, (label, fn, color) in enumerate(audit_models):
        offset = (idx - (len(audit_models) - 1) / 2) * w2
        vals = [fn(ds) for ds in datasets]
        ax2.bar(x + offset, vals, width=w2 * 0.92, color=color, label=label)

    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("P(delta > 0 | graft ionizable amine)")
    ax2.set_title("B. Single-group ionizable amine response")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.5)

    fig.tight_layout()
    return save_figure(fig, "cyp_double_dissociation")


def main():
    apply_style()
    print(plot_cyp_double_dissociation())


if __name__ == "__main__":
    main()
