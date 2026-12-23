from style import apply_style
from plot_rule_steering import plot_dmpnn_rules, plot_minimol_rules
from plot_rashomon_and_specificity import plot_chemical_specificity, plot_rashomon_collapse
from plot_admet_llm import plot_admet_llm
from plot_cyp_double_dissociation import plot_cyp_double_dissociation
from plot_peg_shortcut import plot_peg_shortcut
from plot_ampc_eg import plot_ampc_eg
from plot_cross_assay_transfer import plot_cross_assay_transfer


def main():
    apply_style()
    outputs = [
        plot_dmpnn_rules(),
        plot_minimol_rules(),
        plot_rashomon_collapse(),
        plot_chemical_specificity(),
        plot_admet_llm(),
        plot_cyp_double_dissociation(),
        plot_peg_shortcut(),
        plot_ampc_eg(),
        plot_cross_assay_transfer(),
    ]
    for path in outputs:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
