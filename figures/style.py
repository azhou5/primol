from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent / "output"

COLORS = {
    "base": "#6c757d",
    "random": "#adb5bd",
    "descriptor": "#d97706",
    "primol": "#0f766e",
    "primol_llm": "#1d4ed8",
    "suppress": "#c2410c",
    "amplify": "#0f766e",
    "neutral": "#9ca3af",
}


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def save_figure(fig, stem: str, out_dir: Path | None = None):
    target = Path(out_dir) if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / f"{stem}.pdf")
    fig.savefig(target / f"{stem}.png", dpi=300)
    plt.close(fig)
    return target / f"{stem}.pdf"


def p_stars(p: float) -> str:
    if p != p:
        return ""
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."
