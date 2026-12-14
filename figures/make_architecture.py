"""Draw the pipeline diagram: sequence encoding, Hamiltonian construction (H0 or
H1), exact and stochastic ground-state search, model-energy analysis and the
external benchmark. Writes figures/fig_architecture.pdf (vector).

Run:  python figures/make_architecture.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch    # noqa: E402

OUT = Path(__file__).resolve().parent / "fig_architecture.pdf"

W, H = 3.45, 4.55
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, 100)
ax.set_ylim(0, 132)
ax.axis("off")

INK = "#1A1A1A"
EDGE = "#44546A"
FILL = "#EDF1F7"
EXACT = "#E3EEF8"
STOCH = "#F6EFE6"
VALID = "#E8F1E8"


def box(x, y, w, h, title, sub=None, fc=FILL, ec=EDGE, ts=7.0, ss=5.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=2.2",
                                linewidth=0.8, edgecolor=ec, facecolor=fc))
    if sub:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=ts, color=INK, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
                fontsize=ss, color="#333333", linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=ts, color=INK, fontweight="bold", linespacing=1.3)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=7,
                                 linewidth=0.8, color=EDGE,
                                 shrinkA=0, shrinkB=0))


# ---------------- pipeline ----------------
box(14, 120, 72, 10, "Peptide sequence input",
    r"single chain, or two chains $S_1,S_2$")
arrow(50, 120, 50, 115.5)

box(14, 105, 72, 10, "Validation and KD encoding",
    r"$w_i$ = Kyte$-$Doolittle value of residue $i$")
arrow(50, 105, 50, 100.5)

box(8, 88, 84, 12, "Four-term Ising Hamiltonian",
    "field + nearest-neighbour coupling +\n"
    "second-neighbour penalty + conditional term")
arrow(50, 88, 50, 83.5)

ax.text(50, 80.5, "ground-state search", ha="center", va="center",
        fontsize=6.0, color="#555555", style="italic")

# branch
arrow(50, 78.5, 27, 73.5)
arrow(50, 78.5, 73, 73.5)

box(3, 56, 46, 17.5, "Exact solvers",
    "CBF: exhaustive, $2^N$ evaluations\n"
    r"DP transfer matrix: $\Theta(N)$," + "\n4N state updates",
    fc=EXACT)
box(51, 56, 46, 17.5, "Stochastic baselines",
    "MCSA, URS, AESS,\nGLS, Parallel Tempering\n"
    "matched evaluation budget", fc=STOCH)

arrow(26, 56, 40, 49.5)
arrow(74, 56, 60, 49.5)

box(10, 37, 80, 12, "Model-energy analysis",
    r"ground state $E^*$, optimal $\sigma^*$, stability class," + "\n"
    r"combined-system difference $\Delta E_{\mathrm{comb}}$")
arrow(50, 37, 50, 32.5)

box(6, 17, 88, 15, "External benchmark evaluation",
    "WALTZ-DB hexapeptides, ROC-AUC against\n"
    "experimental amyloid labels, compared with\n"
    "AGGRESCAN, TANGO, WALTZ, PASTA, mean KD",
    fc=VALID)
arrow(50, 17, 50, 12.5)

box(18, 2, 64, 10, "Reported results",
    "tables, figures, statistical comparisons")

fig.tight_layout(pad=0.12)
fig.savefig(OUT, format="pdf", bbox_inches="tight", pad_inches=0.02)
print(f"written {OUT}")
print(f"size: {OUT.stat().st_size} bytes (vector PDF)")
