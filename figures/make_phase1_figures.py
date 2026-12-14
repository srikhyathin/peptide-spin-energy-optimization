"""Phase 1 figures from results/phase1_exact_energies.csv: exact ground-state
energies coloured by stability class, and mean hydrophobicity against energy.
Writes figures/fig_phase1_energies.pdf and figures/fig_phase1_hydro.pdf.

Run:  python experiments/phase1_exact_energies.py  then  python figures/make_phase1_figures.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
rows = list(csv.DictReader(open(RES / "phase1_exact_energies.csv",
                                encoding="utf-8")))

NAVY, AMBER, GREY = "#1F4E79", "#C07A24", "#7F7F7F"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#444444",
                     "axes.linewidth": 0.7})

# ---------------------------------------------------------------- figure A
labels = [r["padded"] for r in rows]
E = [float(r["E_exact"]) for r in rows]
cls = [r["stability"] for r in rows]
colours = [NAVY if c == "High" else AMBER for c in cls]

fig, ax = plt.subplots(figsize=(3.4, 2.25))
bars = ax.bar(range(len(E)), E, color=colours, width=0.68,
              edgecolor="#333333", linewidth=0.5)
ax.axhline(-10, color=GREY, linestyle="--", linewidth=0.8)
ax.text(len(E) - 0.4, -10, " High/Moderate\n threshold", va="center",
        ha="left", fontsize=5.6, color=GREY)
ax.set_xticks(range(len(E)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6.5)
ax.set_ylabel("Ground-state model energy $E^{*}$", fontsize=7.5)
ax.set_ylim(min(E) * 1.18, 0)
for b, v in zip(bars, E):
    ax.text(b.get_x() + b.get_width() / 2, v - 0.35, f"{v:.2f}",
            ha="center", va="top", fontsize=5.6, color="white")
h = [plt.Rectangle((0, 0), 1, 1, color=NAVY),
     plt.Rectangle((0, 0), 1, 1, color=AMBER)]
ax.legend(h, ["High", "Moderate"], fontsize=6.2, frameon=False,
          loc="lower left", ncol=2, handlelength=1.1)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.25)
fig.savefig(HERE / "fig_phase1_energies.pdf", format="pdf",
            bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("written fig_phase1_energies.pdf")

# ---------------------------------------------------------------- figure B
H = [float(r["hydro_avg"]) for r in rows]
fig, ax = plt.subplots(figsize=(3.4, 2.25))
for hv, ev, cv, lb in zip(H, E, cls, labels):
    ax.scatter(hv, ev, s=26, color=NAVY if cv == "High" else AMBER,
               edgecolor="#333333", linewidth=0.5, zorder=3)
    ax.annotate(lb, (hv, ev), textcoords="offset points", xytext=(4, 3),
                fontsize=5.8, color="#333333")
ax.axhline(-10, color=GREY, linestyle="--", linewidth=0.8)
ax.set_xlabel("Average Kyte–Doolittle hydrophobicity", fontsize=7.5)
ax.set_ylabel("Ground-state model energy $E^{*}$", fontsize=7.5)
ax.grid(alpha=0.25, linewidth=0.5)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.25)
fig.savefig(HERE / "fig_phase1_hydro.pdf", format="pdf",
            bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("written fig_phase1_hydro.pdf")

print("\nsource rows:")
for r in rows:
    print(f"  {r['padded']:<7} E*={float(r['E_exact']):>8.3f}  "
          f"hydro={float(r['hydro_avg']):>6.2f}  {r['stability']}")
