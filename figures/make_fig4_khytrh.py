"""KHYTRH single-chain results, computed rather than typed.

  (a) one MCSA trajectory (T0 = 8, Tmin = 0.01, linear cooling, 1000 iterations,
      fixed seed) against the exact minimum;
  (b) the minimum energy over 30 trials at a matched budget of 2000 Hamiltonian
      evaluations for MCSA, URS and GLS, against the exact value; and
  (c) the exact ground-state spin configuration from the linear-time solver.

Writes figures/fig_khytrh_results.pdf (vector).

Run:  python figures/make_fig4_khytrh.py
"""
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.gridspec import GridSpec                       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import BASE, energy, dp_exact, weights_of, urs, gls, mcsa  # noqa: E402

HERE = Path(__file__).resolve().parent
SEQ = "KHYTRH"
w = weights_of(SEQ)
E_STAR, SIGMA = dp_exact(w, BASE)


# ---------------------------------------------------- (a) MCSA trajectory
def mcsa_trace(seed=42, iters=1000, t0=8.0, tmin=0.01):
    rng = random.Random(seed)
    n = len(w)
    cur = [rng.choice((-1, 1)) for _ in range(n)]
    ec = energy(cur, w, BASE)
    best = ec
    tr = [best]
    for t in range(iters):
        T = max(tmin, t0 * (1.0 - t / iters))
        i = rng.randrange(n)
        cur[i] = -cur[i]
        en = energy(cur, w, BASE)
        d = en - ec
        if d <= 0.0 or rng.random() < math.exp(-d / T):
            ec = en
        else:
            cur[i] = -cur[i]
        best = min(best, ec)
        tr.append(best)
    return tr


trace = mcsa_trace()

# ---------------------------------------------------- (b) matched-budget minima
BUDGET, R, SEED0 = 2000, 30, 1000
methods = [("MCSA", mcsa), ("URS", urs), ("GLS", gls)]
minima = {}
for name, fn in methods:
    es = [fn(w, BASE, BUDGET, SEED0 + r)[0] for r in range(R)]
    minima[name] = min(es)
bars = [("CBF", "(Exact)", E_STAR)] + [(n, "(Best)", minima[n]) for n, _ in methods]

print(f"exact E* = {E_STAR:.4f}   sigma* = "
      f"{''.join('+' if s > 0 else '-' for s in SIGMA)}")
print("trace: start %.3f -> final %.4f after %d iterations" %
      (trace[0], trace[-1], len(trace) - 1))
for n_, sub, v in bars:
    print(f"  bar {n_:<5} {sub:<8} {v:.4f}")

# ---------------------------------------------------- draw
plt.rcParams.update({"font.size": 6.2, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#444444"})
fig = plt.figure(figsize=(3.45, 3.95))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0],
              hspace=0.95, wspace=0.45)

axa = fig.add_subplot(gs[0, :])
axa.plot(range(1, len(trace)), trace[1:], color="#1F4E9A", lw=1.1,
         label="MCSA (best-so-far)")
axa.set_xscale("log")
axa.set_xlim(1, len(trace) - 1)
axa.axhline(E_STAR, color="#C0392B", ls="--", lw=0.9,
            label="CBF / DP (exact minimum)")
axa.set_xlabel("Iteration (log scale)")
axa.set_ylabel("Best energy")
axa.set_title("(a) MCSA Convergence for KHYTRH", fontsize=7, fontweight="bold")
axa.grid(alpha=0.25, lw=0.4)
axa.legend(fontsize=5.6, frameon=False, loc="upper right")
axa.annotate(f"$E^{{*}}={E_STAR:.1f}$", xy=(len(trace) - 1, E_STAR),
             xytext=(len(trace) * 0.045, E_STAR + 9.5), fontsize=6.2,
             arrowprops=dict(arrowstyle="->", lw=0.6),
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#444444",
                       lw=0.5))
axa.spines[["top", "right"]].set_visible(False)

axb = fig.add_subplot(gs[1, 0])
xs = range(len(bars))
colours = ["#2E75B6", "#ED8B2F", "#3E9B4F", "#8E5BB5"]
# bars hang from zero, so each bar's length is proportional to its value
axb.bar(xs, [b[2] for b in bars], color=colours, width=0.68,
        edgecolor="#333333", linewidth=0.4)
axb.set_ylim(-18.5, 0)
for i, (_, _, v) in enumerate(bars):
    axb.text(i, v - 0.45, f"{v:.1f}".replace("-", "\u2212"), ha="center", va="top", fontsize=5.8)
axb.set_xticks(list(xs))
axb.set_xticklabels([f"{b[0]}\n{b[1]}" for b in bars], fontsize=5.4)
axb.set_ylabel("Minimum energy")
axb.set_title("(b) Minimum Energy\nComparison", fontsize=7, fontweight="bold")
axb.spines[["top", "right"]].set_visible(False)

axc = fig.add_subplot(gs[1, 1])
axc.axis("off")
axc.set_title("(c) Best Conformation\n(CBF)", fontsize=7, fontweight="bold")
cells = [[ch for ch in SEQ], [("+1" if s > 0 else "\u22121") for s in SIGMA]]
tab = axc.table(cellText=cells, rowLabels=["Residue", "Spin $s_i$"],
                cellLoc="center", loc="center",
                cellColours=[["#DCE9F7"] * len(SEQ), ["#E3F1DD"] * len(SEQ)])
tab.auto_set_font_size(False)
tab.set_fontsize(6.2)
tab.scale(1.0, 1.45)

fig.savefig(HERE / "fig_khytrh_results.pdf", format="pdf",
            bbox_inches="tight", pad_inches=0.03)
print("\nwritten", HERE / "fig_khytrh_results.pdf")
