"""Phase 1 benchmark: exact ground states under alanine padding to five residues.

Alanine padding reproduces the originally reported hydrophobicity averages for
all nine inputs (see phase1_padding_recovery.py). Each energy is the exact
ground state from the linear-time solver, cross-checked against exhaustive
enumeration over the 32 configurations.

Writes results/phase1_exact_energies.csv and .tex.

Run:  python experiments/phase1_exact_energies.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import BASE, cbf, dp_exact, weights_of        # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)

P1 = [("A / AA", "A", 1.80), ("V", "V", 2.28), ("LW", "LW", 1.66),
      ("DE", "DE", -0.32), ("IV", "IV", 2.82), ("FF", "FF", 2.20),
      ("GG", "GG", 0.92), ("KHYA", "KHYA", -0.96), ("WFPEF", "WFPEF", -0.08)]


def pad_ala(s, n=5):
    return s + "A" * (n - len(s)) if len(s) < n else s[:n]


def stability(E):
    return "High" if E < -10 else ("Moderate" if E < -5 else "Low")


rows = []
cnt = {}
print("Phase 1 regenerated under the recovered alanine-padding rule.")
print("Energies are exact ground states of the published Hamiltonian H0,")
print("computed by the O(N) solver and cross-checked against enumeration.\n")
print(f"{'input':<8} {'padded':<7} {'E* exact':>10} {'sigma*':<8} "
      f"{'hydro':>7} {'published hydro':>16} {'class':<9}")
print("-" * 76)
for lab, raw, pub_h in P1:
    s = pad_ala(raw)
    w = weights_of(s)
    e_dp, st = dp_exact(w, BASE)
    e_cbf, st_c, _ = cbf(w, BASE)
    assert abs(e_dp - e_cbf) < 1e-9, f"solver disagreement for {s}"
    hyd = float(np.mean(w))
    assert abs(hyd - pub_h) < 5e-3, f"hydro mismatch for {s}"
    sig = "".join("+" if x > 0 else "-" for x in st)
    cls = stability(e_dp)
    cnt[cls] = cnt.get(cls, 0) + 1
    rows.append(dict(input=lab, padded=s, E_exact=round(e_dp, 3),
                     sigma=sig, hydro_avg=round(hyd, 2),
                     published_hydro_avg=pub_h, stability=cls))
    print(f"{lab:<8} {s:<7} {e_dp:>10.3f} {sig:<8} {hyd:>7.2f} "
          f"{pub_h:>16.2f} {cls:<9}")

print(f"\nhydrophobicity column reproduces the published values for 9/9 inputs")
print(f"stability distribution: {cnt}")
print(f"distinct optimal configurations: "
      f"{len({r['sigma'] for r in rows})} of {len(rows)}")

with open(RES / "phase1_exact_energies.csv", "w", newline="",
          encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

# ---- LaTeX table, paste-ready
tex = [
    "% Written by experiments/phase1_exact_energies.py; regenerate rather than edit.",
    r"\begin{table}[!t]", r"\centering",
    r"\caption{Phase 1 Benchmark Under The Recovered Alanine-Padding Rule. "
    r"Energies are exact ground states of Equation~\ref{eq:classical_energy}, "
    r"obtained by the solver of Section~\ref{sec:dp} and cross-checked "
    r"against exhaustive enumeration. The hydrophobicity column reproduces "
    r"the originally reported values for all nine inputs.}",
    r"\label{tab:phase1_exact_results}", r"\scriptsize",
    r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.15}",
    r"\resizebox{\columnwidth}{!}{%",
    r"\begin{tabular}{|l|l|r|l|r|l|}", r"\hline",
    r"\textbf{Input} & \textbf{Padded} & \(\boldsymbol{E^{*}}\) & "
    r"\(\boldsymbol{\sigma^{*}}\) & \textbf{Hydro.\ Avg.} & "
    r"\textbf{Stability} \\", r"\hline",
]
for r in rows:
    sg = r["sigma"].replace("-", r"$-$").replace("+", r"$+$")
    tex.append(f"{r['input']} & {r['padded']} & ${r['E_exact']:.3f}$ & "
               f"{sg} & ${r['hydro_avg']:+.2f}$ & {r['stability']} " + r"\\")
    tex.append(r"\hline")
tex += [r"\end{tabular}%", "}", r"\end{table}"]
(RES / "phase1_exact_energies.tex").write_text("\n".join(tex) + "\n",
                                         encoding="utf-8")
print(f"\nwritten {RES/'phase1_exact_energies.csv'} and "
      f"{RES/'phase1_exact_energies.tex'}")
