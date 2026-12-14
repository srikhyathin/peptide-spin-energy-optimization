"""Consistency analysis of the four-term Hamiltonian H0, and the corrected
burial formulation H1.

Checks three things numerically:
  (a)/(c) the coupling term and the aggregation term pull in opposite directions,
          and which prevails depends on the residue pair;
  (b)     the field term is minimised termwise at s_i = -sign(w_i), so its
          optimum contributes -sum |w_i| regardless of sign, and hydrophobic
          and hydrophilic residues are not distinguished;
  and a third conflict between the nearest-neighbour coupling and the
  second-neighbour penalty.

H1 gives burial a desolvation cost c and rewards contiguous buried residues:
    E1(b) = sum_i (c - w_i) b_i - gamma sum_i b_i b_{i+1},  b_i in {0, 1}.

Run:  python experiments/hamiltonian_analysis.py
"""
import itertools
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import KD, BASE, Params, energy, weights_of, dp_exact  # noqa: E402

J, LAM, ALPHA = BASE.J, BASE.lam, BASE.alpha
print("Published formulation H0, Equation (classical_energy):")
print(f"  E = sum w_i s_i + J sum s_i s_i+1 + lam sum I(s_i = s_i+2)")
print(f"      - alpha sum C_i w_i w_i+1 s_i s_i+1 ,  "
      f"C_i = 1 iff w_i>1 and w_i+1>1")
print(f"  J = {J}, lambda_m = {LAM}, alpha = {ALPHA}\n")

print("=" * 76)
print("CONCERN (a)+(c)  H_couple versus H_agg: do they pull the same way?")
print("=" * 76)
print("H_couple = +J s_i s_i+1 with J>0 is minimised at s_i s_i+1 = -1,")
print("i.e. it favours ANTI-ALIGNED neighbours.")
print("H_agg = -alpha C_i w_i w_i+1 s_i s_i+1. When C_i=1 both w>1, so")
print("w_i w_i+1 > 0 and the term is minimised at s_i s_i+1 = +1,")
print("i.e. it favours ALIGNED neighbours. The two are opposed.\n")
print("Which one wins depends on the residue pair:")
print(f"  {'pair':<6} {'w_i*w_i+1':>10} {'alpha*w_i*w_i+1':>16} {'J':>6}  winner")
print("  " + "-" * 56)
for a, b in [("I", "I"), ("I", "V"), ("V", "V"), ("F", "F"), ("A", "A"),
             ("A", "M"), ("M", "C")]:
    wi, wj = KD[a], KD[b]
    if wi > 1 and wj > 1:
        agg = ALPHA * wi * wj
        win = "H_agg (align)" if agg > J else "H_couple (anti-align)"
        print(f"  {a+b:<6} {wi*wj:>10.2f} {agg:>16.3f} {J:>6.2f}  {win}")
print("\nThe competition reverses with residue identity, so the preferred")
print("local geometry is not a property of the model but of the pair. This is")
print("so the two terms conflict.\n")

print("=" * 76)
print("A SECOND CONTRADICTION  H_couple versus H_misfold")
print("=" * 76)
print("H_couple favours s_i s_i+1 = -1 for every i. A chain that alternates at")
print("range 1 necessarily has s_i+2 = s_i at range 2. But H_misfold adds")
print(f"+lambda_m = +{LAM} for every i with s_i = s_i+2, so it penalises exactly")
print("the configuration H_couple drives the chain towards. The two terms are")
print("mutually frustrated by construction.\n")
alt = np.array([1, -1, 1, -1, 1, -1], float)
w6 = weights_of("KHYTRH")
n_same = int(np.sum(alt[:-2] == alt[2:]))
print(f"  perfectly alternating N=6 chain: range-1 term = "
      f"{J*float(np.dot(alt[:-1], alt[1:])):+.2f} (optimal), "
      f"range-2 penalty = +{LAM*n_same:.2f} ({n_same} of 4 pairs)\n")

print("=" * 76)
print("CONCERN (b)  absolute values, and what the field term does")
print("=" * 76)
print("An earlier |w_i w_j| contact term is no longer part of the")
print("formulation. But the field term sum w_i s_i is minimised termwise at")
print("s_i = -sign(w_i), so its optimum contributes -sum|w_i| regardless of")
print("sign. Hydrophobic and hydrophilic residues are therefore NOT")
print("distinguished by the dominant term.\n")
seqs = ["IIIIII", "VVVVVV", "RRRRRR", "DDDDDD", "KKKKKK", "GGGGGG"]
print(f"  {'peptide':<9} {'sum|w|':>8} {'E* (H0)':>10}  comment")
print("  " + "-" * 56)
for s in seqs:
    w = weights_of(s)
    e, _ = dp_exact(w, BASE)
    note = "hydrophobic" if KD[s[0]] > 1 else "charged/polar"
    print(f"  {s:<9} {np.sum(np.abs(w)):>8.1f} {e:>10.3f}  {note}")
print("\n  Poly-R and poly-D score comparably to poly-V despite being among")
print("  the most soluble sequences known.\n")

print("=" * 76)
print("CORRECTED FORMULATION H1")
print("=" * 76)
print("Let s_i = +1 mean residue i is buried in the interface and -1 exposed,")
print("and b_i = (1+s_i)/2. Burying residue i gains -w_i and costs a")
print("desolvation penalty c; adjacent buried residues gain gamma:")
print()
print("    E1(b) = sum_i (c - w_i) b_i  -  gamma sum_i b_i b_i+1")
print()
print("In spin variables this is an Ising form with")
print("    field    h_i = (c - w_i)/2 - gamma/4 * deg(i)")
print("    coupling J1  = -gamma/4   <= 0")
print()
print("so J1 <= 0 favours ALIGNED neighbours, i.e. contiguous buried patches,")
print("which is the geometry a steric zipper actually has. There is no")
print("range-2 term, so nothing is frustrated against the coupling, and the")
print("field is signed in w_i rather than |w_i|. All three concerns are")
print("addressed, and the interaction range is 1, so the exact solver of")
print("Section III applies a fortiori.\n")


def e1(b, w, c, g):
    b = np.asarray(b, float)
    return float(np.sum((c - w) * b) - g * np.sum(b[:-1] * b[1:]))


def e1_exact(w, c, g):
    n = len(w)
    B = np.array(list(itertools.product((0, 1), repeat=n)), float)
    E = c * B.sum(1) - B @ w - g * (B[:, :-1] * B[:, 1:]).sum(1)
    k = int(np.argmin(E))
    return float(E[k]), B[k].astype(int)


C_HAT, G_HAT = 1.0, 0.0
print(f"With the cross-validated c = {C_HAT}, gamma = {G_HAT}:")
print(f"  {'peptide':<9} {'E* (H0)':>10} {'E* (H1)':>10}  H1 buried set")
print("  " + "-" * 56)
for s in seqs + ["KLVFFAE", "VQIVYK"]:
    w = weights_of(s)
    e0, _ = dp_exact(w, BASE)
    e_1, b = e1_exact(w, C_HAT, G_HAT)
    buried = "".join(ch if bb else "." for ch, bb in zip(s, b))
    print(f"  {s:<9} {e0:>10.3f} {e_1:>10.3f}  {buried}")
print("\n  H1 assigns zero to the charged homopolymers and buries only")
print("  residues whose hydropathy exceeds the desolvation cost.")
