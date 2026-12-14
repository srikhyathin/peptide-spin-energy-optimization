"""Is a negative two-chain interaction energy evidence of association, or is it
forced by the form of the interface term?

E_AB = E(s_A) + E(s_B) - J_inter * X * Y,  X = sum_i a_i s^A_i,
                                           Y = sum_j b_j s^B_j,  a,b >= 0.

Let (s_A*, s_B*) be the independently optimised pair, with values X*, Y*.
That pair is feasible for the joint problem, so

    min E_AB  <=  E*_A + E*_B - J_inter * X* * Y*,

hence  interaction <= -J_inter * X* * Y*.  Whenever X* Y* >= 0 the interaction
is therefore non-positive by construction, independently of any property of
the two sequences.
"""
import itertools
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import (KD, BASE, dp_exact, weights_of, dimer_cbf,   # noqa: E402
                           J_INTER)

rng = random.Random(11)
aas = list(KD)
pos = neg = zero = 0
worst_pos = -1e9
rows = []
for trial in range(120):
    nA, nB = rng.randint(3, 6), rng.randint(3, 6)
    A = "".join(rng.choice(aas) for _ in range(nA))
    B = "".join(rng.choice(aas) for _ in range(nB))
    wA, wB = weights_of(A), weights_of(B)
    eA, sA = dp_exact(wA, BASE)
    eB, sB = dp_exact(wB, BASE)
    tot, _, _, _ = dimer_cbf(wA, wB, BASE, J_INTER)
    inter = tot - (eA + eB)
    Xs = float(np.dot(np.maximum(wA, 0), np.array(sA, float)))
    Ys = float(np.dot(np.maximum(wB, 0), np.array(sB, float)))
    if inter > 1e-9:
        pos += 1
        worst_pos = max(worst_pos, inter)
    elif inter < -1e-9:
        neg += 1
    else:
        zero += 1
    rows.append((A, B, inter, Xs * Ys))

print("120 random chain pairs, exact dimer ground state vs unbound reference")
print(f"  interaction < 0 : {neg}")
print(f"  interaction = 0 : {zero}")
print(f"  interaction > 0 : {pos}"
      + (f"  (largest {worst_pos:+.4f})" if pos else ""))
print()
print("X* Y* sign at the unbound optimum, against the observed interaction:")
both = sum(1 for _, _, i, xy in rows if xy > 1e-9 and i < -1e-9)
xy_nonneg = sum(1 for _, _, _, xy in rows if xy >= -1e-9)
print(f"  pairs with X* Y* >= 0 : {xy_nonneg}/120")
print(f"  of those, interaction <= 0 : "
      f"{sum(1 for _, _, i, xy in rows if xy >= -1e-9 and i <= 1e-9)}")
print()
print("Zero-interaction cases arise exactly when one chain has no residue of")
print("positive hydropathy, so its interface sum is identically zero:")
nz = 0
for A, B, i, xy in rows:
    if abs(i) < 1e-9:
        a0 = not any(KD[c] > 0 for c in A)
        b0 = not any(KD[c] > 0 for c in B)
        if a0 or b0:
            nz += 1
print(f"  {nz} of {zero} zero cases explained by an empty interface set")
print()
print("CONCLUSION")
if pos == 0:
    print("  The interaction energy was non-positive in every case tested.")
    print("  It is bounded above by -J_inter X* Y*, so wherever both chains")
    print("  carry hydrophobic residues the quantity is negative as a matter")
    print("  of the functional form, not as a finding about the sequences.")
    print("  Its sign therefore carries no evidence of association; only its")
    print("  magnitude is potentially informative, and that magnitude is set")
    print("  by the hydrophobic content of the two chains.")
else:
    print(f"  {pos} positive cases found; the sign is not forced.")
