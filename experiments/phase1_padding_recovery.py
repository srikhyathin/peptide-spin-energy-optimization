"""Which padding rule and coefficients reproduce the originally reported Phase 1
values?

Step 1 compares the originally reported hydrophobicity averages with those
obtained under repeat padding and under alanine padding. Step 2 searches a grid
of padding rules, weight scalings and coefficient triples for a configuration
that reproduces the originally reported ground-state energies.

Run:  python experiments/phase1_padding_recovery.py
"""
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import KD, Params, cbf, weights_of            # noqa: E402

# input label -> (published padded representation, published CBF E, published hydro avg)
PUB = [
    ("A / AA", "AAAAA", -3.888, 1.80),
    ("V",      "VVVVV", -6.480, 2.28),
    ("LW",     "LWWWW", -5.400, 1.66),
    ("DE",     "DEEEE", -6.948, -0.32),
    ("IV",     "IVVVV", -8.532, 2.82),
    ("FF",     "FFFFF", -5.688, 2.20),
    ("GG",     "GGGGG", -1.368, 0.92),
    ("KHYA",   "KHYAA", -6.594, -0.96),
    ("WFPEF",  "WFPEF", -5.846, -0.08),
]
RAW = {"A / AA": "A", "V": "V", "LW": "LW", "DE": "DE", "IV": "IV",
       "FF": "FF", "GG": "GG", "KHYA": "KHYA", "WFPEF": "WFPEF"}


def pad_repeat(s, n=5):
    return s + s[-1] * (n - len(s)) if len(s) < n else s[:n]


def pad_alanine(s, n=5):
    return s + "A" * (n - len(s)) if len(s) < n else s[:n]


print("=" * 78)
print("STEP 1  Which padding rule explains the published Hydro Avg column?")
print("=" * 78)
print(f"{'input':<8} {'published':>10} {'repeat-pad':>22} {'alanine-pad':>22}")
print("-" * 78)
ok_rep = ok_ala = 0
for lab, rep, _, hyd in PUB:
    raw = RAW[lab]
    wr = weights_of(pad_repeat(raw))
    wa = weights_of(pad_alanine(raw))
    hr, ha = sum(wr) / 5, sum(wa) / 5
    ok_rep += abs(hr - hyd) < 5e-3
    ok_ala += abs(ha - hyd) < 5e-3
    print(f"{lab:<8} {hyd:>10.2f} {pad_repeat(raw):>8} {hr:>8.2f}"
          f"{'  <--' if abs(hr-hyd)<5e-3 else '     '}"
          f" {pad_alanine(raw):>8} {ha:>8.2f}"
          f"{'  <--' if abs(ha-hyd)<5e-3 else ''}")
print(f"\nmatches: repeat padding {ok_rep}/9, alanine padding {ok_ala}/9")

print()
print("=" * 78)
print("STEP 2  Can the published CBF energies be reproduced?")
print("=" * 78)
print("Searching (padding rule) x (J, lambda_m, alpha) x (weight scaling).")

pads = {"repeat": pad_repeat, "alanine": pad_alanine}
Js = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
alphas = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
scales = [1.0, 0.5, 0.2, 0.1, 1 / 3, 0.25]

best = []
for pname, pf in pads.items():
    seqs = [pf(RAW[lab]) for lab, *_ in PUB]
    targets = [e for _, _, e, _ in PUB]
    for sc in scales:
        Ws = [weights_of(s) * sc for s in seqs]
        for J, lam, al in itertools.product(Js, lams, alphas):
            p = Params(J=J, lam=lam, alpha=al)
            err = 0.0
            worst = 0.0
            for w, tgt in zip(Ws, targets):
                e, _, _ = cbf(w, p)
                d = abs(e - tgt)
                err += d
                worst = max(worst, d)
                if worst > 2.5:          # prune hopeless settings early
                    break
            best.append((err / len(targets), worst, pname, sc, J, lam, al))

best.sort()
print(f"\n{'mean|err|':>10} {'max|err|':>9}  {'padding':<9} {'scale':>6} "
      f"{'J':>5} {'lam':>5} {'alpha':>6}")
print("-" * 70)
for row in best[:8]:
    m, w, pn, sc, J, lam, al = row
    print(f"{m:>10.4f} {w:>9.4f}  {pn:<9} {sc:>6.3f} {J:>5.2f} {lam:>5.2f} "
          f"{al:>6.3f}")

m, w, pn, sc, J, lam, al = best[0]
print()
if w < 1e-3:
    print(f"RECOVERED: padding={pn}, weight scale={sc}, J={J}, lam={lam}, "
          f"alpha={al}")
else:
    print(f"NOT RECOVERED. The closest setting in the searched space leaves a")
    print(f"mean absolute error of {m:.3f} and a worst-case error of {w:.3f}")
    print(f"model-energy units, which is far larger than rounding.")
    print(f"Searched: 2 padding rules x {len(scales)} weight scalings x "
          f"{len(Js)*len(lams)*len(alphas)} coefficient triples "
          f"= {2*len(scales)*len(Js)*len(lams)*len(alphas)} configurations.")

print()
print("=" * 78)
print("STEP 3  Detail for the best candidate")
print("=" * 78)
pf = pads[pn]
print(f"{'input':<8} {'padded':<8} {'published':>10} {'recomputed':>11} {'diff':>8}")
print("-" * 52)
for lab, rep, tgt, _ in PUB:
    wv = weights_of(pf(RAW[lab])) * sc
    e, _, _ = cbf(wv, Params(J=J, lam=lam, alpha=al))
    print(f"{lab:<8} {pf(RAW[lab]):<8} {tgt:>10.3f} {e:>11.3f} {e-tgt:>8.3f}")
