"""External validation against WALTZ-DB: dependence-aware analysis (reported).

Hexapeptides in the benchmark are not independent: many differ from another
sequence in the set by a single substitution. This script therefore

  * groups sequences into connected components of the single-substitution
    (Hamming distance 1) graph;
  * scores the corrected burial formulation H1 by five-fold cross-validation
    whose folds keep each component together, fitting its two parameters inside
    each training fold;
  * bootstraps whole components (4000 draws) for every confidence interval and
    every paired AUC difference; and
  * applies a Holm correction over the eleven pairwise comparisons.

Writes results/auc_component_bootstrap.csv and results/pairwise_holm.csv.

Data: run `python data/fetch_waltzdb.py` first.
Run:  python experiments/external_validation_grouped.py
"""
import csv
import io
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.aggrescan import na4vss                                          # noqa: E402
from pepspin.model import KD                                          # noqa: E402

SRC = ROOT / "data" / "waltzdb_export.csv"


def rankdata_avg(x):
    x = np.asarray(x, float)
    n = len(x)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(n)
    sx = x[o]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def auc(s, y):
    s = np.asarray(s, float)
    y = np.asarray(y, int)
    p = y == 1
    a, b = int(p.sum()), int((~p).sum())
    if a == 0 or b == 0:
        return float("nan")
    r = rankdata_avg(s)
    return (r[p].sum() - a * (a + 1) / 2.0) / (a * b)


def paper_E(W):
    N = W.shape[1]
    S = np.array(list(itertools.product((-1, 1), repeat=N)), float)
    E = S @ W.T
    E = E + 0.5 * (S[:, :-1] * S[:, 1:]).sum(1)[:, None]
    C = (W[:, :-1] > 1.0) & (W[:, 1:] > 1.0)
    E = E - 0.05 * np.einsum("kn,pn->kp", S[:, :-1] * S[:, 1:],
                             C * W[:, :-1] * W[:, 1:])
    E = E + 0.3 * (S[:, :-2] == S[:, 2:]).sum(1)[:, None]
    return E.min(0)


def fixed_E(W, c, g):
    n = W.shape[1]
    B = np.array(list(itertools.product((0, 1), repeat=n)), float)
    return (c * B.sum(1)[None, :] - W @ B.T
            - g * (B[:, :-1] * B[:, 1:]).sum(1)[None, :]).min(1)


# ---- data with the precomputed baseline scores
rec = {}
for r in csv.DictReader(io.open(SRC, encoding="utf-8-sig", errors="replace")):
    s = r["Sequence"].strip().upper()
    lab = r["Classification"].strip()
    if len(s) != 6 or lab not in ("amyloid", "non-amyloid") or set(s) - set(KD):
        continue
    yv = 1 if lab == "amyloid" else 0
    if s in rec:
        if rec[s][0] != yv:
            rec[s] = None
        continue
    rec[s] = (yv, float(r["TANGO"]), float(r["WALTZ"]),
              float(r["PASTA parallel"]))
rec = {k: v for k, v in rec.items() if v is not None}
seqs = sorted(rec)
n = len(seqs)
y = np.array([rec[s][0] for s in seqs], int)
tango = np.array([rec[s][1] for s in seqs])
waltz = np.array([rec[s][2] for s in seqs])
pasta = -np.array([rec[s][3] for s in seqs])
W = np.array([[KD[a] for a in s] for s in seqs], float)
meanKD = W.mean(1)
h0 = -paper_E(W)
agg = np.array([na4vss(s) for s in seqs])

# ---- Hamming-1 components
adj = [[] for _ in range(n)]
for i in range(n):
    for j in range(i + 1, n):
        if sum(1 for u, v in zip(seqs[i], seqs[j]) if u != v) == 1:
            adj[i].append(j)
            adj[j].append(i)
comp = -np.ones(n, int)
cid = 0
for i in range(n):
    if comp[i] >= 0:
        continue
    st = [i]
    comp[i] = cid
    while st:
        u = st.pop()
        for v in adj[u]:
            if comp[v] < 0:
                comp[v] = cid
                st.append(v)
    cid += 1
sizes = np.bincount(comp)

# ---- H1, grouped five-fold CV (parameters fitted inside each training fold)
cs = np.round(np.arange(-1.0, 4.01, 0.25), 3)
gs = np.round(np.arange(0.0, 3.01, 0.25), 3)
rng = np.random.default_rng(3)
load = np.zeros(5)
cf = np.empty(cid, int)
for c_ in sorted(range(cid), key=lambda k: -sizes[k]):
    f = int(np.argmin(load))
    cf[c_] = f
    load[f] += sizes[c_]
fold = cf[comp]
h1 = np.full(n, np.nan)
for k in range(5):
    tr, te = fold != k, fold == k
    best = None
    for c in cs:
        for g in gs:
            a = auc(-fixed_E(W[tr], c, g), y[tr])
            if best is None or a > best[0]:
                best = (a, float(c), float(g))
    h1[te] = -fixed_E(W[te], best[1], best[2])

SC = {"H0": h0, "H1": h1, "meanKD": meanKD, "AGGRESCAN": agg,
      "PASTA": pasta, "TANGO": tango, "WALTZ": waltz}
print(f"n={n}  components={cid}  largest={sizes.max()}")
print("AUC:", {k: round(auc(v, y), 4) for k, v in SC.items()})

members = [np.flatnonzero(comp == c_) for c_ in range(cid)]
B = 4000
r2 = np.random.default_rng(17)
draws = [np.concatenate([members[k] for k in r2.integers(0, cid, cid)])
         for _ in range(B)]

PAIRS = [("H0", "TANGO"), ("H0", "WALTZ"), ("H0", "meanKD"),
         ("H1", "TANGO"), ("H1", "WALTZ"), ("H1", "meanKD"),
         ("PASTA", "H1"), ("PASTA", "H0"), ("H0", "AGGRESCAN"),
         ("H1", "AGGRESCAN"), ("AGGRESCAN", "meanKD")]
res = []
for a, b in PAIRS:
    d = np.array([auc(SC[a][ix], y[ix]) - auc(SC[b][ix], y[ix])
                  for ix in draws])
    d = d[~np.isnan(d)]
    obs = auc(SC[a], y) - auc(SC[b], y)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = max(2.0 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / B)
    res.append([f"{a} - {b}", obs, lo, hi, p])

order = sorted(range(len(res)), key=lambda i: res[i][4])
run = 0.0
holm = {}
for rank, i in enumerate(order):
    run = max(run, min(1.0, (len(res) - rank) * res[i][4]))
    holm[i] = run

print("\ncomponent-resampled paired bootstrap, Holm over 11 comparisons")
print(f"{'comparison':<24} {'dAUC':>8}   95% CI              p       Holm    verdict")
for i, (nm, obs, lo, hi, p) in enumerate(res):
    ok = (lo > 0 or hi < 0) and holm[i] < 0.05
    print(f"{nm:<24} {obs:>+8.4f}  [{lo:+.4f}, {hi:+.4f}]  {p:<7.4f} "
          f"{holm[i]:<7.4f} {'significant' if ok else 'NOT significant'}")


# ---- single-method AUCs with component-resampled intervals, and CSV output
print("\nsingle-method AUC, component-resampled 95% CI")
auc_rows = []
for k, v in SC.items():
    d = np.array([auc(v[ix], y[ix]) for ix in draws])
    d = d[~np.isnan(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    auc_rows.append([k, auc(v, y), lo, hi])
    print(f"  {k:<10} {auc(v, y):.4f}  [{lo:.4f}, {hi:.4f}]")

import csv as _csv
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
with open(OUT / "auc_component_bootstrap.csv", "w", newline="", encoding="utf-8") as fh:
    w = _csv.writer(fh)
    w.writerow(["method", "AUC", "CI_low", "CI_high", "n", "n_amyloid",
                "components", "H1_scoring"])
    for r in auc_rows:
        w.writerow([r[0], f"{r[1]:.4f}", f"{r[2]:.4f}", f"{r[3]:.4f}", n,
                    int(y.sum()), cid,
                    "grouped 5-fold CV" if r[0] == "H1" else ""])
with open(OUT / "pairwise_holm.csv", "w", newline="", encoding="utf-8") as fh:
    w = _csv.writer(fh)
    w.writerow(["comparison", "dAUC", "CI_low", "CI_high", "p_boot",
                "p_Holm", "significant_after_Holm"])
    for i, (nm, obs, lo, hi, p) in enumerate(res):
        ok = (lo > 0 or hi < 0) and holm[i] < 0.05
        w.writerow([nm, f"{obs:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                    f"{p:.4f}", f"{holm[i]:.4f}", "yes" if ok else "no"])
print(f"\nwritten {OUT/'auc_component_bootstrap.csv'} and {OUT/'pairwise_holm.csv'}")
