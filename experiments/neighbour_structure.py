"""How related are the benchmark's hexapeptides, and does cross-validation hold up
when related sequences are kept together?

Reports (1) how many sequences have a single-substitution neighbour in the set
and the size of the connected components that result, and (2) the AUC of the
corrected burial formulation H1 under random stratified folds versus folds that
keep each component together.

Data: run `python data/fetch_waltzdb.py` first.
Run:  python experiments/neighbour_structure.py
"""
import csv
import io
import itertools
import re
import sys
from pathlib import Path

import numpy as np

KD = {"I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
      "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
      "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9,
      "R": -4.5}
ROOT = Path(__file__).resolve().parents[1]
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


def fixed_E(W, c, g):
    n = W.shape[1]
    B = np.array(list(itertools.product((0, 1), repeat=n)), float)
    return (c * B.sum(1)[None, :] - W @ B.T
            - g * (B[:, :-1] * B[:, 1:]).sum(1)[None, :]).min(1)


# ---------------------------------------------------------------- data
byseq = {}
for r in csv.DictReader(io.open(SRC, encoding="utf-8-sig", errors="replace")):
    s = r["Sequence"].strip().upper()
    lab = r["Classification"].strip()
    if len(s) != 6 or lab not in ("amyloid", "non-amyloid") or set(s) - set(KD):
        continue
    y = 1 if lab == "amyloid" else 0
    if s in byseq:
        if byseq[s] != y:
            byseq[s] = None
        continue
    byseq[s] = y
byseq = {k: v for k, v in byseq.items() if v is not None}
seqs = sorted(byseq)
y = np.array([byseq[s] for s in seqs], int)
n = len(seqs)
print(f"unique labelled hexapeptides: {n} (amyloid {int(y.sum())})")

# ---------------------------------------------------------------- 1. neighbours
def ham(a, b):
    return sum(1 for u, v in zip(a, b) if u != v)


adj = [[] for _ in range(n)]
for i in range(n):
    for j in range(i + 1, n):
        if ham(seqs[i], seqs[j]) == 1:
            adj[i].append(j)
            adj[j].append(i)
has_nb = sum(1 for a in adj if a)
print(f"\n1. sequences with at least one single-substitution neighbour: "
      f"{has_nb}/{n} ({100*has_nb/n:.1f}%)")

comp = [-1] * n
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
comp = np.array(comp)
sizes = np.bincount(comp)
print(f"   Hamming-1 connected components: {cid}; sizes: largest "
      f"{sizes.max()}, singletons {int((sizes == 1).sum())}, "
      f"median {int(np.median(sizes))}")
# a neighbour pair with the SAME label vs different labels
same = diff = 0
for i in range(n):
    for j in adj[i]:
        if j > i:
            if y[i] == y[j]:
                same += 1
            else:
                diff += 1
print(f"   one-substitution neighbour pairs: {same + diff} "
      f"({same} same label, {diff} different)")

# ---------------------------------------------------------------- 2. CV
W = np.array([[KD[a] for a in s] for s in seqs], float)
meanKD = W.mean(1)
cs = np.round(np.arange(-1.0, 4.01, 0.25), 3)
gs = np.round(np.arange(0.0, 3.01, 0.25), 3)


def cv_oof(fold):
    oof = np.full(n, np.nan)
    picks = []
    for k in range(5):
        tr, te = fold != k, fold == k
        best = None
        for c in cs:
            for g in gs:
                a = auc(-fixed_E(W[tr], c, g), y[tr])
                if best is None or a > best[0]:
                    best = (a, float(c), float(g))
        picks.append((best[1], best[2]))
        oof[te] = -fixed_E(W[te], best[1], best[2])
    return oof, picks


rng = np.random.default_rng(3)
# (a) the protocol used in the manuscript: stratified random folds
fold_rand = np.empty(n, int)
for cls in (0, 1):
    idx = np.flatnonzero(y == cls)
    rng.shuffle(idx)
    fold_rand[idx] = np.arange(len(idx)) % 5
oof_r, picks_r = cv_oof(fold_rand)

# (b) grouped folds: whole components kept together, balanced by size
order = rng.permutation(cid)
load = np.zeros(5)
comp_fold = np.empty(cid, int)
for c_ in sorted(range(cid), key=lambda k: -sizes[k]):
    f = int(np.argmin(load))
    comp_fold[c_] = f
    load[f] += sizes[c_]
fold_grp = comp_fold[comp]
oof_g, picks_g = cv_oof(fold_grp)

print(f"\n2. cross-validation, H1 (c, gamma chosen inside each training fold)")
print(f"   random stratified folds : AUC {auc(oof_r, y):.4f}   picks {picks_r}")
print(f"   grouped (Hamming-1)     : AUC {auc(oof_g, y):.4f}   picks {picks_g}")
print(f"   fold sizes (grouped)    : {np.bincount(fold_grp).tolist()}")
print(f"   mean KD hydropathy      : AUC {auc(meanKD, y):.4f}")


def cluster_boot_diff(sa, sb, B=4000, seed=17):
    """95% CI and bootstrap p for AUC(a)-AUC(b), resampling whole
    components so that near-identical sequences stay together."""
    r2 = np.random.default_rng(seed)
    members = [np.flatnonzero(comp == c_) for c_ in range(cid)]
    d = np.empty(B)
    for b in range(B):
        pick = r2.integers(0, cid, cid)
        idx = np.concatenate([members[k] for k in pick])
        d[b] = auc(sa[idx], y[idx]) - auc(sb[idx], y[idx])
    d = d[~np.isnan(d)]
    obs = auc(sa, y) - auc(sb, y)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, lo, hi, min(1.0, p)


print("\n   component-resampled paired bootstrap (4000 draws):")
for name, sa, sb in [("H1 grouped-CV - mean KD", oof_g, meanKD)]:
    o, lo, hi, p = cluster_boot_diff(sa, sb)
    print(f"   {name:<28} dAUC {o:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
