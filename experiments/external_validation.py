"""External validation against WALTZ-DB: first-pass analysis.

Scores every labelled hexapeptide with the Hamiltonian (exact ground state),
a corrected burial formulation (H1) fitted by five-fold cross-validation, the
mean Kyte-Doolittle hydropathy, AGGRESCAN, and the TANGO, WALTZ and PASTA
scores distributed with the WALTZ-DB export, and reports ROC-AUC against the
experimental amyloid / non-amyloid labels.

Confidence intervals and paired differences here resample individual
sequences, which treats related hexapeptides as independent. That understates
uncertainty on this benchmark; see external_validation_grouped.py, whose
results are the ones to quote.

Data: run `python data/fetch_waltzdb.py` first.
Run:  python experiments/external_validation.py
"""
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import KD, BASE, cbf, dp_exact, weights_of   # noqa: E402

from pepspin.aggrescan import A3V, na4vss, hst as aggrescan_hst   # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


# ------------------------------------------------------------- metrics
def rankdata_avg(x):
    x = np.asarray(x, float)
    n = len(x)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(n, float)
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
    pos = y == 1
    a, b = int(pos.sum()), int((~pos).sum())
    if a == 0 or b == 0:
        return float("nan")
    r = rankdata_avg(s)
    return (r[pos].sum() - a * (a + 1) / 2.0) / (a * b)


def auc_ci(s, y, B=4000, seed=5):
    s = np.asarray(s, float)
    y = np.asarray(y, int)
    ip, ineg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(ip, ip.size, True),
                              rng.choice(ineg, ineg.size, True)])
        out[b] = auc(s[idx], y[idx])
    return tuple(np.percentile(out, [2.5, 97.5]))


def paired(sa, sb, y, B=4000, seed=11):
    y = np.asarray(y, int)
    ip, ineg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(ip, ip.size, True),
                              rng.choice(ineg, ineg.size, True)])
        d[b] = auc(sa[idx], y[idx]) - auc(sb[idx], y[idx])
    obs = auc(sa, y) - auc(sb, y)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, float(lo), float(hi), min(1.0, float(p))


# ------------------------------------------------------- fixed burial model
def fixed_E(W, c, g):
    n = W.shape[1]
    B = np.array(list(itertools.product((0, 1), repeat=n)), float)
    return (c * B.sum(1)[None, :] - W @ B.T
            - g * (B[:, :-1] * B[:, 1:]).sum(1)[None, :]).min(1)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "waltzdb_export.csv")
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig", errors="replace")))

    # keep hexapeptides with a usable label; collapse duplicates, dropping any
    # sequence whose duplicates disagree on the label
    byseq = {}
    conflict = 0
    for r in rows:
        s = r["Sequence"].strip().upper()
        lab = r["Classification"].strip()
        if len(s) != 6 or lab not in ("amyloid", "non-amyloid"):
            continue
        if set(s) - set(KD):
            continue
        y = 1 if lab == "amyloid" else 0
        if s in byseq:
            if byseq[s][0] != y:
                conflict += 1
                byseq[s] = None
            continue
        try:
            byseq[s] = (y, float(r["TANGO"]), float(r["WALTZ"]),
                        float(r["PASTA parallel"]),
                        float(r["PASTA antiparallel"]))
        except (ValueError, KeyError):
            continue
    byseq = {k: v for k, v in byseq.items() if v is not None}

    seqs = sorted(byseq)
    y = np.array([byseq[s][0] for s in seqs], int)
    tango = np.array([byseq[s][1] for s in seqs], float)
    waltz = np.array([byseq[s][2] for s in seqs], float)
    pasta_p = np.array([byseq[s][3] for s in seqs], float)
    pasta_a = np.array([byseq[s][4] for s in seqs], float)

    print(f"source: {Path(src).name}")
    print(f"unique labelled hexapeptides: {len(seqs)}   "
          f"amyloid {int(y.sum())}   non-amyloid {int((y == 0).sum())}")
    print(f"label conflicts among duplicates (dropped): {conflict}\n")

    W = np.array([[KD[a] for a in s] for s in seqs], float)

    # exact ground state of the paper's Hamiltonian, two independent solvers
    E = np.empty(len(seqs))
    mism = 0
    for i, s in enumerate(seqs):
        w = weights_of(s)
        e_dp, _ = dp_exact(w, BASE)
        e_cbf, _, _ = cbf(w, BASE)
        if abs(e_dp - e_cbf) > 1e-9:
            mism += 1
        E[i] = e_dp
    print(f"exactness: DP vs full 2^6 enumeration on all {len(seqs)} "
          f"peptides -> {len(seqs)-mism}/{len(seqs)} agree\n")

    # fixed burial model, grouped 5-fold CV so c and gamma never see the fold
    cs = np.round(np.arange(-1.0, 4.01, 0.25), 3)
    gs = np.round(np.arange(0.0, 3.01, 0.25), 3)
    rng = np.random.default_rng(3)
    fold = np.empty(len(seqs), int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % 5
    oof = np.full(len(seqs), np.nan)
    picks = []
    for k in range(5):
        tr, te = fold != k, fold == k
        best = None
        for c in cs:
            for g in gs:
                a = auc(-fixed_E(W[tr], c, g), y[tr])
                if best is None or a > best[0]:
                    best = (a, float(c), float(g))
        picks.append((k, best[1], best[2]))
        oof[te] = -fixed_E(W[te], best[1], best[2])
    assert not np.isnan(oof).any()
    print("fixed burial model, grouped 5-fold CV picks (c, gamma):",
          [(p[1], p[2]) for p in picks], "\n")

    aggr = np.array([na4vss(s) for s in seqs], float)
    print(f"AGGRESCAN: a3v scale from the reference implementation, "
          f"HST = {aggrescan_hst():.4f}, window = 5 for hexapeptides\n")

    scores = {
        "AGGRESCAN Na4vSS": aggr,
        "TANGO": tango,
        "WALTZ": waltz,
        "PASTA parallel": -pasta_p,
        "PASTA antiparallel": -pasta_a,
        "mean KD hydropathy": W.mean(1),
        "paper's Hamiltonian, -E*": -E,
        "fixed burial model (out-of-fold)": oof,
    }

    # --- how much of each score column is a single repeated value? A column
    # that is mostly one value cannot rank, and its AUC is tie-dominated.
    print("=" * 84)
    print("Tie diagnostic: a tool that emits one value for most inputs cannot")
    print("rank them, so its AUC must be read with this in mind.")
    print("=" * 84)
    print(f"{'score':<36} {'distinct':>9} {'% at mode':>10}  note")
    print("-" * 84)
    for name, v in scores.items():
        vals, cnt = np.unique(v, return_counts=True)
        frac = 100.0 * cnt.max() / len(v)
        note = ""
        if frac > 50:
            mode = vals[cnt.argmax()]
            n_at = int(cnt.max())
            amy = int((y[v == mode] == 1).sum())
            note = (f"mode={mode:g} for {n_at} seqs, {100*amy/n_at:.0f}% amyloid "
                    f"vs {100*y.mean():.0f}% base")
        print(f"{name:<36} {len(vals):>9} {frac:>9.1f}%  {note}")
    print()

    print("=" * 84)
    print("ROC-AUC against the experimental amyloid / non-amyloid labels")
    print("=" * 84)
    print(f"{'method':<36} {'AUC':>7}   95% CI")
    print("-" * 84)
    ranked = sorted(scores.items(), key=lambda kv: -auc(kv[1], y))
    rows_out = []
    for name, v in ranked:
        a = auc(v, y)
        lo, hi = auc_ci(v, y)
        print(f"{name:<36} {a:>7.4f}   [{lo:.4f}, {hi:.4f}]")
        rows_out.append(dict(method=name, n=len(seqs), n_amyloid=int(y.sum()),
                             AUC=round(a, 4), CI_low=round(lo, 4),
                             CI_high=round(hi, 4)))

    with open(OUT / "auc_independent_resampling.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    print("\n" + "=" * 84)
    print("Paired comparisons (bootstrap on the AUC difference)")
    print("=" * 84)
    print(f"{'comparison':<62} {'dAUC':>8}  95% CI              p")
    print("-" * 100)
    pairs = [
        ("paper's Hamiltonian, -E*", "TANGO"),
        ("paper's Hamiltonian, -E*", "WALTZ"),
        ("paper's Hamiltonian, -E*", "mean KD hydropathy"),
        ("fixed burial model (out-of-fold)", "TANGO"),
        ("fixed burial model (out-of-fold)", "WALTZ"),
        ("fixed burial model (out-of-fold)", "mean KD hydropathy"),
        ("PASTA parallel", "fixed burial model (out-of-fold)"),
        ("PASTA parallel", "paper's Hamiltonian, -E*"),
        ("paper's Hamiltonian, -E*", "AGGRESCAN Na4vSS"),
        ("fixed burial model (out-of-fold)", "AGGRESCAN Na4vSS"),
        ("AGGRESCAN Na4vSS", "mean KD hydropathy"),
    ]
    for a, b in pairs:
        obs, lo, hi, p = paired(scores[a], scores[b], y)
        tag = "significant" if lo > 0 or hi < 0 else "NOT significant"
        print(f"{a + '  -  ' + b:<62} {obs:>+8.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]  p={p:.4f}  {tag}")

    print(f"\nwritten: {OUT / 'auc_independent_resampling.csv'}")


if __name__ == "__main__":
    main()
