"""Spin model of a peptide and its ground-state solvers.

Contents
  * Kyte-Doolittle hydropathy weights and the four-term Hamiltonian H0
        E(s) = sum_i w_i s_i + J sum_i s_i s_{i+1} + lam sum_i 1[s_i = s_{i+2}]
               - alpha sum_i C_i w_i w_{i+1} s_i s_{i+1},
    with C_i = 1 when w_i > 1 and w_{i+1} > 1, and 0 otherwise.
  * Exhaustive enumeration (CBF): exact, practical only for small N.
  * An exact transfer-matrix dynamic program (DP) returning the ground state
    in time linear in N, valid for any length.
  * Search heuristics, each run under a common budget of Hamiltonian
    evaluations: Monte Carlo simulated annealing (MCSA), uniform random
    sampling (URS), adaptive elite-set search (AESS) and greedy local search
    with random restarts (GLS).
  * An explicit two-chain model with a separate interface term and an unbound
    reference state.

All energies are model energies in arbitrary units.
"""

from __future__ import annotations

import csv
import itertools
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

BASE_SEED = 20261121
TRIALS = 30                 # independent trials per stochastic method
BUDGET = 2000               # Hamiltonian evaluations per trial, ALL methods
CBF_MAX_N = 20              # above this, exhaustive enumeration is not run

# Kyte-Doolittle hydropathy (Kyte & Doolittle 1982). Raw values, no scaling.
KD: Dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


@dataclass(frozen=True)
class Params:
    J: float = 0.5
    lam: float = 0.3
    alpha: float = 0.05


BASE = Params()

# Experimentally characterised amyloid peptides, at natural length, no padding.
PEPTIDES: Dict[str, str] = {
    "Ab16_22":   "KLVFFAE",                                    # 7
    "Ab25_35":   "GSNKGAIIGLM",                                # 11
    "IAPP20_29": "SNNFGAILSS",                                 # 10
    "NAC68_78":  "GAVVTGVTAVA",                                # 11
    "Ab42":      "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA",  # 42
    "aSyn_NAC":  "EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFV",        # 35
    "IAPP":      "KCNTATCATQRLANFLVHSSNNFGAILSSTNVGSNTY",      # 37
}

EXPECTED_LEN = {"Ab16_22": 7, "Ab25_35": 11, "IAPP20_29": 10, "NAC68_78": 11,
                "Ab42": 42, "aSyn_NAC": 35, "IAPP": 37}


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def weights_of(seq: str) -> np.ndarray:
    seq = seq.strip().upper()
    bad = sorted(set(seq) - set(KD))
    if bad:
        raise ValueError(f"invalid residues {bad} in {seq!r}")
    if not seq:
        raise ValueError("empty sequence")
    return np.array([KD[a] for a in seq], dtype=float)


def energy(spins: Sequence[int], w: np.ndarray, p: Params = BASE) -> float:
    """E = sum w_i s_i + J sum s_i s_i+1 + lam sum I(s_i==s_i+2)
           - alpha sum C_i w_i w_i+1 s_i s_i+1 ,   C_i = [w_i>1 and w_i+1>1]."""
    s = np.asarray(spins, dtype=float)
    n = len(s)
    e = float(np.dot(w, s))
    if n >= 2:
        e += p.J * float(np.dot(s[:-1], s[1:]))
        c = ((w[:-1] > 1.0) & (w[1:] > 1.0)).astype(float)
        e -= p.alpha * float(np.sum(c * w[:-1] * w[1:] * s[:-1] * s[1:]))
    if n >= 3:
        e += p.lam * float(np.sum(s[:-2] == s[2:]))
    return e


# --------------------------------------------------------------------------
# Exact solvers
# --------------------------------------------------------------------------

def cbf(w: np.ndarray, p: Params = BASE) -> Tuple[float, Tuple[int, ...], int]:
    """Exhaustive enumeration. Exact, cost O(N 2^N)."""
    n = len(w)
    best_e, best_s = math.inf, None
    for st in itertools.product((-1, 1), repeat=n):
        e = energy(st, w, p)
        if e < best_e:
            best_e, best_s = e, st
    return best_e, best_s, 2 ** n


def dp_exact(w: np.ndarray, p: Params = BASE) -> Tuple[float, Tuple[int, ...]]:
    """Exact ground state by transfer matrix / dynamic programming, O(N).

    Every term of the Hamiltonian spans at most three consecutive residues,
    so carrying the pair (s_{i-1}, s_i) is a sufficient DP state. For this
    Hamiltonian class the ground state therefore needs no exponential search.
    """
    n = len(w)
    S = (-1, 1)

    if n == 1:
        s = -1 if w[0] > 0 else 1
        return w[0] * s, (s,)

    def pair_cost(i: int, a: int, b: int) -> float:
        """Terms introduced when residue i+1 (spin b) follows residue i (spin a)."""
        c = p.J * a * b
        if w[i] > 1.0 and w[i + 1] > 1.0:
            c -= p.alpha * w[i] * w[i + 1] * a * b
        return c

    # cost[(s0, s1)] after placing the first two residues
    cost = {}
    back = {}
    for a in S:
        for b in S:
            cost[(a, b)] = w[0] * a + w[1] * b + pair_cost(0, a, b)
            back[(a, b)] = None

    for i in range(1, n - 1):            # choose spin for residue i+1
        new_cost, new_back = {}, {}
        for a in S:                      # s_{i-1}
            for b in S:                  # s_i
                base = cost[(a, b)]
                for c in S:              # s_{i+1}
                    val = base + w[i + 1] * c + pair_cost(i, b, c)
                    if a == c:
                        val += p.lam
                    key = (b, c)
                    if key not in new_cost or val < new_cost[key]:
                        new_cost[key] = val
                        new_back[key] = (a, b)
        cost, prev_back = new_cost, new_back
        back = {k: (prev_back[k], back) for k in cost}  # chain of pointers

    best_key = min(cost, key=cost.get)
    best_e = cost[best_key]

    # reconstruct
    spins = [best_key[0], best_key[1]]
    node = back[best_key]
    while node is not None:
        (prev_pair, older) = node
        if prev_pair is None:
            break
        spins.insert(0, prev_pair[0])
        node = older.get(prev_pair) if isinstance(older, dict) else None
    spins = spins[-n:] if len(spins) >= n else spins
    return best_e, tuple(spins)


def dp_energy_only(w: np.ndarray, p: Params = BASE) -> float:
    """Ground-state energy by DP. Reconstruction-free, used for sensitivity."""
    n = len(w)
    S = (-1, 1)
    if n == 1:
        return -abs(w[0])

    def pair_cost(i, a, b):
        c = p.J * a * b
        if w[i] > 1.0 and w[i + 1] > 1.0:
            c -= p.alpha * w[i] * w[i + 1] * a * b
        return c

    cost = {(a, b): w[0] * a + w[1] * b + pair_cost(0, a, b)
            for a in S for b in S}
    for i in range(1, n - 1):
        nxt = {}
        for (a, b), base in cost.items():
            for c in S:
                val = base + w[i + 1] * c + pair_cost(i, b, c)
                if a == c:
                    val += p.lam
                key = (b, c)
                if key not in nxt or val < nxt[key]:
                    nxt[key] = val
        cost = nxt
    return min(cost.values())


# --------------------------------------------------------------------------
# Stochastic / heuristic solvers -- identical evaluation budget
# --------------------------------------------------------------------------

def mcsa(w, p, budget, seed, trace=False):
    rng = random.Random(seed)
    n = len(w)
    cur = [rng.choice((-1, 1)) for _ in range(n)]
    cur_e = energy(cur, w, p)
    best_e, best_s = cur_e, list(cur)
    evals = 1
    tr = []
    steps = budget - 1
    for t in range(steps):
        T = max(0.01, 10.0 * (1.0 - t / steps))
        i = rng.randrange(n)
        cur[i] *= -1
        e = energy(cur, w, p)
        evals += 1
        d = e - cur_e
        if d <= 0 or rng.random() < math.exp(-d / T):
            cur_e = e
            if e < best_e:
                best_e, best_s = e, list(cur)
        else:
            cur[i] *= -1
        if trace:
            tr.append(best_e)
    return best_e, tuple(best_s), evals, tr


def urs(w, p, budget, seed):
    rng = random.Random(seed)
    n = len(w)
    best_e, best_s = math.inf, None
    for _ in range(budget):
        s = [rng.choice((-1, 1)) for _ in range(n)]
        e = energy(s, w, p)
        if e < best_e:
            best_e, best_s = e, s
    return best_e, tuple(best_s), budget, []


def aess(w, p, budget, seed, k0=None, m=10, pmax=0.5, pmin=0.02):
    """Adaptive elite-set search (AESS).

    An elite set of the m lowest-energy configurations is maintained. Each
    step perturbs a randomly chosen elite member, flipping every spin with a
    probability that decreases linearly from pmax to pmin, and admits the
    result if it improves on the worst elite member and is not already in the
    set. The initial sample is one tenth of the budget (at least 20)."""
    rng = random.Random(seed)
    n = len(w)
    k0 = k0 if k0 is not None else max(20, budget // 10)
    pool = []
    for _ in range(k0):
        s = tuple(rng.choice((-1, 1)) for _ in range(n))
        pool.append((energy(s, w, p), s))
    evals = k0
    pool.sort(key=lambda x: x[0])
    elite = pool[:m]
    best_e, best_s = elite[0]
    T = max(1, budget - k0)
    for t in range(T):
        pt = pmin + (pmax - pmin) * (1.0 - t / T)
        _, parent = elite[rng.randrange(len(elite))]
        cand = tuple(-v if rng.random() < pt else v for v in parent)
        e = energy(cand, w, p)
        evals += 1
        if e < elite[-1][0] and all(cand != s for _, s in elite):
            elite.append((e, cand))
            elite.sort(key=lambda x: x[0])
            elite = elite[:m]
        if e < best_e:
            best_e, best_s = e, cand
    return best_e, best_s, evals, []


def gls(w, p, budget, seed):
    """Greedy local search with random restarts, single-spin-flip moves."""
    rng = random.Random(seed)
    n = len(w)
    best_e, best_s = math.inf, None
    evals = 0
    while evals < budget:
        cur = [rng.choice((-1, 1)) for _ in range(n)]
        cur_e = energy(cur, w, p)
        evals += 1
        improved = True
        while improved and evals < budget:
            improved = False
            for i in range(n):
                if evals >= budget:
                    break
                cur[i] *= -1
                e = energy(cur, w, p)
                evals += 1
                if e < cur_e - 1e-12:
                    cur_e = e
                    improved = True
                else:
                    cur[i] *= -1
        if cur_e < best_e:
            best_e, best_s = cur_e, tuple(cur)
    return best_e, best_s, evals, []


METHODS = {"MCSA": mcsa, "URS": urs, "AESS": aess, "GLS": gls}


# --------------------------------------------------------------------------
# Explicit two-chain model (genuine bound / unbound reference)
# --------------------------------------------------------------------------

J_INTER = 0.025


def dimer_components(sA, sB, wA, wB, p: Params = BASE, j_inter=J_INTER):
    eA = energy(sA, wA, p)
    eB = energy(sB, wB, p)
    a = np.maximum(np.asarray(wA), 0.0)
    b = np.maximum(np.asarray(wB), 0.0)
    e_inter = -j_inter * float(
        np.dot(a, np.asarray(sA, dtype=float)) *
        np.dot(b, np.asarray(sB, dtype=float))
    )
    return eA, eB, e_inter, eA + eB + e_inter


def dimer_cbf(wA, wB, p: Params = BASE, j_inter=J_INTER):
    nA, nB = len(wA), len(wB)
    best = (math.inf, None, None, None)
    for sA in itertools.product((-1, 1), repeat=nA):
        for sB in itertools.product((-1, 1), repeat=nB):
            eA, eB, ei, tot = dimer_components(sA, sB, wA, wB, p, j_inter)
            if tot < best[0]:
                best = (tot, sA, sB, (eA, eB, ei))
    return best


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

def verify_dp_against_cbf(rng_seed=7, cases=200, nmax=12) -> Tuple[int, int]:
    """DP must reproduce CBF exactly. Without this check the DP claim is empty."""
    rng = random.Random(rng_seed)
    letters = list(KD)
    ok = 0
    for _ in range(cases):
        n = rng.randint(1, nmax)
        seq = "".join(rng.choice(letters) for _ in range(n))
        w = weights_of(seq)
        p = Params(J=rng.choice([0.1, 0.5, 1.0]),
                   lam=rng.choice([0.0, 0.3, 0.9]),
                   alpha=rng.choice([0.0, 0.05, 0.2]))
        e_cbf, _, _ = cbf(w, p)
        e_dp = dp_energy_only(w, p)
        if abs(e_cbf - e_dp) < 1e-9:
            ok += 1
        else:
            print(f"  MISMATCH {seq} {p} cbf={e_cbf:.6f} dp={e_dp:.6f}")
    return ok, cases
