"""Correctness tests for the peptide spin-model package.

Run:  python -m pytest tests -q        (or:  python tests/test_all.py)

Each test asserts a property that should hold if the implementation is right;
none is a smoke test.
"""
import itertools
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pepspin.model import (KD, BASE, Params, cbf, dp_exact, dp_energy_only,   # noqa: E402
                           energy, weights_of, mcsa, urs, aess, gls,
                           dimer_cbf, dimer_components, J_INTER)
from pepspin.parallel_tempering import parallel_tempering                             # noqa: E402
from pepspin.aggrescan import A3V, AA, na4vss, window_size, hst                       # noqa: E402

def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    assert cond, msg


# ---------------------------------------------------------------- model
def test_energy_matches_definition():
    """energy() must equal Equation (4) written out termwise."""
    rng = random.Random(1)
    worst = 0.0
    for _ in range(200):
        n = rng.randint(1, 9)
        seq = "".join(rng.choice(list(KD)) for _ in range(n))
        w = weights_of(seq)
        s = [rng.choice((-1, 1)) for _ in range(n)]
        ref = sum(w[i] * s[i] for i in range(n))
        ref += BASE.J * sum(s[i] * s[i + 1] for i in range(n - 1))
        ref += BASE.lam * sum(1.0 for i in range(n - 2) if s[i] == s[i + 2])
        ref -= BASE.alpha * sum(w[i] * w[i + 1] * s[i] * s[i + 1]
                                for i in range(n - 1)
                                if w[i] > 1.0 and w[i + 1] > 1.0)
        worst = max(worst, abs(ref - energy(s, w, BASE)))
    check(worst < 1e-9, f"energy() matches the written Hamiltonian "
                        f"(worst |diff| = {worst:.2e})")


def test_dp_equals_enumeration():
    """The O(N) solver must equal exhaustive enumeration, including under
    randomised coefficients."""
    rng = random.Random(7)
    bad = 0
    for _ in range(300):
        n = rng.randint(1, 11)
        seq = "".join(rng.choice(list(KD)) for _ in range(n))
        w = weights_of(seq)
        p = Params(J=rng.choice([0.0, 0.1, 0.5, 1.0]),
                   lam=rng.choice([0.0, 0.3, 0.9]),
                   alpha=rng.choice([0.0, 0.05, 0.2]))
        if abs(cbf(w, p)[0] - dp_energy_only(w, p)) > 1e-9:
            bad += 1
    check(bad == 0, f"DP equals enumeration on 300 randomised cases "
                    f"({bad} mismatches)")


def test_dp_state_is_optimal():
    """The configuration returned by the solver must actually attain E*."""
    worst = 0.0
    for seq in ["KHYTRH", "IKLPI", "KLVFFAE", "WFPEF", "GGAAA"]:
        w = weights_of(seq)
        e, st = dp_exact(w, BASE)
        worst = max(worst, abs(energy(st, w, BASE) - e))
    check(worst < 1e-9, f"traceback configuration attains E* "
                        f"(worst |diff| = {worst:.2e})")


def test_dp_is_linear():
    """Runtime must grow about linearly, not exponentially."""
    import time
    seq = "KHYTRHIKLPIMAHIVLK" * 20
    ts = []
    for n in (50, 100, 200, 400):
        w = weights_of(seq[:n])
        t0 = time.perf_counter()
        for _ in range(20):
            dp_energy_only(w, BASE)
        ts.append((time.perf_counter() - t0) / 20)
    ratio = ts[-1] / ts[0]
    check(ratio < 16, f"runtime ratio N=400 vs N=50 is {ratio:.1f}x "
                      f"(linear would be ~8x, exponential astronomically more)")


# ---------------------------------------------------------------- budgets
def test_budgets_respected():
    """No search method may exceed its evaluation budget."""
    w = weights_of("KHYTRHIKLPI")
    over = []
    for name, fn in [("MCSA", mcsa), ("URS", urs), ("AESS", aess),
                     ("GLS", gls), ("PT", parallel_tempering)]:
        for seed in range(5):
            res = fn(w, BASE, 500, seed)
            ev = res[2] if isinstance(res, tuple) else 500
            if ev > 500:
                over.append((name, ev))
    check(not over, f"all methods stay within budget ({over})")


def test_searches_never_beat_the_exact_optimum():
    """A heuristic may tie the exact optimum but must never go below it."""
    bad = []
    for seq in ["KHYTRH", "KLVFFAE", "KHYTRHIKLPI"]:
        w = weights_of(seq)
        e_star, _ = dp_exact(w, BASE)
        for name, fn in [("MCSA", mcsa), ("URS", urs), ("AESS", aess),
                         ("GLS", gls), ("PT", parallel_tempering)]:
            for seed in range(5):
                e = fn(w, BASE, 800, seed)[0]
                if e < e_star - 1e-9:
                    bad.append((seq, name, e, e_star))
    check(not bad, f"no search undercuts the exact ground state ({bad})")


# ---------------------------------------------------------------- dimer
def test_dimer_reduces_to_unbound():
    """At zero coupling the two-chain model must equal the unbound
    reference exactly."""
    wA, wB = weights_of("KHYTRH"), weights_of("IKLPI")
    tot, _, _, _ = dimer_cbf(wA, wB, BASE, 0.0)
    unb = dp_exact(wA, BASE)[0] + dp_exact(wB, BASE)[0]
    check(abs(tot - unb) < 1e-9,
          f"dimer at J_inter=0 equals E*_A + E*_B ({tot:.6f} vs {unb:.6f})")


def test_interface_needs_hydrophobic_residues():
    """A chain with no positive-hydropathy residue cannot form an interface."""
    wA, wB = weights_of("KHYTRH"), weights_of("IKLPI")
    tot, _, _, _ = dimer_cbf(wA, wB, BASE, J_INTER)
    unb = dp_exact(wA, BASE)[0] + dp_exact(wB, BASE)[0]
    check(abs(tot - unb) < 1e-9,
          "KHYTRH has no w>0 residue, so its interaction energy is exactly 0")


def test_concatenation_is_not_binding():
    """The concatenation construction gives a positive difference, i.e. it
    cannot represent association."""
    pos = []
    for A, B in [("KHYA", "MAHI"), ("KLVFFAE", "KLVFFAE")]:
        wA, wB = weights_of(A), weights_of(B)
        unb = dp_exact(wA, BASE)[0] + dp_exact(wB, BASE)[0]
        econ = dp_exact(weights_of(A + B), BASE)[0]
        pos.append(econ - unb > 0)
    check(all(pos), "concatenation yields a positive (unbinding) difference")


# ---------------------------------------------------------------- aggrescan
def test_aggrescan_scale_complete():
    check(set(A3V) == set(AA) and len(A3V) == 20,
          "AGGRESCAN a3v scale covers all 20 residues")
    check(window_size(6) == 5 and window_size(100) == 7
          and window_size(200) == 9 and window_size(400) == 11,
          "AGGRESCAN window sizes follow the published rule")


def test_aggrescan_ranks_sensibly():
    """Hydrophobic homopolymers must score above charged ones."""
    hi = na4vss("IIIIII")
    lo = na4vss("RRRRRR")
    check(hi > 0 > lo, f"Na4vSS ranks poly-I above poly-R ({hi:.1f} vs {lo:.1f})")


if __name__ == "__main__":
    print("peptide spin-model test suite\n")
    for fn in [test_energy_matches_definition, test_dp_equals_enumeration,
               test_dp_state_is_optimal, test_dp_is_linear,
               test_budgets_respected,
               test_searches_never_beat_the_exact_optimum,
               test_dimer_reduces_to_unbound,
               test_interface_needs_hydrophobic_residues,
               test_concatenation_is_not_binding,
               test_aggrescan_scale_complete, test_aggrescan_ranks_sensibly]:
        fn()
    print()
    print("all tests passed")
