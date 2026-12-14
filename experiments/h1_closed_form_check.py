"""At gamma = 0 the corrected burial formulation H1 decouples across sites and has
the closed form

    E1* = - sum_i max(w_i - c, 0).

This script verifies that identity against exhaustive minimisation over 400
random sequences at five values of the desolvation cost c. It means that, at
gamma = 0, H1 is a thresholded sum of hydropathy and is not an interaction model.

Run:  python experiments/h1_closed_form_check.py
"""
import itertools
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import KD, weights_of          # noqa: E402


def e1_exact(w, c, g):
    n = len(w)
    B = np.array(list(itertools.product((0, 1), repeat=n)), float)
    return float((c * B.sum(1) - B @ w - g * (B[:, :-1] * B[:, 1:]).sum(1)).min())


def closed_form(w, c):
    return -float(np.sum(np.maximum(np.asarray(w) - c, 0.0)))


rng = random.Random(3)
aas = list(KD)
worst = 0.0
for _ in range(400):
    n = rng.randint(1, 10)
    w = weights_of("".join(rng.choice(aas) for _ in range(n)))
    for c in (0.0, 0.5, 1.0, 1.5, 2.0):
        worst = max(worst, abs(e1_exact(w, c, 0.0) - closed_form(w, c)))
print(f"worst |exact - closed form| over 400 sequences x 5 thresholds = {worst:.2e}")
assert worst < 1e-9, "closed form does not match"
print("closed form verified")
