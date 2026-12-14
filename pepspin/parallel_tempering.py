"""Parallel tempering (replica-exchange Monte Carlo) for the peptide spin model.

Reference: K. Hukushima and K. Nemoto, "Exchange Monte Carlo Method and
Application to Spin Glass Simulations", J. Phys. Soc. Jpn. 65(6):1604-1608, 1996.

Budget accounting matches every other method in the package: one Hamiltonian
evaluation is counted per proposed move, and the run stops the moment the
budget is exhausted. Replica swaps cost no evaluations because both replica
energies are already known.

Interface matches pepspin.model:
    parallel_tempering(w, p, budget, seed) -> (best_energy, best_state, evals_used, trace)
"""
import math
import random

from pepspin.model import energy, Params, BASE

N_REPLICAS = 4
T_MIN = 0.05
T_MAX = 8.0
SWAP_INTERVAL = 10          # sweeps between swap attempts


def _ladder(n_rep=N_REPLICAS, tmin=T_MIN, tmax=T_MAX):
    """Geometric temperature ladder: constant ratio gives roughly uniform
    swap acceptance across the ladder."""
    if n_rep == 1:
        return [tmin]
    r = (tmax / tmin) ** (1.0 / (n_rep - 1))
    return [tmin * r ** k for k in range(n_rep)]


def parallel_tempering(w, p: Params = BASE, budget: int = 2000, seed: int = 0,
                       n_rep: int = N_REPLICAS, swap_interval: int = SWAP_INTERVAL,
                       trace: bool = False):
    rng = random.Random(seed)
    n = len(w)
    temps = _ladder(n_rep)

    # independent random start per replica; n_rep evaluations spent here
    states = [[rng.choice((-1, 1)) for _ in range(n)] for _ in range(n_rep)]
    enes = [energy(s, w, p) for s in states]
    evals = n_rep

    bi = min(range(n_rep), key=lambda k: enes[k])
    best_e, best_s = enes[bi], list(states[bi])
    tr = [best_e] if trace else []

    sweep = 0
    n_swap_try = n_swap_ok = 0
    while evals < budget:
        # one Metropolis move in each replica
        for k in range(n_rep):
            if evals >= budget:
                break
            i = rng.randrange(n)
            states[k][i] = -states[k][i]
            e_new = energy(states[k], w, p)
            evals += 1
            d = e_new - enes[k]
            if d <= 0.0 or rng.random() < math.exp(-d / temps[k]):
                enes[k] = e_new
                if e_new < best_e:
                    best_e, best_s = e_new, list(states[k])
            else:
                states[k][i] = -states[k][i]      # reject, undo
            if trace:
                tr.append(best_e)

        sweep += 1
        # replica exchange between adjacent temperatures: costs no evaluations
        if sweep % swap_interval == 0:
            for k in range(n_rep - 1):
                n_swap_try += 1
                arg = (1.0 / temps[k] - 1.0 / temps[k + 1]) * (enes[k] - enes[k + 1])
                if arg >= 0.0 or rng.random() < math.exp(arg):
                    states[k], states[k + 1] = states[k + 1], states[k]
                    enes[k], enes[k + 1] = enes[k + 1], enes[k]
                    n_swap_ok += 1

    return best_e, tuple(best_s), evals, tr


def swap_rate(w, p=BASE, budget=2000, seed=0):
    """Diagnostic: a ladder with a near-zero or near-one swap rate is
    badly tuned and the comparison would be unfair to PT."""
    rng = random.Random(seed)
    n = len(w)
    temps = _ladder()
    states = [[rng.choice((-1, 1)) for _ in range(n)] for _ in range(len(temps))]
    enes = [energy(s, w, p) for s in states]
    evals = len(temps)
    tries = ok = 0
    sweep = 0
    while evals < budget:
        for k in range(len(temps)):
            if evals >= budget:
                break
            i = rng.randrange(n)
            states[k][i] = -states[k][i]
            e_new = energy(states[k], w, p)
            evals += 1
            d = e_new - enes[k]
            if d <= 0.0 or rng.random() < math.exp(-d / temps[k]):
                enes[k] = e_new
            else:
                states[k][i] = -states[k][i]
        sweep += 1
        if sweep % SWAP_INTERVAL == 0:
            for k in range(len(temps) - 1):
                tries += 1
                arg = (1.0 / temps[k] - 1.0 / temps[k + 1]) * (enes[k] - enes[k + 1])
                if arg >= 0.0 or rng.random() < math.exp(arg):
                    states[k], states[k + 1] = states[k + 1], states[k]
                    enes[k], enes[k + 1] = enes[k + 1], enes[k]
                    ok += 1
    return (ok / tries) if tries else float("nan")


if __name__ == "__main__":
    from pepspin.model import weights_of, dp_exact
    print("temperature ladder:", [round(t, 4) for t in _ladder()])
    for seq in ["KHYTRH", "KHYTRHIKLPI", "KLVFFAE"]:
        w = weights_of(seq)
        exact, _ = dp_exact(w, BASE)
        hits = 0
        R = 30
        for r in range(R):
            e, _, ev, _ = parallel_tempering(w, BASE, 2000, 1000 + r)
            assert ev <= 2000, f"budget overrun: {ev}"
            if abs(e - exact) < 1e-9:
                hits += 1
        print(f"  {seq:<12} N={len(w):2d}  exact={exact:9.4f}  "
              f"PT recovery {100*hits/R:5.1f}%  swap rate "
              f"{swap_rate(w, BASE, 2000, 7):.3f}")
