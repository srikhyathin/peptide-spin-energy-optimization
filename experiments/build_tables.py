"""Regenerate the Phase 1 table, the matched-budget method comparison (with
parallel tempering) and the parameter-sensitivity table.

Each table is written as LaTeX and CSV to results/tables/. The exact solver is
first re-verified against exhaustive enumeration and the run aborts if a single
case disagrees. Every stochastic method asserts that it never exceeds its
evaluation budget.

Run:  python experiments/build_tables.py
"""
import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pepspin.model import (KD, BASE, Params, weights_of, energy, cbf,      # noqa: E402
                           dp_exact, dp_energy_only, mcsa, urs, aess, gls,
                           verify_dp_against_cbf)
from pepspin.parallel_tempering import parallel_tempering, swap_rate               # noqa: E402

OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

R = 30                  # independent trials
BUDGET = 2000           # Hamiltonian evaluations, identical for every method
SEED0 = 1000

METHODS = {
    "MCSA": mcsa,
    "URS": urs,
    "AESS": aess,
    "GLS": gls,
    "PT": parallel_tempering,
}

# Student-t 97.5th percentile, for the 95% CI
T975 = {9: 2.262, 19: 2.093, 29: 2.045, 49: 2.010, 99: 1.984}


def t_crit(df):
    return T975.get(df, 1.96)


def stability(E):
    """The paper's own rule, Eq. (25)."""
    return "High" if E < -10 else ("Moderate" if E < -5 else "Low")


def run_method(name, w, p, budget=BUDGET, reps=R, ref=None):
    es, ts = [], []
    for r in range(reps):
        t0 = time.perf_counter()
        e, _, ev, _ = METHODS[name](w, p, budget, SEED0 + r)
        ts.append(time.perf_counter() - t0)
        assert ev <= budget, f"{name} overran budget: {ev} > {budget}"
        es.append(e)
    n = len(es)
    mean = sum(es) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in es) / (n - 1)) if n > 1 else 0.0
    ci = t_crit(n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
    rec = (100.0 * sum(1 for x in es if abs(x - ref) < 1e-9) / n
           if ref is not None else float("nan"))
    err = (sum(abs(x - ref) for x in es) / n) if ref is not None else float("nan")
    return dict(method=name, mean=mean, sd=sd, ci95=ci, best=min(es),
                worst=max(es), recovery=rec, abs_err=err,
                runtime=sum(ts) / n)


def csv_out(name, rows):
    if not rows:
        return
    path = OUT / (name + ".csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)


def tex_out(name, caption, label, header, body_rows, colspec, note=None):
    lines = [
        "% Written by experiments/build_tables.py; regenerate rather than edit.",
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{" + caption + "}",
        "\\label{" + label + "}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\renewcommand{\\arraystretch}{1.15}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{" + colspec + "}",
        "\\hline",
        " & ".join("\\textbf{" + h + "}" for h in header) + " \\\\",
        "\\hline",
    ]
    for r in body_rows:
        lines.append(" & ".join(str(c) for c in r) + " \\\\")
        lines.append("\\hline")
    lines += ["\\end{tabular}%", "}"]
    if note:
        lines += ["\\\\[2pt]", "\\footnotesize " + note]
    lines.append("\\end{table}")
    (OUT / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def f(x, nd=3):
    return f"${x:.{nd}f}$" if isinstance(x, float) else str(x)


# =====================================================================
def main():
    print("=" * 74)
    print("0. Re-verifying the exact O(N) solver")
    print("=" * 74)
    ok, tot = verify_dp_against_cbf(cases=400, nmax=12)
    print(f"   DP vs brute force: {ok}/{tot} exact agreement")
    if ok != tot:
        print("   ABORTING: solver disagreement")
        return
    print()

    # -----------------------------------------------------------------
    # M4: Phase 1 table, recomputed consistently
    # -----------------------------------------------------------------
    print("=" * 74)
    print("1. Phase 1 table regenerated")
    print("=" * 74)
    # Padding rule as the paper's own 'Padded Representation' column shows:
    # repeat the last residue to length 5.
    PHASE1 = [("A / AA", "A"), ("V", "V"), ("LW", "LW"), ("DE", "DE"),
              ("IV", "IV"), ("FF", "FF"), ("GG", "GG"), ("KHYA", "KHYA"),
              ("WFPEF", "WFPEF")]

    def pad_repeat(s, n=5):
        return s + s[-1] * (n - len(s)) if len(s) < n else s[:n]

    def pad_alanine(s, n=5):
        return s + "A" * (n - len(s)) if len(s) < n else s[:n]

    rows, tex_rows = [], []
    print(f"   {'input':<8} {'padded':<8} {'E* exact':>10} {'hydro avg':>10} "
          f"{'class':<9} {'alaE*':>9} {'alaHydro':>9}")
    for label, raw in PHASE1:
        padded = pad_repeat(raw)
        w = weights_of(padded)
        e_exact, state = dp_exact(w, BASE)
        e_cbf, _, _ = cbf(w, BASE)
        assert abs(e_exact - e_cbf) < 1e-9
        hyd = sum(w) / len(w)
        # the alanine-padded variant, which is what the paper's Hydro Avg
        # column actually corresponds to
        wa = weights_of(pad_alanine(raw))
        ea, _ = dp_exact(wa, BASE)
        hyda = sum(wa) / len(wa)
        print(f"   {label:<8} {padded:<8} {e_exact:>10.3f} {hyd:>10.3f} "
              f"{stability(e_exact):<9} {ea:>9.3f} {hyda:>9.3f}")
        rows.append(dict(input=label, padded=padded, E_exact=round(e_exact, 4),
                         optimal_state="".join("+" if s > 0 else "-" for s in state),
                         hydro_avg=round(hyd, 4),
                         stability=stability(e_exact),
                         E_if_alanine_padded=round(ea, 4),
                         hydro_avg_if_alanine_padded=round(hyda, 4)))
        tex_rows.append([label, padded, f(e_exact), f(hyd),
                         stability(e_exact), f(hyda)])
    csv_out("phase1_regenerated", rows)
    tex_out("phase1_regenerated",
            "Phase 1 benchmark recomputed. Every value is the exact ground "
            "state of the four-term Hamiltonian, obtained by transfer-matrix "
            "dynamic programming and cross-checked against exhaustive "
            "enumeration. Padding repeats the final residue, matching the "
            "padded representations listed.",
            "tab:phase1_regen",
            ["Input", "Padded", "$E^{*}$", "Hydro.\\ avg.",
             "Stability", "Hydro.\\ avg.\\ (Ala-pad)"],
            tex_rows, "|l|l|c|c|l|c|",
            note="The final column gives the hydrophobicity average obtained "
                 "under alanine padding. The previously reported values "
                 "correspond to this column while the padded representations "
                 "shown correspond to repeat padding; the two were not "
                 "computed under the same rule.")
    cnt = {}
    for r in rows:
        cnt[r["stability"]] = cnt.get(r["stability"], 0) + 1
    print(f"   stability distribution: {cnt}")
    print()

    # -----------------------------------------------------------------
    # M13: method comparison including PT
    # -----------------------------------------------------------------
    print("=" * 74)
    print("2. Method comparison at matched budget, now including Parallel")
    print("   Tempering")
    print("=" * 74)
    for seq in ["KHYTRH", "KHYTRHIKLPI"]:
        w = weights_of(seq)
        n = len(w)
        e_exact, _ = dp_exact(w, BASE)
        t0 = time.perf_counter()
        dp_energy_only(w, BASE)
        dp_ms = (time.perf_counter() - t0) * 1e3
        print(f"\n   {seq}  N={n}  exact E* = {e_exact:.4f}  "
              f"(DP in {dp_ms:.3f} ms)   PT swap rate "
              f"{swap_rate(w, BASE, BUDGET, 7):.3f}")
        rows, tex_rows = [], []
        print(f"   {'method':<7} {'mean':>10} {'sd':>8} {'95% CI':>8} "
              f"{'recovery':>9} {'mean |dE|':>10} {'ms':>8}")
        for m in METHODS:
            r = run_method(m, w, BASE, ref=e_exact)
            rows.append({k: (round(v, 5) if isinstance(v, float) else v)
                         for k, v in r.items()})
            print(f"   {m:<7} {r['mean']:>10.4f} {r['sd']:>8.4f} "
                  f"{r['ci95']:>8.4f} {r['recovery']:>8.1f}% "
                  f"{r['abs_err']:>10.4f} {r['runtime']*1e3:>8.2f}")
            tex_rows.append([m, R, BUDGET, f(r["mean"]), f(r["sd"]),
                             f(r["ci95"]), f"${r['recovery']:.1f}$",
                             f(r["abs_err"])])
        tex_rows.insert(0, ["CBF (exact)", 1, f"$2^{{{n}}}$", f(e_exact),
                            "$0.000$", "$0.000$", "$100.0$", "$0.000$"])
        tex_rows.insert(1, ["DP (exact, $O(N)$)", 1, f"${4*n}$", f(e_exact),
                            "$0.000$", "$0.000$", "$100.0$", "$0.000$"])
        csv_out(f"methods_{seq}", rows)
        tex_out(f"methods_{seq}",
                f"Optimization performance for {seq} ($N={n}$). All stochastic "
                f"methods receive an identical budget of {BUDGET} Hamiltonian "
                f"evaluations over $R={R}$ independent trials. Recovery is the "
                f"percentage of trials reaching the exact ground state. "
                f"Parallel Tempering is included as the standard classical "
                f"baseline.",
                f"tab:methods_{seq.lower()}",
                ["Method", "$R$", "Evals", "Mean $E$", "SD", "95\\% CI",
                 "Recovery (\\%)", "Mean $|\\Delta E|$"],
                tex_rows, "|l|c|c|c|c|c|c|c|")

    # -----------------------------------------------------------------
    # M14: sensitivity
    # -----------------------------------------------------------------
    print()
    print("=" * 74)
    print("3. Parameter sensitivity, exact at every setting")
    print("=" * 74)
    w = weights_of("KHYTRH")
    rows, tex_rows = [], []
    base_e, _ = dp_exact(w, BASE)
    print(f"   {'param':<8} {'scale':>6} {'value':>8} {'E*':>10} "
          f"{'dE vs base':>11}  state")
    for pname, attr in [("$J$", "J"), ("$\\lambda_m$", "lam"),
                        ("$\\alpha$", "alpha")]:
        for sc in [0.8, 0.9, 1.0, 1.1, 1.2]:
            kw = dict(J=BASE.J, lam=BASE.lam, alpha=BASE.alpha)
            kw[attr] = getattr(BASE, attr) * sc
            p = Params(**kw)
            e, st = dp_exact(w, p)
            e_c, _, _ = cbf(w, p)
            assert abs(e - e_c) < 1e-9
            s = "".join("+" if x > 0 else "-" for x in st)
            print(f"   {attr:<8} {sc:>6.1f} {kw[attr]:>8.3f} {e:>10.4f} "
                  f"{e-base_e:>11.4f}  {s}")
            rows.append(dict(param=attr, scale=sc, value=round(kw[attr], 4),
                             E_exact=round(e, 4), delta=round(e - base_e, 4),
                             state=s))
            tex_rows.append([pname, f"${sc:.1f}$", f(kw[attr]), f(e),
                             f(e - base_e), f"\\texttt{{{s}}}"])
    csv_out("sensitivity_khytrh", rows)
    tex_out("sensitivity_khytrh",
            "Parameter sensitivity for KHYTRH. Each coefficient is varied "
            "independently from 80\\% to 120\\% of its baseline value. Every "
            "entry is the exact ground state, computed by dynamic programming "
            "and cross-checked against exhaustive enumeration, so no "
            "sampling error is present.",
            "tab:sensitivity",
            ["Parameter", "Scale", "Value", "$E^{*}$", "$\\Delta E^{*}$",
             "Optimal $\\sigma^{*}$"],
            tex_rows, "|l|c|c|c|c|l|")

    print()
    print("=" * 74)
    print("Written to", OUT)
    for p_ in sorted(OUT.iterdir()):
        print("   ", p_.name)


if __name__ == "__main__":
    main()
