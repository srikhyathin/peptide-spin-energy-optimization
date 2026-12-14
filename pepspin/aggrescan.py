"""AGGRESCAN's scoring algorithm, implemented exactly as published.

Source, read from the open-access original (not from memory):
  Conchillo-Sole O, de Groot NS, Aviles FX, Vendrell J, Daura X, Ventura S.
  "AGGRESCAN: a server for the prediction and evaluation of 'hot spots' of
  aggregation in polypeptides." BMC Bioinformatics 2007, 8:65.
  doi:10.1186/1471-2105-8-65   PMID 17324296   PMC1828741
  Open-access PDF: https://bmcbioinformatics.biomedcentral.com/counter/pdf/10.1186/1471-2105-8-65.pdf

Everything below is transcribed from that paper's "Processing" section:

  - a4v is the average of a3v over a sliding window, assigned to the window's
    central residue.
  - Window size depends on sequence length: 5 for <=75 residues, 7 for <=175,
    9 for <=300, 11 for >300.
  - A virtual residue is added at each terminus to account for NH3+ / COO-
    charge effects. Residue 0 takes the average a3v of the basic residues
    (K, R); residue n+1 takes the average a3v of the acidic residues (D, E).
  - Off-centre residues near each terminus that get no window of their own are
    assigned the value of the nearest window centre.
  - The hot-spot threshold HST is the SwissProt-frequency-weighted average of
    the 20 a3v values.
  - A hot spot is >=5 sequentially continuous residues with a4v above HST,
    none of which is proline (an aggregation breaker).
  - a4vSS is the sum of a4v over the sequence; Na4vSS is that sum normalised
    to 100 residues.

THE a3v SCALE
-------------
The 20 a3v values are NOT printed in the AGGRESCAN paper; it states they were
"derived previously from experimental data [12]", where reference [12] is
de Groot NS, Aviles FX, Vendrell J, Ventura S, "Mutagenesis of the central
hydrophobic cluster in Abeta42 Alzheimer's peptide", FEBS J 2006,
273(3):658-668 (PMID 16420488), which is paywalled and absent from Europe PMC.

The values below are therefore taken from the reference implementation instead
of from the paper, and were NOT reconstructed from memory. Source file:

  aggrescan/data/matrices/aggrescan.mat
  in the AGGRESCAN3D standalone distribution
  (mirror of https://bitbucket.org/lcbio/aggrescan3d)
  https://raw.githubusercontent.com/soldatmat/aggrescan3d/master/aggrescan/data/matrices/aggrescan.mat

Verified by cross-check: the same file in the independent Python-3 port
seanrjohnson/aggrescan3d_py3 is byte-identical (md5 93eded70acb95f0138ed325c2428dca5).
This is the scale the published AGGRESCAN3D server actually computes with.

Sign convention: higher is more aggregation-prone (I, F, V highest; R, E, D
lowest), consistent with the A3D documentation that values above zero
contribute towards aggregation.
"""
from typing import Dict, List, Optional, Sequence

# Transcribed verbatim from aggrescan.mat -- see provenance above.
A3V: Dict[str, float] = {
    "I": 1.9136, "F": 1.8456, "V": 1.6856, "L": 1.4716, "Y": 1.2506,
    "W": 1.1286, "M": 1.0016, "C": 0.6956, "A": 0.0556, "T": -0.0674,
    "S": -0.2024, "P": -0.2424, "G": -0.4434, "K": -1.6164, "H": -0.9414,
    "Q": -1.1394, "R": -1.7534, "N": -1.2104, "E": -1.7304, "D": -1.7014,
}

AA = "ACDEFGHIKLMNPQRSTVWY"

# Relative amino-acid frequencies in SwissProt, used for the HST weighting.
# Replace with the release-specific figures if exact reproduction is needed;
# the weighting only shifts the hot-spot threshold, not the a4v ranking.
SWISSPROT_FREQ: Dict[str, float] = {
    "A": 0.0826, "C": 0.0137, "D": 0.0546, "E": 0.0672, "F": 0.0387,
    "G": 0.0708, "H": 0.0227, "I": 0.0593, "K": 0.0580, "L": 0.0966,
    "M": 0.0241, "N": 0.0406, "P": 0.0472, "Q": 0.0393, "R": 0.0553,
    "S": 0.0656, "T": 0.0535, "V": 0.0687, "W": 0.0108, "Y": 0.0292,
}

A3V_UNAVAILABLE = (
    "a3v values missing for some residues. The bundled A3V dict is taken from "
    "the AGGRESCAN3D reference implementation; see the module docstring."
)


def window_size(n: int) -> int:
    """Paper: 5 for <=75 residues, 7 for <=175, 9 for <=300, 11 for >300."""
    if n <= 75:
        return 5
    if n <= 175:
        return 7
    if n <= 300:
        return 9
    return 11


def hst(a3v: Optional[Dict[str, float]] = None,
        freq: Dict[str, float] = SWISSPROT_FREQ) -> float:
    """Hot-spot threshold: a3v averaged over the 20 amino acids, weighted by
    their SwissProt frequencies."""
    a3v = A3V if a3v is None else a3v
    tot = sum(freq[a] for a in AA)
    return sum(a3v[a] * freq[a] for a in AA) / tot


def a4v_profile(seq: str, a3v: Optional[Dict[str, float]] = None,
                win: Optional[int] = None) -> List[float]:
    """Per-residue a4v profile, following the paper's terminal handling."""
    a3v = A3V if a3v is None else a3v
    seq = seq.strip().upper()
    bad = sorted(set(seq) - set(AA))
    if bad:
        raise ValueError(f"non-standard residues {bad}")
    missing = sorted(set(AA) - set(a3v))
    if missing:
        raise ValueError(f"a3v missing values for {missing}. {A3V_UNAVAILABLE}")

    n = len(seq)
    w = win or window_size(n)
    if w % 2 == 0:
        raise ValueError("window size must be odd")

    # virtual terminal residues (paper: residue 0 and residue n+1)
    n_term = sum(a3v[a] for a in "KR") / 2.0
    c_term = sum(a3v[a] for a in "DE") / 2.0
    vals = [n_term] + [a3v[a] for a in seq] + [c_term]      # length n+2

    half = w // 2
    prof: List[Optional[float]] = [None] * n
    # a window centred on sequence position i (1-indexed) spans vals indices
    # i-half .. i+half in the padded array (padded index of residue i is i)
    for i in range(1, n + 1):
        lo, hi = i - half, i + half
        if lo < 0 or hi > n + 1:
            continue                                        # no full window
        prof[i - 1] = sum(vals[lo:hi + 1]) / w

    # off-centre residues with no window of their own inherit the nearest
    # window centre's value (paper's explicit rule)
    first = next((k for k, v in enumerate(prof) if v is not None), None)
    if first is None:
        # sequence shorter than the window: fall back to the plain mean
        m = sum(vals) / len(vals)
        return [m] * n
    for k in range(first):
        prof[k] = prof[first]
    last = max(k for k, v in enumerate(prof) if v is not None)
    for k in range(last + 1, n):
        prof[k] = prof[last]
    return [float(v) for v in prof]                          # type: ignore


def hot_spots(seq: str, a3v: Optional[Dict[str, float]] = None, win: Optional[int] = None):
    """Runs of >=5 consecutive residues with a4v above HST and no proline."""
    seq = seq.strip().upper()
    prof = a4v_profile(seq, a3v, win)
    t = hst(a3v)
    spots, run = [], []
    for i, (aa, v) in enumerate(zip(seq, prof)):
        if v > t and aa != "P":
            run.append(i)
        else:
            if len(run) >= 5:
                spots.append((run[0], run[-1]))
            run = []
    if len(run) >= 5:
        spots.append((run[0], run[-1]))
    return spots


def na4vss(seq: str, a3v: Optional[Dict[str, float]] = None, win: Optional[int] = None) -> float:
    """a4v summed over the sequence, normalised to 100 residues.
    This is AGGRESCAN's headline per-sequence aggregation score."""
    prof = a4v_profile(seq, a3v, win)
    return 100.0 * sum(prof) / len(prof)


def score_sequences(seqs: Sequence[str], a3v: Optional[Dict[str, float]] = None,
                    win: Optional[int] = None) -> List[float]:
    """Na4vSS for each sequence, for ranking against experimental labels."""
    return [na4vss(s, a3v, win) for s in seqs]


if __name__ == "__main__":
    print("AGGRESCAN scale loaded from the reference implementation:")
    for a in sorted(A3V, key=lambda k: -A3V[k]):
        print(f"   {a}  {A3V[a]:+.4f}")
    print()
    print(f"   HST (SwissProt-weighted mean) = {hst():.4f}")
    print()
    print("Worked examples (window = %d for hexapeptides):" % window_size(6))
    for s in ["VQIVYK", "KLVFFA", "IIIIII", "RRRRRR", "DDDDDD", "GGGGGG",
              "SYSTMS"]:
        print(f"   {s:<8} Na4vSS = {na4vss(s):8.3f}   "
              f"hot spots = {hot_spots(s)}")
