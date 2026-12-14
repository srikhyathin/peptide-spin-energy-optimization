# Peptide Spin-Energy Optimization

A classical, CPU-only framework for ranking peptides by aggregation risk with a cheap Ising-type spin model, together with an **exact linear-time solver**, matched-budget stochastic baselines, a two-chain interface model, and an external benchmark on WALTZ-DB.

![Python](https://img.shields.io/badge/tested%20on%20python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CPU only](https://img.shields.io/badge/hardware-CPU%20only-lightgrey)
![Tests](https://img.shields.io/badge/tests-11%20passing-brightgreen)

---

## Overview

Each residue of a peptide is assigned a binary spin (exposed / buried, or aggregation-prone / not). The energy of a spin configuration combines a per-residue hydropathy field with nearest-neighbour and next-nearest-neighbour couplings. Finding the minimum-energy configuration is a one-dimensional Ising problem, so it can be solved **exactly in Θ(N)** with a transfer-matrix dynamic program rather than searched for heuristically.

This repository provides:

- an exact transfer-matrix DP solver, verified against brute-force enumeration;
- five stochastic search methods compared at an identical evaluation budget (MCSA, URS, AESS, GLS, parallel tempering);
- a two-chain (dimer) interface model with a sign-constrained interaction term;
- natural-length analysis of real amyloid-related peptides (Aβ, α-synuclein, IAPP);
- an external validation on 1,399 labelled hexapeptides from WALTZ-DB against AGGRESCAN, PASTA, WALTZ and TANGO, using dependence-aware statistics;
- scripts that regenerate every table, figure and CSV, and a test suite.

## Main findings

All numbers below are reproduced by the scripts in `experiments/` (see [Reproducing results](#reproducing-results)).

**Optimisation.** The exact DP returns the global minimum at every length tested and agrees with brute force on all instances small enough to enumerate. Stochastic search is therefore useful only as a comparison, not as the primary solver.

**Two-sequence model.** The interface interaction is non-positive by construction (0 of 120 random pairs had a positive value). Example dimer interaction energies: 0.000, −0.369 and −5.929.

**External validation (WALTZ-DB, 1,399 unique hexapeptides, 507 amyloid).** AUC with a component-resampled bootstrap (4,000 draws):

| Predictor | AUC |
|---|---|
| AGGRESCAN | 0.8475 |
| PASTA | 0.8470 |
| H1 (grouped 5-fold CV) | 0.8149 |
| Mean Kyte–Doolittle hydropathy | 0.8133 |
| WALTZ | 0.7268 |
| H0 (exact ground-state energy) | 0.7265 |
| TANGO | 0.6392 |

Differences that survive Holm correction over 11 comparisons: H0 > TANGO (+0.087), H0 < AGGRESCAN and H0 < PASTA (−0.121), H1 > TANGO (+0.176), AGGRESCAN > mean hydropathy (+0.034). Differences that do **not** survive: H0 vs mean hydropathy, and H1 vs mean hydropathy, WALTZ, PASTA or AGGRESCAN. In short, the spin model is competitive with simple hydropathy baselines but does not beat the established aggregation predictors.

## Model

**H0 – four-term Hamiltonian** for spins sᵢ ∈ {−1, +1} and Kyte–Doolittle weights wᵢ:

```
E(s) = Σ wᵢ sᵢ  +  J Σ sᵢ sᵢ₊₁  +  λ Σ 1[sᵢ = sᵢ₊₂]  −  α Σ Cᵢ wᵢ wᵢ₊₁ sᵢ sᵢ₊₁
```

with Cᵢ = 1 iff wᵢ > 1 and wᵢ₊₁ > 1; defaults J = 0.5, λ = 0.3, α = 0.05.

**H1 – burial formulation** for bᵢ ∈ {0, 1}:

```
E1(b) = Σ (c − wᵢ) bᵢ  −  γ Σ bᵢ bᵢ₊₁
```

At γ = 0 this reduces to −Σ max(wᵢ − c, 0), a thresholded hydropathy sum (checked by `experiments/h1_closed_form_check.py`).

**Two-chain interface model:**

```
E_AB = E(s_A) + E(s_B) − J_inter · (Σ max(w_A, 0) s_A) · (Σ max(w_B, 0) s_B),   J_inter = 0.025
```

**Exact solver.** Because every term couples at most positions i, i+1, i+2, the state of a transfer matrix is the pair of the last two spins (4 states). A forward pass with back-pointers gives the global minimum and a minimising configuration in Θ(N) time and memory.

**Search baselines** (matched evaluation budget): Monte-Carlo simulated annealing (MCSA), uniform random sampling (URS), adaptive exploration-sampling search (AESS), greedy local search (GLS), and parallel tempering (Hukushima & Nemoto).

![Framework architecture](docs/architecture.png)

## Repository layout

```
pepspin/                    importable package
  model.py                  Hamiltonians, exact DP, search methods, two-chain model
  parallel_tempering.py     replica-exchange baseline
  aggrescan.py              AGGRESCAN a3v scale and scoring
experiments/                one script per analysis (outputs go to results/)
figures/                    figure scripts
tests/test_all.py           11 tests (DP vs brute force, symmetries, sign checks, ...)
data/                       UniProt FASTA files, WALTZ-DB fetch script
results/                    committed CSV outputs of the analyses
docs/                       documentation images
```

## Installation

Tested on Python 3.12. No GPU is required.

```bash
git clone https://github.com/srikhyathin/peptide-spin-energy-optimization.git
cd peptide-spin-energy-optimization
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pytest                 # optional, for the tests
```

## Quick start

```python
from pepspin.model import weights_of, dp_exact, mcsa, BASE

w = weights_of("KLVFFA")                 # Kyte-Doolittle weights
energy, spins = dp_exact(w, BASE)        # exact global minimum, Theta(N)
print(energy, spins)

best_e, best_spins, *_ = mcsa(w, BASE, 1000, 0)   # stochastic baseline (budget=1000, seed=0)
```

Run the tests:

```bash
python -m pytest tests -q
```

## Reproducing results

Fetch the external dataset first (checksum-verified):

```bash
python data/fetch_waltzdb.py
```

| Output | Script |
|---|---|
| Exact vs heuristic energies, Phase-1 sequences | `experiments/phase1_exact_energies.py`, `experiments/phase1_padding_recovery.py` |
| Hamiltonian analysis | `experiments/hamiltonian_analysis.py` |
| H1 closed form | `experiments/h1_closed_form_check.py` |
| Two-chain dimer and natural-length peptides | `experiments/two_chain_and_natural_length.py` |
| Interaction-sign check | `experiments/interaction_sign_check.py` |
| WALTZ-DB neighbour structure | `experiments/neighbour_structure.py` |
| WALTZ-DB AUC, independent resampling | `experiments/external_validation.py` |
| WALTZ-DB AUC, component bootstrap + Holm (reported analysis) | `experiments/external_validation_grouped.py` |
| LaTeX tables | `experiments/build_tables.py` |
| Figures | `figures/make_*.py` |

Seeds are fixed in the scripts. Everything runs on a laptop CPU; the bootstrap analysis is the longest step.

## Statistical methodology

- **Unique sequences.** Duplicates in WALTZ-DB are collapsed to 1,399 labelled hexapeptides.
- **Dependence.** 44.9% of peptides have a single-substitution neighbour; Hamming-1 connected components (878) are the resampling unit, so confidence intervals are not inflated by near-duplicate peptides.
- **H1** is evaluated with grouped 5-fold cross-validation (folds respect components); the random-fold AUC (0.828) is reported only for contrast.
- **Multiple comparisons.** Holm correction over 11 pairwise comparisons.
- **Zeros.** 86.1% of TANGO and 62.3% of WALTZ scores are exactly zero, which limits their AUC resolution.

## Limitations

- The model is a coarse one-dimensional abstraction with a single hydropathy scale; it does not represent side-chain packing, secondary structure or solvent.
- On WALTZ-DB it does not outperform AGGRESCAN or PASTA.
- The dimer interaction is sign-constrained by construction, so a negative interaction energy is an assumption of the model, not evidence of binding.
- Validation is on hexapeptides; natural-length results are illustrative and not experimentally validated here.
- The AGGRESCAN a3v propensity scale is not tabulated in the original AGGRESCAN paper; the values used here come from the AGGRESCAN3D reference implementation (Zambrano et al., 2015), which uses the same scale.

## Data and licences

- Code: MIT (see `LICENSE`).
- UniProt FASTA files in `data/uniprot/`: CC BY 4.0.
- WALTZ-DB is **not** redistributed here; `data/fetch_waltzdb.py` downloads it and verifies SHA-256. Use is subject to the WALTZ-DB maintainers' terms. See `data/README.md`.

## References

- Kyte, J. & Doolittle, R. F. A simple method for displaying the hydropathic character of a protein. *J. Mol. Biol.* 157, 105–132 (1982).
- Louros, N. et al. WALTZ-DB 2.0: an updated database containing structural information of experimentally determined amyloid-forming peptides. *Nucleic Acids Res.* 48, D389–D393 (2020).
- Conchillo-Solé, O. et al. AGGRESCAN: a server for the prediction and evaluation of "hot spots" of aggregation in polypeptides. *BMC Bioinformatics* 8, 65 (2007).
- Fernandez-Escamilla, A.-M. et al. Prediction of sequence-dependent and mutational effects on the aggregation of peptides and proteins. *Nat. Biotechnol.* 22, 1302–1306 (2004). (TANGO)
- Maurer-Stroh, S. et al. Exploring the sequence determinants of amyloid structure using position-specific scoring matrices. *Nat. Methods* 7, 237–242 (2010). (WALTZ)
- Trovato, A., Seno, F. & Tosatto, S. C. E. The PASTA server for protein aggregation prediction. *Protein Eng. Des. Sel.* 20, 521–523 (2007).
- Hukushima, K. & Nemoto, K. Exchange Monte Carlo method and application to spin glass simulations. *J. Phys. Soc. Jpn.* 65, 1604–1608 (1996).
- Zambrano, R. et al. AGGRESCAN3D (A3D): server for prediction of aggregation properties of protein structures. *Nucleic Acids Res.* 43, W306–W313 (2015).
- The UniProt Consortium. UniProt: the Universal Protein Knowledgebase. *Nucleic Acids Res.*

## License

Released under the [MIT License](LICENSE).
