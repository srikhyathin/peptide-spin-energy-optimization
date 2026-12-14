"""Derive the four named peptides from UniProt records and check each against its
published numbering.

  Abeta(16-22) KLVFFAE   APP P05067, Abeta starts at APP residue 672, so
                         Abeta(16-22) = APP 687-693
  Abeta42                APP P05067 residues 672-713
  alpha-syn NAC          SNCA P37840 residues 61-95
  IAPP (mature, 1-37)    IAPP P10997 residues 34-70 of the precursor

Reads data/uniprot/*.fasta and writes results/natural_length_sequences.json.

Run:  python experiments/extract_natural_length_sequences.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "uniprot"


def seq(acc):
    txt = (D / f"{acc}.fasta").read_text()
    return "".join(txt.split("\n")[1:]).strip()


APP = seq("P05067")
SNCA = seq("P37840")
IAPP_PRE = seq("P10997")

print(f"APP   P05067  {len(APP)} aa")
print(f"SNCA  P37840  {len(SNCA)} aa")
print(f"IAPP  P10997  {len(IAPP_PRE)} aa (precursor)")
print()

# ---- A-beta numbering: A-beta 1 == APP 672 (1-indexed)
ab42 = APP[671:671 + 42]
ab16_22 = APP[671 + 15:671 + 22]
print("A-beta42        =", ab42)
print("  length", len(ab42), "| APP 672-713")
print("A-beta(16-22)   =", ab16_22, "| APP 687-693")
print("  expected KLVFFAE ->",
      "MATCH" if ab16_22 == "KLVFFAE" else "MISMATCH")
print("  A-beta42[15:22] ->", ab42[15:22],
      "MATCH" if ab42[15:22] == "KLVFFAE" else "MISMATCH")
print()

nac = SNCA[60:95]
print("alpha-syn NAC   =", nac)
print("  length", len(nac), "| SNCA 61-95")
print("  NAC(68-78)    =", SNCA[67:78], "(a commonly studied core)")
print()

# ---- mature IAPP is residues 34-70 of the precursor, 37 aa, amidated
iapp = IAPP_PRE[33:33 + 37]
print("IAPP mature     =", iapp)
print("  length", len(iapp), "| IAPP 34-70 of precursor")
print("  IAPP(20-29)   =", iapp[19:29],
      "expected SNNFGAILSS ->",
      "MATCH" if iapp[19:29] == "SNNFGAILSS" else "MISMATCH")
print()

out = {
    "Abeta16_22": ab16_22,
    "Abeta42": ab42,
    "aSyn_NAC61_95": nac,
    "IAPP1_37": iapp,
}
import json
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "natural_length_sequences.json").write_text(
    json.dumps(out, indent=1), encoding="utf-8")
print("written results/natural_length_sequences.json")
for k, v in out.items():
    print(f"  {k:<16} N={len(v):>3}  {v}")
