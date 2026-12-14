# Data

| File | Source | Licence / terms | In this repository |
|---|---|---|---|
| `uniprot/P05067.fasta` | UniProtKB, amyloid-beta precursor protein (APP) | CC BY 4.0 | yes |
| `uniprot/P37840.fasta` | UniProtKB, alpha-synuclein (SNCA) | CC BY 4.0 | yes |
| `uniprot/P10997.fasta` | UniProtKB, islet amyloid polypeptide (IAPP) | CC BY 4.0 | yes |
| `waltzdb_export.csv` | WALTZ-DB 2.0 export, 1416 hexapeptides | set by the WALTZ-DB maintainers | **no, fetched on demand** |

UniProt records are redistributed with attribution: The UniProt Consortium,
*UniProt: the Universal Protein Knowledgebase*, Nucleic Acids Research.

## WALTZ-DB

The WALTZ-DB export is not re-hosted here. `fetch_waltzdb.py` downloads it from
the public repository that already hosts it and verifies a SHA-256 checksum:

```bash
python data/fetch_waltzdb.py
```

The file carries the experimental amyloid / non-amyloid classification for each
hexapeptide together with precomputed TANGO, WALTZ and PASTA scores. Those scores
are used as distributed and are not recomputed by this code.

Reference: N. Louros, K. Konstantoulea, M. De Vleeschouwer, M. Ramakers,
J. Schymkowitz and F. Rousseau, "WALTZ-DB 2.0: an updated database containing
structural information of experimentally determined amyloid-forming peptides",
*Nucleic Acids Research* 48(D1):D389-D393, 2020, doi:10.1093/nar/gkz758.
