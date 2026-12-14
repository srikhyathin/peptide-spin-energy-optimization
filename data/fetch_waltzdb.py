"""Download the WALTZ-DB 2.0 export used by the external-validation experiments.

The file is not stored in this repository. It is fetched from the public
repository that already hosts it, and verified against a SHA-256 checksum so
that every user analyses exactly the same data.

Run:  python data/fetch_waltzdb.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = ("https://raw.githubusercontent.com/srikhyathin/Peptide-Misfolding/"
       "main/Dataset/waltzdb_export.csv")
SHA256 = "0708b0dfb587ff6d27b613194dae3912907f0c89dc92cabb8b6d13245f534e87"
DEST = Path(__file__).resolve().parent / "waltzdb_export.csv"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if DEST.exists() and digest(DEST) == SHA256:
        print(f"{DEST.name} already present and verified")
        return 0
    print(f"downloading {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "pepspin-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    DEST.write_bytes(data)
    got = digest(DEST)
    if got != SHA256:
        DEST.unlink()
        print(f"checksum mismatch\n  expected {SHA256}\n  got      {got}\n"
              "the file was removed; do not analyse it", file=sys.stderr)
        return 1
    print(f"saved {DEST.name} ({len(data)} bytes), checksum verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
