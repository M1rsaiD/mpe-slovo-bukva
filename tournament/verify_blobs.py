"""Check tournament/ against BLOBS.tsv (standard library only).

For every row: the file exists and its git blob id (sha1 of b"blob <size>\\0" + content, i.e. `git hash-object`)
and sha256 equal the `blob` and `sha256` columns. Byte-for-byte copies (masked = no) must also equal the source blob
(`orig_blob`); masked copies are checked by their own sha256 (the source blob and sha256 are given for reference).
Files under tournament/ that are not listed in BLOBS.tsv are reported too (run_configs/ and the files of this
folder's own documentation are exempt). Exit code 0 only if everything matches.

    python tournament/verify_blobs.py
"""
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OWN = {"README.md", "BLOBS.tsv", "verify_blobs.py", "conftest.py"}


def git_blob(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


with open(HERE / "BLOBS.tsv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
bad = []
for r in rows:
    p = ROOT / r["release_path"]
    if not p.is_file():
        bad.append(("missing", r["release_path"]))
        continue
    b = p.read_bytes()
    ok = git_blob(b) == r["blob"] and hashlib.sha256(b).hexdigest() == r["sha256"]
    if r["masked"] == "no":
        ok = ok and r["blob"] == r["orig_blob"] and r["sha256"] == r["orig_sha256"]
    elif r["masked"] != "yes":
        ok = False
    if not ok:
        bad.append(("mismatch", r["release_path"]))
listed = {r["release_path"] for r in rows}
extra = sorted(str(p.relative_to(ROOT)) for p in HERE.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.relative_to(HERE).parts[0] != "run_configs"
               and not (p.parent == HERE and p.name in OWN) and str(p.relative_to(ROOT)) not in listed)
n_mask = sum(r["masked"] == "yes" for r in rows)
print(f"rows {len(rows)}: byte-for-byte {len(rows) - n_mask}, masked {n_mask}; mismatches {len(bad)}; unlisted files {len(extra)}")
for kind, path in bad:
    print(f"  {kind}: {path}")
for path in extra:
    print(f"  unlisted: {path}")
sys.exit(1 if bad or extra else 0)
