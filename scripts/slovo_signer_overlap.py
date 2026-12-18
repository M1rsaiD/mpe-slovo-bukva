"""M9.3 (letter 0005 item 2.1): signer overlap of the official Slovo split — how many test signers of the
full official test are in the official training set and how many test records that is. CPU only, annotations only.

[SLOVO_ANNOTATIONS=path/to/annotations.csv] python scripts/slovo_signer_overlap.py
Check: the train/test record sets match splits/slovo_official.json (train ∪ val = official training set).
"""
import csv
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN = Path(os.environ.get("SLOVO_ANNOTATIONS", ROOT / "data/slovo_annotations.csv"))  # official Slovo annotations.csv


def main() -> dict:
    with open(ANN, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert {r["train"] for r in rows} == {"True", "False"}
    tr = [r for r in rows if r["train"] == "True"]
    te = [r for r in rows if r["train"] == "False"]
    sp = json.loads((ROOT / "splits/slovo_official.json").read_text())["folds"]["main"]
    assert {r["attachment_id"] for r in te} == set(sp["test"]), "test does not match splits/slovo_official.json"
    assert {r["attachment_id"] for r in tr} == set(sp["train"]) | set(sp["val"]), "training set does not match"
    tr_u = {r["user_id"] for r in tr}
    te_n = Counter(r["user_id"] for r in te)
    shared = set(te_n) & tr_u
    out = {"test_clips": len(te), "test_signers": len(te_n), "train_clips": len(tr), "train_signers": len(tr_u),
           "shared_signers": len(shared), "test_clips_of_shared": sum(te_n[u] for u in shared),
           "test_only_signers": len(te_n) - len(shared)}
    out["test_clips_of_shared_pct"] = round(100 * out["test_clips_of_shared"] / len(te), 1)
    print(json.dumps(out, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
