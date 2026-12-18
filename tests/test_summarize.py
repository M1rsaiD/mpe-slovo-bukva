"""M9.1: the bootstrap CI in scripts/summarize.py does not depend on row iteration order (PYTHONHASHSEED)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
CODE = f"""
import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r})
from pathlib import Path
from summarize import pooled, paired
d = Path(sys.argv[1])
r = lambda n: [{{"seed": 0, "fold": "f", "dir": d / n}}]
print(pooled(r("a"))["top1_ci"], paired(r("a"), r("b"))["ci"])
"""


def test_boot_independent_of_hashseed(tmp_path):
    rng = np.random.default_rng(1)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        rows = ["dataset,sample_id,signer_id,gloss,pred,correct,top5"]
        for i in range(400):
            c = int(rng.random() < 0.3 + 0.02 * (i % 25))
            rows.append(f"x,s{i},signer_{i % 25},g,{'g' if c else 'h'},{c},g|h")
        (tmp_path / name / "predictions.csv").write_text("\n".join(rows) + "\n")
    out = {subprocess.run([sys.executable, "-c", CODE, str(tmp_path)], capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONHASHSEED": str(h)}).stdout for h in (1, 2, 3)}
    assert len(out) == 1, out
