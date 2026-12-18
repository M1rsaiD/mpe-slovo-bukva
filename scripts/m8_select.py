"""Decisions of the M8 series from finished runs → reports/M8_select.json, then config regeneration (make_configs.py).

python scripts/m8_select.py recipe   # M8.1: recipe of each baseline — by Slovo VALIDATION (11.2 item 2)
python scripts/m8_select.py window   # M8.2: +2 seeds if better on Slovo and not worse on Bukva (§6)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_configs  # noqa: E402
from summarize import fmt_d, load_runs, paired  # noqa: E402

N_RUNS = 15  # 3 seeds × 5 folds


def pick(val: dict[str, list[float]]) -> str:
    """Recipe with the highest mean best_val_top1; on a tie — the common MPE recipe (no extra lever)."""
    return max(sorted(val, key=lambda r: r != "mpkrec"), key=lambda r: np.mean(val[r]))


def main() -> None:
    what = sys.argv[1]
    R = load_runs(ROOT / "runs")
    g = lambda s, c, seeds=None: [r for r in R if r["series"] == s and r["condition"] == c and (seeds is None or r["seed"] in seeds)]
    sel = json.loads(make_configs.SELECT.read_text()) if make_configs.SELECT.is_file() else {}
    if what == "recipe":
        sel["recipe"] = {}
        for m in make_configs.M8_MODELS:
            val = {rec: [r["metrics"]["best_val_top1"] for r in g("M8", f"m81_slovo_{m}_{rec}")] for rec in make_configs.M8_RECIPES[m]}
            assert all(len(v) == N_RUNS for v in val.values()), {k: len(v) for k, v in val.items()}
            sel["recipe"][m] = {"best": pick(val), "val_top1_mean": {k: float(np.mean(v)) for k, v in val.items()}, "n_runs": N_RUNS}
    elif what == "window":
        assert "recipe" in sel, "run recipe first"
        d = {ds: paired(g("M8", f"m82_{ds}_a1_okno_e1", {0}), ref) for ds, ref in
             (("slovo", g("M3", "slovo_a_ema", {0})), ("bukva", g("M7", "bukva_a_ema", {0})))}
        assert all(x is not None and x["pairs"] == 5 for x in d.values()), d
        sel["window"] = {"confirm": d["slovo"]["verdict"] == "better" and d["bukva"]["verdict"] != "worse",
                         **{ds: fmt_d(x) for ds, x in d.items()}}
    else:
        sys.exit(__doc__)
    make_configs.SELECT.write_text(json.dumps(sel, ensure_ascii=False, indent=1))
    print(json.dumps(sel, ensure_ascii=False, indent=1))
    make_configs.main()


if __name__ == "__main__":
    assert pick({"mpkrec": [0.5], "e1rec": [0.6]}) == "e1rec" and pick({"mpkrec": [0.5], "e1rec": [0.5]}) == "mpkrec"
    main()
