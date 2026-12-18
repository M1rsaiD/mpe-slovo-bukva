"""M7 pilot budgets (SPEC_MPK §10.9 item 21) from the Bukva k = 4 simulation → reports/M7_budgets.json.

python scripts/m7_budget.py [--runs DIR]
Run epochs = best_step · batch / N_train (N_train — training records of the fold); budget — median over 5 folds × 3 seeds.
scratch — bukva_k4_scratch; ft — bukva_k4_slovo_ft; probe — bukva_k4_slovo_probe. One budget for all pilot sources.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KINDS = {"scratch": "bukva_k4_scratch", "ft": "bukva_k4_slovo_ft", "probe": "bukva_k4_slovo_probe"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args()
    out = {}
    for kind, cond in KINDS.items():
        ms = [json.loads(p.read_text()) for p in sorted(Path(a.runs).glob(f"M7/{cond}/fold*/seed*/metrics.json"))]
        assert len(ms) == 15, (cond, len(ms))
        ep = [m["best_step"] * m["config"]["train"]["batch_size"] / m["counts"]["bukva"]["train_real"] for m in ms]
        out[kind] = {"epochs": float(np.median(ep)), "epochs_q25_q75": np.quantile(ep, [0.25, 0.75]).tolist(),
                     "best_step_median": float(np.median([m["best_step"] for m in ms])), "steps_budget_bukva": ms[0]["steps"],
                     "n_train_bukva": sorted({m["counts"]["bukva"]["train_real"] for m in ms}), "n_runs": len(ms),
                     "source": f"runs/M7/{cond}"}
    p = ROOT / "reports/M7_budgets.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k, v in out.items():
        print(f"{k}: {v['epochs']:.1f} epochs (IQR {v['epochs_q25_q75'][0]:.1f}–{v['epochs_q25_q75'][1]:.1f}), "
              f"median best_step {v['best_step_median']:.0f} of {v['steps_budget_bukva']}")


if __name__ == "__main__":
    main()
