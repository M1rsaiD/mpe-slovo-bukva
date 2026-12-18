"""Tables of the M9 series (SPEC_MPK §12) → reports/m9_tables.md; pooling and paired difference — scripts/summarize.py (M9.1).

python scripts/m9_tables.py
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m8_tables import a1, g, pct  # noqa: E402
from m94_robust import OUT as M94, PS, SIGMAS, cond_name, models  # noqa: E402
from summarize import boot, fmt, fmt_d, paired, pooled, preds  # noqa: E402

def main():
    L = ["# Tables of the M9 series (scripts/m9_tables.py)", "",
         "Top-1 — % over records, mean over seeds [95 % CI by bootstrap over signers, signer order sorted "
         "(M9.1)]; Δ — paired difference on shared (fold, seed, record).", ""]
    # --- M9.3
    L += ["", "## M9.3. Official Slovo split (train and test signers overlap), 3 seeds", "",
          "Full test — 5,100 records, 174 signers; E1.2 subset — 966 records, 128 signers (it has "
          "MViTv2-S predictions: a predictions.csv file with the fields sample_id, signer_id, correct1 — environment variable "
          "MVIT_PREDICTIONS; without it the comparison with MViTv2-S is skipped).", "",
          "| test | model | top-1 [CI] | top-5 | runs | Δ to A1 [95 % CI paired] | Δ to MViTv2-S [95 % CI paired] |",
          "|---|---|---|---|---|---|---|"]
    ref = g("M9", "slovo_official_a1")
    mv = {}
    if os.environ.get("MVIT_PREDICTIONS"):  # predictions of the MViTv2-S video baseline (not part of this repository)
        with open(os.environ["MVIT_PREDICTIONS"], newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                mv[r["sample_id"]] = (r["signer_id"], int(r["correct1"]))

    def vs_mvit(rs):
        """Paired difference (mean over seeds) − MViTv2-S on 966 records; CI by bootstrap over signers, as in summarize."""
        sig = defaultdict(lambda: np.zeros(2))
        for r in rs:
            pv = preds(r["dir"])
            for sid in mv.keys() & pv.keys():
                sig[mv[sid][0]] += [(pv[sid][1] - mv[sid][1]) / len(rs), 1 / len(rs)]
        a = np.array([sig[k] for k in sorted(sig)])
        lo, hi = boot(a[:, 0], a[:, 1])
        return fmt_d({"delta": a[:, 0].sum() / a[:, 1].sum(), "ci": (lo, hi), "pairs": len(rs),
                      "verdict": "better" if lo > 0 else "worse" if hi < 0 else "difference not established"})

    for test, ids in (("5 100", None), ("966", set(mv))) if mv else (("5 100", None),):
        for name, rs in (("MPE A1", ref), ("MPE A0 (M1)", g("M1", "slovo_official_a0")),
                         ("E1 Transformer, SPEC_E1 v0.2 recipe (M7)", g("M7", "slovo_official_e1tr_e1rec"))):
            if rs:
                p = pooled(rs, ids)
                d = "—" if rs is ref or not ref else fmt_d(paired([dict(r, preds_ids=ids) for r in rs] if ids else rs, ref))
                L.append(f"| {test} | {name} | {fmt(p)} | {pct(p['top5'])} | {len(rs)} | {d} | {vs_mvit(rs) if ids else ''} |")
        if ids is None:
            L.append("| 5 100 | MViTv2-S (published in the Slovo paper, video, no CI) | 64.09 | | | | |")
    if mv:
        s = defaultdict(lambda: np.zeros(2))
        for g_, c in mv.values():
            s[g_] += [c, 1]
        a = np.array([s[k] for k in sorted(s)])
        L.append(f"| 966 | MViTv2-S (our run E1.2, ONNX, video) | {fmt({'top1': a[:, 0].sum() / a[:, 1].sum(), 'top1_ci': boot(a[:, 0], a[:, 1])})} "
                 "| | | | — |")
    # --- M9.4
    mods = models()
    L += ["", "## M9.4. Robustness: dropout of the leading hand (fraction p of window frames) × Gaussian noise σ (fraction of frame width)", "",
          "Inference only on A1 (M3/M7 a_ema) and A2 (M8.5 without graph) checkpoints, 5 folds × 3 seeds. The condition p = 0, σ = 0 "
          "matches the M8 test.", ""]
    for ds in ("slovo", "bukva"):
        L += [f"### {ds}", "", "| p | σ | A1 top-1 [CI] | A1 − clean | A2 top-1 [CI] | A2 − clean | A2 − A1 [95 % CI paired] |",
              "|---|---|---|---|---|---|---|"]
        R = {(m, p, s): [{"seed": r["seed"], "fold": r["fold"], "dir": M94 / cond_name(p, s) / m / ds / r["fold"] / f"seed{r['seed']}"}
                         for r in mods[(m, ds)]] for m in ("A1", "A2") for p in PS for s in SIGMAS}
        if not all((r["dir"] / "predictions.csv").is_file() for v in R.values() for r in v):
            L.append("| no complete predictions (scripts/m94_robust.py) | | | | | | |")
            continue
        for p in PS:
            for s in SIGMAS:
                c = lambda m: fmt_d(paired(R[(m, p, s)], R[(m, 0.0, 0.0)])) if (p, s) != (0.0, 0.0) else "—"
                L.append(f"| {p:g} | {s:g} | {fmt(pooled(R[('A1', p, s)]))} | {c('A1')} | {fmt(pooled(R[('A2', p, s)]))} | {c('A2')} | "
                         f"{fmt_d(paired(R[('A2', p, s)], R[('A1', p, s)]))} |")
        L.append("")
    # --- cost of A2 (M9.0)
    cp = ROOT / "reports/m8_cost.json"
    cost = json.loads(cp.read_text()).get("a2_same_session") if cp.is_file() else None
    if cost:
        L += ["## M9.0. Cost of A2 and A1 in one measurement session (reports/m8_cost.json, a2_same_session)", "",
              "| model | inference parameters, M | GFLOPs | CPU, ms |", "|---|---|---|---|"]
        for k, v in cost["models"].items():
            L.append(f"| {k} | {v['params_inference_m']:.2f} | {v['cost']['gflops_per_window']:.3f} | {v['cost']['cpu_latency_ms_median']:.1f} |")
        L.append(f"\nMeasured: load {cost['load_avg_1min']:.1f}, torch threads {cost['torch_threads']}.")
    (ROOT / "reports/m9_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("reports/m9_tables.md")


if __name__ == "__main__":
    main()
