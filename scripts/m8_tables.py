"""Tables of series M8 (SPEC_MPK §11) → reports/m8_tables.md; pooling and paired difference — scripts/summarize.py.

python scripts/m8_tables.py
Main table (11.3 item 4): reference — A1 (A0 + EMA): Slovo — M3/slovo_a_ema (seed 0) + M7/slovo_a_ema (1, 2),
Bukva — M7/bukva_a_ema; baselines — M8.1 on the recipe that is best on Slovo validation (reports/M8_select.json).
Parameters, GFLOPs, CPU — reports/m8_cost.json (scripts/m8_cost.py, idle machine), otherwise from the runs (distorted).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize import fmt, fmt_d, load_runs, paired, pooled  # noqa: E402

_G = None
NAMES = {"stgcn": "ST-GCN (27 nodes)", "slgcn": "SL-GCN (27 nodes)", "e1_transformer": "E1 Transformer (E1 input)"}


def G():
    global _G
    if _G is None:
        _G = defaultdict(list)
        for r in load_runs(ROOT / "runs"):
            _G[(r["series"], r["condition"])].append(r)
    return _G


def g(s, c, seeds=None):
    return [r for r in G().get((s, c), []) if seeds is None or r["seed"] in seeds]


def a1(ds):
    return g("M3", "slovo_a_ema", {0}) + g("M7", "slovo_a_ema") if ds == "slovo" else g("M7", "bukva_a_ema")


def select():
    p = ROOT / "reports/M8_select.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def main_rows(ds):
    """(name, runs) of the main-table rows of dataset ds."""
    rec = select().get("recipe", {})
    rows = [("**MPE A1** (A0 + EMA)", a1(ds)), ("MPE A1-large (D 256, N 6)", g("M8", f"m83_{ds}_a1_big")),
            ("MPE A0 (no EMA)", g("M1", f"{ds}_a0"))]
    for m, name in NAMES.items():
        if m in rec:
            rows.append((f"{name}, recipe {rec[m]['best']}, EMA", g("M8", f"m81_{ds}_{m}_{rec[m]['best']}")))
    for m, name in (("e16_transformer", "E1.6 Transformer-2L"), ("e16_bilstm", "E1.6 Bi-LSTM + attention"), ("e16_mlp", "E1.6 MLP")):
        rows.append((f"{name} (no EMA, shared recipe)", g("E1F", f"{ds}_{m}")))
    return rows


def pct(v):
    return "—" if v is None or v != v else f"{100 * v:.1f}"


def main():
    cost = json.loads((ROOT / "reports/m8_cost.json").read_text()) if (ROOT / "reports/m8_cost.json").is_file() else None
    L = ["# Tables of series M8 (scripts/m8_tables.py)", "",
         "Top-1 — % over records of all folds, mean over seeds [95 % CI by bootstrap over test signers]; Δ — paired "
         "difference on common (fold, seed, record), verdict by §6. Worst signer — among signers with ≥ 10 records.", ""]
    # --- M8.0
    new, old = g("M8", "slovo_a0_recheck"), g("M1", "slovo_a0", {0})
    L += ["## M8.0. Code version check (A0, Slovo, seed 0, 5 folds)", "",
          "| runs | commit | top-1 | top-5 | macro over signers | worst signer |", "|---|---|---|---|---|---|"]
    for name, rs in (("M1 (`5b83100`)", old), ("M8.0 (current)", new)):
        p = pooled(rs) if rs else None
        if p:
            cm = sorted({r["metrics"].get("code", {}).get("osnovnaya_model", {}).get("commit") or "5b83100" for r in rs})
            L.append(f"| {name} | {', '.join(cm)} | {fmt(p)} | {pct(p['top5'])} | {pct(p['macro_signer'])} | {pct(p['worst_signer'])} |")
    L += ["", f"Paired difference M8.0 − M1: {fmt_d(paired(new, old)) if new and old else '—'}", ""]
    # --- main table
    for ds in ("slovo", "bukva"):
        ref = a1(ds)
        L += [f"## Main table — {ds}, SD-5 protocol (5 folds × 3 seeds)", "",
              "| model | inference parameters, M | GFLOPs (window T*) | CPU, ms (batch 1, window T*) | top-1 | top-5 | macro over signers "
              "| worst signer | runs | Δ vs A1 [95 % CI of paired], verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, rs in main_rows(ds):
            p = pooled(rs) if rs else None
            if p is None:
                L.append(f"| {name} | | | | — | | | | 0 | |")
                continue
            key = f"{ds}/{name}"
            if cost and key in cost["models"]:
                c = cost["models"][key]
                cc = f"{c['params_inference_m']:.2f} | {c['cost']['gflops_per_window']:.3f} | {c['cost']['cpu_latency_ms_median']:.1f}"
            else:
                m = rs[0]["metrics"]
                cc = (f"{(m['n_params']['encoder'] + m['n_params']['inference_heads']) / 1e6:.2f} | "
                      f"{m['cost']['gflops_per_window']:.3f} (T = {m['cost']['T']}) | not measured")
            d = "—" if name.startswith("**MPE A1**") else fmt_d(paired(rs, ref))
            L.append(f"| {name} | {cc} | {fmt(p)} | {pct(p['top5'])} | {pct(p['macro_signer'])} | {pct(p['worst_signer'])} "
                     f"| {p['n_runs']} | {d} |")
        L.append("")
    if cost:
        L += [f"\\* Window T = 32; the E1 Transformer uses its own T = 64 (fixed-length positional embeddings). Measured "
              f"on an idle machine (scripts/m8_cost.py): load {cost['load_avg_1min']:.1f}, torch threads {cost['torch_threads']}.", ""]
    # --- M8.1: recipe choice
    sel = select()
    L += ["## M8.1. Baseline recipe (Slovo, 3 × 5, EMA): chosen by validation", "",
          "| model | recipe | val top-1 (mean best_val) | test top-1 | runs | Δ e1rec − mpkrec (test) |", "|---|---|---|---|---|---|"]
    for m, name in NAMES.items():
        rr = {rec: g("M8", f"m81_slovo_{m}_{rec}") for rec in ("mpkrec", "e1rec")}
        for rec, rs in rr.items():
            if not rs:
                continue
            best = sel.get("recipe", {}).get(m, {}).get("best") == rec
            d = fmt_d(paired(rs, rr["mpkrec"])) if rec == "e1rec" and rr["mpkrec"] else "—"
            L.append(f"| {name} | {rec}{' ✓' if best else ''} | {pct(np.mean([r['metrics']['best_val_top1'] for r in rs]))} | "
                     f"{fmt(pooled(rs))} | {len(rs)} | {d} |")
    # --- M8.2, M8.3
    L += ["", "## M8.2. A1 with the E1 window; M8.3. A1-large — Δ vs A1 on the same (fold, seed)", "",
          "| condition | top-1 | macro over signers | runs | Δ vs A1 [95 % CI of paired], verdict |", "|---|---|---|---|---|"]
    for ds in ("slovo", "bukva"):
        for c in (f"m82_{ds}_a1_okno_e1", f"m83_{ds}_a1_big"):
            rs = g("M8", c)
            if rs:
                p = pooled(rs)
                L.append(f"| {c} | {fmt(p)} | {pct(p['macro_signer'])} | {len(rs)} | {fmt_d(paired(rs, a1(ds)))} |")
    if "window" in sel:
        L += ["", f"Decision M8.2 (m8_select.py): confirm on 3 seeds — {'yes' if sel['window']['confirm'] else 'no'}."]
    # --- M8.5: graph ablations on A1 (3 × 5); for reference — the same levers on A0 (M3 Slovo / M7 Bukva, seed 0, paired with M1)
    L += ["", "## M8.5. Graph ablations on A1 (SD-5 protocol, 3 seeds × 5 folds) — Δ vs A1 on the same (fold, seed)", "",
          "| dataset | condition | top-1 | top-5 | macro over signers | runs | Δ vs A1 [95 % CI of paired], verdict | for reference: same lever on A0 (1 seed), Δ vs A0 |",
          "|---|---|---|---|---|---|---|---|"]
    for ds in ("slovo", "bukva"):
        ref, p = a1(ds), pooled(a1(ds))
        L.append(f"| {ds} | A1 | {fmt(p)} | {pct(p['top5'])} | {pct(p['macro_signer'])} | {p['n_runs']} | — | — |")
        for c, name in (("bez_grafa", "A1-no-graph"), ("bez_tokenov", "A1-no-part-tokens"), ("dalnie", "A1-no-long-range (no long-range edges)")):
            rs = g("M8", f"m85_{ds}_a1_{c}")
            old = g("M3", f"slovo_a_{c}") if ds == "slovo" else g("M7", f"bukva_a_{c}")
            od = fmt_d(paired(old, g("M1", f"{ds}_a0", {0}))) if old else "—"
            if rs:
                p = pooled(rs)
                L.append(f"| {ds} | {name} | {fmt(p)} | {pct(p['top5'])} | {pct(p['macro_signer'])} | {len(rs)} | "
                         f"{fmt_d(paired(rs, ref))} | {od} |")
    (ROOT / "reports/m8_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
