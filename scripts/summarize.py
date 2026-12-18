"""Summary of MPE runs → reports/mpk_results.csv (one row per run, §8) and draft tables reports/mpk_tables.md.

python scripts/summarize.py [--runs DIR] [--out DIR]
Pooling of folds: every test signer of the SD-5 protocol is in exactly one fold, so the records of the folds are pooled;
seeds are averaged per record. 95 % CI — bootstrap over test signers (2000, seed 0).
Inference rule §6: a variant ≠ A0 only if the CI of the PAIRED difference (same folds, seeds, records) excludes 0;
pilot — only if the sign of the difference is the same for all seeds and both folds. Otherwise "difference not established".
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_BOOT, CI = 2000, 0.95
A0 = {"slovo": ("M1", "slovo_a0"), "bukva": ("M1", "bukva_a0")}
MIN_WORST = 10  # worst signer — among signers with ≥ 10 test records (§10.1 item 3)
# the first 721 runs (plan v1.3) did not write the commit to metrics.json; MPE code — 5b83100: runs window 23.10 10:43 – 24.10 04:59
# after the commit of 23.10 10:42, git diff 5b83100 -- src scripts configs splits is empty (M7_plan.md §2, accepted in SPEC §10.9 item 20)
OLD_CODE_COMMIT = "5b83100"


def load_runs(runs: Path) -> list[dict]:
    out = []
    for m in sorted(p for p in runs.glob("*/*/*/seed*/metrics.json") if p.parts[-5] != "final"):  # final — demo model
        series, cond, fold, seed = m.parts[-5:-1]
        r = {"series": series, "condition": cond, "fold": fold, "seed": int(seed[4:]), "dir": m.parent,
             "metrics": json.loads(m.read_text())}
        ref = m.parent / "refit/metrics.json"
        r["refit"] = json.loads(ref.read_text()) if ref.is_file() else None
        out.append(r)
    return out


def preds(d: Path) -> dict[str, tuple[str, int, int]]:
    """sample_id → (signer, top-1 correct, top-5 correct)."""
    with open(d / "predictions.csv", newline="", encoding="utf-8") as f:
        return {r["sample_id"]: (r["signer_id"], int(r["correct"]), int(r["gloss"] in r["top5"].split("|")))
                for r in csv.DictReader(f)}


def boot(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """CI of a ratio of sums by bootstrap over signers (rows of num/den are signers)."""
    b = np.random.default_rng(0).integers(0, len(num), (N_BOOT, len(num)))
    return tuple(np.quantile(num[b].sum(1) / den[b].sum(1), [(1 - CI) / 2, (1 + CI) / 2]).tolist())


def pooled(runs: list[dict], ids: set | None = None) -> dict | None:
    """Records of all folds, mean over seeds → top-1/top-5 with CI, macro over signers, worst signer."""
    by_seed = defaultdict(dict)
    for r in runs:
        by_seed[r["seed"]].update(preds(r["dir"]))
    seeds = sorted(by_seed)
    common = set.intersection(*(set(v) for v in by_seed.values())) if seeds else set()
    if ids is not None:
        common &= ids
    if not common:
        return None
    sig = defaultdict(lambda: np.zeros(3))  # [sum top-1, sum top-5, records] (mean over seeds)
    for sid in common:
        for s in seeds:
            g, h1, h5 = by_seed[s][sid]
            sig[g] += [h1 / len(seeds), h5 / len(seeds), 1 / len(seeds)]
    a = np.array([sig[k] for k in sorted(sig)])  # M9.1: signer order does not depend on PYTHONHASHSEED
    per = a[:, 0] / a[:, 2]
    big = a[:, 2] >= MIN_WORST - 1e-9
    return {"top1": a[:, 0].sum() / a[:, 2].sum(), "top1_ci": boot(a[:, 0], a[:, 2]), "top5": a[:, 1].sum() / a[:, 2].sum(),
            "macro_signer": per.mean(), "worst_signer": per[big].min() if big.any() else float("nan"), "n_signers": len(a), "n_clips": len(common),
            "seeds": seeds, "folds": sorted({r["fold"] for r in runs}), "n_runs": len(runs)}


def paired(var: list[dict], ref: list[dict]) -> dict | None:
    """Paired difference variant − A0 on common (fold, seed, record); CI by bootstrap over signers."""
    rk = {(r["fold"], r["seed"]): r for r in ref}
    keys = [(r["fold"], r["seed"]) for r in var if (r["fold"], r["seed"]) in rk]
    if not keys:
        return None
    sig = defaultdict(lambda: np.zeros(2))
    n_seed = len({k[1] for k in keys})
    for k in keys:
        rv = next(r for r in var if (r["fold"], r["seed"]) == k)
        pv, pr = preds(rv["dir"]), preds(rk[k]["dir"])
        keep = pv.keys() & pr.keys()
        if "preds_ids" in rv:  # M7: difference on a test subset (966 records of E1.2)
            keep &= rv["preds_ids"]
        for sid in keep:
            sig[pv[sid][0]] += [(pv[sid][1] - pr[sid][1]) / n_seed, 1 / n_seed]
    a = np.array([sig[k] for k in sorted(sig)])  # M9.1: signer order does not depend on PYTHONHASHSEED
    lo, hi = boot(a[:, 0], a[:, 1])
    verdict = "better" if lo > 0 else "worse" if hi < 0 else "difference not established"
    return {"delta": a[:, 0].sum() / a[:, 1].sum(), "ci": (lo, hi), "verdict": verdict, "pairs": len(keys)}


def fmt_d(d: dict | None) -> str:
    return "no pair" if d is None else (f"{100 * d['delta']:+.1f} [{100 * d['ci'][0]:+.1f}; {100 * d['ci'][1]:+.1f}], "
                                         f"{d['verdict']} ({d['pairs']} pairs)")


def slovo_signers() -> set:
    return {c["signer_id"] for c in json.loads(str(np.load(ROOT / "cache/slovo.npz", allow_pickle=False)["clips"]))}


def mean_metric(runs: list[dict], key: str):
    v = [r["metrics"]["n_params"]["total"] / 1e6 if key == "params" else r["metrics"]["cost"][key] for r in runs]
    return float(np.mean(v)) if v else float("nan")


def ds_of(r: dict) -> str | None:
    t = r["metrics"]["test"]
    return next((k for k, v in t.items() if v is not None), None)


def code_cols(m: dict) -> dict:
    if "code" in m:
        c = m["code"]
        r = c.get("repo") or c["osnovnaya_model"]  # osnovnaya_model — key of runs made before this repository was split out
        return {"code_commit": r["commit"], "code_dirty": r["dirty"], "e1_commit": "", "e1_dirty": ""}
    return {"code_commit": OLD_CODE_COMMIT, "code_dirty": "", "e1_commit": (m["git_commit"] or "")[:7], "e1_dirty": ""}


def csv_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for r in runs:
        m, cfg = r["metrics"], r["metrics"]["config"]
        ds = ds_of(r)
        t = m["test"][ds] if ds else None
        rf = (r["refit"] or {}).get("test", {}).get(ds) if ds else None
        rows.append({
            "series": r["series"], "condition": r["condition"], "config": f"configs/{r['series']}/{r['condition']}.yaml",
            "dataset": ds or "+".join(m["test"]), "fold": r["fold"], "seed": r["seed"], 
            **code_cols(m),
            "arch": cfg["model"]["arch"], "input": cfg["model"]["input"], "steps": m["steps"], "steps_done": m["steps_done"],
            "best_step": m["best_step"], "best_val_top1": m["best_val_top1"],
            "top1": t and t["top1"]["mean"], "top1_ci_low": t and t["top1"]["ci_low"], "top1_ci_high": t and t["top1"]["ci_high"],
            "top5": t and t["top5"]["mean"], "macro_top1_by_signer": t and t["macro_top1_by_signer"]["mean"],
            "macro_top1_by_class": t and t["macro_top1_by_class"], "worst_signer_top1": t and pooled([r])["worst_signer"],
            "seen_classes_top1": t and t["seen_classes"]["top1"], "proto_top1": t and t["proto_top1"],
            "refit_top1": rf and rf["top1"]["mean"], "refit_seen_classes_top1": rf and rf["seen_classes"]["top1"],
            "n_test": t and t["n_clips"], "n_test_signers": t and t["n_signers"],
            "params_total": m["n_params"]["total"], "params_encoder": m["n_params"]["encoder"],
            "gflops": m["cost"]["gflops_per_window"], "cpu_latency_ms": m["cost"]["cpu_latency_ms_median"],
            "train_steps_per_s": m["train_steps_per_s"], "wall_time_s": m["wall_time_s"],
            "init_from": (m["init_from"] or {}).get("path"), "max_steps": m["max_steps"]})
    return rows


def fmt(p: dict | None, pct=True) -> str:
    if p is None:
        return "—"
    return f"{100 * p['top1']:.1f} [{100 * p['top1_ci'][0]:.1f}; {100 * p['top1_ci'][1]:.1f}]"


def tables(runs: list[dict]) -> str:
    g = defaultdict(list)
    for r in runs:
        g[(r["series"], r["condition"])].append(r)
    L = ["# Draft MPE tables (scripts/summarize.py)", "",
         "Top-1 — % over records of all folds, mean over seeds, [95 % CI by bootstrap over signers]. "
         "CPU latency inside a run is distorted by parallel load — measure separately for §8.", ""]
    # §8 item 1 — main table M1 (+ E1F baselines)
    for ds in ("slovo", "bukva"):
        L += [f"## M1 — {ds}, SD-5 protocol", "", "| model | input | parameters, M | GFLOPs | CPU, ms | top-1 | top-5 | macro over signers "
              "| worst signer | runs | Δ top-1 vs A0 [95 % CI of paired], verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in [("M1", f"{ds}_a0"), *sorted(k for k in g if k[0] == "E1F" and k[1].startswith(ds + "_"))]:
            rs = g.get(key, [])
            p = pooled(rs)
            if not rs or p is None:
                continue
            mc = rs[0]["metrics"]["config"]["model"]
            name = "MPE A0" if key[0] == "M1" else f"baseline {key[1][len(ds) + 1:]}"
            L.append(f"| {name} | {mc['input']} | {mean_metric(rs, 'params'):.2f} | {mean_metric(rs, 'gflops_per_window'):.3f} | "
                     f"{mean_metric(rs, 'cpu_latency_ms_median'):.1f} | {fmt(p)} | {100 * p['top5']:.1f} | "
                     f"{100 * p['macro_signer']:.1f} | {100 * p['worst_signer']:.1f} | {p['n_runs']} | "
                     f"{'—' if key[0] == 'M1' else fmt_d(paired(rs, g.get(('M1', f'{ds}_a0'), [])))} |")
        L.append("")
    old = ROOT / "splits/do_dokachki/slovo_official.json"
    ids966 = set(json.loads(old.read_text())["folds"]["main"]["test"]) if old.is_file() else None
    L += ["## M1 — official Slovo split (train and test signers overlap)", "",
          "| model | top-1, whole test | top-1, 966 test records of E1.2 | reference |", "|---|---|---|---|"]
    for cond, ref in (("slovo_official_a0", "MViTv2 65.1 %"), ("slovo_official_e1_transformer", "E1.2 61.9 %")):
        rs = g.get(("M1", cond), [])
        if rs:
            L.append(f"| {cond} | {fmt(pooled(rs))} | {fmt(pooled(rs, ids966)) if ids966 else '—'} | {ref} |")
    L += ["", "## M2 — 2×2 bridge (Slovo, SD-5 protocol)", "", "| | E1 Transformer | MPE |", "|---|---|---|"]
    cell = lambda k: fmt(pooled(g.get(k, []))) if g.get(k) else "—"
    L.append(f"| E1 input | {cell(('E1F', 'slovo_e1_transformer'))} | {cell(('M2', 'slovo_mpk_e1in'))} |")
    L.append(f"| MPE input | {cell(('M2', 'slovo_e1tr_mpkin'))} | {cell(('M1', 'slovo_a0'))} |")
    # §8 items 3–4 — ablations and hyperparameters: Δ vs A0 (seed 0 of the same folds)
    for series in ("M4", "M3", "M5"):
        L += ["", f"## {series} — Δ vs A0, pp [95 % CI of the paired difference]", "",
              "| variant | top-1 | Δ top-1 | verdict | pairs (fold, seed) | parameters, M |", "|---|---|---|---|---|---|"]
        for (s, cond), rs in sorted(g.items()):
            if s != series or not cond.startswith("slovo_"):
                continue
            d = paired(rs, [r for r in g.get(A0["slovo"], []) if r["seed"] in {x["seed"] for x in rs}])
            L.append(f"| {cond} | {fmt(pooled(rs))} | " + (f"{100 * d['delta']:+.1f} [{100 * d['ci'][0]:+.1f}; "
                     f"{100 * d['ci'][1]:+.1f}] | {d['verdict']} | {d['pairs']}" if d else "— | no A0 pair | 0")
                     + f" | {mean_metric(rs, 'params'):.2f} |")
    L += ["", "## M4 — A-synth, Bukva E1.4 \"pre-top-up\" (equal budget of 661 steps)", "",
          "| condition | top-1 | runs | Δ vs \"augmentation\" [95 % CI of paired], verdict |", "|---|---|---|---|"]
    for (s, cond), rs in sorted(g.items()):
        if s == "M4" and cond.startswith("bukva_low"):
            ref = g.get(("M4", cond.rsplit("_", 1)[0] + "_aug"), [])
            L.append(f"| {cond} | {fmt(pooled(rs))} | {len(rs)} | {'—' if cond.endswith('_aug') else fmt_d(paired(rs, ref))} |")
    # 70 Bukva signers are also in Slovo (about half of the Bukva test records): pretraining has seen these people
    seen = slovo_signers()
    L += ["", "## M6 — Slovo → Bukva ladder simulation (Bukva SD-5 protocol)", "",
          "About half of the Bukva test records come from signers who are also in Slovo (pretraining has seen them); "
          "the column \"outside Slovo\" uses only the records of the other signers.", "",
          "| condition | top-1 | top-1 outside Slovo | runs | Δ vs \"from scratch\" of the same step [95 % CI of paired], verdict |",
          "|---|---|---|---|---|"]
    for (s, cond), rs in sorted(g.items()):
        if s == "M6" and cond.startswith("bukva_"):
            shots = cond.split("_")[1]
            ref = g.get(("M1", "bukva_a0") if shots == "all" else ("M6", f"bukva_{shots}_scratch"), [])
            ids = {sid for r in rs for sid, v in preds(r["dir"]).items() if v[0] not in seen}
            L.append(f"| {cond} | {fmt(pooled(rs))} | {fmt(pooled(rs, ids))} | {len(rs)} | "
                     f"{'—' if cond.endswith('_scratch') else fmt_d(paired(rs, ref))} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    a = ap.parse_args()
    runs = load_runs(Path(a.runs))
    assert runs, f"no runs in {a.runs}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = csv_rows(runs)
    with open(out / "mpk_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "mpk_tables.md").write_text(tables(runs), encoding="utf-8")
    print(f"{len(rows)} runs → {out / 'mpk_results.csv'}, {out / 'mpk_tables.md'}")


if __name__ == "__main__":
    main()
