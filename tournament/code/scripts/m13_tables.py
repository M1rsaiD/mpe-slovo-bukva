"""M13-Sohn: таблицы по reports/M13_sohn_prereg.md → reports/m13_tables.md и reports/M13_report.md (только сводные числа).

cd osnovnaya_model && python scripts/m13_tables.py
Протокол П (Slovo, Bukva): парно по записям, бутстреп по исполнителям (2 000, default_rng(0), ДИ отношения сумм —
m11_tables.paired); A1 и SL-GCN — среднее по затравкам на запись. Корпус: macro top-1 по 10 исполнителям («other» —
отдельно), разность по исполнителям, бутстреп 10 000, default_rng(20261104) (как loso_slgcn_tables). Главные строки ★ —
m = 6 (правило 0046, Бонферрони): ДИ 1 − 0,05/6 ≈ 99,17 %; прочие — 95 %, «справочно».
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
M13 = Path(os.environ.get("M13_RUNS", RUNS / "UzSohn"))  # M13_RUNS — только проверка кода на поддельных прогонах
UZ2 = ROOT.parent / "uzsign_ai_v2"
sys.path.insert(0, str(ROOT / "scripts"))
from m11_tables import model, paired, row  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)   # поправка 1: 5 затравок (0059 п. 5)
ENS4 = (42, 43, 44, 45)        # ансамбль «как у автора» — справочно
M_MAIN = 6
LEV = 1 - 0.05 / M_MAIN
A1 = {"slovo": ["M3/slovo_a_ema/fold*/seed0", "M7/slovo_a_ema/fold*/seed[12]"], "bukva": ["M7/bukva_a_ema/fold*/seed*"]}
SLGCN = {"slovo": ["M11G2/g2_slovo_slgcn_orig_mpkrec/fold*/seed0"], "bukva": ["M12/m12_1_bukva_slgcn_orig_A3/fold*/seed0"]}
FOLDS5 = [f"fold{i}" for i in range(1, 6)]


def dirs(pats):
    return sorted(d for p in pats for d in RUNS.glob(p) if (d / "predictions.csv").is_file())


def ens(run_dirs: list[Path]) -> dict:
    """Ансамбль: среднее softmax логитов затравок (их итог — 4 затравки на всех данных; способ сложения в ноутбуке
    не дан — допущение предрегистрации). → формат m11_tables.model."""
    acc = {}
    by_fold = defaultdict(list)
    for d in run_dirs:
        by_fold[d.parent].append(d)
    for fold, ds in by_fold.items():
        zs = [np.load(d / "logits.npz") for d in ds]
        ids = zs[0]["sample_ids"]
        assert all(np.array_equal(z["sample_ids"], ids) for z in zs)
        p = np.mean([np.exp(z["logits"] - z["logits"].max(1, keepdims=True)) /
                     np.exp(z["logits"] - z["logits"].max(1, keepdims=True)).sum(1, keepdims=True) for z in zs], 0)
        lab = zs[0]["labels"]
        top = np.argsort(-p, 1)[:, :5]
        meta = {r["sample_id"]: r for r in csv.DictReader(open(ds[0] / "predictions.csv", newline="", encoding="utf-8"))}
        for i, s in enumerate(ids):
            acc[str(s)] = {"signer": meta[str(s)]["signer_id"], "gloss": meta[str(s)]["gloss"], "c1": float(top[i, 0] == lab[i]),
                           "c5": float(lab[i] in top[i]), "noev": 0.0, "n": len(ds)}
    return acc


def sohn_dirs(tag: str, folds) -> list[Path]:
    return [M13 / tag / f / f"seed{s}" for f in folds for s in SEEDS if (M13 / tag / f / f"seed{s}" / "metrics.json").is_file()]


def verdict(lo: float, hi: float, a: str, b: str) -> str:
    return f"**{a} лучше**" if lo > 0 else f"**{b} лучше**" if hi < 0 else "**не установлено**"


def part_p(ds: str, out: list[str], verd: list[str]) -> None:
    out += [f"## {ds.capitalize()} — протокол П", ""]
    sd = sohn_dirs(ds, FOLDS5)
    need = len(FOLDS5) * len(SEEDS)
    out.append(f"Готово прогонов Sohn: {len(sd)}/{need}.")
    if len(sd) < need:
        out.append("")
        return
    S1, SE = model(sd), ens([d for d in sd if int(d.name[4:]) in ENS4])
    S42 = model([d for d in sd if d.name == "seed42"])
    a1, sl = model(dirs(A1[ds])), model(dirs(SLGCN[ds]))
    hdr = "| модель | записей | top-1 [95 % ДИ] | по классам | top-5 | no_event, % | no_event на жестах, % | верно no_event, % | SD | — |"
    out += ["", hdr, "|---|---|---|---|---|---|---|---|---|---|",
            row("Sohn, одиночная (★; среднее по 5 затравкам на запись)", S1), row("Sohn, ансамбль 4 (42–45, как у автора; справочно)", SE),
            row("Sohn, одиночная, затравка 42 (их CV)", S42),
            row("A1 (M8), 3 × 5", a1), row("SL-GCN оригинал, наш рецепт, 1 × 5", sl), ""]
    lastd = [d for d in sd]
    lt = np.mean([json.loads((d / "metrics.json").read_text())["top1_last"] for d in lastd]) * 100
    be = [json.loads((d / "metrics.json").read_text())["best_epoch"] for d in lastd]
    out += [f"Справочно: последняя эпоха (вместо лучшей по val_loss) — среднее top-1 по прогонам {lt:.2f}; эпоха лучшей "
            f"val_loss: медиана {int(np.median(be))}, мин–макс {min(be)}–{max(be)} из 300.", ""]
    out += ["| сравнение | записей | разность | ДИ | уровень | вывод |", "|---|---|---|---|---|---|"]
    for nm, x, y, a, b in (("A1 − Sohn (одиночные)", a1, S1, "A1", "Sohn"), ("SL-GCN − Sohn (одиночные)", sl, S1, "SL-GCN", "Sohn")):
        dl, lo, hi, n = paired(x, y, LEV)
        v = verdict(lo, hi, a, b)
        out.append(f"| ★ {nm} | {n} | {dl:+.2f} | [{lo:+.2f}; {hi:+.2f}] | {100 * LEV:.2f} % | {v} |")
        verd.append(f"{ds}: {nm} = {dl:+.2f} [{lo:+.2f}; {hi:+.2f}] ({100 * LEV:.2f} %) → {v}")
    for nm, x, y in (("Sohn: ансамбль 4 − одиночная (внутри Sohn; ансамбль против ансамбля — Э3)", SE, S1),):
        dl, lo, hi, n = paired(x, y, 0.95)
        out.append(f"| {nm} | {n} | {dl:+.2f} | [{lo:+.2f}; {hi:+.2f}] | 95 % | справочно |")
    out.append("")


def per_signer_runs(run_dirs: list[Path], key: str = "c1") -> dict[str, float]:
    """Корпус: точность по фолду-исполнителю, среднее по затравкам на запись (как loso_slgcn_tables)."""
    by = defaultdict(lambda: defaultdict(list))
    for d in run_dirs:
        for r in csv.DictReader(open(d / "predictions.csv", newline="", encoding="utf-8")):
            v = int(r["correct"]) if key == "c1" else int(r["gloss"] in r["top5"].split("|"))
            by[d.parent.name][r["sample_id"]].append(v)
    return {f: 100 * np.mean([np.mean(v) for v in rs.values()]) for f, rs in by.items()}


def per_signer_ens(run_dirs: list[Path]) -> dict[str, float]:
    e = ens(run_dirs)
    fold_of = {}
    for d in run_dirs:
        for s in np.load(d / "logits.npz")["sample_ids"]:
            fold_of[str(s)] = d.parent.name
    by = defaultdict(list)
    for s, r in e.items():
        by[fold_of[s]].append(r["c1"])
    return {f: 100 * np.mean(v) for f, v in by.items()}


def boot(a: dict, b: dict, level: float) -> tuple[float, float, float, int, int]:
    ids = sorted(set(a) & set(b) - {"other"})
    d = np.array([a[s] - b[s] for s in ids])
    bs = d[np.random.default_rng(20261104).integers(0, len(d), (10000, len(d)))].mean(1)
    lo, hi = np.quantile(bs, [(1 - level) / 2, (1 + level) / 2])
    return d.mean(), lo, hi, int((d > 0).sum()), len(d)


def part_uzsl(out: list[str], verd: list[str]) -> None:
    out += ["## Корпус УзЖЯ — LOSO (числа предварительные до проверки меток автором)", ""]
    folds = sorted(json.loads((UZ2 / "splits/uzsl_loso.json").read_text())["folds"])
    A = {"A1 (шаг 1)": [UZ2 / "runs/loso" / f / f"seed{s}" for f in folds for s in (0, 1, 2)],
         "SL-GCN ориг.": [UZ2 / "runs/M12_slgcn_loso" / f / f"seed{s}" for f in folds for s in (0, 1, 2)]}
    A = {k: [d for d in v if (d / "predictions.csv").is_file()] for k, v in A.items()}
    S = {t: sohn_dirs(t, folds) for t in ("uzsl_pre", "uzsl_scratch")}
    need = len(folds) * len(SEEDS)
    out.append("Готово прогонов Sohn: " + ", ".join(f"{t} {len(v)}/{need}" for t, v in S.items()) + ".")
    if len(S["uzsl_pre"]) < need:
        out.append("")
        return
    S = {t: v for t, v in S.items() if len(v) == need}            # «с нуля» — справочно, идёт последним в очереди
    acc = {k: per_signer_runs(v) for k, v in A.items()}
    for t, v in S.items():
        acc[f"Sohn {t} ансамбль 4"] = per_signer_ens([d for d in v if int(d.name[4:]) in ENS4])
        acc[f"Sohn {t} одиночная"] = per_signer_runs(v)
    sig = sorted(set.intersection(*(set(v) for v in acc.values())) - {"other"})
    cols = list(acc)
    out += ["", "| исполнитель | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    out += [f"| {s} | " + " | ".join(f"{acc[c][s]:.1f}" for c in cols) + " |" for s in sig]
    out += ["| **macro (10)** | " + " | ".join(f"**{np.mean([acc[c][s] for s in sig]):.2f}**" for c in cols) + " |",
            "| other (вне среднего) | " + " | ".join(f"{acc[c].get('other', float('nan')):.1f}" for c in cols) + " |", ""]
    out += ["| сравнение (по исполнителям) | исп. | разность | ДИ | уровень | знак + | вывод |", "|---|---|---|---|---|---|---|"]
    main = "Sohn uzsl_pre одиночная"
    for nm, a, b, x, y in (("A1 − Sohn (перенос S+B, одиночные)", "A1 (шаг 1)", main, "A1", "Sohn"),
                           ("SL-GCN − Sohn (перенос S+B, одиночные)", "SL-GCN ориг.", main, "SL-GCN", "Sohn")):
        dl, lo, hi, k, n = boot(acc[a], acc[b], LEV)
        v = verdict(lo, hi, x, y)
        out.append(f"| ★ {nm} | {n} | {dl:+.2f} | [{lo:+.2f}; {hi:+.2f}] | {100 * LEV:.2f} % | {k}/{n} | {v} (предв.) |")
        verd.append(f"корпус (предв.): {nm} = {dl:+.2f} [{lo:+.2f}; {hi:+.2f}] → {v}")
    for nm, a, b in (("A1 − Sohn (с нуля, одиночные)", "A1 (шаг 1)", "Sohn uzsl_scratch одиночная"),
                     ("SL-GCN − Sohn (с нуля, одиночные)", "SL-GCN ориг.", "Sohn uzsl_scratch одиночная"),
                     ("Sohn: перенос − с нуля (одиночные)", main, "Sohn uzsl_scratch одиночная"),
                     ("Sohn перенос: ансамбль 4 − одиночная", "Sohn uzsl_pre ансамбль 4", main)):
        if a not in acc or b not in acc:
            continue
        dl, lo, hi, k, n = boot(acc[a], acc[b], 0.95)
        out.append(f"| {nm} | {n} | {dl:+.2f} | [{lo:+.2f}; {hi:+.2f}] | 95 % | {k}/{n} | справочно |")
    out.append("")


def part_cost(out: list[str]) -> None:
    p = ROOT / "reports/m13_cost.json"
    if not p.is_file():
        out += ["## Стоимость", "", "Нет `reports/m13_cost.json`.", ""]
        return
    c = json.loads(p.read_text())
    a1, sl = c["A1"]["T32_m8"], c["slgcn_orig"]
    out += ["## Стоимость (один сеанс, ЦП i9-14900KF, float32, batch 1, медиана 100)", "",
            f"Нагрузка при замере: load {c['load_avg_1min']:.1f}, потоков {c['torch_threads']}.", "",
            "| модель | T | параметры, млн | GFLOPs | мс ЦП |", "|---|---|---|---|---|",
            f"| A1 (M8) | 32 | {a1['params_inference_m']:.2f} | {a1['gflops_per_window']:.3f} | {a1['cpu_latency_ms_median']:.1f} |"]
    for T in ("T32", "T150"):
        out.append(f"| SL-GCN оригинал | {T[1:]} | {sl[T]['params_m']:.2f} | {sl[T]['gflops_per_window']:.3f} | {sl[T]['cpu_latency_ms_median']:.1f} |")
    for T, v in c["sohn"].items():
        out.append(f"| Sohn, одиночная | {T[1:]} | {v['params_m']:.2f} | {v['gflops_single']:.3f} | {v['cpu_latency_ms_single']:.1f} |")
        out.append(f"| Sohn, ансамбль 4 | {T[1:]} | {4 * v['params_m']:.2f} | {v['gflops_ens4']:.3f} | {v['cpu_latency_ms_ens4']:.1f} |")
    out.append("")


M13_TAGS = {"asl_e0", "bukva", "slovo", "sb", "uzsl_pre", "uzsl_scratch"}  # теги цепочки M13


def gpu_hours() -> str:
    ms = [m for m in (json.loads(p.read_text()) for p in M13.glob("*/*/seed*/metrics.json") if "_oborvan" not in str(p))
          if m["tag"] in M13_TAGS and 42 <= m["seed"] <= 46]  # в runs/UzSohn и прогоны UzSohn, ALL-UZ, ×10 — не M13
    if not ms:
        return "—"
    by = defaultdict(float)
    for m in ms:
        by[m["tag"]] += m["total_sec"] / 3600
    return ", ".join(f"{k} {v:.1f} ч" for k, v in sorted(by.items())) + f"; Σ {sum(by.values()):.1f} ч (сумма по прогонам; при параллельных прогонах время стены меньше)"


def main() -> None:
    out, verd = ["# M13-Sohn — таблицы", "", "Предрегистрация — `M13_sohn_prereg.md`; источник — `scripts/m13_tables.py`.", ""], []
    part_p("bukva", out, verd)
    part_p("slovo", out, verd)
    part_uzsl(out, verd)
    part_cost(out)
    tp = Path(os.environ["M13_RUNS"]) / "m13_tables_test.md" if os.environ.get("M13_RUNS") else ROOT / "reports/m13_tables.md"
    tp.write_text("\n".join(out) + "\n", encoding="utf-8")
    pc = json.loads((ROOT / "reports/m13_port_check.json").read_text())
    k = pc["models"]["250"]
    rep = ["# M13-Sohn — отчёт (собран `scripts/m13_tables.py`; толкование — консультант_2 после просмотра)", "",
           "Предрегистрация: `M13_sohn_prereg.md` (там же — список расхождений порта с ноутбуком). Таблицы: `m13_tables.md`.", "",
           "## Перенос TF → PyTorch (`reports/m13_port_check.json`)",
           f"- Параметры при 250 классах: TF {k['tf_total']:,} (обучаемых {k['tf_trainable']:,}) = ноутбук 1 836 569; PyTorch "
           f"{k['torch_keras_count']['total']:,} — {'совпадает' if k['params_equal'] else 'НЕ совпадает'} (то же для 1 001 / 33 / 682).",
           f"- Выход (веса TF перенесены): макс. |Δ логита| {max(v['max_abs_logit_diff_tf_vs_torch'] for v in pc['models'].values()):.1e}; "
           f"Preprocess Δ {pc['preprocess_max_abs_diff']:.1e}; ресэмплинг (3 метода, вкл. растекание NaN) — совпадает; flip — "
           f"{'совпадает' if pc['flip_equal'] else 'нет'}.",
           f"- Шаг обучения (AWP + Lookahead(RAdam) + OneCycle, {pc['train_step']['steps']} шагов): медиана относительной ошибки "
           f"обновления весов {pc['train_step']['update_rel_err_median']:.1e}.", "",
           "## Главные строки ★ (m = 6, ДИ 99,17 %)", ""] + [f"- {v}" for v in verd] + ["",
           "## Время ГП", "", gpu_hours(), ""]
    rp = ROOT / "reports/M13_report.md"
    rp = rp if not rp.exists() or os.environ.get("M13_RUNS") else rp.with_name("M13_report_auto.md")  # ручной отчёт не затирается
    if os.environ.get("M13_RUNS"):
        rp = Path(os.environ["M13_RUNS"]) / "M13_report_test.md"
    rp.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(verd) or "главных строк пока нет")


if __name__ == "__main__":
    main()
