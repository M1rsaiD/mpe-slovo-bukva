"""Шаг 1 v2: LOSO УзЖЯ (reports/V2_step1_report.md §1) и итоговая модель на всех данных.

cd uzsign_ai_v2; export PYTHONPATH=../osnovnaya_model/src:../uzsign_e1/src:src
python scripts/loso.py prepare                 # splits/uzsl_loso.json, splits/uzsl_all.json, план
setsid nohup python scripts/loso.py run --jobs 1 > runs/loso.log 2>&1 &   # повтор продолжает с места
python scripts/loso.py final                   # все исполнители → runs/final/uzsl_all/seed0
Шаг 2a (reports/V2_step2a_report.md §1): prepare2a → splits/uzsl2a_{A,B,AB}.json; run2a → runs/loso2a/<усл>/<фолд>/seed<k>;
final2a <усл> → runs/final2a/<усл>/seed0.
Шаг 1b (reports/V2_step1b_report.md §1): run1b <A|B|B1> → runs/loso1b/<усл>/<фолд>/seed<k>; final1b <A|B> → runs/final1b/<усл>/seed0.
Модель В (reports/V2_modelV_report.md §1): pretrainV — A1 на Slovo + Bukva + asl-signs → runs/modelV/pretrain/seed<k>;
runV → runs/modelV/loso/<фолд>/seed<k> (протокол шага 1); finalV → runs/modelV/final/all/seed0. Оборванный прогон В не
удаляется — переименовывается в _oborvan_seed<k>_<время> (правило автора: ничего не удалять).
Повтор любой команды продолжает с места (готовые прогоны — по metrics.json).
Ядро МПК — импорт (mpk.train.run), рецепт A1 ft пилота M8.3 (configs/M8/m83_pilot_all_sb_ft_a1@test002.yaml).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OM = ROOT.parent / "osnovnaya_model"
CACHE = ROOT / "cache/uzsl.npz"
SPLITS = ROOT / "splits"
RUNS = ROOT / "runs"
BASE_CFG = OM / "configs/M8/m83_pilot_all_sb_ft_a1@test002.yaml"
SCRATCH_CFG = OM / "configs/M7/pilot_all_scratch_a_ema@test002.yaml"  # рецепт «с нуля» M7 (A0 + EMA = A1)
PRETRAIN = str(OM / "runs/M8/m83_pretrain_sb_a1/all/seed{seed}/best.pt")
SEEDS = (0, 1, 2)
MIN_TEST = 20                 # §1 п. 3: исполнитель с < 20 записями — в общую корзину «other»
FREEZE_FRAC, UNFREEZE_FRAC = 0.2, 1 / 15  # как make_configs.ft (M7/M8)


def clips() -> list[dict]:
    return json.loads(str(np.load(CACHE, allow_pickle=False)["clips"]))


def folds(cl: list[dict]) -> dict:
    n = Counter(c["signer_id"] for c in cl)
    group = {s: (s if k >= MIN_TEST else "other") for s, k in n.items()}
    out = {}
    for g in sorted(set(group.values())):
        test = [c["sample_id"] for c in cl if group[c["signer_id"]] == g]
        train = [c["sample_id"] for c in cl if group[c["signer_id"]] != g]
        # val формально (train.merge_val сливает его с train): одна запись train
        out[g] = {"train": train[1:], "val": train[:1], "test": test}
    return out


def steps_for(n_train: int, kind: str = "ft") -> int:
    ep = json.loads((OM / "reports/M7_budgets.json").read_text())[kind]["epochs"]
    return math.ceil(ep * n_train / 128)


def cfg_for(split: Path, fold: str, n_train: int, has_test: bool, init: str | None, cache: Path = CACHE, partial: bool = False,
            cond: str = "", ema_warmup: bool = True) -> dict:
    """init=None — с нуля: рецепт «с нуля» M7 с EMA (= A1, configs/M7/pilot_all_scratch_a_ema), бюджет scratch.
    ema_warmup (M9.7, письмо 0005 п. 1.1): по умолчанию — для всех новых команд; прежние команды передают False явно."""
    sys.path[:0] = [str(OM / "src"), str(OM.parent / "uzsign_e1/src")]
    from mpk.train import load_config
    cfg = load_config(BASE_CFG if init else SCRATCH_CFG)
    steps = steps_for(n_train, "ft" if init else "scratch")
    rec = "sb_ft_a1" if init else "scratch_a1"
    cfg["experiment"], cfg["condition"] = "V2", (f"uzsl_loso_{rec}" if has_test else f"uzsl_all_{rec}") + cond
    cfg["data"] = {"dataset": "uzsl", "cache": str(cache), "split": str(split), "fold": fold, "has_test": has_test,
                   "disjoint": [["train", "test"], ["val", "test"]] if has_test else [], "partial_split_ok": partial}
    cfg["train"] = {**cfg["train"], "steps": steps, "eval_every": max(1, round(steps / 20)), "merge_val": True,
                    "select": "last", "ema": True, "compile": False}
    if ema_warmup:
        cfg["train"]["ema_warmup"] = True  # ключ только в новых конфигах: прежние прогоны воспроизводятся бит в бит
    if init:
        cfg["finetune"] = {**cfg["finetune"], "init_from": init, "freeze_steps": round(FREEZE_FRAC * steps),
                           "unfreeze_every": round(UNFREEZE_FRAC * steps), "backbone_lr_mult": 0.1}
    else:
        assert cfg["finetune"]["init_from"] is False and cfg["train"]["ema"], cfg["finetune"]
    cfg.pop("plan", None)
    return cfg


def prepare() -> None:
    cl = clips()
    SPLITS.mkdir(exist_ok=True)
    f = folds(cl)
    gl = {c["sample_id"]: c["gloss"] for c in cl}
    for k, v in f.items():  # каждый класс теста есть в train (следствие ≥ 2 исполнителей; для «other» — проверка)
        miss = {gl[i] for i in v["test"]} - {gl[i] for i in v["train"] + v["val"]}
        print(k, {r: len(x) for r, x in v.items()}, "классов теста вне train:", len(miss))
    (SPLITS / "uzsl_loso.json").write_text(json.dumps({"name": "uzsl_loso", "min_test": MIN_TEST, "folds": f}))
    ids = [c["sample_id"] for c in cl]
    (SPLITS / "uzsl_all.json").write_text(json.dumps({"name": "uzsl_all", "folds": {"all": {
        "train": ids[1:], "val": ids[:1], "test": []}}}))
    print("шагов (все данные):", steps_for(len(ids)))


def one(fold: str, seed: int) -> str:
    import yaml
    out = RUNS / "loso" / fold / f"seed{seed}"
    if (out / "metrics.json").exists():
        return f"{fold}/{seed}: есть"
    if out.exists():
        shutil.rmtree(out)  # оборванный прогон
    split = SPLITS / "uzsl_loso.json"
    f = json.loads(split.read_text())["folds"][fold]
    cfg = cfg_for(split, fold, len(f["train"]) + len(f["val"]), True, PRETRAIN.format(seed=seed), ema_warmup=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    cp = out.parent / f"seed{seed}.yaml"
    cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    r = subprocess.run([sys.executable, "-m", "mpk.train", "--config", str(cp), "--seed", str(seed), "--out", str(out)],
                       capture_output=True, text=True)
    (out.parent / f"seed{seed}.stderr").write_text(r.stderr[-20000:])
    return f"{fold}/{seed}: код {r.returncode}"


# --- шаг 2a: A — только слияние (правило ≥ 3/≥ 2 после слияния), B — все записи без слияния, AB — оба
CONDS = {"A": ("uzsl_full_merged", True), "B": ("uzsl_full", False), "AB": ("uzsl_full_merged", False)}


def folds2a(cl: list[dict], rule_only: bool) -> dict:
    """Фолды шага 1 (те же исполнители и корзина «other»). Обучение — корпус условия без отложенных; тест — их записи, класс
    которых проходит ≥ 3/≥ 2 (in_rule) и есть в обучении фолда. Записи отложенных вне теста не используются."""
    step1 = set(json.loads((SPLITS / "uzsl_loso.json").read_text())["folds"]) - {"other"}
    group = lambda s: s if s in step1 else "other"
    corpus = [c for c in cl if c["in_rule"] or not rule_only]
    out = {}
    for g in sorted(step1 | {"other"}):
        tr = [c for c in corpus if group(c["signer_id"]) != g]
        tg = {c["gloss"] for c in tr[1:]}  # val (1 запись) сливается с train, но класс должен быть и в train
        te = [c["sample_id"] for c in corpus if group(c["signer_id"]) == g and c["in_rule"] and c["gloss"] in tg]
        out[g] = {"train": [c["sample_id"] for c in tr[1:]], "val": [tr[0]["sample_id"]], "test": te}
    return out


def prepare2a() -> None:
    for cond, (cache, rule_only) in CONDS.items():
        cl = json.loads(str(np.load(ROOT / f"cache/{cache}.npz", allow_pickle=False)["clips"]))
        f = folds2a(cl, rule_only)
        gl = {c["sample_id"]: c["gloss"] for c in cl}
        for k, v in f.items():
            print(cond, k, {r: len(x) for r, x in v.items()}, "классов в голове:", len({gl[i] for r in v for i in v[r]}),
                  "шагов:", steps_for(len(v["train"]) + len(v["val"])))
        (SPLITS / f"uzsl2a_{cond}.json").write_text(json.dumps({"name": f"uzsl2a_{cond}", "folds": f}))
        ids = [c["sample_id"] for c in cl if c["in_rule"] or not rule_only]
        (SPLITS / f"uzsl2a_{cond}_all.json").write_text(json.dumps({"name": f"uzsl2a_{cond}_all", "folds": {"all": {
            "train": ids[1:], "val": ids[:1], "test": []}}}))
        print(cond, "все данные:", len(ids), "шагов:", steps_for(len(ids)))


def one2a(cond: str, fold: str, seed: int) -> str:
    import yaml
    out = RUNS / "loso2a" / cond / fold / f"seed{seed}"
    if (out / "metrics.json").exists():
        return f"{cond}/{fold}/{seed}: есть"
    if out.exists():
        shutil.rmtree(out)  # оборванный прогон
    split = SPLITS / f"uzsl2a_{cond}.json"
    f = json.loads(split.read_text())["folds"][fold]
    cfg = cfg_for(split, fold, len(f["train"]) + len(f["val"]), True, PRETRAIN.format(seed=seed),
                  ROOT / f"cache/{CONDS[cond][0]}.npz", True, f"_2a{cond}", ema_warmup=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    cp = out.parent / f"seed{seed}.yaml"
    cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    r = subprocess.run([sys.executable, "-m", "mpk.train", "--config", str(cp), "--seed", str(seed), "--out", str(out)],
                       capture_output=True, text=True)
    (out.parent / f"seed{seed}.stderr").write_text(r.stderr[-20000:])
    return f"{cond}/{fold}/{seed}: код {r.returncode}"


def run2a() -> None:
    fl = sorted(json.loads((SPLITS / "uzsl2a_A.json").read_text())["folds"])
    for s in SEEDS:  # затравка 0 по всем условиям и фолдам — первой
        for c in CONDS:
            for f in fl:
                print(one2a(c, f, s), flush=True)


def final2a(cond: str) -> None:
    import yaml
    out = RUNS / "final2a" / cond / "seed0"
    assert not (out / "metrics.json").exists(), f"{out} уже есть"
    if out.exists():
        shutil.rmtree(out)
    split = SPLITS / f"uzsl2a_{cond}_all.json"
    f = json.loads(split.read_text())["folds"]["all"]
    cfg = cfg_for(split, "all", len(f["train"]) + len(f["val"]), False, PRETRAIN.format(seed=0),
                  ROOT / f"cache/{CONDS[cond][0]}.npz", True, f"_2a{cond}", ema_warmup=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    cp = out.parent / "seed0.yaml"
    cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    subprocess.run([sys.executable, "-m", "mpk.train", "--config", str(cp), "--seed", "0", "--out", str(out)], check=True)


# --- шаг 1b: A — A1 Slovo+Bukva → ft на всех записях без слияния (= условие B шага 2a, splits/uzsl2a_B*.json из 9404d55);
# B — с нуля на тех же данных; B1 — с нуля на данных шага 1. Тест A/B = тест шага 1 (3 418 записей, проверено).
COND1B = {"A": ("uzsl_full", "uzsl2a_B", True), "B": ("uzsl_full", "uzsl2a_B", False), "B1": ("uzsl", "uzsl_loso", False)}


def _train(cfg: dict, seed: int, out: Path, extra: list[str] = ()) -> int:
    import yaml
    out.parent.mkdir(parents=True, exist_ok=True)
    cp = out.parent / f"seed{seed}.yaml"
    cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    r = subprocess.run([sys.executable, "-m", "mpk.train", "--config", str(cp), "--seed", str(seed), "--out", str(out), *extra],
                       capture_output=True, text=True)
    (out.parent / f"seed{seed}.stderr").write_text(r.stderr[-20000:])
    return r.returncode


def cfg1b(cond: str, fold: str, seed: int) -> dict:
    cache, split, ft = COND1B[cond]
    sp = SPLITS / (f"{split}.json" if fold != "all" else f"{split.replace('_loso', '')}_all.json" if cond == "B1" else f"{split}_all.json")
    f = json.loads(sp.read_text())["folds"][fold]
    return cfg_for(sp, fold, len(f["train"]) + len(f["val"]), fold != "all", PRETRAIN.format(seed=seed) if ft else None,
                   ROOT / f"cache/{cache}.npz", cond != "B1", f"_1b{cond}", ema_warmup=False)


def one1b(cond: str, fold: str, seed: int, root: Path = RUNS / "loso1b", extra: list[str] = ()) -> str:
    out = root / cond / fold / f"seed{seed}"
    if (out / "metrics.json").exists():
        return f"{cond}/{fold}/{seed}: есть"
    if out.exists():
        shutil.rmtree(out)  # оборванный прогон
    cfg = cfg1b(cond, fold, seed)
    rc = _train(cfg, seed, out, extra)
    return f"{cond}/{fold}/{seed}: код {rc}, шагов {cfg['train']['steps']}"


def run1b(cond: str) -> None:
    fl = sorted(json.loads((SPLITS / f"{COND1B[cond][1]}.json").read_text())["folds"])
    for s in SEEDS:  # затравка 0 по всем фолдам — первой
        for f in fl:
            print(time.strftime("[%F %T]"), one1b(cond, f, s), flush=True)


def final1b(cond: str) -> None:
    print(time.strftime("[%F %T]"), one1b(cond, "all", 0, RUNS / "final1b"), flush=True)
    assert (RUNS / "final1b" / cond / "all/seed0/metrics.json").exists(), "итоговая модель не обучена"


# --- модель В: предобучение A1 на Slovo + Bukva + asl-signs (временные головы наборов), затем протокол шага 1
RUNS_V = RUNS / "modelV"
PRETRAIN_V = str(RUNS_V / "pretrain/seed{seed}/best.pt")
ASL_EXTRACTOR = "asl-signs:kaggle-legacy-holistic-543"  # = osnovnaya_model/scripts/build_asl_cache.EXTRACTOR


def _fresh(out: Path) -> bool:
    """False — прогон готов; оборванный — в сторону (переименование), True — можно обучать."""
    if (out / "metrics.json").exists():
        return False
    if out.exists():
        out.rename(out.parent / f"_oborvan_{out.name}_{time.strftime('%Y%m%d_%H%M%S')}")
    return True


def cfg_pretrainV() -> dict:
    """Конфиг m83_pretrain_sb_a1 без изменений рецепта + набор asl_signs; бюджет — правило M6/M8: ⌈100 · Σ N_train / 128⌉."""
    sys.path[:0] = [str(OM / "src"), str(OM.parent / "uzsign_e1/src")]
    from mpk.train import load_config
    cfg = load_config(OM / "configs/M8/m83_pretrain_sb_a1.yaml")
    sets = cfg["data"]["sets"]
    assert sorted(sets) == ["bukva", "slovo"] and cfg["train"]["ema"] and cfg["train"]["select"] == "best_val"
    sets["asl_signs"] = {"dataset": "asl_signs", "cache": "cache/asl_signs.npz", "split": "splits/asl_signs_pretrain_all.json",
                         "fold": "all", "disjoint": [["train", "val"]], "partial_split_ok": False, "has_test": False,
                         "boundary_inward_only": True, "extractor": ASL_EXTRACTOR}
    sizes = json.loads((OM / "splits/sizes.json").read_text())
    n = {k: sizes[Path(d["split"]).stem]["all"]["train"][0] for k, d in sets.items()}
    steps = math.ceil(100 * sum(n.values()) / 128)
    old = math.ceil(100 * (n["slovo"] + n["bukva"]) / 128)
    assert old == load_config(OM / "configs/M8/m83_pretrain_sb_a1.yaml")["train"]["steps"], (old, "правило бюджета m83")
    cfg["train"] = {**cfg["train"], "steps": steps, "eval_every": max(1, round(steps / 20))}
    cfg["experiment"], cfg["condition"] = "V2", "modelV_pretrain_sba_a1"
    cfg.pop("plan", None)
    return cfg


def pretrainV(max_steps: int | None = None, out_root: Path = RUNS_V / "pretrain") -> None:
    import yaml
    cfg = cfg_pretrainV()
    for s in SEEDS:
        out = out_root / f"seed{s}"
        if not _fresh(out):
            print(f"pretrainV/{s}: есть", flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        cp = out.parent / f"seed{s}.yaml"
        cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        extra = [] if max_steps is None else ["--max-steps", str(max_steps)]
        r = subprocess.run([sys.executable, "-m", "mpk.train", "--config", str(cp), "--seed", str(s), "--out", str(out), *extra],
                           capture_output=True, text=True, cwd=OM)
        (out.parent / f"seed{s}.stderr").write_text(r.stderr[-20000:])
        print(time.strftime("[%F %T]"), f"pretrainV/{s}: код {r.returncode}, шагов {cfg['train']['steps']}", flush=True)
        if max_steps is not None:
            return


def oneV(fold: str, seed: int, root: Path = RUNS_V / "loso", init: str = PRETRAIN_V) -> str:
    out = root / fold / f"seed{seed}"
    if not _fresh(out):
        return f"V/{fold}/{seed}: есть"
    split = SPLITS / ("uzsl_loso.json" if fold != "all" else "uzsl_all.json")
    f = json.loads(split.read_text())["folds"][fold]
    cfg = cfg_for(split, fold, len(f["train"]) + len(f["val"]), fold != "all", init.format(seed=seed), cond="_modelV",
                  ema_warmup=False)
    rc = _train(cfg, seed, out)
    return f"V/{fold}/{seed}: код {rc}, шагов {cfg['train']['steps']}"


def runV() -> None:
    fl = sorted(json.loads((SPLITS / "uzsl_loso.json").read_text())["folds"])
    for s in SEEDS:  # затравка 0 по всем фолдам — первой
        assert Path(PRETRAIN_V.format(seed=s)).exists(), f"нет предобучения В seed{s}"
        for f in fl:
            print(time.strftime("[%F %T]"), oneV(f, s), flush=True)


def finalV() -> None:
    print(time.strftime("[%F %T]"), oneV("all", 0, RUNS_V / "final"), flush=True)
    assert (RUNS_V / "final/all/seed0/metrics.json").exists(), "итоговая модель В не обучена"


def run_all(jobs: int) -> None:
    fl = sorted(json.loads((SPLITS / "uzsl_loso.json").read_text())["folds"])
    tasks = [(f, s) for s in SEEDS for f in fl]  # затравка 0 по всем фолдам — первой
    with ThreadPoolExecutor(jobs) as ex:
        for msg in ex.map(lambda t: one(*t), tasks):
            print(msg, flush=True)


def final() -> None:
    import yaml
    out = RUNS / "final/uzsl_all/seed0"
    assert not (out / "metrics.json").exists(), f"{out} уже есть"
    if out.exists():
        shutil.rmtree(out)
    split = SPLITS / "uzsl_all.json"
    n = len(clips())
    cfg = cfg_for(split, "all", n, False, PRETRAIN.format(seed=0), ema_warmup=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    cp = out.parent / "seed0.yaml"
    cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    subprocess.run([sys.executable, "-m", "mpk.train", "--config", str(cp), "--seed", "0", "--out", str(out)], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["prepare", "run", "final", "prepare2a", "run2a", "final2a", "run1b", "final1b",
                                    "pretrainV", "runV", "finalV"])
    ap.add_argument("cond", nargs="?", choices=sorted(set(CONDS) | set(COND1B)))
    ap.add_argument("--max-steps", type=int, help="pretrainV: только пробный прогон (затравка 0, в runs/modelV/smoke)")
    ap.add_argument("--jobs", type=int, default=1)  # 3 параллельно: OOM при проверке (infer bs 1024), суммарно те же ≈ 36 шаг/с
    a = ap.parse_args()
    {"prepare": prepare, "run": lambda: run_all(a.jobs), "final": final, "prepare2a": prepare2a, "run2a": run2a,
     "final2a": lambda: final2a(a.cond), "run1b": lambda: run1b(a.cond), "final1b": lambda: final1b(a.cond),
     "pretrainV": lambda: pretrainV(a.max_steps, RUNS_V / ("pretrain" if a.max_steps is None else "smoke")),
     "runV": runV, "finalV": finalV}[a.cmd]()
