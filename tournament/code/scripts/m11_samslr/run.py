"""M11 Г: обучение и тест SL-GCN SAM-SLR (их main.py без правок) на фолде протокола П Slovo; выход — predictions.csv.

cd osnovnaya_model && python scripts/m11_samslr/run.py --fold fold1 [--fold fold2 ...] [--dataset bukva]
Каталог прогона: runs/M11/samslr/<фолд>/ (Bukva, M11-Г2-3 — runs/M11/samslr_bukva/<фолд>/: num_class — число классов набора,
num_worker 8 — только железо: параллельно идут другие прогоны Г2; у Slovo — их значение по умолчанию 32) (их ./work_dir, ./save_models — относительно него). Обучение: 250 эпох, оценка
на нашей валидации каждую эпоху (их main.py); контрольная точка — эпоха с лучшей точностью валидации (первая при равенстве,
как их `accuracy > self.best_acc`); тест — их phase: test с этими весами. Готовый фолд (predictions.csv) пропускается.
Совместимость с Python 3.14 / PyTorch 2.14 / PyYAML 6 — только подменами снаружи: yaml.load без Loader, параметр verbose у
ReduceLROnPlateau (у них планировщик создаётся, но не используется: step закомментирован), input() на вопрос «delete it?» → 'n',
способ запуска процессов fork (как у них на Python 3.6; в 3.14 по умолчанию forkserver).
"""
import argparse
import builtins
import csv
import json
import pickle
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
SLGCN = Path.home() / "uzsign/external/sam-slr/SL-GCN"
HERE = Path(__file__).resolve().parent
_load = yaml.load
yaml.load = lambda f, Loader=yaml.FullLoader: _load(f, Loader=Loader)
_RLR = torch.optim.lr_scheduler.ReduceLROnPlateau


class RLR(_RLR):
    def __init__(self, *a, verbose=None, **k):
        super().__init__(*a, **k)


torch.optim.lr_scheduler.ReduceLROnPlateau = RLR
builtins.input = lambda *a: "n"
# Python 3.14 сменил способ запуска процессов по умолчанию на forkserver: их DataLoader (без persistent_workers) тогда
# каждую эпоху пересылает рабочим весь набор (≈ 105 с/эпоха, ГП простаивает). У авторов (Linux, Python 3.6) — fork.
torch.multiprocessing.set_start_method("fork", force=True)


def their_main(cfg: Path) -> None:
    sys.argv = ["main.py", "--config", str(cfg)]
    runpy.run_path(str(SLGCN / "main.py"), run_name="__main__")


def epochs_done(wd: Path) -> dict[int, float]:
    out = {}
    for p in (wd / "eval_results").glob("epoch_*_*.pkl"):
        e, acc = re.fullmatch(r"epoch_(\d+)_([0-9.eE-]+)\.pkl", p.name).groups()
        out[int(e)] = float(acc)
    return out


DIRS = {"slovo": "samslr", "bukva": "samslr_bukva"}


def load_cfg(tpl: str, fold: str, data: Path, ds: str, n_class: int) -> dict:
    cfg = yaml.safe_load(tpl.replace("{fold}", fold).replace("{data}", str(data)))
    if ds != "slovo":
        cfg["model_args"]["num_class"] = n_class
        cfg["num_worker"] = 8
    assert cfg["model_args"]["num_class"] == n_class, (cfg["model_args"]["num_class"], n_class)
    return cfg


def run_fold(fold: str, ds: str = "slovo") -> None:
    rd = ROOT / "runs/M11" / DIRS[ds] / fold
    data = ROOT / "runs/M11" / DIRS[ds] / "data" / fold
    n_class = len(json.loads((data / "labels.json").read_text()))
    if (rd / "predictions.csv").is_file():
        print(fold, "готово")
        return
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "save_models").mkdir(exist_ok=True)
    import os
    os.chdir(rd)
    tpl = (HERE / "train_joint_mpk.yaml").read_text()
    name = f"sam_slr_joint_{fold}"
    wd = rd / "work_dir" / name
    done = epochs_done(wd) if wd.is_dir() else {}
    if len(done) < 250:
        cfg = load_cfg(tpl, fold, data, ds, n_class)
        if done:  # возобновление после обрыва: с эпохи после последней сохранённой (состояние SGD не сохраняется у авторов)
            last = max(e for e in done if (rd / f"save_models/{name}-{e}.pt").is_file())
            cfg |= {"start_epoch": last + 1, "weights": str(rd / f"save_models/{name}-{last}.pt")}
            print(f"{fold}: возобновление с эпохи {last + 1}", flush=True)
        (rd / "train.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        their_main(rd / "train.yaml")
        done = epochs_done(wd)
    assert sorted(done) == list(range(250)), (fold, len(done))
    best = max(sorted(done), key=lambda e: done[e])  # max берёт первую эпоху среди равных
    cfg = load_cfg(tpl, fold, data, ds, n_class)
    cfg["Experiment_name"] = name + "_test"
    cfg["test_feeder_args"] |= {"data_path": str(data / "test_data_joint.npy"), "label_path": str(data / "test_label.pkl"),
                                "debug": False}
    cfg |= {"phase": "test", "weights": str(rd / f"save_models/{name}-{best}.pt"), "start_epoch": best, "save_score": True}
    (rd / "test.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    their_main(rd / "test.yaml")
    (pk,) = (rd / "work_dir" / (name + "_test") / "eval_results").glob(f"epoch_{best}_*.pkl")
    score = pickle.loads(pk.read_bytes())
    labels = json.loads((data / "labels.json").read_text())
    meta = json.loads((data / "test_meta.json").read_text())
    with open(rd / "predictions.csv.tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "sample_id", "signer_id", "gloss", "pred", "correct", "top5"])
        for sid, s in score.items():
            t5 = np.argsort(-s)[:5]
            m = meta[sid]
            w.writerow([ds, sid, m["signer_id"], m["gloss"], labels[t5[0]], int(labels[t5[0]] == m["gloss"]),
                        "|".join(labels[k] for k in t5)])
    (rd / "predictions.csv.tmp").rename(rd / "predictions.csv")
    (rd / "summary.json").write_text(json.dumps({"fold": fold, "best_epoch": best, "best_val_top1": done[best],
                                                 "val_top1_last": done[249], "n_test": len(score)}, indent=1))
    print(fold, "лучшая эпоха", best, "val", done[best], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", nargs="+", required=True)
    ap.add_argument("--dataset", choices=sorted(DIRS), default="slovo")
    a = ap.parse_args()
    sys.path[:0] = [str(HERE), str(SLGCN)]
    for f in a.fold:
        run_fold(f, a.dataset)
