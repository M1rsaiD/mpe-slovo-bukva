"""M11-Г3-1/Г3-3: обучение и тест оригинального ST-GCN (их processor.recognition.REC_Processor без правок — то же, что их
`python main.py recognition -c …`; main.py не запускается, т. к. при старте импортирует демо-процессоры с OpenCV) на фолде
протокола П; выход — predictions.csv. Единственное отличие цикла — эмуляция их 4 ГП на одной (REC4GPU, ниже).

cd osnovnaya_model && python scripts/m11_stgcn/run.py --fold fold1 [fold2 …] [--dataset bukva] [--data DIR --out DIR --epochs N --cpu]
Каталог прогона: runs/M11/stgcn[_bukva]/<фолд>/. Рецепт — их kinetics-skeleton/train.yaml (train_kinetics_mpk.yaml): 50 эпох,
оценка на нашей валидации каждые 5 эпох (их eval_interval), сохранение каждые 10. Контрольная точка — последняя эпоха (50):
у них выбора по валидации нет (тест — их test.yaml с весами конца обучения). Тест — их phase: test (весь буфер 300 кадров).
Затравка: в их коде не задаётся; здесь random/numpy/torch = 0 перед запуском (только воспроизводимость; DataLoader с
4 рабочими и cuDNN всё равно не детерминированы). Возобновление после обрыва — их start_epoch + weights с последней
сохранённой эпохи (состояние SGD у них не сохраняется). Способ запуска процессов — fork (как у них на Linux/Python 3.6).
--data/--out/--epochs/--cpu — только проверка кода (не runs/).
"""
import argparse
import csv
import json
import os
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stgcn_mpk  # noqa: E402,F401  (пути, подмены, граф mpk27)
from processor.recognition import REC_Processor  # noqa: E402  (их код)

ROOT = stgcn_mpk.ROOT
HERE = Path(__file__).resolve().parent
DIRS = {"slovo": "stgcn", "bukva": "stgcn_bukva"}
torch.multiprocessing.set_start_method("fork", force=True)
CPU = "--cpu" in sys.argv  # только проверка кода


class REC4GPU(REC_Processor):
    """Железо: у них device [0,1,2,3], batch 256 → nn.DataParallel, на каждой ГП 64 записи (BatchNorm считает статистику
    по своим 64, градиент — среднее CE по 256). На одной ГП (16 ГБ) 256 записей × T 150 в float32 не помещаются, поэтому
    их REC_Processor.train повторён с одним отличием: пакет 256 делится на 4 части по 64, потеря части × 64/256, backward по
    частям, один шаг SGD на пакет — тот же градиент и та же BN по 64, что у их 4 ГП (бегущие средние BN обновляются по
    каждой части, у DataParallel — по части первой ГП; на обучение не влияет, только на оценку)."""

    def train(self):
        self.model.train()
        self.adjust_lr()
        loss_value = []
        for data, label in self.data_loader['train']:
            data = data.float().to(self.dev)
            label = label.long().to(self.dev)
            self.optimizer.zero_grad()
            tot = 0.0
            for d, l in zip(data.chunk(N_GPU_THEIRS), label.chunk(N_GPU_THEIRS)):
                loss = self.loss(self.model(d), l) * (len(l) / len(label))
                loss.backward()
                tot += loss.item()
            self.optimizer.step()
            self.iter_info['loss'] = tot
            self.iter_info['lr'] = '{:.6f}'.format(self.lr)
            loss_value.append(self.iter_info['loss'])
            self.show_iter_info()
            self.meta_info['iter'] += 1
        self.epoch_info['mean_loss'] = np.mean(loss_value)
        self.show_epoch_info()
        self.io.print_timer()


N_GPU_THEIRS = 4


def their(cfg: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    REC4GPU(["-c", str(path)]).start()


def val_log(wd: Path) -> dict[int, float]:
    """их log.txt: «Eval epoch: e» … «Top1: xx.xx%» → {e: top1}."""
    out, e = {}, None
    for line in (wd / "log.txt").read_text().splitlines() if (wd / "log.txt").is_file() else []:
        if m := re.search(r"Eval epoch: (\d+)", line):
            e = int(m.group(1))
        elif (m := re.search(r"Top1: ([0-9.]+)%", line)) and e is not None:
            out[e] = float(m.group(1)) / 100
            e = None
    return out


def run_fold(fold: str, ds: str, data: Path, rd: Path, n_epoch: int) -> None:
    if (rd / "predictions.csv").is_file():
        print(fold, "готово")
        return
    labels = json.loads((data / "labels.json").read_text())
    rd.mkdir(parents=True, exist_ok=True)
    wd = rd / "work_dir"
    cfg = yaml.safe_load((HERE / "train_kinetics_mpk.yaml").read_text().replace("{work_dir}", str(wd))
                         .replace("{data}", str(data)).replace("{num_class}", str(len(labels))))
    cfg["num_epoch"] = n_epoch
    cfg["use_gpu"] = test_gpu = not CPU
    final = wd / f"epoch{n_epoch}_model.pt"
    if not final.is_file():
        saved = [int(m.group(1)) for p in wd.glob("epoch*_model.pt") if (m := re.fullmatch(r"epoch(\d+)_model\.pt", p.name))]
        if saved:
            cfg |= {"start_epoch": max(saved), "weights": str(wd / f"epoch{max(saved)}_model.pt")}
            print(f"{fold}: возобновление с эпохи {max(saved)}", flush=True)
        their(cfg, rd / "train.yaml")
    assert final.is_file(), final
    test = {"work_dir": str(rd / "work_dir_test"), "feeder": cfg["feeder"], "model": cfg["model"],
            "model_args": cfg["model_args"], "phase": "test", "device": [0], "use_gpu": test_gpu, "test_batch_size": 64,
            "weights": str(final), "save_result": True,
            "test_feeder_args": {"data_path": str(data / "test_data.npy"), "label_path": str(data / "test_label.pkl")}}
    their(test, rd / "test.yaml")
    score = pickle.loads((rd / "work_dir_test/test_result.pkl").read_bytes())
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
    v = val_log(wd)
    (rd / "summary.json").write_text(json.dumps({"fold": fold, "epoch": n_epoch, "val_top1_last": v.get(n_epoch - 1),
                                                 "val_top1_by_epoch": v, "n_test": len(score)}, indent=1))
    print(fold, "val (конец)", v.get(n_epoch - 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", nargs="+", required=True)
    ap.add_argument("--dataset", choices=sorted(DIRS), default="slovo")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    base = ROOT / "runs/M11" / DIRS[a.dataset]
    for f in a.fold:
        run_fold(f, a.dataset, Path(a.data or base / "data") / f, Path(a.out or base) / f, a.epochs)
