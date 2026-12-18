"""M10: общий кэш вывода готовых моделей (без обучения) — логиты и вложение z (вход головы) всех записей набора.

python scripts/m10_cache.py --threads 16 RUN_DIR [RUN_DIR ...]  (RUN_DIR — каталог прогона mpk.train: config.yaml + best.pt)
Выход: <корень M10>/cache/<эксперимент>/<условие>/<фолд>_seed<k>.npz — sample_id, signer, gloss, role (train/val/test/-),
y (индекс класса головы, −1 — нет в голове), logits [N,C] float32, z [N,D] float32, labels.
Окна проверки — те же, что в mpk.train.infer (T равномерных кадров), на ЦП без autocast (float32); проверка: top-1 теста
совпадает с metrics.json прогона (допуск 0,5 п. п. или 2 записи — на ГП считалось в bfloat16).
"""
import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # M10 — строго ЦП (ГП занята цепочкой)
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "uzsign_e1" / "src")]
from mpk import augment, train  # noqa: E402
from mpk.model import build_model  # noqa: E402


def within_tol(acc: float, ref: float, n: int) -> bool:
    """Допуск М10: |Δ| ≤ max(2 записи; 0,5 % n) — в целых записях: в дробных 2 записи из 118 дают 2,0000000000000013 > 2."""
    for x in (acc, ref):  # страж (к3 0075, к1 0176): обе доли — целые записи из n (ref хранится полной точностью), иначе отказ
        assert abs(x * n - round(x * n)) <= 1e-6, f"доля {x} не кратна 1/{n} — округлённое опорное число, допуск в записях не определён"
    return abs(round(acc * n) - round(ref * n)) <= max(2, 0.005 * n)


@torch.no_grad()
def one(rd: Path, out_root: Path) -> Path:
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    dc = cfg["data"]
    fold = dc["fold"]
    out = out_root / cfg["experiment"] / cfg["condition"] / f"{fold}_seed{cfg['seed']}.npz"
    if out.is_file():
        print("есть", out, flush=True)
        return out
    cfg = {**cfg, "device": "cpu"}
    cfg["aug"].setdefault("window", "mpk")  # старые конфиги (M3) — до ключа aug.window; на проверку не влияет
    s = train.prepare_set(dc["dataset"], dc, cfg, torch.device("cpu"), refit=bool(cfg["train"].get("merge_val", False)))
    ck = torch.load(rd / "best.pt", map_location="cpu")
    assert ck["labels"][s["name"]] == s["labels"], "метки головы ≠ метки набора"
    model = build_model(cfg["model"], {s["name"]: len(s["labels"])})
    model.load_state_dict(ck["model"])
    model.eval()
    N, T = len(s["cache"]["clips"]), cfg["model"]["T"]
    lg, zz = [], []
    for a in range(0, N, 256):
        r = model(*augment.batch(s["ds"], torch.arange(a, min(a + 256, N)), T, None, None), s["name"])
        lg.append(r["logits"].float())
        zz.append(r["z"].float())
    lg, zz = torch.cat(lg).numpy(), torch.cat(zz).numpy()
    role = np.full(N, "-", dtype="<U5")
    for r, ix in s["idx"].items():
        role[ix] = r
    y = s["y"].numpy()
    te = role == "test"
    acc = float((lg[te].argmax(1) == y[te]).mean())
    ref = json.loads((rd / "metrics.json").read_text())
    ref = ref.get("top1", (ref["test"][s["name"]] or {}).get("top1", {}).get("mean"))
    print(rd, "top1 теста", round(acc, 4), "metrics.json", ref, flush=True)
    # допуск: 0,5 п. п. или 2 записи (малые тесты LOSO: bfloat16 на ГП против float32 на ЦП меняет 1 запись = 0,85 п. п.)
    assert ref is None or within_tol(acc, ref, int(te.sum())), (acc, ref)
    clips = s["cache"]["clips"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), sample_id=np.array([c["sample_id"] for c in clips]),
             signer=np.array([c["signer_id"] for c in clips]), gloss=np.array([c["gloss"] for c in clips]),
             role=role, y=y, logits=lg, z=zz, labels=np.array(s["labels"]), top1_test=acc, run=str(rd))
    out.with_suffix(".tmp.npz").rename(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "runs/M10/cache"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for rd in a.runs:
        one(Path(rd).resolve(), Path(a.out))
