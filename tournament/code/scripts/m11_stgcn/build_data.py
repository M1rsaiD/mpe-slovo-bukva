"""M11-Г3: наши точки (cache/<набор>.npz, протокол П splits/<набор>_p5.json) → формат данных ST-GCN (Kinetics-skeleton).

cd osnovnaya_model && PYTHONPATH=src python scripts/m11_stgcn/build_data.py [--dataset bukva]
Выход (персональные данные, не в git): runs/M11/stgcn[_bukva]/data/<фолд>/{train,val,test}_data.npy [N,3,300,27,1] float32,
{part}_label.pkl = (sample_names, labels), {part}_meta.json, labels.json — как их tools/kinetics_gendata.py + Feeder_kinetics:
x, y — доли кадра (как нормированные координаты OpenPose у Kinetics-skeleton) минус 0,5; score = 1, если часть точки
найдена в кадре, иначе 0 (у MediaPipe нет оценки точки), и тогда x = y = 0 (их «centralization»: data[0][score == 0] = 0).
Буфер 300 кадров (их T у Kinetics). Кадры — жест [lo, hi) кэша (как у A1); жесты 24–241 кадр (медиана 47) заполняются
повтором по кругу до 300 (как sign_gendata.py в Г): нулевой хвост, как у Kinetics (ролики ≈ 300 кадров), при окне 150 из
300 давал бы окна без жеста. Длиннее 300 — первые 300 (у наших наборов таких нет).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from mpk import data
from mpk.model import NODES, NODE_PART, PART_MASK_COL

ROOT = Path(__file__).resolve().parents[2]
MAX_FRAME = 300
DIRS = {"slovo": "stgcn", "bukva": "stgcn_bukva"}


def clip(c: dict, i: int) -> np.ndarray:
    a, b = c["offsets"][i] + c["lo"][i], c["offsets"][i] + c["hi"][i]
    xy = c["xy"][a:b][:, NODES].astype(np.float32)                                       # [L,27,2] доли кадра
    sc = c["present"][a:b][:, [PART_MASK_COL[p] for p in NODE_PART]].astype(np.float32)  # [L,27]
    sk = np.concatenate([(xy - 0.5) * sc[..., None], sc[..., None]], -1)                 # [L,27,3]
    L = len(sk)
    return np.concatenate([sk] * int(np.ceil(MAX_FRAME / L)))[:MAX_FRAME]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DIRS), default="slovo")
    ap.add_argument("--smoke", type=int, default=0, help="только проверка кода: первые N записей train/val фолда 1 → каталог --out")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    OUT = Path(a.out) if a.out else ROOT / "runs/M11" / DIRS[a.dataset] / "data"
    c = data.load(ROOT / f"cache/{a.dataset}.npz")
    pos = {cl["sample_id"]: i for i, cl in enumerate(c["clips"])}
    folds = json.loads((ROOT / f"splits/{a.dataset}_p5.json").read_text())["folds"]
    for fold, f in folds.items():
        labels = sorted({c["clips"][pos[s]]["gloss"] for r in ("train", "val", "test") for s in f[r]})  # как train.prepare_set
        lab = {g: k for k, g in enumerate(labels)}
        o = OUT / fold
        if (o / "test_meta.json").is_file():
            print(fold, "готово")
            continue
        o.mkdir(parents=True, exist_ok=True)
        (o / "labels.json").write_text(json.dumps(labels, ensure_ascii=False))
        for part in ("train", "val", "test"):
            ids = f[part][:a.smoke] if a.smoke else f[part]
            x = np.stack([clip(c, pos[s]) for s in ids]).transpose(0, 3, 1, 2)[..., None]  # [N,3,300,27,1]
            np.save(o / f"{part}_data.npy", x.astype(np.float32))
            with open(o / f"{part}_label.pkl", "wb") as fh:
                pickle.dump((list(ids), [lab[c["clips"][pos[s]]["gloss"]] for s in ids]), fh)
            meta = {s: {"signer_id": c["clips"][pos[s]]["signer_id"], "gloss": c["clips"][pos[s]]["gloss"]} for s in ids}
            (o / f"{part}_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
            print(fold, part, x.shape, flush=True)
        if a.smoke:
            break


if __name__ == "__main__":
    main()
