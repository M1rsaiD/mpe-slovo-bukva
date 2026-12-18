"""M11 Г: наши точки Slovo (cache/slovo.npz, протокол П splits/slovo_p5.json) → формат данных SL-GCN SAM-SLR.

cd osnovnaya_model && PYTHONPATH=src python scripts/m11_samslr/build_data.py [--dataset bukva]
Bukva (M11-Г2-3): cache/bukva.npz, splits/bukva_p5.json → runs/M11/samslr_bukva/data/<фолд>/ — всё остальное так же.
Выход (персональные данные, не в git): runs/M11/samslr/data/<фолд>/{train,val,test}_data_joint.npy [N,3,150,27,1] float32 и
{part}_label.pkl = (sample_names, labels) — как data_gen/sign_gendata.py авторов. Каналы: x, y в пикселях кадра 512×512
(запись вписана по длинной стороне по центру, как кадры AUTSL 512×512, под их отражение 512 − x и сдвиг ±10), score = 1,
если часть точки найдена в кадре, иначе 0 (у MediaPipe нет оценки точки); x, y — и на кадрах, интерполированных в кэше;
точка, которой в записи нет совсем (в кэше 0), — (0, 0, 0).
Кадры — жест [lo, hi) кэша (как у A1); короче 150 — повтор записи по кругу, длиннее — первые 150 (sign_gendata.py).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from mpk import data
from mpk.model import NODES, NODE_PART, PART_MASK_COL

ROOT = Path(__file__).resolve().parents[2]
MAX_FRAME, SIDE = 150, 512.0
DIRS = {"slovo": "samslr", "bukva": "samslr_bukva"}  # каталог прогонов в runs/M11


def clip(c: dict, i: int) -> np.ndarray:
    a, b = c["offsets"][i] + c["lo"][i], c["offsets"][i] + c["hi"][i]
    xy = c["xy"][a:b][:, NODES].astype(np.float32)                                # [L,27,2] доли кадра
    sc = c["present"][a:b][:, [PART_MASK_COL[p] for p in NODE_PART]].astype(np.float32)  # [L,27]
    asp = float(c["aspect"][i])                                                    # H / W
    w, h = SIDE * min(1.0, 1.0 / asp), SIDE * min(1.0, asp)                        # размер вписанного кадра
    x = SIDE / 2 + (xy[..., 0] - 0.5) * w
    y = SIDE / 2 + (xy[..., 1] - 0.5) * h
    ok = (xy != 0).any(-1).astype(np.float32)       # точка есть (найдена или интерполирована по кэшу), иначе (0, 0)
    sk = np.stack([x * ok, y * ok, sc], -1)                                         # [L,27,3]
    L = len(sk)
    if L < MAX_FRAME:
        sk = np.concatenate([sk] * int(np.ceil(MAX_FRAME / L)))[:MAX_FRAME]          # = fp[:L] + повтор по кругу
    return sk[:MAX_FRAME]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DIRS), default="slovo")
    ds = ap.parse_args().dataset
    OUT = ROOT / "runs/M11" / DIRS[ds] / "data"
    c = data.load(ROOT / f"cache/{ds}.npz")
    pos = {cl["sample_id"]: i for i, cl in enumerate(c["clips"])}
    folds = json.loads((ROOT / f"splits/{ds}_p5.json").read_text())["folds"]
    for fold, f in folds.items():
        labels = sorted({c["clips"][pos[s]]["gloss"] for r in ("train", "val", "test") for s in f[r]})  # как train.prepare_set
        lab = {g: k for k, g in enumerate(labels)}
        o = OUT / fold
        o.mkdir(parents=True, exist_ok=True)
        (o / "labels.json").write_text(json.dumps(labels, ensure_ascii=False))
        for part in ("train", "val", "test"):
            ids = f[part]
            x = np.stack([clip(c, pos[s]) for s in ids]).transpose(0, 3, 1, 2)[..., None]  # [N,3,150,27,1]
            np.save(o / f"{part}_data_joint.npy", x.astype(np.float32))
            with open(o / f"{part}_label.pkl", "wb") as fh:
                pickle.dump((list(ids), [lab[c["clips"][pos[s]]["gloss"]] for s in ids]), fh)
            meta = {s: {"signer_id": c["clips"][pos[s]]["signer_id"], "gloss": c["clips"][pos[s]]["gloss"]} for s in ids}
            (o / f"{part}_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
            print(fold, part, x.shape, flush=True)


if __name__ == "__main__":
    main()
