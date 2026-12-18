"""Кэш МПК из Google ISLR `asl-signs` (Kaggle) — третий источник предобучения (SPEC_MPK §10.6 п. 17), модель В v2.

cd osnovnaya_model && PYTHONPATH=src python scripts/build_asl_cache.py [--workers 16] [--limit N --out ДРУГОЙ.npz]
→ cache/asl_signs.npz (формат mpk.data, тот же порядок 85 точек MPK_POINTS), cache/asl_signs.missing.csv,
  splits/asl_signs_pretrain_all.json (+ запись в splits/sizes.json). Данные и кэш — только на этом ПК (LICENSE_NOTE.md).

Отличия от кэшей Э0 (оговорки, проверка — V2_modelV_report.md §0):
- экстрактор — старый MediaPipe Holistic (Kaggle), 543 точки: лицо 468 без радужки → центры радужек 468/473 заменены
  средними углов век 33/133 и 362/263 (на Slovo: |468 − ср(33,133)| = 0,0025 против 0,088 до другого глаза);
- видимости позы нет → vis = средняя vis этой точки на Slovo в кадре / вне кадра [0,1]² (VIS_IN / VIS_OUT);
- размеры кадра неизвестны → aspect = ASPECT для всех записей (оценка по геометрии лица, см. §0 отчёта);
- запись = уже вырезанный жест: lo = 0, hi = T; кадры — строки parquet по возрастанию `frame` (пропуски номеров не
  заполняются — fps неизвестен).
"""
from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mpk import data

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "datasets/asl_signs"
EXTRACTOR = "asl-signs:kaggle-legacy-holistic-543"  # вместо sha256 модели Э0 (train.prepare_set: data.sets.<имя>.extractor)
ASPECT = 1.43   # H/W, портрет; оценка по лицу (V2_modelV_report.md §0): медиана по 21 исполнителю 1,43 (1,31–1,61)
SWAP_HANDS = False  # соглашение left/right_hand asl-signs = нашему Holistic Landmarker (проверено, §0 отчёта)
# средняя pose_vis точек 11, 12, 13, 14, 23, 24 на Slovo (каждый 20-й кадр с позой): в кадре / вне кадра
VIS_IN = np.array([1.0, 1.0, 0.97, 0.95, 0.94, 0.93], np.float32)
VIS_OUT = np.array([0.99, 0.99, 0.89, 0.87, 0.29, 0.28], np.float32)
PARTS = {"face": 468, "left_hand": 21, "pose": 33, "right_hand": 21}
EYE = {468: (33, 133), 473: (362, 263)}


def read(path: str) -> np.ndarray:
    """parquet → xyz [T,543,3] в раскладке Э0 без радужек: поза 0–32, лк 33–53, пк 54–74, лицо 75–542; NaN — нет точки."""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["frame", "type", "landmark_index", "x", "y", "z"]).to_pandas()
    frames = np.unique(t["frame"].to_numpy())
    fi = np.searchsorted(frames, t["frame"].to_numpy())
    base = {"pose": 0, "left_hand": 33, "right_hand": 54, "face": 75}
    li = t["landmark_index"].to_numpy().astype(np.int64)
    ty = t["type"].to_numpy()
    assert set(np.unique(ty)) <= PARTS.keys(), set(np.unique(ty))
    for k, n in PARTS.items():
        assert (li[ty == k] < n).all(), (path, k)
    col = li + np.vectorize(base.get, otypes=[np.int64])(ty)
    xyz = np.full((len(frames), 543, 3), np.nan, np.float32)
    xyz[fi, col] = t[["x", "y", "z"]].to_numpy(np.float32)
    return xyz


def to_e0(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """xyz [T,543,3] → раскладка Э0 [T,553,3] (радужки 468/473 = средние углов век), present [T,4], pose_vis [T,33]."""
    T = len(xyz)
    out = np.full((T, 553, 3), np.nan, np.float32)
    out[:, :543] = xyz
    if SWAP_HANDS:
        out[:, 33:54], out[:, 54:75] = xyz[:, 54:75], xyz[:, 33:54]
    for i, (a, b) in EYE.items():  # контур радужки (469–472, 474–477) — тот же центр: в 85 точках не используется
        out[:, 75 + i:75 + i + 5] = ((out[:, 75 + a] + out[:, 75 + b]) / 2)[:, None]
    present = np.stack([np.isfinite(out[:, s]).all((1, 2)) for s in data.E0_PART_SLICES], 1)
    out[~np.repeat(present, [33, 21, 21, 478], 1)] = np.nan  # часть с частичными NaN — нет части (контракт Э0)
    p = out[:, :33, :2]
    inside = ((p >= 0) & (p <= 1)).all(-1)
    vis = np.zeros((T, 33), np.float32)
    vis[:, list(data.POSE_MP)] = np.where(inside[:, list(data.POSE_MP)], VIS_IN, VIS_OUT)
    return out, present, np.where(present[:, :1], vis, 0)


def load(task: tuple[str, float]):
    path, aspect = task
    xyz, pres0, vis = to_e0(read(path))
    xy, vis, present = data.clip_arrays(xyz, pres0, vis)
    S = data.PART_SLICES
    z = np.concatenate([data.interpolate(xyz[:, data.MPK_POINTS[s], 2], pres0[:, j]) for j, s in enumerate(S)], 1)
    extra = data.interpolate(xyz[:, list(data.E1_EXTRA), :2], pres0[:, 0])
    fpart = data.interpolate(xyz[:, [75 + i for i in data.FACE_PARTNER], :2], pres0[:, 3])
    sh = xy[:, :2].astype(np.float64) * [1.0, aspect]
    sh = sh[present[:, 0]]
    ctr = np.median((sh[:, 0] + sh[:, 1]) / 2, 0) if len(sh) else np.full(2, np.nan)
    scale = np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1)) if len(sh) else np.nan
    return (xy.astype(np.float16), vis.astype(np.float16), present, z.astype(np.float16), extra.astype(np.float16),
            ctr, scale, fpart.astype(np.float16))


def build(rows: list[dict], out: Path, workers: int, aspect: float = ASPECT) -> dict:
    with Pool(workers) as pool:
        res = pool.map(load, [(str(SRC / r["path"]), aspect) for r in rows], chunksize=32)
    # нет позы ни в одном кадре — нормировка E1 не определена: запись в missing, не молча
    ok = [i for i, r in enumerate(res) if r[6] > 0]
    miss = [(rows[i]["sequence_id"], "no_pose") for i in range(len(rows)) if not res[i][6] > 0]
    rows, res = [rows[i] for i in ok], [res[i] for i in ok]
    xy, vis, pres, z, extra, ctr, scale, fpart = zip(*res)
    L = np.array([len(a) for a in xy])
    clips = [{"sample_id": r["sequence_id"], "signer_id": f"asl{r['participant_id']}", "gloss": r["sign"],
              "split": "train"} for r in rows]
    P = np.concatenate(pres)
    info = {"dataset": "asl_signs", "e0_model_sha256": EXTRACTOR, "aspect_assumed": aspect, "swap_hands": SWAP_HANDS,
            "eye_centers": "468 = mean(33,133), 473 = mean(362,263)", "vis": "Slovo calibration VIS_IN/VIS_OUT",
            "counts": {"train_csv": len(rows) + len(miss), "no_pose": len(miss), "cache": len(clips)},
            "n_frames": int(L.sum()), "len_median": float(np.median(L)), "len_q05_q95": np.quantile(L, [.05, .95]).tolist(),
            "n_signers": len({c["signer_id"] for c in clips}), "n_classes": len({c["gloss"] for c in clips}),
            "frame_share": dict(zip(("pose", "left_hand", "right_hand", "face"), P.mean(0).round(4).tolist())),
            "any_hand_share": float((P[:, 1] | P[:, 2]).mean())}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, xy=np.concatenate(xy), vis=np.concatenate(vis), present=P,
             offsets=np.concatenate([[0], np.cumsum(L)]).astype(np.int64), lo=np.zeros(len(L), np.int32),
             hi=L.astype(np.int32), aspect=np.full(len(L), aspect, np.float32), z=np.concatenate(z),
             pose_extra=np.concatenate(extra), e1_center=np.array(ctr, np.float32), e1_scale=np.array(scale, np.float32),
             face_partner=np.concatenate(fpart), clips=np.array(json.dumps(clips)), info=np.array(json.dumps(info)))
    with open(out.with_suffix(".missing.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("sample_id", "reason"), *miss])
    data.load(out)  # проверка формата
    return info


def split(cache: Path) -> dict:
    """Правило предобучения §5.0 п. 2 (как slovo/bukva_pretrain_all, configs/splits.yaml): 5 % исполнителей — val."""
    import yaml
    sc = yaml.safe_load((ROOT / "configs/splits.yaml").read_text())
    clips = json.loads(str(np.load(cache, allow_pickle=False)["clips"]))
    s = {"name": "asl_signs_pretrain_all", "dataset": "asl_signs", "seed": sc["seed"], "disjoint": [["train", "val"]],
         "holdout_frac": sc["pretrain_holdout_frac"], "folds": data.pretrain_split(clips, None, sc["pretrain_holdout_frac"], sc["seed"])}
    data.check_split(s, clips, s["disjoint"], True)
    (ROOT / "splits/asl_signs_pretrain_all.json").write_text(json.dumps(s, indent=1))
    sizes = json.loads((ROOT / "splits/sizes.json").read_text())
    sizes[s["name"]] = data.describe(s, clips)
    (ROOT / "splits/sizes.json").write_text(json.dumps(sizes, ensure_ascii=False, indent=1))
    return sizes[s["name"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=ROOT / "cache/asl_signs.npz")
    a = ap.parse_args()
    with open(SRC / "train.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        assert a.out != ROOT / "cache/asl_signs.npz", "--limit — только в другой файл"
        rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))[:a.limit]]
    print(json.dumps(build(rows, a.out, a.workers), ensure_ascii=False, indent=1))
    if not a.limit:
        print(split(a.out))
