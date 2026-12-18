"""M13-Sohn: вход Sohn из ПОЛНЫХ точек Э0 (543 точки GISLR ← 553 точки Э0) → cache/M13/<набор>.npz (персональные данные).

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src:../uzsign_ai_v2/src python scripts/m13_build.py [slovo bukva uzsl]
Кэш МПК (85 точек, 37 лица) не годится: у Sohn 118 точек, из них 76 лица (губы 40, нос 4, глаза 32) — из 37 точек лица
МПК есть лишь 20 (см. предрегистрацию), поэтому читаются исходные файлы Э0: [T, 553, 3], поза 0–32, левая кисть
33–53, правая 54–74, лицо 75–552 (478 точек; 0–467 = сетка лица GISLR). Индекс GISLR k → Э0: лицо 75 + k, левая кисть
33 + (k − 468), правая 54 + (k − 522). Записи и их кадры — те же, что в кэше МПК (assert по длине):
Slovo — всё видео, Bukva — [begin, end) разметки, корпус УзЖЯ — пилот целиком, YouTube — [start_frame, end_frame)
урока (landmarks/ вместо landmarks_mpk/; сверка 85 точек с landmarks_mpk на каждом уроке).
Частота кадров: GISLR — запись телефоном, ≈ 30 к/с (у Kaggle не опубликована — допущение); записи с |fps − 30| > 1
(YouTube 25, 23,976, 50) приводятся к 30 к/с выбором ближайшего кадра (tf nearest: floor((i + 0,5)·fps/30)).
Выход: xy float32 [ΣT, 118, 2] (NaN — часть не найдена), absent bool [ΣT, 4] (поза, лк, пк, лицо), offsets [n+1],
fps_src [n], clips (sample_id, signer_id, gloss), info (счётчики).
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mpk import data, sohn

ROOT = Path(__file__).resolve().parents[1]
UZ = ROOT.parent
E0 = UZ / "uzsign_e0/runs"
OUT = ROOT / "cache/M13"
GIS2E0 = np.array([75 + k if k < 468 else 33 + k - 468 if k < 489 else 54 + k - 522 for k in sohn.POINT_LANDMARKS])
assert all(k < 468 or 468 <= k < 489 or 522 <= k < 543 for k in sohn.POINT_LANDMARKS)
FPS = 30.0


def to30(n: int, fps: float) -> np.ndarray:
    if abs(fps - FPS) <= 1.0:
        return np.arange(n)
    m = max(1, int(round(n * FPS / fps)))
    return np.minimum(np.floor((np.arange(m) + 0.5) * (fps / FPS)).astype(np.int64), n - 1)


def one(task: tuple) -> tuple:
    path, a, b, fps, key = task
    with np.load(path, allow_pickle=False) as z:
        xyz, present = z[key], z["present"]
        meta = json.loads(str(z["meta"]))
    if key == "xyz":
        assert xyz.shape[1:] == (553, 3), (path, xyz.shape)
    b = len(xyz) if b is None else b
    assert 0 <= a < b <= len(xyz), (path, a, b, len(xyz))
    for j, s in enumerate(data.E0_PART_SLICES):  # контракт Э0: NaN ровно там, где части нет
        assert np.array_equal(np.isfinite(xyz[a:b, s]).all((1, 2)), present[a:b, j]), (path, j)
    if fps is None:
        fps = float(meta.get("fps_container") or 30.0)
    idx = a + to30(b - a, fps)
    return xyz[idx][:, GIS2E0, :2].astype(np.float32), ~present[idx], fps, b - a


_LESSON: dict = {}


def _lesson_init(groups: dict) -> None:
    _LESSON.update(groups)


def lesson(full: str) -> list:
    """Все отрезки одного урока за одно чтение (файл урока — до 30 тыс. кадров × 553 точек)."""
    out = []
    check_mpk_lesson(full, full.replace("/landmarks/", "/landmarks_mpk/"))
    with np.load(full, allow_pickle=False) as z:
        xyz, present = z["xyz"], z["present"]
    for i, a, b, fps in _LESSON[full]:
        for j, s in enumerate(data.E0_PART_SLICES):
            assert np.array_equal(np.isfinite(xyz[a:b, s]).all((1, 2)), present[a:b, j]), (full, j)
        idx = a + to30(b - a, fps)
        out.append((i, (xyz[idx][:, GIS2E0, :2].astype(np.float32), ~present[idx], fps, b - a)))
    return out


def check_mpk_lesson(full: str, mpk: str) -> None:
    """landmarks_mpk (85 точек, корпус) = landmarks[:, MPK_POINTS] — те же кадры и точки."""
    with np.load(full) as f, np.load(mpk) as g:
        a, b = f["xyz"][:, data.MPK_POINTS], g["xyz85"]
    assert a.shape == b.shape and np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-3) and \
        np.array_equal(np.isnan(a), np.isnan(b)), (full, a.shape, b.shape)


def e0_index(run: str) -> dict:
    with open(E0 / run / "index.jsonl", encoding="utf-8") as f:
        return {r["sample_id"]: E0 / run / r["npz_relpath"] for r in map(json.loads, f)}


def tasks_for(name: str) -> tuple[list, list[dict], np.ndarray]:
    if name in ("slovo", "bukva"):
        c = data.load(ROOT / f"cache/{name}.npz")
        idx = e0_index(f"e0_{name}")
        ann = None
        if name == "bukva":
            import csv
            with open(UZ / "datasets/bukva/bukva/annotations.csv", newline="", encoding="utf-8") as f:
                ann = {r["attachment_id"]: r for r in csv.DictReader(f, delimiter="\t")}
        T = []
        for cl in c["clips"]:
            s = cl["sample_id"]
            ab = (int(ann[s]["begin"]), int(ann[s]["end"])) if ann else (0, None)
            T.append((str(idx[s]), *ab, None, "xyz"))
        return T, c["clips"], (c["hi"] - c["lo"])
    assert name == "uzsl", name
    sys.path.insert(0, str(UZ / "uzsign_ai_v2/src"))
    from uzv2.cache import assert_not_heldout, youtube_records
    c = data.load(UZ / "uzsign_ai_v2/cache/uzsl.npz")
    pidx = e0_index("e0_uzsign_pilot")
    yt = {r["sample_id"]: r for r in youtube_records()[0]}
    T, lessons = [], set()
    for cl in c["clips"]:
        s = cl["sample_id"]
        if cl["source"] == "pilot":
            T.append((str(pidx[s.split("/", 1)[1]]), 0, None, 30.0, "xyz"))  # пилот ≈ 30 к/с (uzv2.cache)
        else:
            r = yt[s]
            full = r["path"].replace("/landmarks_mpk/", "/landmarks/")
            assert full != r["path"] and Path(full).is_file(), full
            assert_not_heldout(full)
            lessons.add((full, r["path"]))
            T.append((full, r["a"], r["b"], r["fps"], "xyz"))
    return T, c["clips"], (c["hi"] - c["lo"])


ASL = UZ / "datasets/asl_signs"
LOC = np.array(sohn.POINT_LANDMARKS)


def asl_one(rel: str) -> tuple:
    """Сырой parquet GISLR (543 строки на кадр: лицо, левая кисть, поза, правая кисть — как их decode_tfrec) → 118 точек."""
    import pyarrow.parquet as pq
    t = pq.read_table(ASL / rel, columns=["x", "y"])
    xy = np.stack([t["x"].to_numpy(zero_copy_only=False), t["y"].to_numpy(zero_copy_only=False)], 1).astype(np.float32)
    xy = xy.reshape(-1, 543, 2)
    nan = np.isnan(xy).all(2)
    absent = np.stack([nan[:, 489:522].all(1), nan[:, 468:489].all(1), nan[:, 522:543].all(1), nan[:, :468].all(1)], 1)
    return xy[:, LOC], absent, 30.0, len(xy)


def build_asl() -> dict:
    """Э0 турнира (0059/0060): asl-signs в формате входа Sohn — из исходных parquet (их же вход), без Э0 и без смены fps."""
    import csv
    rows = list(csv.DictReader(open(ASL / "train.csv", newline="")))
    with Pool(16) as pool:
        res = pool.map(asl_one, [r["path"] for r in rows], chunksize=64)
    xy, absent, _, L = zip(*res)
    lens = np.array(L)
    n_empty = sum(bool(np.isnan(sohn.filter_nans(a, b)[0]).all()) for a, b in zip(xy, absent))
    info = {"dataset": "asl_signs", "n": len(xy), "n_frames": int(lens.sum()), "points": "POINT_LANDMARKS Sohn (118), из parquet GISLR",
            "len_pct": np.percentile(lens, [0, 50, 90, 99, 100]).astype(int).tolist(), "records_without_any_point": n_empty,
            "over_max_len": int((lens > sohn.MAX_LEN).sum()), "note": "данные соревнования: только этот ПК (LICENSE_NOTE.md)"}
    keep = [{"sample_id": r["sequence_id"], "signer_id": r["participant_id"], "gloss": r["sign"]} for r in rows]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "asl.npz", xy=np.concatenate(xy), absent=np.concatenate(absent),
             offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), fps_src=np.full(len(xy), 30.0, np.float32),
             clips=np.array(json.dumps(keep)), info=np.array(json.dumps(info, ensure_ascii=False)))
    (OUT / "asl_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print("asl", json.dumps(info, ensure_ascii=False), flush=True)
    return info


def build(name: str) -> dict:
    if name == "asl":
        return build_asl()
    tasks, clips, L_mpk = tasks_for(name)
    return build_tasks(name, tasks, clips, L_mpk)


def build_tasks(name: str, tasks: list, clips: list[dict], L_mpk) -> dict:
    """Задачи (путь, a, b, fps, ключ) → cache/M13/<name>.npz; L_mpk — длины записей в кэше МПК (сверка кадров)."""
    groups: dict = {}
    for i, t in enumerate(tasks):
        if "/landmarks/" in t[0] and ("youtube_" in t[0] or "heldout_" in t[0]):  # большие файлы уроков — одно чтение на урок
            groups.setdefault(t[0], []).append((i, t[1], t[2], t[3]))
    rest = [i for i, t in enumerate(tasks) if t[0] not in groups]
    with Pool(16) as pool:
        res = dict(zip(rest, pool.map(one, [tasks[i] for i in rest], chunksize=8)))
    with Pool(6, initializer=_lesson_init, initargs=(groups,)) as pool:  # уроки большие: 6 процессов (память)
        for part in pool.imap_unordered(lesson, sorted(groups)):
            res.update(part)
    res = [res[i] for i in range(len(tasks))]
    xy, absent, fps, L = zip(*res)
    assert np.array_equal(np.array(L), L_mpk), f"{name}: кадры записей ≠ кэшу МПК"
    xy, absent = list(xy), list(absent)
    n_empty = 0
    for i in range(len(xy)):
        xf, af = sohn.filter_nans(xy[i], absent[i])
        n_empty += bool(np.isnan(xf).all())
    lens = np.array([len(a) for a in xy])
    info = {"dataset": name, "n": len(xy), "n_frames": int(lens.sum()), "points": "POINT_LANDMARKS Sohn (118), из полных точек Э0",
            "fps_src": dict(Counter(round(f, 2) for f in fps)), "resampled_to_30": int(sum(abs(f - FPS) > 1 for f in fps)),
            "len_after_fps_pct": np.percentile(lens, [0, 50, 90, 99, 100]).astype(int).tolist(),
            "records_without_any_point": n_empty,
            "over_max_len": int((lens > sohn.MAX_LEN).sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    keep = [{"sample_id": c["sample_id"], "signer_id": c["signer_id"], "gloss": c["gloss"]} for c in clips]
    np.savez(OUT / f"{name}.npz", xy=np.concatenate(xy), absent=np.concatenate(absent),
             offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), fps_src=np.array(fps, np.float32),
             clips=np.array(json.dumps(keep, ensure_ascii=False)), info=np.array(json.dumps(info, ensure_ascii=False)))
    (OUT / f"{name}_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(name, json.dumps(info, ensure_ascii=False), flush=True)
    return info


def load(name: str) -> dict:
    """name — набор в cache/M13/ или путь к .npz (ALL-UZ ×10: uzsign_ai_v2/datasets_local/UZSL_X10/uzsl_x10_sohn.npz)."""
    with np.load(name if name.endswith(".npz") else OUT / f"{name}.npz", allow_pickle=False) as z:
        c = {k: z[k] for k in ("xy", "absent", "offsets", "fps_src")}
        c["clips"], c["info"] = json.loads(str(z["clips"])), json.loads(str(z["info"]))
    assert len(c["offsets"]) == len(c["clips"]) + 1 and c["offsets"][-1] == len(c["xy"])
    return c


if __name__ == "__main__":
    for nm in sys.argv[1:] or ["bukva", "slovo", "uzsl", "asl"]:
        if (OUT / f"{nm}.npz").is_file():
            print(nm, "готово")
            continue
        build(nm)
