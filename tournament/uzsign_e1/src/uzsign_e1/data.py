"""Данные Э1: кэш признаков из файлов точек Э0, приведение ведущей руки, сплиты (SPEC_E1.md, раздел 3)."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

N_POINTS = 67  # поза 0–24, левая кисть 33–53, правая 54–74 из xyz Э0
MASK_COLUMNS = ("pose", "left_hand", "right_hand")
POINT_IDX = np.r_[0:25, 33:75]  # индексы 67 точек в xyz Э0 [T,553,3]
BLOCKS = (slice(0, 25), slice(25, 46), slice(46, 67))  # поза, левая, правая кисть в 67 точках
POSE_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24))  # левая↔правая сторона позы (SPEC §3)
L_SHOULDER, R_SHOULDER = 11, 12

# Перестановка точек при отражении: пары позы и блоки кистей меняются местами
FLIP_PERM = np.arange(N_POINTS)
for _a, _b in POSE_PAIRS:
    FLIP_PERM[[_a, _b]] = _b, _a
FLIP_PERM[BLOCKS[1]], FLIP_PERM[BLOCKS[2]] = np.arange(46, 67), np.arange(25, 46)


@dataclass(frozen=True)
class Cache:
    """Записи набора подряд: кадры записи i — frames[offsets[i]:offsets[i+1]]."""
    frames: np.ndarray   # float32 [ΣT, 67, 2], нормировано к плечам; NaN заменены на 0
    mask: np.ndarray     # bool [ΣT, 3]: поза, левая, правая кисть
    offsets: np.ndarray  # int64 [n+1]
    clips: list[dict]    # {sample_id, signer_id, gloss, split, dominant}

    def __post_init__(self) -> None:
        n = len(self.clips)
        assert self.offsets.shape == (n + 1,) and self.offsets[0] == 0, self.offsets.shape
        assert self.frames.shape == (int(self.offsets[-1]), N_POINTS, 2), self.frames.shape
        assert self.mask.shape == (int(self.offsets[-1]), 3), self.mask.shape
        assert np.all(np.diff(self.offsets) > 0), "запись без кадров"
        assert np.isfinite(self.frames).all(), "NaN/inf в кэше"

    def clip(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.frames[a:b], self.mask[a:b]


def save_cache(cache: Cache, path: str | Path) -> None:
    np.savez_compressed(path, frames=cache.frames, mask=cache.mask, offsets=cache.offsets,
                        clips=np.array(json.dumps(cache.clips, ensure_ascii=False)))


def load_cache(path: str | Path) -> Cache:
    with np.load(path, allow_pickle=False) as z:
        return Cache(z["frames"], z["mask"], z["offsets"], json.loads(str(z["clips"])))


def normalize_clip(xyz: np.ndarray, present: np.ndarray, width: int, height: int
                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """xyz [T,553,3] (доли кадра, NaN = нет) → frames [T,67,2] в ширинах плеч от середины плеч, mask [T,3].

    Центр и масштаб — медианы по кадрам с позой (константы на запись). None, если позы нет ни в одном кадре.
    """
    assert xyz.ndim == 3 and xyz.shape[1:] == (553, 3) and present.shape == (len(xyz), 4), (xyz.shape, present.shape)
    xy = xyz[:, POINT_IDX, :2].astype(np.float64) * np.array([width, height], np.float64)  # пиксели
    mask = present[:, :3].copy()
    pose = xy[mask[:, 0]]
    if len(pose) == 0:
        return None
    center = np.median((pose[:, L_SHOULDER] + pose[:, R_SHOULDER]) / 2, axis=0)
    scale = np.median(np.linalg.norm(pose[:, L_SHOULDER] - pose[:, R_SHOULDER], axis=1))
    assert np.isfinite(center).all() and scale > 0, (center, scale)
    frames = (xy - center) / scale
    for j, s in enumerate(BLOCKS):  # NaN Э0 должны совпадать с present поблочно
        assert np.array_equal(np.isfinite(frames[:, s]).all((1, 2)), mask[:, j]), f"NaN ≠ present, блок {j}"
    return np.where(np.isfinite(frames), frames, 0.0).astype(np.float32), mask


def canonicalize(frames: np.ndarray, mask: np.ndarray, dominant: str) -> tuple[np.ndarray, np.ndarray]:
    """Приведение к правой ведущей руке: при "left" — x → −x, обмен сторон позы, кистей и столбцов маски."""
    assert frames.ndim == 3 and frames.shape[1:] == (N_POINTS, 2) and mask.shape == (len(frames), 3)
    if dominant in ("right", "unclear"):
        return frames, mask
    if dominant != "left":
        raise ValueError(f"dominant={dominant!r}")
    return frames[:, FLIP_PERM] * np.array([-1, 1], frames.dtype), mask[:, [0, 2, 1]]


def subset(cache: Cache, indices) -> Cache:
    idx = np.asarray(indices, dtype=np.int64)
    rows = np.concatenate([np.arange(cache.offsets[i], cache.offsets[i + 1]) for i in idx])
    lengths = np.diff(cache.offsets)[idx]
    return Cache(cache.frames[rows], cache.mask[rows], np.concatenate([[0], np.cumsum(lengths)]),
                 [cache.clips[i] for i in idx])


def concat_caches(a: Cache, b: Cache) -> Cache:
    return Cache(np.concatenate([a.frames, b.frames]), np.concatenate([a.mask, b.mask]),
                 np.concatenate([a.offsets, b.offsets[1:] + a.offsets[-1]]), a.clips + b.clips)


def detect_dominant(n_left: int, n_right: int, ratio: float) -> str:
    """Ведущая рука по числу кадров с найденной левой и правой кистью (SPEC §3): одна ≥ ratio × другая, иначе unclear."""
    assert ratio > 1, ratio
    if n_left + n_right == 0:
        return "unclear"
    return "left" if n_left >= ratio * n_right else "right" if n_right >= ratio * n_left else "unclear"


def _load_clip(task: tuple[str, tuple[int, int] | None]):
    path, crop = task
    with np.load(path, allow_pickle=False) as z:
        xyz, present, meta = z["xyz"], z["present"], json.loads(str(z["meta"]))
    if crop is not None:  # Bukva: только кадры жеста [begin, end)
        begin, end = crop
        assert 0 <= begin < end <= len(xyz), (path, crop, len(xyz))
        xyz, present = xyz[begin:end], present[begin:end]
    return normalize_clip(xyz, present, int(meta["width"]), int(meta["height"]))


def _read_csv(path: Path, delimiter: str = ",") -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def build_cache(e0_dir: str | Path, dataset: str, out_path: str | Path, ann_path: str | Path | None) -> Cache:
    """Кэш признаков набора из прогона Э0; исключённые записи — в <out>.excluded.csv."""
    e0, out_path = Path(e0_dir), Path(out_path)
    manifest = {r["sample_id"]: r for r in _read_csv(e0 / "manifest.csv")}
    with open(e0 / "index.jsonl", encoding="utf-8") as f:
        index = [json.loads(line) for line in f]
    # skipped в Э0 = файл уже был актуален и не пересчитывался; файл точек есть
    assert {r["status"] for r in index} <= {"ok", "skipped"}, {r["status"] for r in index}
    ann = None if ann_path is None else {r["attachment_id"]: r for r in _read_csv(Path(ann_path), "\t")}
    tasks = [(str(e0 / r["npz_relpath"]),
              None if ann is None else (int(ann[r["sample_id"]]["begin"]), int(ann[r["sample_id"]]["end"])))
             for r in index]
    with Pool() as pool:
        results = pool.map(_load_clip, tasks, chunksize=32)

    frames, masks, clips, excluded = [], [], [], []
    for r, res in zip(index, results):
        m = manifest[r["sample_id"]]
        assert m["dataset"] == dataset and m["signer_id"] == r["signer_id"], (m["dataset"], r["sample_id"])
        if res is None:
            excluded.append({"sample_id": r["sample_id"], "signer_id": r["signer_id"], "reason": "no_pose"})
            continue
        frames.append(res[0])
        masks.append(res[1])
        clips.append({"sample_id": r["sample_id"], "signer_id": r["signer_id"], "gloss": m["gloss"],
                      "split": m["split"]})
    hands: dict[str, np.ndarray] = {}  # кадров с левой, правой кистью по исполнителю (Bukva — после обрезки)
    for c, mk in zip(clips, masks):
        hands[c["signer_id"]] = hands.get(c["signer_id"], 0) + mk[:, 1:].sum(0)
    dominant = {s: detect_dominant(int(lr[0]), int(lr[1]), 1.25) for s, lr in hands.items()}
    for c in clips:
        c["dominant"] = dominant[c["signer_id"]]
    lengths = [len(f) for f in frames]
    cache = Cache(np.concatenate(frames), np.concatenate(masks), np.concatenate([[0], np.cumsum(lengths)]), clips)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_cache(cache, out_path)
    with open(out_path.with_suffix(".excluded.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["sample_id", "signer_id", "reason"])
        w.writeheader()
        w.writerows(excluded)
    print(f"[{dataset}] записей {len(clips)}, кадров {sum(lengths)}, исключено {len(excluded)} (нет позы), "
          f"исполнителей {len(dominant)}, классов {len({c['gloss'] for c in clips})}, "
          f"ведущая рука {dict(sorted(Counter(dominant.values()).items()))}")
    return cache


# ---------- сплиты (SPEC §3; сид передаётся явно, у каждого сплита свой default_rng(seed)) ----------

def _fold(cache: Cache, part_of) -> dict[str, list[str]]:
    """part_of(clip) → 'train' | 'val' | 'test' | None (запись не входит в сплит)."""
    fold = {"train": [], "val": [], "test": []}
    for c in cache.clips:
        p = part_of(c)
        if p is not None:
            fold[p].append(c["sample_id"])
    return fold


def split_by_signers(cache: Cache, frac_val: float, frac_test: float, min_clips_train: int, seed: int) -> dict:
    """Исполнители с ≥ min_clips_train записями — в train; остальные — доли frac_test/frac_val исполнителей."""
    n_clips = Counter(c["signer_id"] for c in cache.clips)
    big = {s for s, n in n_clips.items() if n >= min_clips_train}
    perm = np.random.default_rng(seed).permutation(sorted(n_clips.keys() - big)).tolist()
    n_test, n_val = round(frac_test * len(perm)), round(frac_val * len(perm))
    part = {s: "test" for s in perm[:n_test]} | {s: "val" for s in perm[n_test:n_test + n_val]} \
        | {s: "train" for s in perm[n_test + n_val:]} | {s: "train" for s in big}
    return {"main": _fold(cache, lambda c: part[c["signer_id"]])}


def split_official(cache: Cache, frac_val: float, seed: int) -> dict:
    """Официальный train/test; val — доля исполнителей официального train."""
    assert {c["split"] for c in cache.clips} == {"train", "test"}
    train_s = sorted({c["signer_id"] for c in cache.clips if c["split"] == "train"})
    val_s = set(np.random.default_rng(seed).permutation(train_s)[:round(frac_val * len(train_s))].tolist())
    return {"main": _fold(cache, lambda c: "test" if c["split"] == "test"
                          else "val" if c["signer_id"] in val_s else "train")}


def split_low_resource(cache: Cache, base: dict, n_signers: int, seed: int) -> dict:
    """train — все записи n_signers исполнителей train базового сплита; val/test — как в базовом."""
    fold = base["main"]
    signer = {c["sample_id"]: c["signer_id"] for c in cache.clips}
    train_s = sorted({signer[i] for i in fold["train"]})
    # префикс одной перестановки: подмножество из 10 исполнителей вложено в подмножество из 30
    pick = set(np.random.default_rng(seed).permutation(train_s)[:n_signers].tolist())
    assert len(pick) == n_signers
    return {"main": {"train": [i for i in fold["train"] if signer[i] in pick],
                     "val": list(fold["val"]), "test": list(fold["test"])}}


def split_loso(cache: Cache, test_signers: list[str], always_train: str, frac_val: float, seed: int) -> dict:
    """Фолд на тестового исполнителя; val — случайная доля записей train (кроме always_train)."""
    folds = {}
    for t in test_signers:
        cand = [c["sample_id"] for c in cache.clips if c["signer_id"] not in (t, always_train)]
        val = set(np.random.default_rng(seed).choice(cand, round(frac_val * len(cand)), replace=False).tolist())
        folds[f"test{t}"] = _fold(cache, lambda c: "test" if c["signer_id"] == t
                                  else "val" if c["sample_id"] in val else "train")
    return folds


def check_split(split: dict, cache: Cache, disjoint: list[tuple[str, str]]) -> None:
    """Записи не повторяются и есть в кэше; пары частей из disjoint не делят исполнителей."""
    signer = {c["sample_id"]: c["signer_id"] for c in cache.clips}
    for name, fold in split["folds"].items():
        ids = fold["train"] + fold["val"] + fold["test"]
        assert len(ids) == len(set(ids)), f"{split['name']}/{name}: повтор записей"
        assert set(ids) <= signer.keys(), f"{split['name']}/{name}: записи нет в кэше"
        assert all(fold[p] for p in ("train", "val", "test")), f"{split['name']}/{name}: пустая часть"
        for a, b in disjoint:
            common = {signer[i] for i in fold[a]} & {signer[i] for i in fold[b]}
            assert not common, f"{split['name']}/{name}: исполнители {a}∩{b}: {len(common)}"


def describe_split(split: dict, cache: Cache) -> None:
    clip = {c["sample_id"]: c for c in cache.clips}
    for name, fold in split["folds"].items():
        train_g = {clip[i]["gloss"] for i in fold["train"]}
        parts = []
        for p in ("train", "val", "test"):
            cs = [clip[i] for i in fold[p]]
            g = {c["gloss"] for c in cs}
            parts.append(f"{p}: записей {len(cs)}, исполнителей {len({c['signer_id'] for c in cs})}, "
                         f"классов {len(g)}" + ("" if p == "train" else f" (нет в train: {len(g - train_g)})"))
        print(f"  {split['name']}/{name}: " + "; ".join(parts))


def make_splits(caches: dict[str, Cache], out_dir: str | Path, seed: int) -> dict[str, dict]:
    """Все сплиты SPEC §3 и общего контракта; доли и числа — из SPEC_E1.md, раздел 3 и таблица E1.4."""
    all3 = [("train", "val"), ("train", "test"), ("val", "test")]
    bukva = split_official(caches["bukva"], 0.10, seed)
    specs = [  # (имя, кэш, фолды, пары частей без общих исполнителей)
        ("slovo_si", "slovo", split_by_signers(caches["slovo"], 0.15, 0.15, 500, seed), all3),
        # официальный Slovo: исполнители train и test пересекаются по самому датасету
        ("slovo_official", "slovo", split_official(caches["slovo"], 0.10, seed), [("train", "val")]),
        ("bukva", "bukva", bukva, all3),
        ("bukva_low10", "bukva", split_low_resource(caches["bukva"], bukva, 10, seed), all3),
        ("bukva_low30", "bukva", split_low_resource(caches["bukva"], bukva, 30, seed), all3),
        # пилот: val — записи тех же исполнителей, что и train (исполнителей мало)
        ("pilot_loso", "pilot", split_loso(caches["pilot"], ["002", "003"], "001", 0.15, seed),
         [("train", "test"), ("val", "test")]),
    ]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name, ds, folds, disjoint in specs:
        split = {"name": name, "dataset": ds, "seed": seed, "folds": folds}
        check_split(split, caches[ds], disjoint)
        (out_dir / f"{name}.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
        describe_split(split, caches[ds])
        splits[name] = split
    return splits


ROOT = Path(__file__).resolve().parents[2]  # каталог uzsign_e1
E0_RUNS = ROOT.parent / "uzsign_e0" / "runs"
BUKVA_ANN = ROOT.parent / "datasets" / "bukva" / "bukva" / "annotations.csv"
SOURCES = {"slovo": ("e0_slovo", "slovo", None), "bukva": ("e0_bukva", "bukva", BUKVA_ANN),
           "pilot": ("e0_uzsign_pilot", "uzsign_pilot", None)}

if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        sys.exit("использование: python -m uzsign_e1.data build")
    caches = {name: build_cache(E0_RUNS / run, ds, ROOT / "cache" / f"{name}.npz", ann)
              for name, (run, ds, ann) in SOURCES.items()}
    make_splits(caches, ROOT / "splits", seed=0)
