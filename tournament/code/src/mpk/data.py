"""Кэш входа МПК из файлов точек Э0 (SPEC_MPK §2, §5.0).

python -m mpk.data build --config configs/data.yaml      (из каталога osnovnaya_model, PYTHONPATH=src)
python -m mpk.data splits --config configs/splits.yaml   (PYTHONPATH=src:../uzsign_e1/src; разбиения §5.0–5.1)

Кэш набора `cache/<имя>.npz` (без pickle), записи подряд, кадры записи i — [offsets[i], offsets[i+1]):
  xy       float16 [ΣT,85,2]  x, y MediaPipe (доли кадра; y ещё НЕ умножен на H/W), пропуски интерполированы, отсутствие — 0
  vis      float16 [ΣT,6]     pose_vis 6 точек позы (0 там, где позы нет)
  present  bool    [ΣT,4]     часть найдена в кадре: поза, левая кисть, правая кисть, лицо (= маска m; на заполненных кадрах 0)
  offsets  int64   [n+1]
  lo, hi   int32   [n]        границы жеста внутри сохранённого отрезка (Bukva — с полями для сдвига границ)
  aspect   float32 [n]        H / W
  z        float16 [ΣT,85]    z MediaPipe тех же точек, интерполирована как xy (A-z)
  pose_extra float16 [ΣT,19,2] точки позы E1_EXTRA (0–10, 15–22), как xy — для входа E1 (мост M2, 67 точек)
  e1_center, e1_scale float32 [n,2], [n]  нормировка E1 (uzsign_e1.data.normalize_clip): медианы середины и ширины
                      плеч по кадрам жеста [lo, hi) с позой, в изотропных координатах (x, y·H/W)
  clips    JSON: sample_id, signer_id, gloss, split (официальный)
  info     JSON: счётчики по стадиям (§5.0), sha256 модели Э0, поля Bukva
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

# §2.1: индексы MediaPipe лица (Uthus et al., YouTube-ASL, arXiv:2306.15162, разд. 4.1, сноски 5–6; сверка с PDF — открытый вопрос)
POSE_MP = (11, 12, 13, 14, 23, 24)
FACE_MP = (0, 4, 13, 14, 17, 33, 37, 39, 46, 52, 55, 61, 64, 81, 82, 93, 133, 151, 152, 159, 172, 178, 181,
           263, 269, 276, 282, 285, 291, 294, 311, 323, 362, 386, 397, 468, 473)
# раскладка xyz Э0 [T,553,3]: поза 0–32, левая кисть 33–53, правая 54–74, лицо 75–552
MPK_POINTS = np.array([*POSE_MP, *range(33, 54), *range(54, 75), *(75 + i for i in FACE_MP)], np.int64)
PART_SLICES = (slice(0, 6), slice(6, 27), slice(27, 48), slice(48, 85))  # = столбцы present: поза, лк, пк, лицо
POINT_PART = np.repeat(np.arange(4), [6, 21, 21, 37])                     # столбец present для каждой из 85 точек
E0_PART_SLICES = (slice(0, 33), slice(33, 54), slice(54, 75), slice(75, 553))
E1_EXTRA = tuple(i for i in range(25) if i not in POSE_MP)               # 19 точек позы E1 вне 85 точек МПК
E1_POSE = [POSE_MP.index(i) if i in POSE_MP else 85 + E1_EXTRA.index(i) for i in range(25)]  # поза E1 0–24 в [85+19]
assert len(MPK_POINTS) == 85 and len(set(MPK_POINTS.tolist())) == 85
# A-доминант (§10.1 п. 2, §10.9 п. 22, вариант а): партнёры точек лица 37, 82, 178, 181, которых нет среди 37 точек;
# хранятся в кэше только для отражения, вход модели — 85 точек
FACE_PARTNER = (267, 312, 402, 405)
FACE_OBJ = Path(__file__).parent / "assets/canonical_face_model.obj"
# источник пар: каноническая геометрия лица MediaPipe (google-ai-edge/mediapipe, master,
# mediapipe/modules/face_geometry/data/canonical_face_model.obj, загружен 24.10.2026, sha256 ниже); 468 вершин
FACE_OBJ_SHA256 = "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618"


def face_pairs() -> np.ndarray:
    """Симметричный партнёр каждой из 478 точек сетки лица: вершина j, ближайшая к (−x, y, z) вершины i канонической
    модели (у неё зеркальная симметрия точная, расхождение 0); радужки (468–477 нет в модели) — центры 468 ↔ 473 и
    контуры 469–472 ↔ 474–477 по порядку."""
    import hashlib
    assert hashlib.sha256(FACE_OBJ.read_bytes()).hexdigest() == FACE_OBJ_SHA256, "другая версия canonical_face_model.obj"
    v = np.array([[float(t) for t in ln.split()[1:4]] for ln in FACE_OBJ.read_text().splitlines() if ln.startswith("v ")])
    assert v.shape == (468, 3), v.shape
    d = np.linalg.norm(v[:, None] - (v * [-1, 1, 1])[None], axis=-1)
    p = d.argmin(1)
    assert d.min(1).max() < 1e-6 and (p[p] == np.arange(468)).all(), "модель лица не симметрична"
    return np.concatenate([p, [473, 474, 475, 476, 477, 468, 469, 470, 471, 472]])


def mirror_points() -> np.ndarray:
    """Перестановка 85 + 4 точек при отражении (поза, кисти — смена сторон; лицо — симметричные пары по face_pairs)."""
    fp, ext = face_pairs(), [*FACE_MP, *FACE_PARTNER]
    face = [48 + ext.index(fp[i]) if ext.index(fp[i]) < 37 else 85 + ext.index(fp[i]) - 37 for i in ext]
    perm = np.array([1, 0, 3, 2, 5, 4, *range(27, 48), *range(6, 27), *face])
    assert sorted(perm) == list(range(89)) and (perm[perm] == np.arange(89)).all()
    return perm


def interpolate(a: np.ndarray, present: np.ndarray) -> np.ndarray:
    """a [T,...] (NaN там, где present=False) → линейная интерполяция по найденным кадрам, на краях — ближайший
    найденный кадр (np.interp держит крайние значения); части нет ни в одном кадре — нули (§2.3)."""
    assert present.dtype == bool and present.shape == (len(a),), (present.shape, a.shape)
    if not present.any():
        return np.zeros(a.shape, np.float32)
    t = np.flatnonzero(present)
    flat = a.reshape(len(a), -1)
    assert np.isfinite(flat[t]).all(), "NaN в найденном кадре"
    out = np.stack([np.interp(np.arange(len(a)), t, flat[t, j]) for j in range(flat.shape[1])], 1)
    return out.reshape(a.shape).astype(np.float32)


def clip_arrays(xyz: np.ndarray, present: np.ndarray, pose_vis: np.ndarray) -> tuple[np.ndarray, ...]:
    """Э0 одной записи → (xy [T,85,2], vis [T,6], present [T,4]) по §2.2–2.3."""
    T = len(xyz)
    assert xyz.shape == (T, 553, 3) and present.shape == (T, 4) and pose_vis.shape == (T, 33), (xyz.shape,)
    for j, s in enumerate(E0_PART_SLICES):  # контракт Э0: NaN ровно там, где часть не найдена
        assert np.array_equal(np.isfinite(xyz[:, s]).all((1, 2)), present[:, j]), f"NaN ≠ present, часть {j}"
    sel = xyz[:, MPK_POINTS, :2]
    xy = np.concatenate([interpolate(sel[:, s], present[:, j]) for j, s in enumerate(PART_SLICES)], 1)
    vis = np.where(present[:, :1], np.nan_to_num(pose_vis[:, list(POSE_MP)]), 0.0)
    return xy, vis.astype(np.float32), present.copy()


def _load(task: tuple[str, tuple[int, int] | None, int]):
    path, crop, margin = task
    with np.load(path, allow_pickle=False) as z:
        xyz, present, vis, meta = z["xyz"], z["present"], z["pose_vis"], json.loads(str(z["meta"]))
    pres0 = present
    xy, vis, present = clip_arrays(xyz, present, vis)  # интерполяция по всему видео, потом обрезка
    z = np.concatenate([interpolate(xyz[:, MPK_POINTS[s], 2], pres0[:, j]) for j, s in enumerate(PART_SLICES)], 1)
    extra = interpolate(xyz[:, list(E1_EXTRA), :2], pres0[:, 0])
    fpart = interpolate(xyz[:, [75 + i for i in FACE_PARTNER], :2], pres0[:, 3])
    lo, hi = 0, len(xy)
    if crop is not None:  # Bukva: жест [begin, end) + поля margin для сдвига границ (§4)
        b, e = crop
        assert 0 <= b < e <= len(xy), (path, crop, len(xy))
        a0, a1 = max(0, b - margin), min(len(xy), e + margin)
        xy, vis, present, z, extra, fpart, lo, hi = (xy[a0:a1], vis[a0:a1], present[a0:a1], z[a0:a1], extra[a0:a1],
                                                     fpart[a0:a1], b - a0, e - a0)
    aspect = int(meta["height"]) / int(meta["width"])
    # нормировка E1 по кадрам жеста с позой (как normalize_clip E1 на обрезанной записи); позы нет — NaN, падение в build
    sh = xy[lo:hi, :2].astype(np.float64) * [1.0, aspect]
    sh = sh[present[lo:hi, 0]]
    ctr = np.median((sh[:, 0] + sh[:, 1]) / 2, 0) if len(sh) else np.full(2, np.nan)
    scale = np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1)) if len(sh) else np.nan
    return (xy.astype(np.float16), vis.astype(np.float16), present, lo, hi, aspect, meta["model_sha256"],
            z.astype(np.float16), extra.astype(np.float16), ctr, scale, fpart.astype(np.float16))


def _csv(path: Path, delimiter: str = ",") -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def build(name: str, dc: dict, cfg: dict, out_dir: Path) -> dict:
    """Кэш одного набора; ничего не пропускается молча — все расхождения в info.counts и <имя>.missing.csv."""
    e0 = Path(cfg["e0_runs"]) / dc["e0"]
    data_root = Path(json.loads((e0 / "run_extract.json").read_text())["config"]["data_root"])
    excl = set(dc["exclude_glosses"])
    manifest = [r for r in _csv(e0 / "manifest.csv") if r["dataset"] == dc["dataset"]]
    assert len(manifest) == len(_csv(e0 / "manifest.csv")), f"{name}: чужие записи в описи"
    with open(e0 / "index.jsonl", encoding="utf-8") as f:
        index = {r["sample_id"]: r for r in map(json.loads, f)}
    assert {r["status"] for r in index.values()} <= {"ok", "skipped"}, {r["status"] for r in index.values()}
    kept = [r for r in manifest if r["gloss"] not in excl]
    on_disk = [r for r in kept if r["video_relpath"] and (data_root / r["video_relpath"]).is_file()]
    have = [r for r in on_disk if r["sample_id"] in index and (e0 / index[r["sample_id"]]["npz_relpath"]).is_file()]
    have_ids, disk_ids = {r["sample_id"] for r in have}, {r["sample_id"] for r in on_disk}
    no_e0 = [r for r in on_disk if r["sample_id"] not in have_ids]
    stale = [s for s in index if s not in disk_ids]  # .npz есть, видео нет / исключено
    ann = None
    if dc["crop"]:
        ann = {r["attachment_id"]: r for r in _csv(Path(cfg["bukva_annotations"]), "\t")}
    tasks = [(str(e0 / index[r["sample_id"]]["npz_relpath"]),
              None if ann is None else (int(ann[r["sample_id"]]["begin"]), int(ann[r["sample_id"]]["end"])),
              cfg["bukva_margin"]) for r in have]
    with Pool() as pool:
        res = pool.map(_load, tasks, chunksize=16)
    shas = {r[6] for r in res}
    assert shas == {cfg["e0_model_sha256"]}, f"{name}: sha256 модели Э0 {shas}"
    xy, vis, pres, lo, hi, aspect, _, z, extra, e1c, e1s, fpart = zip(*res)
    e1c, e1s = np.array(e1c, np.float32), np.array(e1s, np.float32)
    bad = [c["sample_id"] for c, s in zip(have, e1s) if not s > 0]
    assert not bad, f"{name}: нет позы (или ширина плеч 0) в кадрах жеста — нормировка E1 не определена: {bad[:5]} из {len(bad)}"
    lengths = np.array([len(a) for a in xy])
    assert (lengths > 0).all(), "запись без кадров"
    clips = [{"sample_id": r["sample_id"], "signer_id": r["signer_id"], "gloss": r["gloss"], "split": r["split"]}
             for r in have]
    counts = {"manifest": len(manifest), "excluded_gloss": len(manifest) - len(kept), "manifest_kept": len(kept),
              # видео не было при описи Э0 (путь пуст): после докачки нужна новая опись Э0
              "manifest_no_video_path": sum(not r["video_relpath"] for r in kept),
              "on_disk": len(on_disk), "e0_ok": len(have), "on_disk_without_e0": len(no_e0),
              "e0_without_video_or_excluded": len(stale), "cache": len(clips)}
    info = {"dataset": name, "counts": counts, "exclude_glosses": sorted(excl), "e0_model_sha256": cfg["e0_model_sha256"],
            "bukva_margin": cfg["bukva_margin"] if dc["crop"] else None, "n_frames": int(lengths.sum()),
            "n_signers": len({c["signer_id"] for c in clips}), "n_classes": len({c["gloss"] for c in clips})}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", xy=np.concatenate(xy), vis=np.concatenate(vis), present=np.concatenate(pres),
             offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
             lo=np.array(lo, np.int32), hi=np.array(hi, np.int32), aspect=np.array(aspect, np.float32),
             z=np.concatenate(z), pose_extra=np.concatenate(extra), e1_center=e1c, e1_scale=e1s,
             face_partner=np.concatenate(fpart),
             clips=np.array(json.dumps(clips, ensure_ascii=False)), info=np.array(json.dumps(info, ensure_ascii=False)))
    with open(out_dir / f"{name}.missing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "reason"])
        w.writerows([(r["sample_id"], "on_disk_without_e0") for r in no_e0] + [(s, "e0_without_video_or_excluded")
                                                                                for s in stale])
    print(f"[{name}] {counts}; кадров {info['n_frames']}, исполнителей {info['n_signers']}, классов {info['n_classes']}")
    return info


OPTIONAL = {"z", "pose_extra", "e1_center", "e1_scale", "face_partner"}


def load(path: str | Path) -> dict:
    """Кэш набора → dict массивов + clips/info; проверка согласованности форм."""
    with np.load(path, allow_pickle=False) as z:
        c = {k: z[k] for k in ("xy", "vis", "present", "offsets", "lo", "hi", "aspect")}
        c |= {k: z[k] for k in OPTIONAL if k in z}  # нужны только A-z и входу E1 (проверяет augment.GpuSet)
        c["clips"], c["info"] = json.loads(str(z["clips"])), json.loads(str(z["info"]))
    n, F = len(c["clips"]), int(c["offsets"][-1])
    assert c["xy"].shape == (F, 85, 2) and c["vis"].shape == (F, 6) and c["present"].shape == (F, 4), c["xy"].shape
    assert c["offsets"].shape == (n + 1,) and c["lo"].shape == c["hi"].shape == c["aspect"].shape == (n,)
    L = np.diff(c["offsets"])
    assert ((0 <= c["lo"]) & (c["lo"] < c["hi"]) & (c["hi"] <= L)).all(), "границы жеста вне отрезка"
    assert np.isfinite(c["xy"]).all() and np.isfinite(c["aspect"]).all(), "NaN/inf в кэше"
    shapes = {"z": (F, 85), "pose_extra": (F, len(E1_EXTRA), 2), "e1_center": (n, 2), "e1_scale": (n,),
              "face_partner": (F, len(FACE_PARTNER), 2)}
    for k in OPTIONAL & c.keys():
        assert c[k].shape == shapes[k] and np.isfinite(c[k]).all(), (k, c[k].shape)
    return c


# ---------- разбиения (§5.0, §5.1); затравка явная, у каждого фолда свой default_rng([seed, k]) ----------

def _parts(clips: list[dict], part_of) -> dict[str, list[str]]:
    """part_of(signer_id) → 'train' | 'val' | 'test' для каждой записи."""
    fold = {"train": [], "val": [], "test": []}
    for c in clips:
        fold[part_of(c["signer_id"])].append(c["sample_id"])
    return fold


def _rest(clips: list[dict], min_clips_train: int | None) -> tuple[Counter, list[str], list[str]]:
    """(записей на исполнителя, «тяжёлые» с ≥ min_clips_train записями — всегда train, остальные)."""
    n = Counter(c["signer_id"] for c in clips)
    big = sorted(s for s, k in n.items() if min_clips_train is not None and k >= min_clips_train)
    return n, big, sorted(n.keys() - set(big))


def signer_folds(clips: list[dict], n_folds: int, min_clips_train: int | None, val_frac: float,
                 seed: int) -> tuple[dict, dict[str, int], list[str]]:
    """Протокол П: «тяжёлые» — всегда train; остальные исполнители — в n_folds групп со стратификацией по числу
    записей (сортировка по убыванию, ничьи — случайно; каждый блок из n_folds подряд — случайная перестановка
    групп). Фолд k: test — группа k, val — round(val_frac·N) исполнителей остальных групп, train — прочие."""
    n, big, rest = _rest(clips, min_clips_train)
    rng = np.random.default_rng(seed)
    order = sorted(rng.permutation(rest).tolist(), key=lambda s: -n[s])  # sorted устойчив: ничьи — случайно
    group = {}
    for i in range(0, len(order), n_folds):
        for g, s in zip(rng.permutation(n_folds).tolist(), order[i:i + n_folds]):
            group[s] = g
    folds = {}
    for k in range(n_folds):
        others = sorted(s for s in rest if group[s] != k)
        val = set(np.random.default_rng([seed, k]).permutation(others)[:round(val_frac * len(others))].tolist())
        folds[f"fold{k + 1}"] = _parts(clips, lambda s: "test" if group.get(s) == k else "val" if s in val
                                       else "train")
    return folds, group, big


def pretrain_split(clips: list[dict], min_clips_train: int | None, holdout_frac: float, seed: int) -> dict:
    """§5.0 п. 2: все записи в train, кроме round(holdout_frac·N) исполнителей (не «тяжёлых») в val для выбора
    контрольной точки; test пуст — качество переноса меряется на UZSign.AI."""
    _, _, rest = _rest(clips, min_clips_train)
    val = set(np.random.default_rng(seed).permutation(rest)[:round(holdout_frac * len(rest))].tolist())
    return {"all": _parts(clips, lambda s: "val" if s in val else "train")}


def check_split(split: dict, clips: list[dict], disjoint: list[list[str]], allow_empty_test: bool) -> None:
    """§5.0–5.1: объединение частей = весь кэш, без повторов; части из disjoint не делят исполнителей."""
    signer = {c["sample_id"]: c["signer_id"] for c in clips}
    assert len(signer) == len(clips), "повтор sample_id в кэше"
    for name, f in split["folds"].items():
        ids = f["train"] + f["val"] + f["test"]
        assert len(ids) == len(set(ids)), f"{split['name']}/{name}: повтор записей"
        assert set(ids) == signer.keys(), f"{split['name']}/{name}: объединение {len(set(ids))} ≠ кэш {len(signer)}"
        assert f["train"] and f["val"] and (f["test"] or allow_empty_test), f"{split['name']}/{name}: пустая часть"
        for a, b in disjoint:
            common = {signer[i] for i in f[a]} & {signer[i] for i in f[b]}
            assert not common, f"{split['name']}/{name}: общие исполнители {a}∩{b}: {len(common)}"


def describe(split: dict, clips: list[dict]) -> dict:
    """{фолд: {часть: [записей, исполнителей, классов, классов вне train]}} — для отчёта и журнала."""
    clip = {c["sample_id"]: c for c in clips}
    out = {}
    for name, f in split["folds"].items():
        tg = {clip[i]["gloss"] for i in f["train"]}
        out[name] = {p: [len(f[p]), len({clip[i]["signer_id"] for i in f[p]}), len({clip[i]["gloss"] for i in f[p]}),
                         len({clip[i]["gloss"] for i in f[p]} - tg)] for p in ("train", "val", "test")}
        print(f"  {split['name']}/{name}: " + "; ".join(f"{p} {v[0]} зап., {v[1]} исп., {v[2]} кл."
                                                        + (f" (вне train {v[3]})" if p != "train" else "")
                                                        for p, v in out[name].items()))
    return out


def shot_subset(split: dict, clips: list[dict], k: int, seed: int) -> dict:
    """Лестница M6 (§6): в train каждого фолда — k записей на класс (меньше, если столько нет), случайно с затравкой
    [seed, k, фолд]; val и test без изменений. Подмножество — замысел опыта (как E1.4), поэтому partial_split_ok."""
    gloss = {c["sample_id"]: c["gloss"] for c in clips}
    folds = {}
    for j, (name, f) in enumerate(sorted(split["folds"].items())):
        rng = np.random.default_rng([seed, k, j])
        by = {}
        for i in f["train"]:
            by.setdefault(gloss[i], []).append(i)
        train = sorted(i for g in sorted(by) for i in rng.permutation(by[g])[:k].tolist())
        assert set(train) <= set(f["train"]) and len({gloss[i] for i in train}) == len(by), (name, k)
        folds[name] = {"train": train, "val": f["val"], "test": f["test"]}
    return {**{x: v for x, v in split.items() if x != "folds"}, "name": f"{split['name']}_k{k}", "shots": k,
            "source": split["name"], "folds": folds}


def make_splits(cfg: dict) -> dict:
    """Все разбиения §5.0–5.1 из кэшей → <out_dir>/<имя>.json; старые разбиения E1 → <out_dir>/do_dokachki/."""
    from types import SimpleNamespace

    from uzsign_e1.data import split_official  # то же правило, что в E1

    out, seed = Path(cfg["out_dir"]), cfg["seed"]
    old = out / "do_dokachki"
    if not old.exists():  # копия «до докачки» делается один раз и не перезаписывается
        shutil.copytree(cfg["e1_splits"], old)
    clips = {n: json.loads(str(np.load(Path(cfg["cache_dir"]) / f"{n}.npz", allow_pickle=False)["clips"]))
             for n in ("slovo", "bukva", "pilot")}
    fc, all3, sizes = cfg["folds"], [["train", "val"], ["train", "test"], ["val", "test"]], {}
    specs = []  # (имя, набор, фолды, disjoint, пустой test допустим, доп. поля)
    for ds in ("slovo", "bukva"):
        mct = cfg[ds]["min_clips_train"]
        folds, group, big = signer_folds(clips[ds], fc["n"], mct, fc["val_frac"], seed)
        specs.append((f"{ds}_p5", ds, folds, all3, False,
                      {"always_train": big, "groups": group, "n_folds": fc["n"], "val_frac": fc["val_frac"]}))
        specs.append((f"{ds}_pretrain_all", ds, pretrain_split(clips[ds], mct, cfg["pretrain_holdout_frac"], seed),
                      [["train", "val"]], True, {"holdout_frac": cfg["pretrain_holdout_frac"]}))
    # официальные — только для сравнения с литературой; у Slovo исполнители train и test пересекаются
    for ds, disj in (("slovo", [["train", "val"]]), ("bukva", all3)):
        specs.append((f"{ds}_official", ds, split_official(SimpleNamespace(clips=clips[ds]), cfg["official_val_frac"],
                                                           seed), disj, False, {}))
    # пилот не докачивался: берём ровно разбиение E1.5 (val в split_loso зависит от порядка записей в кэше)
    pc = cfg["pilot"]
    pilot = json.loads((old / "pilot_loso.json").read_text())["folds"]
    assert sorted(pilot) == [f"test{t}" for t in pc["test_signers"]], sorted(pilot)
    specs.append(("pilot_loso", "pilot", pilot, [["train", "test"], ["val", "test"]], False,
                  {"always_train": [pc["always_train"]], "source": "uzsign_e1/splits/pilot_loso.json"}))
    out.mkdir(parents=True, exist_ok=True)
    for name, ds, folds, disjoint, empty_test, extra in specs:
        split = {"name": name, "dataset": ds, "seed": seed, "disjoint": disjoint, **extra, "folds": folds}
        check_split(split, clips[ds], disjoint, empty_test)
        (out / f"{name}.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
        sizes[name] = describe(split, clips[ds])
    for name, ks in cfg["shots"].items():  # лестница примеров на класс M6 (подмножества train)
        base = json.loads((out / f"{name}.json").read_text())
        ds = base["dataset"]
        for k in ks:
            split = shot_subset(base, clips[ds], k, seed)
            (out / f"{split['name']}.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
            sizes[split["name"]] = describe(split, clips[ds])
    # M7 (§10.2 п. 5), рычаг no_event разбора трансформера E1: официальное Slovo без класса no_event во всех частях
    off = json.loads((out / "slovo_official.json").read_text())
    gl = {c["sample_id"]: c["gloss"] for c in clips["slovo"]}
    noev = {**off, "name": "slovo_official_noev", "source": "slovo_official",
            "folds": {k: {r: [i for i in v if gl[i] != "no_event"] for r, v in f.items()} for k, f in off["folds"].items()}}
    (out / "slovo_official_noev.json").write_text(json.dumps(noev, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes["slovo_official_noev"] = describe(noev, clips["slovo"])
    (out / "sizes.json").write_text(json.dumps(sizes, ensure_ascii=False, indent=1), encoding="utf-8")
    return sizes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "splits"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.cmd == "splits":
        make_splits(cfg)
    else:
        infos = {n: build(n, dc, cfg, Path(cfg["out_dir"])) for n, dc in cfg["datasets"].items()}
        Path(cfg["out_dir"], "counts.json").write_text(json.dumps(infos, ensure_ascii=False, indent=1))
