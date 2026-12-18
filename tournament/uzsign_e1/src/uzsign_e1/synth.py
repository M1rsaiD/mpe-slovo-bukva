"""Синтетические исполнители из реальных записей train (SPEC_E1.md, раздел 4).

params — все ключи обязательны (из конфига), лишние ключи — ошибка:
  shoulder_scale: [lo, hi]  множитель ширины плеч; руки сдвигаются вместе с плечами,
                            затем кадр снова нормируется к ширине плеч (как в data.build_cache)
  arm_scale:      [lo, hi]  множитель длин плечо–локоть и локоть–запястье; кисть сдвигается
                            жёстко вместе с запястьем
  hand_scale:     [lo, hi]  множитель размера кисти относительно её запястья
  tempo:          [lo, hi]  темп: T' = round(T / tempo), > 1 — быстрее
  rot_deg:        [lo, hi]  поворот в плоскости кадра, градусы, вокруг начала координат
                            (= медианная середина плеч записи после нормировки)
  p_flip:         float     вероятность отражения (смена ведущей руки)
Величины из [lo, hi] — равномерно; один набор на синтетического исполнителя, общий для всех его записей.
"""
from __future__ import annotations

import numpy as np

from .data import N_POINTS, Cache, canonicalize

RANGE_KEYS = ("shoulder_scale", "arm_scale", "hand_scale", "tempo", "rot_deg")
# плечо, локоть, запястье позы, точки кисти в позе, блок кисти (его первая точка — запястье)
ARMS = ((11, 13, 15, [17, 19, 21], list(range(25, 46))),   # левая рука
        (12, 14, 16, [18, 20, 22], list(range(46, 67))))   # правая рука
SWAP_DOMINANT = {"right": "left", "left": "right", "unclear": "unclear", "": ""}

def draw_params(params: dict, rng: np.random.Generator) -> dict:
    """Один набор параметров синтетического исполнителя."""
    assert set(params) == {*RANGE_KEYS, "p_flip"}, sorted(set(params) ^ {*RANGE_KEYS, "p_flip"})
    for k in RANGE_KEYS:
        lo, hi = params[k]
        assert lo <= hi and (k == "rot_deg" or lo > 0), (k, lo, hi)
    assert 0.0 <= params["p_flip"] <= 1.0, params["p_flip"]
    p = {k: float(rng.uniform(*params[k])) for k in RANGE_KEYS}
    p["flip"] = bool(rng.random() < params["p_flip"])
    return p


def transform_clip(frames: np.ndarray, mask: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Применяет набор p к одной записи; отсутствующие точки остаются ровно 0."""
    T = len(frames)
    assert frames.shape == (T, N_POINTS, 2) and mask.shape == (T, 3), (frames.shape, mask.shape)
    # темп: ближайший кадр, а не линейная интерполяция — иначе точки смешались бы с нулями пропусков
    idx = np.rint(np.linspace(0, T - 1, max(1, round(T / p["tempo"])))).astype(np.int64)
    x, m = frames[idx].astype(np.float64), mask[idx]
    present = np.repeat(m, [25, 21, 21], axis=1)  # [T', 67]
    assert not x[~present].any(), "отсутствующие точки на входе не 0"
    # смещения считаются от нулевых точек отсутствующей позы и потому там равны 0
    mid = (x[:, 11] + x[:, 12]) / 2
    for sh, el, wr, hp, hand in ARMS:
        x[:, [sh, el, wr, *hp, *hand]] += ((p["shoulder_scale"] - 1) * (x[:, sh] - mid))[:, None]
        x[:, el] += (p["arm_scale"] - 1) * (x[:, el] - x[:, sh])
        x[:, [wr, *hp, *hand]] += ((p["arm_scale"] - 1) * (x[:, wr] - x[:, sh]))[:, None]
        x[:, hp] = x[:, wr, None] + p["hand_scale"] * (x[:, hp] - x[:, wr, None])
        x[:, hand] = x[:, hand[:1]] + p["hand_scale"] * (x[:, hand] - x[:, hand[:1]])
    a = np.deg2rad(p["rot_deg"])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    # повторная нормировка: медианная ширина плеч выросла ровно в shoulder_scale раз
    x = x @ rot.T / p["shoulder_scale"]
    if p["flip"]:
        x, m = canonicalize(x, m, "left")  # то же отражение, что и приведение руки (SPEC §3)
        present = np.repeat(m, [25, 21, 21], axis=1)
    x[~present] = 0.0  # после отражения: иначе −0.0
    return x.astype(np.float32), m


def make_synthetic(cache: Cache, n_per_signer: int, params: dict, rng: np.random.Generator) -> Cache:
    """n_per_signer синтетических исполнителей на каждого исполнителя cache; только синтетические записи."""
    assert n_per_signer >= 1, n_per_signer
    assert all(c["split"] == "train" for c in cache.clips), "синтетика строится только из train"
    by_signer: dict[str, list[int]] = {}
    for i, c in enumerate(cache.clips):
        by_signer.setdefault(c["signer_id"], []).append(i)
    frames, masks, clips = [], [], []
    for src in sorted(by_signer):  # порядок обхода фиксирован — воспроизводимость при одном rng
        for k in range(n_per_signer):
            p = draw_params(params, rng)
            for i in by_signer[src]:
                f, m = transform_clip(*cache.clip(i), p)
                c = cache.clips[i]
                frames.append(f)
                masks.append(m)
                clips.append({"sample_id": f"{c['sample_id']}__syn{k}", "signer_id": f"syn_{src}_{k}",
                              "gloss": c["gloss"], "split": "train",
                              "dominant": SWAP_DOMINANT[c["dominant"]] if p["flip"] else c["dominant"]})
    offsets = np.concatenate([[0], np.cumsum([len(f) for f in frames])]).astype(np.int64)
    return Cache(np.concatenate(frames), np.concatenate(masks), offsets, clips)
