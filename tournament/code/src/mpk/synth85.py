"""A-синт (SPEC_MPK §6): синтетические исполнители E1 (uzsign_e1.synth) на сыром входе МПК — 85 точек (x, y) в долях кадра.

Логика E1 без изменений, кроме раскладки точек: один набор параметров на синтетического исполнителя, только из train;
  shoulder_scale  ширина плеч ×s, руки сдвигаются вместе с плечами;
  arm_scale       длины плечо–локоть и локоть–запястье ×a, кисть сдвигается жёстко вместе с запястьем;
  hand_scale      размер кисти ×h относительно её запястья;
  rot_deg         поворот в плоскости кадра вокруг медианной середины плеч записи; затем, как в E1, всё ÷s вокруг неё
                  (повторная нормировка к ширине плеч).
Отличия от E1 (раскладка, не логика): запястье — точка 0 кисти (в 85 точках нет запястья позы); геометрия — в изотропных
координатах (x, y·H/W); темп и отражение E1 не переносятся: темп в E1 был выключен (tempo [1, 1]), отражение (p_flip) —
не синтетика пропорций, а зеркалирование, которое в A0 выключено (§4). Отсутствующие точки (0, 0) остаются 0.
"""
from __future__ import annotations

import numpy as np

KEYS = ("shoulder_scale", "arm_scale", "hand_scale", "rot_deg")
ARMS = ((0, 2, slice(6, 27)), (1, 3, slice(27, 48)))   # плечо, локоть, кисть (её точка 0 — запястье): левая, правая


def draw_params(params: dict, rng: np.random.Generator) -> dict:
    assert set(params) == set(KEYS), sorted(set(params) ^ set(KEYS))
    for k in KEYS:
        lo, hi = params[k]
        assert lo <= hi and (k == "rot_deg" or lo > 0), (k, lo, hi)
    return {k: float(rng.uniform(*params[k])) for k in KEYS}


def transform_clip(xy: np.ndarray, aspect: float, p: dict) -> np.ndarray:
    """xy [T,85(+k),2] (доли кадра) → то же для синтетического исполнителя p; точки после 85 (партнёры лица A-доминант)
    — как точки лица: только общий поворот и масштаб."""
    assert xy.ndim == 3 and xy.shape[1] >= 85 and xy.shape[2] == 2, xy.shape
    has = (xy != 0).any(-1)                                                    # [T,85]
    q = xy.astype(np.float64) * [1.0, aspect]
    pose = (has[:, 0] & has[:, 1])[:, None]                                    # кадры с обоими плечами
    mid = (q[:, 0] + q[:, 1]) / 2
    s, a, h = p["shoulder_scale"], p["arm_scale"], p["hand_scale"]
    for sh, el, hand in ARMS:
        d = (s - 1) * (q[:, sh] - mid) * pose
        q[:, [sh, el]] += d[:, None]
        q[:, hand] += d[:, None]
        q[:, el] += (a - 1) * (q[:, el] - q[:, sh]) * pose
        q[:, hand] += ((a - 1) * (q[:, hand.start] - q[:, sh]) * pose)[:, None]
        q[:, hand] = q[:, hand.start, None] + h * (q[:, hand] - q[:, hand.start, None])
    c = np.median(mid[pose[:, 0]], 0) if pose.any() else np.array([0.5, 0.5 * aspect])
    t = np.deg2rad(p["rot_deg"])
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q = c + (q - c) @ R.T / s
    q[~has] = 0.0
    return (q / [1.0, aspect]).astype(np.float32)


def extend(cache: dict, train_idx: np.ndarray, n_per_signer: int, params: dict,
           rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Кэш mpk.data + n_per_signer синтетических исполнителей на каждого исполнителя train_idx → (новый кэш, индексы
    синтетических записей). vis, present, lo/hi, aspect копируются из исходной записи."""
    assert n_per_signer >= 1, n_per_signer
    by_signer: dict[str, list[int]] = {}
    for i in train_idx.tolist():
        by_signer.setdefault(cache["clips"][i]["signer_id"], []).append(i)
    off = cache["offsets"]
    fp = cache.get("face_partner")
    xy, src_i, clips = [], [], []
    for sg in sorted(by_signer):  # порядок фиксирован — воспроизводимость при одном rng
        for k in range(n_per_signer):
            p = draw_params(params, rng)
            for i in by_signer[sg]:
                r = slice(off[i], off[i + 1])
                xy.append(transform_clip(cache["xy"][r] if fp is None else np.concatenate([cache["xy"][r], fp[r]], 1),
                                         float(cache["aspect"][i]), p))
                src_i.append(i)
                c = cache["clips"][i]
                clips.append({**c, "sample_id": f"{c['sample_id']}__syn{k}", "signer_id": f"syn_{sg}_{k}", "split": "train"})
    src_i = np.array(src_i, np.int64)
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in src_i])
    lengths = np.diff(off)[src_i]
    n0 = len(cache["clips"])
    xy = np.concatenate(xy).astype(cache["xy"].dtype)
    out = {"xy": np.concatenate([cache["xy"], xy[:, :85]]),
           "vis": np.concatenate([cache["vis"], cache["vis"][rows]]),
           "present": np.concatenate([cache["present"], cache["present"][rows]]),
           "offsets": np.concatenate([off, off[-1] + np.cumsum(lengths)]),
           "clips": cache["clips"] + clips, "info": cache["info"]}
    for k in ("lo", "hi", "aspect", *({"e1_center", "e1_scale"} & cache.keys())):
        out[k] = np.concatenate([cache[k], cache[k][src_i]])
    if fp is not None:
        out["face_partner"] = np.concatenate([fp, xy[:, 85:]])
    for k in {"z", "pose_extra"} & cache.keys():  # не преобразуются: A-синт не совмещается с A-z и входом E1 (train)
        out[k] = np.concatenate([cache[k], cache[k][rows]])
    assert out["xy"].shape[0] == out["offsets"][-1] and len(out["clips"]) == len(out["lo"]) == n0 + len(src_i)
    return out, np.arange(n0, n0 + len(src_i))
