"""A-synth (SPEC_MPK §6): E1 synthetic signers (E1 synth) on the raw MPE input — 85 points (x, y) in frame fractions.

E1 logic unchanged except for the point layout: one parameter set per synthetic signer, train only;
  shoulder_scale  shoulder width ×s, arms move with the shoulders;
  arm_scale       shoulder–elbow and elbow–wrist lengths ×a, the hand moves rigidly with the wrist;
  hand_scale      hand size ×h relative to its wrist;
  rot_deg         in-plane rotation around the record's median shoulder midpoint; then, as in E1, everything ÷s around it
                  (renormalization to shoulder width).
Differences from E1 (layout, not logic): the wrist is hand point 0 (the 85 points have no pose wrist); geometry is in isotropic
coordinates (x, y·H/W); E1 tempo and flip are not carried over: tempo was off in E1 (tempo [1, 1]), flip (p_flip) is
not proportion synthesis but mirroring, which is off in A0 (§4). Missing points (0, 0) stay 0.
"""
from __future__ import annotations

import numpy as np

KEYS = ("shoulder_scale", "arm_scale", "hand_scale", "rot_deg")
ARMS = ((0, 2, slice(6, 27)), (1, 3, slice(27, 48)))   # shoulder, elbow, hand (its point 0 is the wrist): left, right


def draw_params(params: dict, rng: np.random.Generator) -> dict:
    assert set(params) == set(KEYS), sorted(set(params) ^ set(KEYS))
    for k in KEYS:
        lo, hi = params[k]
        assert lo <= hi and (k == "rot_deg" or lo > 0), (k, lo, hi)
    return {k: float(rng.uniform(*params[k])) for k in KEYS}


def transform_clip(xy: np.ndarray, aspect: float, p: dict) -> np.ndarray:
    """xy [T,85(+k),2] (frame fractions) → the same for synthetic signer p; points after 85 (A-dominant face partners)
    — like face points: only the global rotation and scale."""
    assert xy.ndim == 3 and xy.shape[1] >= 85 and xy.shape[2] == 2, xy.shape
    has = (xy != 0).any(-1)                                                    # [T,85]
    q = xy.astype(np.float64) * [1.0, aspect]
    pose = (has[:, 0] & has[:, 1])[:, None]                                    # frames with both shoulders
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
    """mpk.data cache + n_per_signer synthetic signers per signer of train_idx → (new cache, indices
    of synthetic records). vis, present, lo/hi, aspect are copied from the source record."""
    assert n_per_signer >= 1, n_per_signer
    by_signer: dict[str, list[int]] = {}
    for i in train_idx.tolist():
        by_signer.setdefault(cache["clips"][i]["signer_id"], []).append(i)
    off = cache["offsets"]
    fp = cache.get("face_partner")
    xy, src_i, clips = [], [], []
    for sg in sorted(by_signer):  # fixed order: reproducible with one rng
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
    for k in {"z", "pose_extra"} & cache.keys():  # not transformed: A-synth is not combined with A-z and the E1 input (train)
        out[k] = np.concatenate([cache[k], cache[k][rows]])
    assert out["xy"].shape[0] == out["offsets"][-1] and len(out["clips"]) == len(out["lo"]) == n0 + len(src_i)
    return out, np.arange(n0, n0 + len(src_i))
