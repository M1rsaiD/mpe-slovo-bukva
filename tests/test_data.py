"""Data and window tests: MPK_POINTS, interpolation, Bukva trimming, window/augmentations (§2, §4)."""
import json

import numpy as np
import torch

from mpk import augment, data


def test_mpk_points():
    p = data.MPK_POINTS
    assert len(p) == 85 and len(set(p.tolist())) == 85
    assert p[:6].tolist() == [11, 12, 13, 14, 23, 24]
    assert p[6:27].tolist() == list(range(33, 54)) and p[27:48].tolist() == list(range(54, 75))
    assert p[48] == 75 and p[49] == 79 and p[83] == 75 + 468 and p[84] == 75 + 473
    assert np.bincount(data.POINT_PART).tolist() == [6, 21, 21, 37]


def test_interpolate():
    a = np.full((6, 1, 2), np.nan)
    pres = np.array([False, True, False, False, True, False])
    a[1], a[4] = 1.0, 4.0
    out = data.interpolate(a, pres)
    assert out[:, 0, 0].tolist() == [1, 1, 2, 3, 4, 4]  # edges: nearest frame, inside: linear
    assert not data.interpolate(np.full((3, 2, 2), np.nan), np.zeros(3, bool)).any()


def fake_e0(T=12, seed=0):
    rng = np.random.default_rng(seed)
    xyz = rng.random((T, 553, 3)).astype(np.float32)
    present = np.ones((T, 4), bool)
    present[2:5, 1] = False      # left hand missing for 3 frames
    present[:, 2] = False        # right hand absent entirely
    present[0, 0] = False        # no pose in frame 0
    for j, s in enumerate(data.E0_PART_SLICES):
        xyz[~present[:, j], s] = np.nan
    vis = np.where(present[:, :1], rng.random((T, 33)), np.nan).astype(np.float32)
    return xyz, present, vis


def test_clip_arrays():
    xyz, present, vis = fake_e0()
    xy, v, m = data.clip_arrays(xyz, present, vis)
    assert xy.shape == (12, 85, 2) and v.shape == (12, 6) and np.isfinite(xy).all()
    assert np.array_equal(m, present)                  # m = 0 on filled frames
    assert not xy[:, 27:48].any()                      # right hand absent: zeros
    assert np.allclose(xy[3, 6:27], (2 * xy[1, 6:27] + 2 * xy[5, 6:27]) / 4, atol=1e-6)  # midpoint of 1..5
    assert v[0].sum() == 0 and v[1:].all()


def test_crop(tmp_path):
    xyz, present, vis = fake_e0(T=30)
    meta = {"width": 1080, "height": 1920, "model_sha256": "x"}
    f = tmp_path / "a.npz"
    np.savez(f, xyz=xyz, present=present, pose_vis=vis, meta=np.array(json.dumps(meta)))
    xy, v, m, lo, hi, aspect, sha, *_ = data._load((str(f), (3, 20), 5))
    assert (lo, hi, len(xy)) == (3, 20, 25) and aspect == 1920 / 1080   # left margin clipped by the video edge
    full = data._load((str(f), None, 5))
    assert np.array_equal(xy, full[0][0:25]) and (full[3], full[4]) == (0, 30)


E1A = dict(window="mpk", spatial="mpk", e1=dict(time_scale=[0.8, 1.2], rot_deg=15.0, scale=[0.9, 1.1], shift=0.1, noise_std=0.01, p_hand_drop=0.1))


def test_window_eval_and_identity():
    lo, hi, n = torch.tensor([0, 2, 0]), torch.tensor([64, 12, 10]), torch.tensor([64, 14, 10])
    ev = augment.window(lo, hi, n, 32, None, None)
    assert ev[0].tolist() == list(range(1, 64, 2))                       # uniform over the clip
    assert ev[2].tolist() == [int((k + 0.5) * 10 / 32) for k in range(32)]  # short clip: repeats
    aug = dict(boundary_shift=0, boundary_inward_only=True, min_keep_frac=0.5, tempo=[1.0, 1.0], p_drop=0.0, p_dup=0.0, **E1A)
    tr = augment.window(lo, hi, n, 32, aug, torch.Generator().manual_seed(0))
    assert torch.equal(tr, ev)                                            # factor 1 = evaluation


def test_window_bounds():
    g = torch.Generator().manual_seed(0)
    lo, hi, n = torch.randint(0, 6, (500,)), None, None
    L = torch.randint(1, 120, (500,))
    hi, n = lo + L, lo + L + torch.randint(0, 6, (500,))
    base = dict(boundary_shift=5, min_keep_frac=0.5, tempo=[0.5, 2.0], p_drop=0.1, p_dup=0.3, **E1A)
    w = augment.window(lo, hi, n, 32, {**base, "boundary_inward_only": True}, g)
    assert ((w >= lo[:, None]) & (w < hi[:, None])).all()               # Slovo: inward only
    w = augment.window(lo, hi, n, 32, {**base, "boundary_inward_only": False}, g)
    assert ((w >= (lo - 5).clamp(min=0)[:, None]) & (w < torch.minimum(hi + 5, n)[:, None])).all()
    assert (w < (hi + 5)[:, None]).all() and (w >= 0).all()


def test_batch_hand_drop():
    T, n = 16, 3
    rng = np.random.default_rng(0)
    c = {"xy": rng.random((n * T, 85, 2)).astype(np.float16), "vis": np.ones((n * T, 6), np.float16),
         "present": np.ones((n * T, 4), bool), "offsets": np.arange(n + 1) * T, "lo": np.zeros(n, np.int32),
         "hi": np.full(n, T, np.int32), "aspect": np.full(n, 16 / 9, np.float32)}
    ds = augment.GpuSet(c, torch.device("cpu"))
    aug = dict(boundary_shift=5, boundary_inward_only=True, min_keep_frac=0.5, tempo=[0.5, 2.0], p_drop=0.1,
               p_dup=0.3, p_hand_drop=[1.0, 1.0], rot_deg=15.0, scale=[0.9, 1.1], shift=0.05, hand_jitter=0.002, **E1A)
    x, m, a = augment.batch(ds, torch.arange(n), 32, aug, torch.Generator().manual_seed(0))
    assert x.shape == (n, 32, 85, 3) and m.shape == (n, 32, 4) and a.shape == (n,)
    assert not m[..., 1:3].any() and not x[:, :, 6:48].any()            # hands dropped: coordinates and c = 0
    assert m[..., 0].all() and x[:, :, 48:, :2].abs().sum() > 0
    x, m, _ = augment.batch(ds, torch.arange(n), 32, None, None)
    assert m.all() and torch.isfinite(x).all()


def test_window_e1_recipe():
    """E1 recipe window: inside [lo, hi); with time_scale = 1 exactly rint(linspace(0, L − 1, T)) (sample_clip)."""
    g = torch.Generator().manual_seed(0)
    lo = torch.randint(0, 6, (300,))
    L = torch.randint(1, 120, (300,))
    a = {**E1A, "window": "e1"}
    w = augment.window(lo, lo + L, lo + L, 64, a, g)
    assert ((w >= lo[:, None]) & (w < (lo + L)[:, None])).all()
    one = {**a, "e1": {**E1A["e1"], "time_scale": [1.0, 1.0]}}
    w = augment.window(lo, lo + L, lo + L, 64, one, g)
    ref = [np.rint(np.linspace(0, n - 1, 64)).astype(int) + l for n, l in zip(L.tolist(), lo.tolist())]
    assert np.array_equal(w.numpy(), np.stack(ref))


def _clips(spec: dict[str, int]) -> list[dict]:
    return [{"sample_id": f"{s}_{i}", "signer_id": s, "gloss": f"g{i % 7}", "split": "train"}
            for s, k in spec.items() for i in range(k)]


def test_signer_folds_protocol_p():
    rng = np.random.default_rng(1)
    spec = {f"big{i}": 600 + i for i in range(3)} | {f"s{i:03d}": int(rng.integers(1, 40)) for i in range(57)}
    clips = _clips(spec)
    folds, group, big = data.signer_folds(clips, 5, 500, 0.10, seed=0)
    assert big == ["big0", "big1", "big2"] and sorted(group) == sorted(s for s in spec if s.startswith("s"))
    split = {"name": "t", "folds": folds}
    data.check_split(split, clips, [["train", "val"], ["train", "test"], ["val", "test"]], False)
    signer = {c["sample_id"]: c["signer_id"] for c in clips}
    tests = [{signer[i] for i in f["test"]} for f in folds.values()]
    assert set().union(*tests) == set(group) and sum(map(len, tests)) == len(group)   # each exactly once in test
    assert all(abs(len(t) - 57 / 5) <= 1 for t in tests)                                 # groups are balanced
    tot = [sum(spec[s] for s in t) for t in tests]
    assert max(tot) - min(tot) <= max(spec[s] for s in group)                           # stratified by record count
    for f in folds.values():
        val_s = {signer[i] for i in f["val"]}
        assert len(val_s) == round(0.10 * (57 - len({signer[i] for i in f["test"]})))
        assert {"big0", "big1", "big2"} <= {signer[i] for i in f["train"]}
    assert data.signer_folds(clips, 5, 500, 0.10, seed=0)[0] == folds                   # seed makes it deterministic


def test_pretrain_split_and_check():
    clips = _clips({"big": 700} | {f"s{i:02d}": 5 for i in range(40)})
    sp = data.pretrain_split(clips, 500, 0.05, seed=0)["all"]
    assert not sp["test"] and len(sp["val"]) == 2 * 5 and len(sp["train"]) == len(clips) - 10
    data.check_split({"name": "p", "folds": {"all": sp}}, clips, [["train", "val"]], True)
    bad = {"all": {**sp, "train": sp["train"][1:]}}                                       # a record is lost
    try:
        data.check_split({"name": "p", "folds": bad}, clips, [["train", "val"]], True)
        raise AssertionError("lost record not detected")
    except AssertionError as e:
        assert "union" in str(e)


def test_e1_view_matches_e1_normalization(tmp_path):
    """E1 input from the MPE cache (augment.e1_view) = e1util.normalize_clip on the same frames (up to float16)."""
    from mpk.e1util import normalize_clip
    xyz, present, vis = fake_e0(T=30)
    present[:, 2] = True                                    # right hand present (to compare it too)
    xyz[:, 54:75] = np.random.default_rng(1).random((30, 21, 3))
    meta = {"width": 1080, "height": 1920, "model_sha256": "x"}
    f = tmp_path / "a.npz"
    np.savez(f, xyz=xyz, present=present, pose_vis=vis, meta=np.array(json.dumps(meta)))
    xy, v, m, lo, hi, aspect, _, z, extra, ctr, scale, _ = data._load((str(f), (3, 20), 5))
    c = {"xy": xy, "vis": v, "present": m, "offsets": np.array([0, len(xy)]), "lo": np.array([lo], np.int32),
         "hi": np.array([hi], np.int32), "aspect": np.array([aspect], np.float32), "pose_extra": extra,
         "e1_center": np.array([ctr], np.float32), "e1_scale": np.array([scale], np.float32)}
    ds = augment.GpuSet(c, torch.device("cpu"), view="e1")
    x, mm, _ = augment.batch(ds, torch.tensor([0]), hi - lo, None, None)
    ref, rm = normalize_clip(xyz[3:20], present[3:20], 1080, 1920)
    assert np.array_equal(mm[0].numpy(), rm) and np.abs(x[0].numpy() - ref).max() < 2e-2
    # A-dominant on E1 input = e1util.canonicalize; E1 augmentations keep the shape and the zeros of missing parts
    from mpk.e1util import canonicalize
    ds = augment.GpuSet(c, torch.device("cpu"), flip=np.array([True]), view="e1")
    xf, mf, _ = augment.batch(ds, torch.tensor([0]), hi - lo, None, None)
    cf, cm = canonicalize(x[0].numpy(), mm[0].numpy(), "left")
    assert np.allclose(xf[0].numpy(), cf) and np.array_equal(mf[0].numpy(), cm)
    a = {**E1A, "window": "e1", "spatial": "e1", **{k: None for k in ("boundary_shift", "boundary_inward_only",
         "min_keep_frac", "tempo", "p_drop", "p_dup", "p_hand_drop", "rot_deg", "scale", "shift", "hand_jitter")}}
    xa, ma, _ = augment.batch(ds, torch.tensor([0]), 16, a, torch.Generator().manual_seed(0))
    assert xa.shape == (1, 16, 67, 2) and (xa[0, :, 25:46] == 0).all() == (~ma[0, :, 1]).all()
