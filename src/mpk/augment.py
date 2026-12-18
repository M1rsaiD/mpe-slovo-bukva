"""Dataset cache on GPU, T-frame windows and §4 augmentations, batched tensor ops, no CPU in the training loop.

Window (§2.3, §4, v1.3): sampling step h = L/T; in training h·u, u ~ U(tempo); random window start; positions outside
the clip take the edge frame. With u = 1 and no boundary shift the window equals the evaluation one (T uniform frames).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .e1util import FLIP_PERM

from .data import E1_POSE, POINT_PART, mirror_points

# A-dominant: frame flip x → 1 − x with side swap: shoulders/elbows/hips, hands, mask columns and symmetric face
# pairs (data.mirror_points: 85 points + 4 partners from the face_partner cache, §10.9 item 22; output is 85 points)
MIRROR_POINTS = torch.as_tensor(mirror_points())
MIRROR_PARTS, MIRROR_VIS = [0, 2, 1, 3], [1, 0, 3, 2, 5, 4]
AUG_KEYS = {"boundary_shift", "boundary_inward_only", "min_keep_frac", "tempo", "p_drop", "p_dup", "p_hand_drop",
            "rot_deg", "scale", "shift", "hand_jitter", "window", "spatial", "e1"}


VIEWS = ("mpk", "e1", "e1_mpk")


class GpuSet:
    """The whole cache of one dataset on the device (Slovo ≈ 0.3 GB in float16)."""

    def __init__(self, c: dict, dev: torch.device, flip: np.ndarray | None = None, use_z: bool = False,
                 view: str = "mpk"):
        """flip [n] bool — flip the record (A-dominant, left-handed); use_z — cache with z (A-z);
        view — model input (M2 bridge): mpk — 85 N2 points; e1 — 67 E1 points [B,T,67,2] + mask [B,T,3];
        e1_mpk — the same E1 values in the 85-point layout (pose 6 + hands 42, no face) for MPE with norm: none."""
        t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=dt)
        self.xy, self.vis, self.present = t(c["xy"]), t(c["vis"]), t(c["present"])
        self.start = t(c["offsets"][:-1], torch.long)
        self.n = t(np.diff(c["offsets"]), torch.long)
        self.lo, self.hi, self.aspect = t(c["lo"], torch.long), t(c["hi"], torch.long), t(c["aspect"], torch.float32)
        self.point_part = t(POINT_PART, torch.long)
        assert flip is None or flip.shape == (len(self.n),), (None if flip is None else flip.shape, len(self.n))
        assert flip is None or view in ("mpk", "e1"), "A-dominant: input mpk or e1 (e1 uses the E1 flip, canonicalize)"
        self.flip = None if flip is None else t(flip, torch.bool)
        if flip is not None and view == "mpk":
            assert "face_partner" in c, "A-dominant: cache has no face_partner, rebuild it (python -m mpk.data build)"
            self.face_partner = t(c["face_partner"])
        assert not use_z or "z" in c, "A-z: cache has no z (needs a data.py build with z)"
        self.z = t(c["z"]) if use_z else None
        assert view in VIEWS, view
        self.view = view
        if view != "mpk":
            assert not use_z, "E1 input: no A-z (one lever: the input)"
            assert {"pose_extra", "e1_center", "e1_scale"} <= c.keys(), "E1 input: cache lacks pose_extra/e1_*, rebuild it"
            self.extra, self.e1_center, self.e1_scale = t(c["pose_extra"]), t(c["e1_center"]), t(c["e1_scale"])
            self.e1_pose = torch.tensor(E1_POSE, device=dev)


def window(lo: torch.Tensor, hi: torch.Tensor, n: torch.Tensor, T: int, aug: dict | None,
           g: torch.Generator | None) -> torch.Tensor:
    """Frame indices [B,T] within the stored segment of length n. aug=None means evaluation."""
    B, dev = len(lo), lo.device
    k = torch.arange(T, device=dev) + 0.5
    if aug is None:
        L = (hi - lo).double()
        return lo[:, None] + (k * L[:, None] / T).floor().long().clamp(max=(hi - lo - 1)[:, None])
    rnd = lambda *s: torch.rand(*s, device=dev, generator=g, dtype=torch.float64)
    if aug["window"] == "e1":  # SPEC_E1 v0.2 recipe (E1 sample_clip): window of width s·(L−1), nearest frame
        L = (hi - lo).double()
        ts = aug["e1"]["time_scale"]
        width = (L - 1) * (ts[0] + rnd(B) * (ts[1] - ts[0]))
        a0, a1 = torch.minimum(torch.zeros_like(L), L - 1 - width), torch.maximum(torch.zeros_like(L), L - 1 - width)
        st = a0 + rnd(B) * (a1 - a0)
        pos = st[:, None] + width[:, None] * torch.linspace(0, 1, T, device=dev, dtype=torch.float64)
        return lo[:, None] + torch.minimum(pos.round().clamp(min=0), (L - 1)[:, None]).long()
    assert aug["window"] == "mpk", aug["window"]
    S, L0 = aug["boundary_shift"], (hi - lo)
    # boundary shift: >0 inward, <0 outward (only where context exists: Bukva); inward at most a fraction of the clip
    lo_min = 0 if aug["boundary_inward_only"] else -S
    d = (lo_min + (rnd(B, 2) * (S - lo_min + 1)).floor()).long()
    max_in = ((1 - aug["min_keep_frac"]) * L0 / 2).floor().long()[:, None]
    d = torch.minimum(d, max_in)
    a = (lo + d[:, 0]).clamp(min=0)
    b = torch.maximum(torch.minimum(hi - d[:, 1], n), a + 1)
    L = (b - a).double()
    u = aug["tempo"][0] + rnd(B) * (aug["tempo"][1] - aug["tempo"][0])
    step = L / T * u
    span = step * T
    st = torch.minimum(L - span, torch.zeros_like(L)) + rnd(B) * (L - span).abs()  # between 0 and L − span
    idx = (st[:, None] + step[:, None] * k).floor().long()
    idx = torch.minimum(idx.clamp(min=0), (b - a - 1)[:, None])
    # drop and repeat indices within the window, then again T uniform positions over the modified sequence
    cnt = (rnd(B, T) >= aug["p_drop"]).long() * (1 + (rnd(B, T) < aug["p_dup"]).long())
    cnt = torch.where(cnt.sum(1, keepdim=True) > 0, cnt, torch.ones_like(cnt))
    cum = cnt.cumsum(1).double()
    tgt = k[None].double() * cum[:, -1:] / T
    src = torch.searchsorted(cum, tgt, right=True).clamp(max=T - 1)
    return a[:, None] + idx.gather(1, src)


def mirror_xy(xy: torch.Tensor) -> torch.Tensor:
    """[..., 89, 2] (85 points + 4 partners) → flip x → 1 − x with side swap; missing (0, 0) stay 0."""
    xm = xy[..., MIRROR_POINTS.to(xy.device), :]
    return torch.stack([torch.where((xm != 0).any(-1), 1 - xm[..., 0], 0.0), xm[..., 1]], -1)


def batch(ds: GpuSet, clip: torch.Tensor, T: int, aug: dict | None, g: torch.Generator | None):
    """→ x [B,T,85,3] (x, y, c) or [B,T,85,4] (x, y, z, c) with ds.z, mask [B,T,4] float, aspect [B]."""
    if aug is not None:
        assert set(aug) == AUG_KEYS, sorted(set(aug) ^ AUG_KEYS)
    idx = window(ds.lo[clip], ds.hi[clip], ds.n[clip], T, aug, g) + ds.start[clip][:, None]
    xy, pres, vis = ds.xy[idx].float(), ds.present[idx].float(), ds.vis[idx].float()   # [B,T,85,2], [B,T,4], [B,T,6]
    if ds.view != "mpk":  # E1 pose points outside the 85 get the same augmentations as the pose (indices 85+)
        xy = torch.cat([xy, ds.extra[idx].float()], 2)
    z = None if ds.z is None else ds.z[idx].float()                         # [B,T,85]
    aspect = ds.aspect[clip]
    B, dev = len(clip), clip.device
    if ds.flip is not None and ds.view == "mpk":  # A-dominant in both training and evaluation (e1 input: in e1_view)
        f = ds.flip[clip][:, None, None]
        mp = MIRROR_POINTS.to(dev)[:85]
        xm = mirror_xy(torch.cat([xy, ds.face_partner[idx].float()], 2))[:, :, :85]
        xy = torch.where(f[..., None], xm, xy)
        pres = torch.where(f, pres[..., MIRROR_PARTS], pres)
        vis = torch.where(f, vis[..., MIRROR_VIS], vis)
        # shortcut: the cache has no z for the 4 partners, those 4 face points keep their own z (A-z and A-dominant are never combined)
        z = None if z is None else torch.where(f, z[:, :, mp.clamp(max=84)], z)
    if aug is not None:
        assert aug["spatial"] in ("mpk", "e1") and (aug["spatial"] == "mpk" or ds.view == "e1"), aug["spatial"]
    if aug is not None and aug["spatial"] == "mpk":
        rnd = lambda *s: torch.rand(*s, device=dev, generator=g)
        lo_p, hi_p = aug["p_hand_drop"]
        drop = rnd(B, T, 2) < (lo_p + rnd(B, 1, 1) * (hi_p - lo_p))       # per-frame hand dropout
        pres = torch.cat([pres[..., :1], pres[..., 1:3] * ~drop, pres[..., 3:]], -1)
        keep = torch.ones(B, T, xy.shape[2], device=dev)
        keep[:, :, 6:27] = (~drop[..., :1]).float()
        keep[:, :, 27:48] = (~drop[..., 1:]).float()
        has = ((xy != 0).any(-1).float() * keep)[..., None]
        # geometry in isotropic coordinates (y·H/W) around the frame center; missing points stay 0
        p = torch.stack([xy[..., 0] - 0.5, (xy[..., 1] - 0.5) * aspect[:, None, None]], -1)
        ang = (rnd(B) * 2 - 1) * math.radians(aug["rot_deg"])
        sc = aug["scale"][0] + rnd(B) * (aug["scale"][1] - aug["scale"][0])
        cs, sn = (torch.cos(ang) * sc)[:, None, None], (torch.sin(ang) * sc)[:, None, None]
        p = torch.stack([cs * p[..., 0] - sn * p[..., 1], sn * p[..., 0] + cs * p[..., 1]], -1)
        p = p + ((rnd(B, 1, 1, 2) * 2 - 1) * aug["shift"])
        jit = torch.randn(B, T, xy.shape[2], 2, device=dev, generator=g) * aug["hand_jitter"]
        jit[:, :, :6] = 0
        jit[:, :, 48:] = 0
        p = p + jit
        xy = torch.stack([p[..., 0] + 0.5, p[..., 1] / aspect[:, None, None] + 0.5], -1) * has
        z = None if z is None else z * sc[:, None, None] * has[..., 0]
    if ds.view != "mpk":
        return e1_view(ds, clip, xy, pres, aug["e1"] if aug is not None and aug["spatial"] == "e1" else None, g)
    c = pres[:, :, ds.point_part]                                           # hands and face: c = presence
    c = torch.cat([vis * pres[..., :1], c[..., 6:]], -1)                    # pose: pose_vis (0 without pose)
    return torch.cat([xy, *([] if z is None else [z[..., None]]), c[..., None]], -1), pres, aspect


def e1_view(ds: GpuSet, clip: torch.Tensor, xy: torch.Tensor, pres: torch.Tensor, e1aug: dict | None = None,
            g: torch.Generator | None = None):
    """E1 normalization (e1util.normalize_clip) after augmentations: (iso − shoulder midpoint) / record shoulder width;
    a missing part is 0, as in the E1 cache. e1 → (x [B,T,67,2], mask [B,T,3] bool, aspect);
    e1_mpk → (x [B,T,85,3] (x, y, c = m), mask [B,T,4] (no face), aspect = 1)."""
    aspect = ds.aspect[clip][:, None, None]
    p = (torch.stack([xy[..., 0], xy[..., 1] * aspect], -1) - ds.e1_center[clip][:, None, None]) \
        / ds.e1_scale[clip][:, None, None, None]
    m = pres[..., :3]                                                        # pose, left, right hand = E1 mask
    if ds.view == "e1":
        x = torch.cat([p[:, :, ds.e1_pose] * m[..., :1, None], p[:, :, 6:27] * m[..., 1:2, None],
                       p[:, :, 27:48] * m[..., 2:3, None]], 2)
        if ds.flip is not None:  # A-dominant on E1 input = e1util.canonicalize (x → −x, side swap)
            f = ds.flip[clip][:, None, None]
            x = torch.where(f[..., None], x[:, :, FLIP_PERM] * x.new_tensor([-1.0, 1.0]), x)
            m = torch.where(f, m[..., [0, 2, 1]], m)
        if e1aug is not None:  # SPEC_E1 v0.2 augmentations (E1 augment) in E1 normalization
            B, T = x.shape[:2]
            rnd = lambda *s: torch.rand(*s, device=x.device, generator=g)
            a = (rnd(B) * 2 - 1) * math.radians(e1aug["rot_deg"])
            sc = e1aug["scale"][0] + rnd(B) * (e1aug["scale"][1] - e1aug["scale"][0])
            cs, sn = (torch.cos(a) * sc)[:, None, None], (torch.sin(a) * sc)[:, None, None]
            x = torch.stack([cs * x[..., 0] - sn * x[..., 1], sn * x[..., 0] + cs * x[..., 1]], -1)
            x = x + (rnd(B, 1, 1, 2) * 2 - 1) * e1aug["shift"]
            x = x + torch.randn(x.shape, device=x.device, generator=g) * e1aug["noise_std"]
            m = torch.cat([m[..., :1], m[..., 1:] * (rnd(B, T, 2) >= e1aug["p_hand_drop"])], -1)
            x = x * torch.repeat_interleave(m, torch.tensor([25, 21, 21], device=x.device), -1)[..., None]
        return x, m > 0, torch.ones_like(ds.aspect[clip])
    pm = torch.cat([m, torch.zeros_like(m[..., :1])], -1)                   # [B,T,4], face = 0
    c = pm[:, :, ds.point_part]
    x = torch.cat([p[:, :, :85] * c[..., None], c[..., None]], -1)
    return x, pm, torch.ones_like(ds.aspect[clip])
