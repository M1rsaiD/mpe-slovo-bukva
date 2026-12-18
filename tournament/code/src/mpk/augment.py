"""Кэш набора на ГП, окна T кадров и аугментации §4 — батчем тензорными операциями, без ЦП в цикле обучения.

Окно (§2.3, §4, v1.3): шаг выборки h = L/T; при обучении h·u, u ~ U(tempo); начало окна случайное; позиции вне
клипа — крайний кадр. При u = 1 и без сдвига границ окно совпадает с проверочным (T равномерных кадров).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from uzsign_e1.data import FLIP_PERM

from .data import E1_POSE, POINT_PART, mirror_points

# A-доминант: отражение кадра x → 1 − x со сменой сторон: плечи/локти/бёдра, кисти, столбцы маски и симметричные пары
# лица (data.mirror_points: 85 точек + 4 партнёра из кэша face_partner, §10.9 п. 22; на выходе — 85 точек)
MIRROR_POINTS = torch.as_tensor(mirror_points())
MIRROR_PARTS, MIRROR_VIS = [0, 2, 1, 3], [1, 0, 3, 2, 5, 4]
AUG_KEYS = {"boundary_shift", "boundary_inward_only", "min_keep_frac", "tempo", "p_drop", "p_dup", "p_hand_drop",
            "rot_deg", "scale", "shift", "hand_jitter", "window", "spatial", "e1", "samslr"}


VIEWS = ("mpk", "e1", "e1_mpk")


class GpuSet:
    """Весь кэш одного набора на устройстве (Slovo ≈ 0,3 ГБ в float16)."""

    def __init__(self, c: dict, dev: torch.device, flip: np.ndarray | None = None, use_z: bool = False,
                 view: str = "mpk"):
        """flip [n] bool — отражать запись (A-доминант, левша); use_z — кэш с z (A-z);
        view — вход модели (мост M2): mpk — 85 точек Н2; e1 — 67 точек E1 [B,T,67,2] + маска [B,T,3];
        e1_mpk — те же значения E1 в раскладке 85 точек (поза 6 + кисти 42, лица нет) для МПК с norm: none."""
        t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=dt)
        self.xy, self.vis, self.present = t(c["xy"]), t(c["vis"]), t(c["present"])
        self.start = t(c["offsets"][:-1], torch.long)
        self.n = t(np.diff(c["offsets"]), torch.long)
        self.lo, self.hi, self.aspect = t(c["lo"], torch.long), t(c["hi"], torch.long), t(c["aspect"], torch.float32)
        self.point_part = t(POINT_PART, torch.long)
        assert flip is None or flip.shape == (len(self.n),), (None if flip is None else flip.shape, len(self.n))
        assert flip is None or view in ("mpk", "e1"), "A-доминант: вход mpk или e1 (у e1 — отражение E1, canonicalize)"
        self.flip = None if flip is None else t(flip, torch.bool)
        if flip is not None and view == "mpk":
            assert "face_partner" in c, "A-доминант: в кэше нет face_partner — пересобрать (python -m mpk.data build)"
        if "face_partner" in c:
            self.face_partner = t(c["face_partner"])
        # M11-Г2: окно SAM-SLR (aug.samslr) — задаёт train.prepare_set; last_t0 — начала окон последнего batch() [B]
        self.samslr, self.last_t0 = None, None
        assert not use_z or "z" in c, "A-z: в кэше нет z (нужна сборка data.py с z)"
        self.z = t(c["z"]) if use_z else None
        assert view in VIEWS, view
        self.view = view
        if view != "mpk":
            assert not use_z, "вход E1: без A-z (один рычаг — вход)"
            assert {"pose_extra", "e1_center", "e1_scale"} <= c.keys(), "вход E1: кэш без pose_extra/e1_* — пересобрать"
            self.extra, self.e1_center, self.e1_scale = t(c["pose_extra"]), t(c["e1_center"]), t(c["e1_scale"])
            self.e1_pose = torch.tensor(E1_POSE, device=dev)


def window(lo: torch.Tensor, hi: torch.Tensor, n: torch.Tensor, T: int, aug: dict | None,
           g: torch.Generator | None) -> torch.Tensor:
    """Индексы кадров [B,T] внутри сохранённого отрезка длины n. aug=None — проверка."""
    B, dev = len(lo), lo.device
    k = torch.arange(T, device=dev) + 0.5
    if aug is None:
        L = (hi - lo).double()
        return lo[:, None] + (k * L[:, None] / T).floor().long().clamp(max=(hi - lo - 1)[:, None])
    rnd = lambda *s: torch.rand(*s, device=dev, generator=g, dtype=torch.float64)
    if aug["window"] == "e1":  # рецепт SPEC_E1 v0.2 (uzsign_e1.train.sample_clip): окно ширины s·(L−1), ближайший кадр
        L = (hi - lo).double()
        ts = aug["e1"]["time_scale"]
        width = (L - 1) * (ts[0] + rnd(B) * (ts[1] - ts[0]))
        a0, a1 = torch.minimum(torch.zeros_like(L), L - 1 - width), torch.maximum(torch.zeros_like(L), L - 1 - width)
        st = a0 + rnd(B) * (a1 - a0)
        pos = st[:, None] + width[:, None] * torch.linspace(0, 1, T, device=dev, dtype=torch.float64)
        return lo[:, None] + torch.minimum(pos.round().clamp(min=0), (L - 1)[:, None]).long()
    assert aug["window"] == "mpk", aug["window"]
    S, L0 = aug["boundary_shift"], (hi - lo)
    # сдвиг границ: >0 — внутрь, <0 — наружу (только где есть контекст: Bukva); внутрь — не больше доли клипа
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
    st = torch.minimum(L - span, torch.zeros_like(L)) + rnd(B) * (L - span).abs()  # между 0 и L − span
    idx = (st[:, None] + step[:, None] * k).floor().long()
    idx = torch.minimum(idx.clamp(min=0), (b - a - 1)[:, None])
    # выброс и повтор индексов внутри окна, затем снова T позиций равномерно по изменённой последовательности
    cnt = (rnd(B, T) >= aug["p_drop"]).long() * (1 + (rnd(B, T) < aug["p_dup"]).long())
    cnt = torch.where(cnt.sum(1, keepdim=True) > 0, cnt, torch.ones_like(cnt))
    cum = cnt.cumsum(1).double()
    tgt = k[None].double() * cum[:, -1:] / T
    src = torch.searchsorted(cum, tgt, right=True).clamp(max=T - 1)
    return a[:, None] + idx.gather(1, src)


def samslr_window(lo: torch.Tensor, hi: torch.Tensor, T: int, sc: dict, train: bool,
                  g: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
    """M11-Г2, окно SL-GCN SAM-SLR: запись [lo, hi) → буфер sc["buf"] кадров (короче — повтор по кругу, длиннее — первые
    buf, как их data_gen/sign_gendata.py); обучение — подряд sc["win"] кадров с началом randint(0, buf − win) (их
    feeders/tools.random_choose), проверка — весь буфер. → индексы кадров [B,T], начала окон t0 [B]."""
    B, dev = len(lo), lo.device
    assert T == (sc["win"] if train else sc["buf"]), (T, sc, train)
    t0 = (torch.randint(0, sc["buf"] - sc["win"] + 1, (B,), device=dev, generator=g) if train
          else torch.zeros(B, dtype=torch.long, device=dev))
    j = t0[:, None] + torch.arange(T, device=dev)
    return lo[:, None] + j % (hi - lo)[:, None], t0


def mirror_xy(xy: torch.Tensor) -> torch.Tensor:
    """[..., 89, 2] (85 точек + 4 партнёра) → отражение x → 1 − x с перестановкой сторон; отсутствующие (0, 0) остаются 0."""
    xm = xy[..., MIRROR_POINTS.to(xy.device), :]
    return torch.stack([torch.where((xm != 0).any(-1), 1 - xm[..., 0], 0.0), xm[..., 1]], -1)


def batch(ds: GpuSet, clip: torch.Tensor, T: int, aug: dict | None, g: torch.Generator | None):
    """→ x [B,T,85,3] (x, y, c) или [B,T,85,4] (x, y, z, c) при ds.z, mask [B,T,4] float, aspect [B]."""
    if aug is not None:
        assert set(aug) == AUG_KEYS, sorted(set(aug) ^ AUG_KEYS)
    sam = aug is not None and aug["window"] == "samslr"
    assert sam == (ds.samslr is not None and aug is not None), "окно samslr: aug.window и ds.samslr вместе"
    if ds.samslr is not None:
        idx, ds.last_t0 = samslr_window(ds.lo[clip], ds.hi[clip], T, ds.samslr, aug is not None, g)
        idx = idx + ds.start[clip][:, None]
    else:
        idx = window(ds.lo[clip], ds.hi[clip], ds.n[clip], T, aug, g) + ds.start[clip][:, None]
    xy, pres, vis = ds.xy[idx].float(), ds.present[idx].float(), ds.vis[idx].float()   # [B,T,85,2], [B,T,4], [B,T,6]
    if ds.view != "mpk":  # точки позы E1 вне 85 — те же аугментации, что у позы (индексы 85+)
        xy = torch.cat([xy, ds.extra[idx].float()], 2)
    z = None if ds.z is None else ds.z[idx].float()                         # [B,T,85]
    aspect = ds.aspect[clip]
    B, dev = len(clip), clip.device
    f = ds.flip[clip] if ds.flip is not None and ds.view == "mpk" else None  # A-доминант — и при обучении, и при проверке
    if sam:  # M11-Г2: отражение SAM-SLR с вероятностью mirror_p (их `random.random() > p`), со сменой сторон
        assert ds.view == "mpk", ds.view
        r = torch.rand(B, device=dev, generator=g) < aug["samslr"]["mirror_p"]
        f = r if f is None else f ^ r
    if f is not None:  # (вход e1 — в e1_view)
        f = f[:, None, None]
        mp = MIRROR_POINTS.to(dev)[:85]
        xm = mirror_xy(torch.cat([xy, ds.face_partner[idx].float()], 2))[:, :, :85]
        xy = torch.where(f[..., None], xm, xy)
        pres = torch.where(f, pres[..., MIRROR_PARTS], pres)
        vis = torch.where(f, vis[..., MIRROR_VIS], vis)
        # shortcut: z четырёх партнёров в кэше нет — у 4 точек лица z берётся от себя (A-z и A-доминант вместе не ставятся)
        z = None if z is None else torch.where(f, z[:, :, mp.clamp(max=84)], z)
    if sam:  # M11-Г2: сдвиг SAM-SLR ±shift_px пикселей кадра side×side (запись вписана по длинной стороне), одинаковый
        # для всех кадров; отсутствующие точки остаются 0 (у них сдвигаются и нули — у МПК 0 = «точки нет»)
        sc = aug["samslr"]
        px = (torch.rand(B, 2, device=dev, generator=g) * 2 - 1) * sc["shift_px"]
        wh = torch.stack([torch.clamp(1 / aspect, max=1.0), torch.clamp(aspect, max=1.0)], -1) * sc["side"]  # [B,2] пикс.
        xy = (xy + (px / wh)[:, None, None]) * (xy != 0).any(-1, keepdim=True)
    if aug is not None and not sam:
        assert aug["spatial"] in ("mpk", "e1") and (aug["spatial"] == "mpk" or ds.view == "e1"), aug["spatial"]
    if aug is not None and not sam and aug["spatial"] == "mpk":
        rnd = lambda *s: torch.rand(*s, device=dev, generator=g)
        lo_p, hi_p = aug["p_hand_drop"]
        drop = rnd(B, T, 2) < (lo_p + rnd(B, 1, 1) * (hi_p - lo_p))       # выпадение кисти по кадрам
        pres = torch.cat([pres[..., :1], pres[..., 1:3] * ~drop, pres[..., 3:]], -1)
        keep = torch.ones(B, T, xy.shape[2], device=dev)
        keep[:, :, 6:27] = (~drop[..., :1]).float()
        keep[:, :, 27:48] = (~drop[..., 1:]).float()
        has = ((xy != 0).any(-1).float() * keep)[..., None]
        # геометрия в изотропных координатах (y·H/W) вокруг центра кадра; отсутствующие точки остаются 0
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
    c = pres[:, :, ds.point_part]                                           # кисти и лицо: c = присутствие
    c = torch.cat([vis * pres[..., :1], c[..., 6:]], -1)                    # поза: pose_vis (0 без позы)
    return torch.cat([xy, *([] if z is None else [z[..., None]]), c[..., None]], -1), pres, aspect


def e1_view(ds: GpuSet, clip: torch.Tensor, xy: torch.Tensor, pres: torch.Tensor, e1aug: dict | None = None,
            g: torch.Generator | None = None):
    """Нормировка E1 (uzsign_e1.data.normalize_clip) после аугментаций: (iso − середина плеч) / ширина плеч записи;
    отсутствующая часть — 0, как в кэше E1. e1 → (x [B,T,67,2], mask [B,T,3] bool, aspect);
    e1_mpk → (x [B,T,85,3] (x, y, c = m), mask [B,T,4] (лица нет), aspect = 1)."""
    aspect = ds.aspect[clip][:, None, None]
    p = (torch.stack([xy[..., 0], xy[..., 1] * aspect], -1) - ds.e1_center[clip][:, None, None]) \
        / ds.e1_scale[clip][:, None, None, None]
    m = pres[..., :3]                                                        # поза, левая, правая кисть = маска E1
    if ds.view == "e1":
        x = torch.cat([p[:, :, ds.e1_pose] * m[..., :1, None], p[:, :, 6:27] * m[..., 1:2, None],
                       p[:, :, 27:48] * m[..., 2:3, None]], 2)
        if ds.flip is not None:  # A-доминант на входе E1 = uzsign_e1.data.canonicalize (x → −x, обмен сторон)
            f = ds.flip[clip][:, None, None]
            x = torch.where(f[..., None], x[:, :, FLIP_PERM] * x.new_tensor([-1.0, 1.0]), x)
            m = torch.where(f, m[..., [0, 2, 1]], m)
        if e1aug is not None:  # аугментации SPEC_E1 v0.2 (uzsign_e1.train.augment) в нормировке E1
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
    pm = torch.cat([m, torch.zeros_like(m[..., :1])], -1)                   # [B,T,4], лицо = 0
    c = pm[:, :, ds.point_part]
    x = torch.cat([p[:, :, :85] * c[..., None], c[..., None]], -1)
    return x, pm, torch.ones_like(ds.aspect[clip])
