"""M11 Б (Kaggle `asl-signs`): препроцессинг в графе и экспортируемая модель (M11_prereg_B.md §2).

Вход соревнования `inputs` [n_frames, 543, 3] (x, y, z; NaN — нет точки; строки кадра: лицо 0–467, левая кисть 468–488,
поза 489–521, правая кисть 522–542) → 85 точек МПК (центры радужек 468/473 = средние углов век 33/133, 362/263, как
scripts/build_asl_cache.py) → часть есть в кадре ⇔ все её точки конечны (контракт Э0) → NaN → 0 (без интерполяции —
отклонение от рецепта A1) → T = 32 кадра по равномерной сетке (= augment.window при проверке) → c: поза — VIS_IN/VIS_OUT
(в кадре / вне), кисти и лицо — присутствие; aspect = 1,43 → МПК → `outputs` [250] (логиты в порядке
sign_to_prediction_index_map.json).

Тот же препроцессинг в обучении: `zero_absent(cache)` — кэш asl_signs.npz с обнулёнными точками отсутствующих частей.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .data import FACE_MP, POSE_MP

ASPECT = 1.43                                             # = build_asl_cache.ASPECT
VIS_IN = (1.0, 1.0, 0.97, 0.95, 0.94, 0.93)               # = build_asl_cache.VIS_IN / VIS_OUT
VIS_OUT = (0.99, 0.99, 0.89, 0.87, 0.29, 0.28)
FACE0, LH0, POSE0, RH0 = 0, 468, 489, 522                 # начало частей в строке кадра соревнования
PART_ROWS = ((POSE0, 33), (LH0, 21), (RH0, 21), (FACE0, 468))   # порядок столбцов present: поза, лк, пк, лицо
EYE = {468: (33, 133), 473: (362, 263)}


def _gather_index() -> tuple[list[int], list[int]]:
    """Две строки 543 на каждую из 85 точек: точка = среднее двух строк (у обычной точки строки совпадают)."""
    a = [POSE0 + i for i in POSE_MP] + [LH0 + k for k in range(21)] + [RH0 + k for k in range(21)]
    b = list(a)
    for i in FACE_MP:
        u, v = EYE.get(i, (i, i))
        a.append(FACE0 + u)
        b.append(FACE0 + v)
    assert len(a) == 85
    return a, b


class AslPreprocess(nn.Module):
    """[n,543,3] → x [1,T,85,3] (x, y, c), mask [1,T,4], aspect [1] — вход MPK.forward."""

    def __init__(self, T: int = 32):
        super().__init__()
        self.T = T
        a, b = _gather_index()
        self.register_buffer("ia", torch.tensor(a), persistent=False)
        self.register_buffer("ib", torch.tensor(b), persistent=False)
        self.register_buffer("vis_in", torch.tensor(VIS_IN), persistent=False)
        self.register_buffer("vis_out", torch.tensor(VIS_OUT), persistent=False)
        self.register_buffer("pose_idx", torch.tensor([POSE0 + i for i in POSE_MP]), persistent=False)
        # точка → столбец present: поза 6, кисти 21 + 21, лицо 37
        self.register_buffer("point_part", torch.tensor([0] * 6 + [1] * 21 + [2] * 21 + [3] * 37), persistent=False)

    def forward(self, raw: torch.Tensor):
        n = raw.shape[0]
        k = torch.arange(self.T, device=raw.device, dtype=torch.float32) + 0.5
        idx = torch.clamp(torch.floor(k * n / self.T), max=n - 1).to(torch.int64)   # = augment.window(aug=None)
        # выбор кадров — умножением на one-hot [T,n], а не gather: gather по динамической оси не конвертируется
        frame = torch.cumsum(torch.ones_like(raw).mean((1, 2)), 0) - 1             # 0..n−1 (arange(n) и срез — не конвертируются)
        sel = (frame[None] == idx[:, None].to(raw.dtype)).to(raw.dtype)
        nan = torch.isnan(raw)
        fin = (sel @ (~nan.any(-1)).to(raw.dtype)) > 0.5                          # [T,543]
        r = (sel @ torch.where(nan, 0.0, raw).flatten(1)).reshape(self.T, 543, 3)[..., :2]
        pres = torch.stack([fin[:, s:s + m].all(-1) for s, m in PART_ROWS], -1)  # [T,4]
        xy = (r[:, self.ia] + r[:, self.ib]) / 2                                   # [T,85,2]
        pf = pres.to(xy.dtype)                                                     # gather по bool — GATHER_ND v5, нет в TFLite 2.9
        pp = pf[:, self.point_part]                                                # [T,85]
        xy = xy * pp[..., None]
        p = r[:, self.pose_idx]                                                    # [T,6,2]
        inside = ((p >= 0) & (p <= 1)).all(-1)
        vis = torch.where(inside, self.vis_in, self.vis_out) * pf[:, :1]
        c = torch.cat([vis, pp[:, 6:]], -1)
        x = torch.cat([xy, c[..., None]], -1)[None]
        return x, pf[None], torch.full((1,), ASPECT, device=raw.device)


class AslExport(nn.Module):
    """inputs [n,543,3] → {"outputs": [250]}; perm — индексы наших меток в порядке index_map соревнования.
    models — одна модель или ансамбль (средний логит)."""

    def __init__(self, models: list[nn.Module], head: str, perm: list[int], T: int = 32):
        super().__init__()
        self.pre, self.models, self.head = AslPreprocess(T), nn.ModuleList(models), head
        self.register_buffer("perm", torch.tensor(perm), persistent=False)

    def forward(self, inputs: torch.Tensor):
        x, m, a = self.pre(inputs)
        lg = sum(md(x, m, a, self.head)["logits"] for md in self.models) / len(self.models)
        return {"outputs": lg[0, self.perm]}


def zero_absent(cache: dict) -> dict:
    """Кэш набора (mpk.data.load) → тот же кэш, но точки отсутствующих в кадре частей = 0 вместо интерполяции
    (препроцессинг в графе; vis в кэше уже 0 без позы)."""
    from .data import POINT_PART
    keep = cache["present"][:, POINT_PART]                                         # [F,85]
    return {**cache, "xy": np.where(keep[..., None], cache["xy"], 0).astype(cache["xy"].dtype)}
