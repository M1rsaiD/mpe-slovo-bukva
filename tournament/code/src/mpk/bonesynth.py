"""M12-3 (reports/M12_3_prereg.md): синтез исполнителей переносом длин костей — 2D прямая кинематика по дереву 85 точек МПК.

Новый модуль; mpk.train / augment / data не меняются (ERRORS_LESSONS № 12). Раскладка 85 точек — mpk.data:
поза 0–5 (плечи L/R, локти L/R, бёдра L/R), левая кисть 6–26, правая 27–47 (MediaPipe Hands 0–20), лицо 48–84
(FACE_MP; 49 — кончик носа FaceMesh 4, 83/84 — центры радужек 468/473). Корень — виртуальная точка 85 (середина плеч).

Дерево (кость = ребёнок, у каждой из 85 точек один родитель):
  85 → плечи 0, 1;  плечо → локоть (0→2, 1→3) и бедро (0→4, 1→5);  локоть → запястье (2→6, 3→27);
  кисть — дерево MediaPipe Hands с фалангами (0→1→2→3→4, 0→5→…→8, 0→9→…→12, 0→13→…→16, 0→17→…→20);
  85 → нос 49 («шея»); нос → прочие 36 точек лица (звезда).
Длины — в изотропных координатах (x, y·H/W), относительно ширины плеч исполнителя (масштаб камеры сокращается; нормировка
МПК всё равно делит на ширину плеч) → у плеч отношение всегда 1. Медиана — только по «фронтальным» кадрам части
(тело: ширина плеч ≥ 0,9 · p95; кисть: площадь ладони 0–5–17 ≥ 0,8 · p95; лицо: межзрачковое ≥ 0,9 · p95) — частичная
мера против ракурсного сокращения (угроза 2D, правка 2 письма 0046).
Перенос: вектор каждой кости в кадре умножается на r_b = L_донор / L_свой (направление и покадровое сокращение
сохраняются), точки собираются от корня. Затем локальная обратная кинематика контакта «кисть–лицо».
"""
from __future__ import annotations

import numpy as np

NP = 85
ROOT = 85  # виртуальная середина плеч
NOSE = 49
HAND_PARENT = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)
PARENT = np.full(NP, -1, np.int64)
PARENT[[0, 1]] = ROOT
PARENT[[2, 3, 4, 5]] = [0, 1, 0, 1]
for _b, _e in ((6, 2), (27, 3)):
    PARENT[_b] = _e
    PARENT[_b + 1:_b + 21] = _b + np.array(HAND_PARENT[1:])
PARENT[NOSE] = ROOT
PARENT[[j for j in range(48, 85) if j != NOSE]] = NOSE
ORDER = [0, 1, 2, 3, 4, 5, 6, *range(7, 27), 27, *range(28, 48), NOSE, *(j for j in range(48, 85) if j != NOSE)]
assert sorted(ORDER) == list(range(NP)) and all(PARENT[c] == ROOT or ORDER.index(PARENT[c]) < ORDER.index(c) for c in ORDER)
# часть кости для «фронтальных» кадров: 0 — тело (поза, предплечья, шея), 1/2 — левая/правая кисть, 3 — лицо
PART = np.zeros(NP, np.int64)
PART[7:27], PART[28:48] = 1, 2
PART[[j for j in range(48, 85) if j != NOSE]] = 3
# симметричные пары костей — одна длина на пару (анатомия L ≈ R; у одноручного жеста вторая кисть часто не видна)
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 27), *((6 + j, 27 + j) for j in range(1, 21))]
RATIO_CLIP = (0.67, 1.5)  # shortcut: отсечка отношений против выбросов измерения 2D; доля отсечённых пишется в манифест
CONTACT_FRAC = 0.05       # контакт «кисть–лицо»: ближе 0,05 ширины плеч — полный учёт, до 0,10 — плавно убывает
# (в Bukva 2D-близость < 0,30 — у 68 % кадров синтеза: кисть перед лицом ≠ касание; при 0,05…0,10 — ≈ 32 %, вес плавный)
ARMS = ((0, 2, 6, slice(6, 27)), (1, 3, 27, slice(27, 48)))  # плечо, локоть, запястье, кисть


def iso(xy: np.ndarray, aspect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """xy [F,85,2] (доли кадра), aspect [F] → q [F,86,2] float64 (изотропные, + корень 85), has [F,86]."""
    has = (xy != 0).any(-1)
    q = xy.astype(np.float64) * np.stack([np.ones_like(aspect), aspect], -1)[:, None].astype(np.float64)
    mid = (q[:, 0] + q[:, 1]) / 2
    h85 = has[:, 0] & has[:, 1]
    return np.concatenate([q, mid[:, None]], 1), np.concatenate([has, h85[:, None]], 1)


def bone_len(q: np.ndarray, has: np.ndarray) -> np.ndarray:
    """[F,85] длины костей (NaN, где нет одного из концов)."""
    d = np.linalg.norm(q[:, :NP] - q[:, PARENT], axis=-1)
    return np.where(has[:, :NP] & has[:, PARENT], d, np.nan)


def frontal(q: np.ndarray, has: np.ndarray) -> np.ndarray:
    """[F,4] кадры, фронтальные для части (тело, лк, пк, лицо) — по порогу от p95 этой же группы кадров."""
    sw = np.where(has[:, 0] & has[:, 1], np.linalg.norm(q[:, 0] - q[:, 1], axis=-1), np.nan)
    ipd = np.where(has[:, 83] & has[:, 84], np.linalg.norm(q[:, 83] - q[:, 84], axis=-1), np.nan)
    out = np.zeros((len(q), 4), bool)
    for k, b in ((1, 6), (2, 27)):  # площадь ладони: запястье, MCP указательного (5) и мизинца (17)
        u, w = q[:, b + 5] - q[:, b], q[:, b + 17] - q[:, b]
        a = np.where(has[:, b] & has[:, b + 5] & has[:, b + 17], np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]), np.nan)
        out[:, k] = _top(a, 0.8)
    out[:, 0], out[:, 3] = _top(sw, 0.9), _top(ipd, 0.9)
    return out


def _top(v: np.ndarray, frac: float) -> np.ndarray:
    ok = np.isfinite(v)
    if not ok.any():
        return ok
    return ok & (v >= frac * np.percentile(v[ok], 95))


def measure(xy: np.ndarray, aspect: np.ndarray) -> np.ndarray:
    """Кадры одного исполнителя (или одной записи) → относительные длины [85] (NaN — не измерена; полукости плеч = 0,5 — нормировщик)."""
    q, has = iso(xy, aspect)
    L, fr = bone_len(q, has), frontal(q, has)
    sw = L[:, 0] + L[:, 1]  # ширина плеч = две полукости от середины
    s = np.nanmedian(np.where(fr[:, 0], sw, np.nan)) if (fr[:, 0] & np.isfinite(sw)).any() else np.nan
    rel = np.full(NP, np.nan)
    for b in range(NP):
        v = L[fr[:, PART[b]], b]
        v = v[np.isfinite(v)]
        if len(v):
            rel[b] = np.median(v) / s
    for a, b in PAIRS:
        rel[a] = rel[b] = np.nanmean([rel[a], rel[b]]) if np.isfinite([rel[a], rel[b]]).any() else np.nan
    rel[[0, 1]] = 0.5 if np.isfinite(s) else np.nan
    return rel


def ratios(target: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, int]:
    """r_b = target/own; не измерено — 1; плечи — 1 (нормировщик); отсечка RATIO_CLIP → (r [85], число отсечённых)."""
    r = target / own
    r = np.where(np.isfinite(r), r, 1.0)
    r[[0, 1]] = 1.0
    n_clip = int(((r < RATIO_CLIP[0]) | (r > RATIO_CLIP[1])).sum())
    return np.clip(r, *RATIO_CLIP), n_clip


def forward(q: np.ndarray, has: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Прямая кинематика: new[c] = new[p] + r_c · (q[c] − q[p]) от корня; нет родителя в кадре — точка остаётся на месте
    (корень поддерева без сдвига, его кости всё равно масштабируются). r [85] или [F,85]."""
    r = np.broadcast_to(r, (len(q), NP))
    new = q.copy()
    for c in ORDER:
        p = PARENT[c]
        ok = (has[:, c] & has[:, p])[:, None]
        new[:, c] = np.where(ok, new[:, p] + r[:, c, None] * (q[:, c] - q[:, p]), q[:, c])
    return new


def contact_ik(q: np.ndarray, has: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, int]:
    """Локальная обратная кинематика контакта «кисть–лицо»: если в исходном кадре кисть у лица, кисть сдвигается так, чтобы
    ближайшая пара «точка кисти – точка лица» сохранила исходное смещение (вес w: 1 при d ≤ τ, 0 при d ≥ 2τ, τ = 0,05 ширины
    плеч), локоть — аналитическое решение двухзвенника (плечо, длины плеча/предплечья после переноса, сторона сгиба — как была).
    shortcut: недостижимое запястье — локоть на прямой «плечо–запястье», предплечье тогда отличается от целевой длины
    (сдвиг мал); касание в 2D не отличить от «кисть перед лицом» (глубины нет) — близость в кадре служит заменой;
    контакт с телом (грудь) не учитывается; апгрейд — по просмотру кадров с контактом или по z MediaPipe."""
    new = new.copy()
    face = np.arange(48, 85)
    sw = np.linalg.norm(q[:, 0] - q[:, 1], axis=-1)
    n_frames = 0
    for s, e, wr, hand in ARMS:
        hi = np.arange(hand.start, hand.stop)
        okf = has[:, hi].all(1) & has[:, face].any(1) & has[:, s] & has[:, e] & has[:, 0] & has[:, 1]
        if not okf.any():
            continue
        t = np.flatnonzero(okf)
        d = np.linalg.norm(q[t][:, hi, None] - q[t][:, None, face], axis=-1)            # [n,21,37]
        d = np.where(has[t][:, None, face], d, np.inf)
        flat = d.reshape(len(t), -1).argmin(1)
        h, f = hi[flat // len(face)], face[flat % len(face)]
        dmin = d.reshape(len(t), -1)[np.arange(len(t)), flat]
        tau = CONTACT_FRAC * sw[t]
        w = np.clip((2 * tau - dmin) / tau, 0, 1)
        m = w > 0
        if not m.any():
            continue
        t, h, f, w = t[m], h[m], f[m], w[m]
        n_frames += len(t)
        delta = (q[t, h] - q[t, f]) - (new[t, h] - new[t, f])
        S, E, W = new[t, s], new[t, e], new[t, wr]
        l1, l2 = np.linalg.norm(E - S, axis=-1), np.linalg.norm(W - E, axis=-1)
        side = np.sign((W - S)[:, 0] * (E - S)[:, 1] - (W - S)[:, 1] * (E - S)[:, 0])
        new[t[:, None], hi[None]] += (w[:, None] * delta)[:, None]
        W2 = new[t, wr]
        v = W2 - S
        dist = np.linalg.norm(v, axis=-1)
        dc = np.clip(dist, np.abs(l1 - l2), l1 + l2)
        u = v / np.maximum(dist, 1e-12)[:, None]
        a = (l1 ** 2 - l2 ** 2 + dc ** 2) / (2 * np.maximum(dc, 1e-12))
        hh = np.sqrt(np.maximum(l1 ** 2 - a ** 2, 0))
        nrm = np.stack([-u[:, 1], u[:, 0]], -1)
        new[t, e] = S + a[:, None] * u + (side * hh)[:, None] * nrm
    return new, n_frames


def retarget(xy: np.ndarray, aspect: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, int]:
    """xy [F,85,2] (доли кадра), aspect [F], r [85] или [F,85] → (xy того же формата и dtype, кадров с контактом)."""
    q, has = iso(xy, aspect)
    new, n = contact_ik(q, has, forward(q, has, r))
    out = new[:, :NP] / np.stack([np.ones_like(aspect), aspect], -1)[:, None]
    out[~has[:, :NP]] = 0.0
    return out.astype(xy.dtype), n
