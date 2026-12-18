"""UzSohn этап 1 — описательная сверка позы (reports/UZSOHN_prereg.md, разд. 10, угроза 7). Только ЦП, без меток и моделей.

Вызывается из `uzsohn_gates.py facts` (→ runs/UZSOHN/facts_stage1.json: ключи pose_vs_e0, elbows_by_signer).
  pose_e0()  — кэш позы UzSohn (cache/UZSOHN/<набор>_pose.npz) = точки Э0 553 с индексами 11–14 кадр в кадр (те же кадры to30,
               что у кэша Sohn); контроль, что это не бёдра 23/24, и анатомия Э0: запястье позы 15 — у запястья левой кисти (33),
               16 — у правой (54). Выборка: по 12 записей на источник ALL-UZ, по 40 Slovo и Bukva (default_rng(1); тот же код, что
               runs/UZSOHN/revision_r1/pose_vs_e0.py ревизии р1, — те же записи и числа).
  elbows()   — где локти 13/14 по y в кадре и их видимость MediaPipe, по исполнителям ALL-UZ (кадры с позой; угроза 7).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UZ = ROOT.parent
sys.path[:0] = [str(ROOT / "scripts"), str(UZ / "uzsign_ai_v2/scripts")]


def _compare(tasks, S, P, picks, label_of) -> dict:
    import m13_build
    so, gis = S["offsets"], m13_build.GIS2E0
    res = defaultdict(lambda: defaultdict(list))
    for i in picks:
        path, a, b, fps = tasks[i]
        with np.load(path, allow_pickle=False) as z:
            xyz, pres = z["xyz"], z["present"]
            meta = json.loads(str(z["meta"]))
        b = len(xyz) if b is None else b
        fps = float(meta.get("fps_container") or 30.0) if fps is None else fps
        idx = a + m13_build.to30(b - a, fps)
        e, sx, p, r = xyz[idx], S["xy"][so[i]:so[i + 1]], P[so[i]:so[i + 1]], res[label_of(i)]
        r["sohn_eq_e0"].append(np.array_equal(np.nan_to_num(e[:, gis, :2], nan=-9), np.nan_to_num(sx, nan=-9)))
        okp = pres[idx, 0]
        r["nan_match"].append(np.array_equal(np.isnan(p).any((1, 2)), ~okp))
        if not okp.any():
            continue
        r["pose_maxabs"].append(float(np.abs(p[okp] - e[okp][:, [11, 12, 13, 14], :2]).max()))
        r["elbows_vs_hips_mean_abs"].append(float(np.abs(p[okp][:, 2:4] - e[okp][:, [23, 24], :2]).mean()))   # не бёдра
        lh, rh = pres[idx, 1] & okp, pres[idx, 2] & okp
        if lh.any():
            r["d15_lh"].append(float(np.median(np.linalg.norm(e[lh, 15, :2] - e[lh, 33, :2], axis=-1))))
            r["d16_lh"].append(float(np.median(np.linalg.norm(e[lh, 16, :2] - e[lh, 33, :2], axis=-1))))
        if rh.any():
            r["d16_rh"].append(float(np.median(np.linalg.norm(e[rh, 16, :2] - e[rh, 54, :2], axis=-1))))
    out = {}
    for g, r in res.items():
        out[g] = {k: (bool(all(v)) if isinstance(v[0], (bool, np.bool_)) else
                      {"n": len(v), "max": round(max(v), 6), "median": round(float(np.median(v)), 6)}) for k, v in r.items()}
    return out


def pose_e0() -> dict:
    import csv
    import alluz as AL
    import m13_build
    from mpk import data
    from uzsohn_stage1_cpu import source
    from uzv2.cache import youtube_records
    rng = np.random.default_rng(1)
    out = {}
    full = data.load(UZ / "uzsign_ai_v2/cache/uzsl_full.npz")      # ALL-UZ: корпус (пилот + YouTube) + imo, N01, C12
    ext, _ = AL.extra_records()
    pidx = m13_build.e0_index("e0_uzsign_pilot")
    yt = {r["sample_id"]: r for r in youtube_records()[0]}
    tasks = []
    for c in full["clips"]:
        s = c["sample_id"]
        if s.startswith("pilot/"):
            tasks.append((str(pidx[s.split("/", 1)[1]]), 0, None, 30.0))
        else:
            r = yt[s]
            tasks.append((r["path"].replace("/landmarks_mpk/", "/landmarks/"), r["a"], r["b"], r["fps"]))
    tasks += [(str(r["full"]), r["a"], r["b"], r["fps"]) for r in ext]
    S = m13_build.load("alluz")
    assert len(tasks) == len(S["clips"])
    with np.load(ROOT / "cache/UZSOHN/alluz_pose.npz", allow_pickle=False) as z:
        P = z["xy"]
    src = [source(c["signer_id"]) for c in S["clips"]]
    by = defaultdict(list)
    for i, s in enumerate(src):
        by[s].append(i)
    picks = []
    for ii in by.values():
        picks += list(rng.choice(np.array(ii), min(12, len(ii)), replace=False))
    out.update(_compare(tasks, S, P, picks, lambda i: src[i]))
    for name in ("slovo", "bukva"):
        c = data.load(ROOT / f"cache/{name}.npz")
        idx = m13_build.e0_index(f"e0_{name}")
        ann = None
        if name == "bukva":
            with open(UZ / "datasets/bukva/bukva/annotations.csv", newline="", encoding="utf-8") as f:
                ann = {r["attachment_id"]: r for r in csv.DictReader(f, delimiter="\t")}
        tasks = [(str(idx[cl["sample_id"]]), *((int(ann[cl["sample_id"]]["begin"]), int(ann[cl["sample_id"]]["end"])) if ann
                                              else (0, None)), None) for cl in c["clips"]]
        S = m13_build.load(name)
        with np.load(ROOT / f"cache/UZSOHN/{name}_pose.npz", allow_pickle=False) as z:
            P = z["xy"]
            assert np.array_equal(z["offsets"], S["offsets"])
        out.update(_compare(tasks, S, P, list(rng.choice(len(tasks), 40, replace=False)), lambda i, n=name: n))
    return out


def elbows() -> dict:
    """По исполнителям ALL-UZ (коды S.., иначе источник), кадры с позой: доля кадров с y локтя (13 или 14) > 1 — ниже кадра
    (и доля по каждому локтю отдельно);
    медиана y локтей; из кадров с локтем ниже кадра — доля, где видимость MediaPipe этого локтя < 0,5."""
    import alluz
    import m13_build
    from mpk import data
    from uzsohn_stage1_cpu import code, source
    A, S = data.load(alluz.CACHE), m13_build.load("alluz")
    with np.load(ROOT / "cache/UZSOHN/alluz_pose.npz", allow_pickle=False) as z:
        P = z["xy"]
    so = S["offsets"]
    ys, vis = defaultdict(list), defaultdict(list)
    for i, c in enumerate(A["clips"]):
        a0, a1 = A["offsets"][i], A["offsets"][i + 1]
        f = m13_build.to30(a1 - a0, float(S["fps_src"][i]))
        pr = A["present"][a0:a1][f, 0]
        if pr.any():
            k = code(c["signer_id"]) if code(c["signer_id"]).startswith("S") else source(c["signer_id"])
            ys[k].append(P[so[i]:so[i + 1]][pr][:, 2:4, 1])                         # y локтей 13, 14
            vis[k].append(A["vis"][a0:a1][f][pr][:, 2:4].astype(np.float32))     # видимость 13, 14 (vis: 11, 12, 13, 14, 23, 24)
    out = {}
    for k in sorted(ys):
        y, v = np.concatenate(ys[k]), np.concatenate(vis[k])
        low = y > 1.0
        out[k] = {"frames": int(len(y)), "frac_frames_elbow_below": round(float(low.any(1).mean()), 4),   # хоть один локоть
                  "frac_elbows_below": round(float(low.mean()), 4),                                       # по каждому локтю
                  "median_y_elbows": round(float(np.nanmedian(y)), 3),
                  "frac_vis_lt05_when_below": round(float((v[low] < 0.5).mean()), 4) if low.any() else None}
    return out


if __name__ == "__main__":
    print(json.dumps({"pose_vs_e0": pose_e0(), "elbows_by_signer": elbows()}, ensure_ascii=False, indent=1))
