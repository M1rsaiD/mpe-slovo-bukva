"""scripts/build_asl_cache.py: раскладка 543 → 85 точек МПК, центры глаз, маски частей (синтетический parquet)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_asl_cache as b  # noqa: E402
from mpk import data  # noqa: E402


def fake_parquet(path, T=4):
    rng = np.random.default_rng(0)
    rows = []
    for f in range(T):
        for ty, n in b.PARTS.items():
            for i in range(n):
                x, y, z = rng.random(3)
                if ty == "right_hand" and f == 1:  # кисть не найдена в кадре 1
                    x = y = z = np.nan
                if ty == "left_hand" and f == 2 and i == 0:  # частичный NaN — часть не найдена
                    x = np.nan
                rows.append((f + 10, f"{f}-{ty}-{i}", ty, i, x, y, z))
    pd.DataFrame(rows, columns=["frame", "row_id", "type", "landmark_index", "x", "y", "z"]).to_parquet(path)
    return pd.DataFrame(rows, columns=["frame", "row_id", "type", "landmark_index", "x", "y", "z"])


def test_layout_and_masks(tmp_path):
    df = fake_parquet(tmp_path / "a.parquet")
    xyz = b.read(str(tmp_path / "a.parquet"))
    assert xyz.shape == (4, 543, 3)
    g = lambda ty, i, f=0: df[(df.type == ty) & (df.landmark_index == i) & (df.frame == f + 10)][["x", "y"]].to_numpy()[0]
    assert np.allclose(xyz[0, 11, :2], g("pose", 11)) and np.allclose(xyz[0, 33 + 5, :2], g("left_hand", 5))
    assert np.allclose(xyz[0, 54 + 7, :2], g("right_hand", 7)) and np.allclose(xyz[0, 75 + 151, :2], g("face", 151))
    out, pres, vis = b.to_e0(xyz)
    assert pres.tolist() == [[1, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 1]]
    assert np.allclose(out[0, 75 + 468, :2], (g("face", 33) + g("face", 133)) / 2)
    assert np.allclose(out[0, 75 + 473, :2], (g("face", 362) + g("face", 263)) / 2)
    xy, v, p = data.clip_arrays(out, pres, vis)  # контракт Э0 (NaN ровно там, где части нет) выполнен
    assert xy.shape == (4, 85, 2) and np.isfinite(xy).all()
    assert np.allclose(xy[0, 84], (g("face", 362) + g("face", 263)) / 2)  # последняя из 85 точек — 473
    assert ((v > 0) == pres[:, :1]).all() and set(np.unique(v[:, :6]).round(2)) <= set(b.VIS_IN.round(2)) | set(b.VIS_OUT.round(2))
