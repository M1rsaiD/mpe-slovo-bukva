"""M12-3: прямая/обратная кинематика mpk.bonesynth и банк доноров (scripts/m12_3_prepare.py) — без ГП."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mpk import bonesynth as bs

spec = importlib.util.spec_from_file_location("m12_3_prepare", Path(__file__).parents[1] / "scripts/m12_3_prepare.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def skeleton(F=40, near_face=True, seed=0):
    rng = np.random.default_rng(seed)
    xy = 0.2 + 0.6 * rng.random((F, 85, 2))
    xy[:, 0], xy[:, 1] = [0.6, 0.5], [0.4, 0.5]          # плечи
    xy[:, 48:85] = [0.5, 0.3] + 0.03 * rng.standard_normal((F, 37, 2))  # лицо
    if near_face:  # правая кисть у лица в половине кадров — путь обратной кинематики
        xy[: F // 2, 27:48] = [0.5, 0.36] + 0.01 * rng.standard_normal((F // 2, 21, 2))
    return xy, np.full(F, 0.75)


def test_identity_at_own_lengths():
    """Прямая → обратная кинематика при исходных длинах (r = 1) возвращает те же точки, в т. ч. в кадрах с контактом."""
    xy, asp = skeleton()
    q, has = bs.iso(xy, asp)
    _, n = bs.contact_ik(q, has, bs.forward(q, has, np.ones(85)))
    assert n > 0
    out, _ = bs.retarget(xy, asp, np.ones(85))
    np.testing.assert_allclose(out, xy, atol=1e-9)


def test_bone_scaled_and_missing_kept():
    xy, asp = skeleton(near_face=False)
    xy[:5, 6:27] = 0  # левой кисти нет в 5 кадрах
    r = np.ones(85)
    r[[2, 3, 6, 27, 13]] = [1.2, 1.2, 0.9, 0.9, 1.3]  # плечо, предплечье, фаланга
    q, has = bs.iso(xy, asp)
    new = bs.forward(q, has, r)
    L0, L1 = bs.bone_len(q, has), bs.bone_len(new, has)
    np.testing.assert_allclose(L1, L0 * r, rtol=1e-9)
    out, _ = bs.retarget(xy, asp, r)
    assert (out[:5, 6:27] == 0).all()
    np.testing.assert_allclose(out[:, 48:85], xy[:, 48:85], atol=1e-9)  # лицо с r = 1 не двигается


def test_measure_shoulders_unit():
    xy, asp = skeleton()
    rel = bs.measure(xy, asp)
    assert rel[0] == rel[1] == 0.5 and np.isfinite(rel).all()


def test_bank_never_test_signer():
    rel = {s: np.ones(85) for s in ("a", "b", "t")}
    assert set(prep.make_bank(rel, {"a", "b"}, {"t"})) == {"a", "b"}
    with pytest.raises(AssertionError):
        prep.make_bank(rel, {"a", "t"}, {"t"})
