"""M12-4: функции обработки пропусков (scripts/m12_4_prepare.py) — без ГП."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("m12_4_prepare", Path(__file__).parents[1] / "scripts/m12_4_prepare.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def clip(T=30, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((T, 21, 2)).astype(np.float32)
    present = rng.random(T) > 0.4
    present[[3, 4]] = True
    a[~present] = np.nan
    return a, present


def test_none_keeps_found_and_zeros_missing():
    a, p = clip()
    out = prep.none(a, p)
    assert np.array_equal(out[p], a[p]) and not out[~p].any()


def test_akima_nodes_edges_and_linear_data():
    a, p = clip()
    p[0] = False
    out = prep.akima(a, p)
    t = np.flatnonzero(p)
    assert np.array_equal(out[p], a[p]) and np.isfinite(out).all()
    assert np.array_equal(out[: t[0]], np.broadcast_to(a[t[0]], out[: t[0]].shape))   # край — ближайший найденный
    assert np.array_equal(out[t[-1] + 1:], np.broadcast_to(a[t[-1]], out[t[-1] + 1:].shape))
    lin = np.linspace(0, 1, 30, dtype=np.float32)[:, None, None] * np.ones((1, 21, 2), np.float32)  # прямая → прямая
    lin_n = np.where(p[:, None, None], lin, np.nan)
    np.testing.assert_allclose(prep.akima(lin_n, p), prep.LINEAR(lin_n, p), atol=1e-6)


def test_degenerate_cases_match_linear():
    a, p = clip()
    for q in (np.zeros(30, bool), np.eye(1, 30, 7, dtype=bool)[0]):
        b = np.where(q[:, None, None], a, np.nan)
        assert np.array_equal(prep.akima(b, q), prep.LINEAR(b, q))
        assert np.array_equal(prep.none(b, q)[q], b[q])
