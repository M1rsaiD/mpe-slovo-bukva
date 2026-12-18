"""Остаток M10 (05.11): градиентная голова низкого ранга = явный SGD; APS через Sig = прямой подсчёт; флаг ⊛ и LTT."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m10  # noqa: E402


def test_grad_lowrank_equals_sgd():
    g = np.random.default_rng(0)
    N, D, C = 30, 8, 5
    z, W, b = g.normal(size=(N, D)), g.normal(size=(C, D)), g.normal(size=C)
    y = g.integers(0, C, N)
    H = m10.Heads.__new__(m10.Heads)
    H.d, H.z, H.C = {"y": y, "logits": z @ W.T + b}, z, C
    E, Q = np.arange(6), np.arange(6, N)
    Wt, bt = W.copy(), b.copy()
    for _ in range(7):
        P = m10.softmax(z[E] @ Wt.T + bt)
        P[np.arange(6), y[E]] -= 1
        Wt -= 0.3 * P.T @ z[E] / 6
        bt -= 0.3 * P.sum(0) / 6
    assert np.array_equal(H.grad(E, Q, 0.3, 7), (z[Q] @ Wt.T + bt).argmax(1))


def test_aps_sig_counts():
    g = np.random.default_rng(1)
    p = m10.softmax(g.normal(size=(40, 6)) * 2)
    y = g.integers(0, 6, 40)
    o = np.argsort(-p, 1, kind="stable")
    V = np.empty_like(p)
    np.put_along_axis(V, o, -np.cumsum(np.take_along_axis(p, o, 1), 1), 1)
    S = m10.Sig(V, y, 0.0)
    for t in (0.3, 0.6, 0.9, 0.99):
        sets = -V <= t + 1e-12
        n, cov, _, size, single, _ = S.sums(t)
        assert cov == sets[np.arange(40), y].sum() and size == sets.sum() and single == (sets.sum(1) == 1).sum()
        assert np.allclose(S.s, -V[np.arange(40), y])


def test_flag_thr_and_ltt():
    v = np.array([0.1, 0.2, 0.3, 0.4])
    w = np.full(4, 0.25)
    assert m10.flag_thr(v, w, -0.01) == -np.inf and m10.flag_thr(v, w, 0.3) == 0.2 and m10.flag_thr(v, w, 1.0) == np.inf
    m = np.linspace(0, 1, 1000)
    lam = m10.ltt_lambda(m, m < 0.5, 0.1)  # «плохо» только при m < 0,5 → λ около 0,5
    assert 0.4 < lam <= 0.55
