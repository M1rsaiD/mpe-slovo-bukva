"""M13-Sohn (mpk.sohn) — без ГП: число параметров = их TF-модели (model.summary ноутбука: 1 836 569 при 250 классах),
формы, независимость от длины дополнения, запись без кистей / без точек (нет NaN), шаг обучения с AWP, аугментации.
Сверка выхода и шага обучения с самим TF — scripts/m13_tf_check.py (reports/m13_port_check.json).
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:../uzsign_e1/src python -m pytest -q tests/test_sohn.py"""
import numpy as np
import torch

from mpk import sohn


def rec(T=40, hands=True, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.2, 0.8, (T, sohn.NUM_NODES, 2)).astype(np.float32)
    ab = np.zeros((T, 4), bool)
    if not hands:
        hand = sohn.OWN_PART != 3
        x[:, hand] = np.nan
        ab[:, 1:3] = True
    return x, ab


def test_params_equal_notebook():
    assert sohn.keras_param_count(sohn.SohnNet(250))["total"] == 1_836_569      # их вывод model.summary(), ячейка 20
    assert sohn.keras_param_count(sohn.SohnNet(250))["trainable"] == 1_830_040


def test_shapes_and_padding_invariance():
    torch.manual_seed(0)
    m = sohn.SohnNet(33).eval()
    feats = [sohn.preprocess(rec(T)[0]) for T in (17, 40)]
    assert feats[0].shape == (17, sohn.CHANNELS)
    x, mk = sohn.collate(feats)
    x2, mk2 = sohn.collate(feats, pad_to=384)
    with torch.no_grad():
        y, y2 = m(x, mk), m(x2, mk2)
        y0 = m(*sohn.collate(feats[:1], pad_to=1))
    assert y.shape == (2, 33) and torch.allclose(y, y2, atol=1e-5) and torch.allclose(y[:1], y0, atol=1e-5)


def test_no_hands_and_empty_no_nan():
    m = sohn.SohnNet(10).eval()
    x, ab = rec(hands=False)
    e, eab = sohn.filter_nans(np.full((5, sohn.NUM_NODES, 2), np.nan, np.float32), np.ones((5, 4), bool))
    assert len(e) == 1
    for xx, aa in ((x, ab), (e, eab)):
        f = sohn.preprocess(sohn.augment(xx, aa, np.random.default_rng(1)))
        assert np.isfinite(f).all()
        with torch.no_grad():
            assert torch.isfinite(m(*sohn.collate([f]))).all()


def test_augment_lengths_and_flip():
    x, ab = rec(T=300)
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = sohn.augment(x, ab, rng)
        assert 1 <= len(y) <= sohn.MAX_LEN and y.shape[1:] == (sohn.NUM_NODES, 2)
    assert (sohn.FLIP[sohn.FLIP] == np.arange(sohn.NUM_NODES)).all()
    lh = [sohn.LOCAL[k] for k in sohn.LHAND]
    rh = [sohn.LOCAL[k] for k in sohn.RHAND]
    assert list(sohn.FLIP[lh]) == rh


def test_train_step_awp_and_bn_two_passes():
    torch.manual_seed(0)
    m = sohn.SohnNet(5)
    opt = sohn.RAdamLookahead(m.parameters())
    parts = []
    for p in range(2):
        f = [sohn.preprocess(rec(T, seed=p * 10 + T)[0]) for T in (20, 30)]
        x, mk = sohn.collate(f)
        parts.append((x, mk, torch.tensor([p, p + 1])))
    w0 = m.stem.weight.detach().clone()
    rm0 = m.stem_bn.running_mean.clone()
    loss = sohn.train_step(m, opt, parts, 1e-3, 1e-4, awp_on=True)
    assert np.isfinite(loss) and not torch.equal(w0, m.stem.weight)
    assert not torch.equal(rm0, m.stem_bn.running_mean) and m.stem_bn.acc == {}


def test_schedule_endpoints():
    lr0, wd0 = sohn.schedules(0, 100)
    lr1, _ = sohn.schedules(100, 100)
    assert abs(lr0 - 4e-3) < 1e-9 and abs(wd0 - 4e-4) < 1e-9 and abs(lr1 - 1e-6) < 1e-9


# ---------------------------------------------------------------- UzSohn (reports/UZSOHN_prereg.md)
import itertools  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

REF = Path(__file__).resolve().parents[1] / "reports/uzsohn_selftest_ref.json"


def _ref_input():
    rng = np.random.default_rng(20261107)
    return [rng.uniform(0.2, 0.8, (T, 118, 2)).astype(np.float32) for T in (23, 57)]


def test_uzsohn_default_is_sohn_bit_for_bit():
    """Флаги по умолчанию: число параметров и выход на фиксированном входе — как до правок (reports/uzsohn_selftest_ref.json)."""
    ref = json.loads(REF.read_text())
    torch.manual_seed(0)
    m = sohn.SohnNet(250).eval()
    assert sohn.keras_param_count(m) == ref["params"] and ref["params"]["total"] == 1_836_569
    with torch.no_grad():
        y = m(*sohn.collate([sohn.preprocess(x) for x in _ref_input()])).double().numpy()
    assert np.abs(y - np.array(ref["logits"])).max() < 1e-5


def test_uzsohn_variants_start_as_sohn():
    """Любая комбинация идей 3/2/1 с весами Sohn (новые модули — как при создании) даёт выход Sohn; поза — 828 столбцов,
    первые 708 = preprocess; аугментация 122 точек меняет местами плечи/локти при отражении."""
    rng = np.random.default_rng(1)
    xs = _ref_input()
    xp = [np.concatenate([x, rng.uniform(0.2, 0.8, (len(x), 4, 2)).astype(np.float32)], 1) for x in xs]
    xp[1][5:9, 118:] = np.nan                                   # поза местами не найдена
    fb, fp = [sohn.preprocess(x) for x in xs], [sohn.preprocess_pose(x) for x in xp]
    assert all(b.shape[1] == sohn.CHANNELS and p.shape[1] == sohn.CHANNELS_POSE and np.array_equal(p[:, :708], b)
               and np.isfinite(p).all() for b, p in zip(fb, fp))
    torch.manual_seed(0)
    base = sohn.SohnNet(250).eval()
    with torch.no_grad():
        y0 = base(*sohn.collate(fb))
    NEW = ("stem_extra.", "gcn.", "part_mlp.", "cross.", "pool_score.")
    combos = [dict(pose=p, hand_gcn=g, parts=q) for p, g, q in itertools.product((False, True), repeat=3)]
    combos += [dict(hand_cross=True), dict(ms_conv=True), dict(attn_pool=True),
               dict(pose=True, hand_gcn=True, parts=True, hand_cross=True, ms_conv=True, attn_pool=True)]
    for fl in combos:
        pose, gcn, parts = fl.get("pose", False), fl.get("hand_gcn", False), fl.get("parts", False)
        torch.manual_seed(0)
        m = sohn.SohnNet(250, **fl).eval()
        r = m.load_state_dict(base.state_dict(), strict=False)
        assert not r.unexpected_keys and all(k.startswith(NEW) or ".dw_ms." in k for k in r.missing_keys), r
        with torch.no_grad():
            x, mk = sohn.collate(fp if pose else fb)
            y = m(x, mk)
            y2 = m(*sohn.collate(fp if pose else fb, pad_to=384))
        assert torch.allclose(y, y0, atol=1e-4), (fl, (y - y0).abs().max())
        assert torch.allclose(y, y2, atol=1e-4)
        if any(fl.values()):              # новые модули обучаемы: градиент доходит
            m.train()
            m(x, mk).sum().backward()
            new = [p for n, p in m.named_parameters() if n.startswith(NEW) or ".dw_ms." in n]
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in new)
    a = sohn.augment(xp[0], np.zeros((23, 4), bool), np.random.default_rng(3))
    assert a.shape[1] == sohn.NUM_NODES_POSE
    assert (sohn.FLIP_POSE[118:] == [119, 118, 121, 120]).all() and (sohn.FLIP_POSE[sohn.FLIP_POSE] == np.arange(122)).all()


def test_uzsohn_cos_head_and_stub():
    torch.manual_seed(0)
    m = sohn.SohnNet(33, cos_head=True)
    x, mk = sohn.collate([sohn.preprocess(x) for x in _ref_input()])
    y = m(x, mk)
    assert y.shape == (2, 33) and y.abs().max() <= 16.0 + 1e-3
    y.sum().backward()
    assert m.cos_scale.grad is not None
    try:
        sohn.SohnNet(33, aux_shape=True)
        assert False
    except NotImplementedError:
        pass


# ---------------------------------------------------------------- UzSohn этап 1: вход U02 / U01a / U04 (reports/UZSOHN_prereg.md)
def _rec122(T=31, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.3, 0.7, (T, sohn.NUM_NODES_POSE, 2)).astype(np.float32)
    x[:, 118] = [0.62, 0.8]
    x[:, 119] = [0.38, 0.8]                                           # плечи 11 (справа в кадре), 12
    x[:, 118:120] += rng.normal(0, 0.01, (T, 2, 2)).astype(np.float32)
    return x


def test_stage1_default_input_is_sohn():
    x = _rec122()
    assert np.array_equal(sohn.preprocess_u(x, 0.56, ()), sohn.preprocess(x[:, :118]))
    ref = json.loads(REF.read_text())                                     # без токенов — прежняя сеть и выход бит в бит
    torch.manual_seed(0)
    m = sohn.SohnNet(250, channels=sohn.input_channels(())).eval()
    with torch.no_grad():
        y = m(*sohn.collate([sohn.preprocess_u(np.concatenate([a, np.full((len(a), 4, 2), 0.5, np.float32)], 1), 0.56, ())
                             for a in _ref_input()])).double().numpy()
    assert sohn.keras_param_count(m)["total"] == 1_836_569 and np.abs(y - np.array(ref["logits"])).max() < 1e-5
    assert sohn.input_channels(()) == sohn.CHANNELS == 708
    assert sohn.input_channels(("u01a",)) == 732 and sohn.input_channels(("u04",)) == 708 + 450
    assert sohn.input_channels(("u02s", "u02c", "u01a", "u04")) == 732 + 450


def test_stage1_u01a_keeps_sohn_norm_by_118():
    """U01a без U02: центр (точка 17) и СКО — по 118 точкам; столбцы 118 точек = Sohn, поза — в той же нормировке."""
    x = _rec122()
    a, b = sohn.preprocess_u(x, 0.56, ("u01a",)), sohn.preprocess(x[:, :118])
    P, Q = 2 * 122, 2 * 118
    for k in range(3):
        assert np.array_equal(a[:, k * P:k * P + Q], b[:, k * Q:(k + 1) * Q])
    mean, std = sohn.center_scale(x[:, :118])
    assert np.allclose(a[:, Q:P].reshape(-1, 4, 2), (x[:, 118:] - mean) / std, atol=1e-6)


def test_stage1_u02_invariance_and_unit_shoulders():
    """U02 (u02s + u02c): сдвиг и изотропный масштаб записи не меняют вход; медиана ширины плеч = 1, середина плеч = 0;
    U04 не зависит от нормировки; плеч нет во всей записи — нормировка Sohn."""
    x, asp, tok = _rec122(), 0.5625, ("u02s", "u02c", "u01a", "u04")
    y = sohn.preprocess_u(x, asp, tok)
    x2 = x * np.float32(1.3)
    x2[..., 0] += 0.05
    x2[..., 1] -= 0.04
    assert np.allclose(sohn.preprocess_u(x2, asp, tok), y, atol=1e-3)   # точность float32
    z = y[:, :244].reshape(-1, 122, 2)
    assert abs(np.median(np.linalg.norm(z[:, 118] - z[:, 119], axis=-1)) - 1) < 1e-5
    assert np.abs(np.median((z[:, 118] + z[:, 119]) / 2, 0)).max() < 0.02
    k, mean, std = sohn.center_scale_u(x, asp, ("u02s",))
    assert k[1] == np.float32(asp) and std[0] == std[1]                    # один масштаб на обе оси, в пикселях
    m0, s0 = sohn.center_scale(x[:, :118] * k)
    assert np.allclose(mean, m0, atol=1e-6)                              # только u02s: центр Sohn (точка 17) в координатах k
    xl = x.copy()
    xl[:, sohn.LOCAL[17]] = np.nan                                       # губы 17 нет — запасной центр Sohn 0,5 в долях кадра
    assert np.allclose(sohn.center_scale_u(xl, asp, ("u02s",))[1], [0.5, 0.5 * asp])
    k, mean, std = sohn.center_scale_u(x, asp, ("u02c",))                # только u02c (U02-2): чистый сдвиг опоры
    m1, s1 = sohn.center_scale(x[:, :118])
    assert (k == 1).all() and np.array_equal(std, s1) and not np.allclose(mean, m1)
    assert np.allclose(mean, np.median((x[:, 118] + x[:, 119]) / 2, 0), atol=1e-6)
    xn = x.copy()
    xn[:, 118:] = np.nan
    k, mean, std = sohn.center_scale_u(xn, asp, ("u02s", "u02c"))
    m1, s1 = sohn.center_scale(xn[:, :118])
    assert (k == 1).all() and np.array_equal(mean, m1) and np.array_equal(std, s1)
    assert np.isfinite(sohn.preprocess_u(xn, asp, tok)).all()
    for t in (("u02s",), ("u02c",), ("u02s", "u02c")):
        assert np.isfinite(sohn.preprocess_u(x, asp, t + ("u04",))).all()


def test_stage1_u04_hand_features():
    """210 расстояний / медиана ладони + 15 значений 1 + cos углов на кисть (к1 0123 пп. 15, 19; к3 0031): не меняются при
    повороте и масштабе кисти; угол <a,b,c> — в вершине b (README 2-го места GISLR; к3 0030 п. 5): прямой палец — 0, прямой
    угол в суставе — 1, острый 60° — 1,5, сложенный палец — 2 (не больше 2). Ладонь — медиана |9 − 0| по кадрам с точками 0 и 9:
    укороченная в одном кадре ладонь знаменатель не
    меняет; точка 0 закрыта в кадре — обнуляются только её пары; точки 9 нет ни в одном кадре — 210 расстояний 0, 1 + cos — по
    кадру; кисти нет — 0."""
    rng = np.random.default_rng(2)
    x = rng.uniform(0.3, 0.7, (4, 118, 2)).astype(np.float32)
    lh = sohn.LH_LOC
    for f in sohn.FINGERS:                                              # прямые пальцы левой кисти
        for j, p in enumerate(f[1:], 1):
            x[:, lh[p]] = x[:, lh[0]] + j * 0.02 * np.array([np.cos(f[1]), np.sin(f[1])], np.float32)
    h = sohn.hand_feats(x)
    assert h.shape == (4, 450) and np.allclose(h[:, 210:225], 0, atol=1e-5) and (h[:, 210:225] >= 0).all()
    xr = x.copy()                                                       # указательный: в суставе 6 — прямой угол (<5,6,7>)
    e = np.array([np.cos(5), np.sin(5)], np.float32)
    xr[:, lh[7]] = xr[:, lh[6]] + 0.02 * np.array([-e[1], e[0]], np.float32)
    assert np.allclose(sohn.hand_feats(xr)[:, 210 + 4], 1, atol=1e-5)  # 3 угла большого (0–2), затем <0,5,6> (3), <5,6,7> (4)
    perp = np.array([-e[1], e[0]], np.float32)                          # значения в (1; 2] (раунд 3 проверки р4: clip(0, 1) проходил)
    xa = x.copy()                                                       # острый угол 60° в суставе 6 (луч 6 → 5 — это −e): 1 + cos 60°
    xa[:, lh[7]] = xa[:, lh[6]] + 0.02 * (0.5 * -e + np.sqrt(3) / 2 * perp)
    xf = x.copy()                                                       # сложенный палец: 7 на луче 6 → 5, угол 0° — 2, не больше 2
    xf[:, lh[7]] = xf[:, lh[6]] - 0.001 * e                             # 0,001: сырое float32 в кадре 2 — 2 + 2,4·10⁻⁷ (при 0,01 — ровно 2,
    u_, v_ = xf[:, lh[5]] - xf[:, lh[6]], xf[:, lh[7]] - xf[:, lh[6]]   # и clip(0, None) проходил; раунд 4 проверки р4)
    assert (1 + (u_ * v_).sum(-1) / (np.linalg.norm(u_, axis=-1) * np.linalg.norm(v_, axis=-1)) > 2).any()   # вход проверяет обрезку
    ha, hf_ = sohn.hand_feats(xa)[:, 210 + 4], sohn.hand_feats(xf)[:, 210 + 4]
    assert np.allclose(ha, 1.5, atol=1e-5) and np.allclose(hf_, 2, atol=1e-5) and (hf_ <= 2).all()
    x9 = xr.copy()
    x9[:, lh[9]] = np.nan                                               # точки 9 нет ни в одном кадре: ладони нет
    h9 = sohn.hand_feats(x9)
    assert (h9[:, :210] == 0).all() and np.allclose(h9[:, 210 + 4], 1, atol=1e-5)
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, s], [-s, c]], np.float32)
    x2 = x.copy()
    x2[:, lh] = (x[:, lh] - x[:, lh[:1]]) @ R * 1.7 + 0.1
    assert np.allclose(sohn.hand_feats(x2)[:, :225], h[:, :225], atol=2e-3)
    i, j = 3, 17
    pair = [k for k, (a, b) in enumerate(sohn.PAIRS) if (a, b) == (i, j)][0]
    pal = np.median(np.linalg.norm(x[:, lh[9]] - x[:, lh[0]], axis=-1))
    assert np.allclose(h[:, pair], np.linalg.norm(x[:, lh[i]] - x[:, lh[j]], axis=-1) / pal, atol=1e-4)
    xs = x.copy()                                                       # кадр 0: ладонь укорочена втрое (поворот вне плоскости)
    xs[0, lh[9]] = xs[0, lh[0]] + (xs[0, lh[9]] - xs[0, lh[0]]) / 3
    hs = sohn.hand_feats(xs)
    assert np.array_equal(hs[1:], h[1:]) and np.isclose(hs[0, pair], h[0, pair])   # покадровое деление раздуло бы кадр 0 втрое
    x0 = x.copy()
    x0[0, lh[0]] = np.nan                                               # точка 0 закрыта в кадре 0 (маска): прочие пары — те же
    h0 = sohn.hand_feats(x0)
    w0 = [k for k, (a, b) in enumerate(sohn.PAIRS) if a == 0]
    assert (h0[0, w0] == 0).all() and np.allclose(np.delete(h0[0, :210], w0), np.delete(h[0, :210], w0), atol=1e-6)
    # медиана (не max / p75 / среднее), кадры «есть 0 и 9» (не «вся кисть») и окно 384 кадра: при ладони, равной во всех
    # кадрах, проверки выше эти мутации пропускали (проверка р4, раунд 1)
    u9 = (x[0, lh[9]] - x[0, lh[0]]) / np.linalg.norm(x[0, lh[9]] - x[0, lh[0]])
    d317 = np.linalg.norm(x[:, lh[3]] - x[:, lh[17]], axis=-1)
    xv = x.copy()
    xv[:, lh[9]] = xv[:, lh[0]] + np.array([0.01, 0.02, 0.03, 0.10], np.float32)[:, None] * u9   # медиана 0,025; max 0,1; ср. 0,04
    assert np.allclose(sohn.hand_feats(xv)[:, pair], d317 / 0.025, atol=1e-4)
    xw = xv.copy()
    xw[3, lh[1:9]] = np.nan                                             # кадр 3: точки 1–8 закрыты, 0 и 9 видны — кадр годен
    p1217 = [k for k, (a, b) in enumerate(sohn.PAIRS) if (a, b) == (12, 17)][0]
    assert np.allclose(sohn.hand_feats(xw)[:, p1217], np.linalg.norm(x[:, lh[12]] - x[:, lh[17]], axis=-1) / 0.025, atol=1e-4)
    xm = xv.copy()
    xm[3, lh[9]] = np.nan                                               # кадр 3 без точки 9 — не годен: медиана 0,01 / 0,02 / 0,03
    assert np.allclose(sohn.hand_feats(xm)[:3, pair], d317[:3] / 0.02, atol=1e-4)
    xl = np.repeat(x[:1], 400, 0)                                       # T = 400: ладонь 0,02 в кадрах 0–199, 0,04 дальше
    xl[:, lh[9]] = xl[:, lh[0]] + np.where(np.arange(400) < 200, 0.02, 0.04).astype(np.float32)[:, None] * u9
    fl = sohn.preprocess_u(np.concatenate([xl, np.full((400, 4, 2), 0.5, np.float32)], 1), 1.0, ("u04",))
    assert len(fl) == sohn.MAX_LEN == 384                               # медиана первых 384 — 0,02; всех 400 была бы 0,03
    assert np.allclose(fl[:, 6 * sohn.NUM_NODES + pair], d317[0] / 0.02, atol=1e-4)
    xn = x.copy()
    xn[:, sohn.RH_LOC] = np.nan
    assert np.isfinite(sohn.hand_feats(xn)).all() and (sohn.hand_feats(xn)[:, 225:] == 0).all()


def test_stage1_model_and_augment():
    x = _rec122(T=40)
    tok = ("u02s", "u02c", "u01a", "u04")
    a = sohn.augment(x, np.zeros((40, 4), bool), np.random.default_rng(4))
    f = sohn.preprocess_u(a, 0.56, tok)
    assert f.shape[1] == sohn.input_channels(tok) and np.isfinite(f).all()
    torch.manual_seed(0)
    m = sohn.SohnNet(250, channels=sohn.input_channels(tok)).eval()
    with torch.no_grad():
        y = m(*sohn.collate([f]))
    assert y.shape == (1, 250) and torch.isfinite(y).all()
    assert sohn.keras_param_count(m)["total"] == 1_836_569 + (sohn.input_channels(tok) - 708) * 192


def test_stage1_each_token_changes_only_its_path():
    """u04 — только +450 столбцов в конце; u01a — только столбцы позы (118 точек = Sohn); аугментация 122 точек не меняет 118 точек
    (тот же расход случайных чисел и те же преобразования); с u01a + u04 первые 732 = только u01a."""
    x, asp = _rec122(T=37), 0.5625
    b = sohn.preprocess(x[:, :118])
    u4 = sohn.preprocess_u(x, asp, ("u04",))
    assert np.array_equal(u4[:, :708], b) and np.array_equal(u4[:, 708:], sohn.hand_feats(x[:, :118] * np.array([1, asp], np.float32)))
    a = sohn.preprocess_u(x, asp, ("u01a",))
    assert np.array_equal(sohn.preprocess_u(x, asp, ("u01a", "u04"))[:, :732], a)
    for t in (("u02s",), ("u02c",), ("u02s", "u02c")):                   # u04 не зависит от нормировки, U02 — только координаты
        f = sohn.preprocess_u(x, asp, t + ("u04",))
        assert np.array_equal(f[:, 708:], u4[:, 708:]) and not np.allclose(f[:, :708], b)
    for s in range(12):
        ab = np.zeros((len(x), 4), bool)
        a122 = sohn.augment(x, ab, np.random.default_rng(s))
        a118 = sohn.augment(x[:, :118].copy(), ab, np.random.default_rng(s))
        assert a122.shape[1] == 122 and np.array_equal(a122[:, :118], a118, equal_nan=True)


def test_stage1_gradient_reaches_new_columns():
    """Новые столбцы входа (поза U01a, признаки U04) обучаемы: градиент доходит до их весов stem."""
    tok = ("u02s", "u02c", "u01a", "u04")
    f = [sohn.preprocess_u(_rec122(T=T, seed=T), 0.56, tok) for T in (21, 33)]
    torch.manual_seed(0)
    m = sohn.SohnNet(7, channels=sohn.input_channels(tok)).train()
    m(*sohn.collate(f)).sum().backward()
    g = m.stem.weight.grad.abs().sum(0)
    pose = [k * 244 + c for k in range(3) for c in range(236, 244)]
    assert (g[pose] > 0).all() and (g[732:] > 0).sum() > 100


def test_stage1_gates_rules():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import uzsohn_gates
    uzsohn_gates.selftest()


def test_stage1_recs_filter_by_118_and_concat():
    """filter_nans (Recs) — по 118 точкам: кадр без 118 точек, но с позой, выбрасывается; concat сохраняет позу и H/W."""
    import sys
    from pathlib import Path as P_
    sys.path.insert(0, str(P_(__file__).resolve().parents[1] / "scripts"))
    import m13_train as T_
    xy = np.random.default_rng(0).uniform(0, 1, (6, 118, 2)).astype(np.float32)
    xy[2] = np.nan
    pose = np.ones((6, 4, 2), np.float32)
    r = T_.Recs(xy, np.zeros((6, 4), bool), np.array([0, 4, 6]), pose, np.array([0.5, 1.0], np.float32))
    assert len(r[0][0]) == 3 and r[0][0].shape[1] == 122 and len(r[1][0]) == 2
    c = T_.Recs.concat([r, r])
    assert len(c) == 4 and c[3][0].shape == (2, 122, 2) and list(c.aspect) == [0.5, 1.0, 0.5, 1.0]


def _m13():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import m13_train
    return m13_train


def test_stage1_u02_anchor_after_masks():
    """U02, вариант (в) (к1 0124 п. 3, к3 0032 п. 3): опора — по входу после temporal/spatial_mask, как у Sohn; после масок нет
    кадра с обоими плечами — ветка Sohn без копии до масок: вход u02s, u02c и {u02s, u02c} = вход Sohn бит в бит (ровно один
    рычаг). AugSet считает такие примеры (счётчик u02 → metrics.json, u02_sohn_branch)."""
    T_ = _m13()
    x, asp, tok = _rec122(T=60), 0.5625, ("u02s", "u02c")
    ab = np.zeros((60, 4), bool)
    r = T_.Recs(x[:, :118].copy(), ab, np.array([0, 60]), x[:, 118:].copy(), np.array([asp], np.float32))
    r.tokens = tok
    ds = T_.AugSet(r, np.array([0]), 7, True)
    lost = 0
    for pos in range(300):
        a = sohn.augment(x, ab, np.random.default_rng([7, pos]))
        assert np.array_equal(ds[(0, pos)][0], sohn.preprocess_u(a, asp, tok))
        if T_.shoulders_seen(a):
            k, mean, std = sohn.center_scale_u(a, asp, ("u02s",))
            assert k[1] == np.float32(asp) and std[0] == std[1]                # опора — плечи
            continue
        lost += 1
        b = sohn.preprocess(a[:, :118]).view(np.uint32)
        for t in (("u02s",), ("u02c",), tok):
            u = sohn.preprocess_u(a, asp, t)
            assert u.shape == b.shape and np.array_equal(u.view(np.uint32), b)
    assert lost > 0 and list(ds.u02) == [300, lost]                           # маска действительно закрывала плечи


def test_stage1_isotropy_circle_16x9():
    """к1 0121 разд. 4: окружность в пикселях на кадре 16:9 (W = 16, H = 9; aspect = H/W) после перевода в изотропные
    координаты остаётся окружностью — на H/W умножается ось y (x, y · H/W). U02: отношение осей входа = 1 ± 1e-6; U04: от
    запястья в центре до 20 точек кисти на окружности все d / ладонь = 1. При ошибке оси (x · H/W) — эллипс (W/H)²."""
    W, H, asp = 16.0, 9.0, 9.0 / 16.0
    phi = np.linspace(0, 2 * np.pi, 21)[:20]
    circ = np.stack([8 + 3 * np.cos(phi), 4.5 + 3 * np.sin(phi)], -1) / [W, H]       # пиксели → доли кадра
    x = _rec122(T=4)
    x[:, sohn.LH_LOC[0]] = np.array([8 / W, 4.5 / H], np.float32)                     # запястье — центр окружности
    x[:, sohn.LH_LOC[1:]] = circ.astype(np.float32)
    z = sohn.preprocess_u(x, asp, ("u02s", "u02c"))[:, :236].reshape(4, 118, 2)[:, sohn.LH_LOC[1:]].astype(np.float64)
    q = z[0] - z[0].mean(0)
    ev = np.linalg.eigvalsh(q.T @ q)
    assert abs(np.sqrt(ev[1] / ev[0]) - 1) < 1e-6
    d = sohn.hand_feats(x[:, :118] * np.array([1.0, asp], np.float32))
    pairs0 = [k for k, (a, b) in enumerate(sohn.PAIRS) if a == 0]                     # (0, j), j = 1…20
    assert np.allclose(d[:, pairs0], 1.0, atol=1e-5)
    bad = sohn.hand_feats(x[:, :118] * np.array([asp, 1.0], np.float32))               # не та ось — не окружность
    assert np.ptp(bad[0, pairs0]) > 0.5


def test_stage1_inner_val_plan_and_lock(tmp_path):
    """m13_train --inner-val (отбор): n и шаги по 10 фолдам = таблица разд. 2 предрегистрации (всего 37 200), одинаковы для
    Sohn и для u02s,u02c,u01a,u04 (равный бюджет). Ловит срез train[:limit_train] при --limit-train 0 (9c4abfe). Замок с PID
    чужой загрузки — устаревший; новый замок — «PID boot_id»."""
    import os
    import pytest
    T_ = _m13()
    if not T_.SPLIT["alluz"].is_file():
        pytest.skip("нет данных ALL-UZ (только ПК автора)")
    want = {"S11": (7496, 4200, 168), "S12": (6815, 3900, 479), "S01": (5160, 3000, 1158), "S02": (4979, 2700, 621),
            "S03": (6611, 3600, 135), "S04": (7254, 4200, 265), "S05": (6307, 3600, 812), "S07": (6496, 3600, 76),
            "S08": (7529, 4200, 77), "S09": (7559, 4200, 143)}
    code = json.loads(T_.CODES.read_text())["signers"]
    folds = sorted(json.loads(T_.SPLIT["alluz"].read_text())["folds"])
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    lock = tmp_path / "v0" / folds[0] / "seed42.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("1 00000000-0000-0000-0000-000000000000")               # PID 1 прошлой загрузки — не m13_train
    total = 0
    for f in folds:
        for inp, sub in (("", "v0"), ("u02s,u02c,u01a,u04", "v4")):
            p = T_.main(["--set", "alluz", "--fold", f, "--seed", "42", "--tag", "uzsohn_plan_test", "--input", inp,
                         "--inner-val", "--plan-only", "--out", str(tmp_path / sub / f / "seed42")])
            assert (p["n_train"], p["steps"], len(p["test_ids"])) == want[code[f]], (code[f], inp)
        total += p["steps"]
    assert total == 37_200
    assert lock.read_text() == f"{os.getpid()} {boot}" and list(lock.parent.glob("seed42.lock.stale_*"))


def test_stage1_init_must_match_input(tmp_path):
    """--init: вход весов предобучения (metrics.json рядом) = --input прогона (к1 0120 п. 6); у плеча без
    metrics.json (предобучение не завершено) — стоп; урезанное предобучение (--max-steps, --stop-epoch, --limit-train, --epochs)
    у плеча и у контроля отбора — стоп (раунд 4 проверки р4). Проверка — до замка и данных; полный бюджет проходит; условия — те же,
    что uzsohn_sel.full_budget (раунд 5: без положительного случая слишком строгая проверка остановила бы все прогоны отбора уже
    после фазы 0; --max-steps — как пишет m13_train, без ключа max_steps: его пишут только U33)."""
    import pytest
    T_ = _m13()
    import uzsohn_sel
    w = tmp_path / "sb" / "best.pt"
    w.parent.mkdir()
    w.write_bytes(b"")
    base = ["--set", "alluz", "--fold", "x", "--seed", "42", "--init", str(w), "--plan-only", "--out", str(tmp_path / "o")]
    with pytest.raises(AssertionError, match="нет metrics.json"):
        T_.main(base + ["--input", "u02s,u02c"])
    with pytest.raises(AssertionError, match="нет metrics.json"):           # контроль отбора (вход Sohn, sb/all/seed48) — тоже
        T_.main(base + ["--input", "", "--inner-val"])
    (w.parent / "metrics.json").write_text(json.dumps({"input": None}))      # предобучение базы (старый формат)
    with pytest.raises(AssertionError, match="вход весов"):
        T_.main(base + ["--input", "u02s,u02c"])
    full = {"steps_run": 13800, "steps": 13800, "limit_train": 0, "epochs": 300, "stop_epoch": None}   # как runs/UzSohn/sb/all/seed42
    done = tmp_path / "done"                                                 # готовый прогон: main выходит после проверки («есть»)
    done.mkdir()
    (done / "metrics.json").write_text("{}")
    for inp, extra in ((["u02s", "u02c"], []), ([], ["--inner-val"])):     # урезанное предобучение — стоп до дообучения (раунд 4)
        (w.parent / "metrics.json").write_text(json.dumps({"input": inp or None, **full}))
        assert uzsohn_sel.full_budget(full) and T_.main(base[:-1] + [str(done), "--input", ",".join(inp)] + extra) is None
        for cut in ({"steps_run": 100}, {"steps_run": 46, "stop_epoch": 1}, {"limit_train": 512},
                    {"steps": 46, "steps_run": 46, "epochs": 1}):            # --max-steps, --stop-epoch, --limit-train, --epochs
            m = {"input": inp or None, **full, **cut}
            assert not uzsohn_sel.full_budget(m)
            (w.parent / "metrics.json").write_text(json.dumps(m))
            with pytest.raises(AssertionError, match="урезанное предобучение.*в копию"):
                T_.main(base + ["--input", ",".join(inp)] + extra)
            assert not (tmp_path / "o").exists() and not list(tmp_path.glob("*.lock*"))   # до замка и каталога прогона


BASE_COMMIT = "eddcca0993e7871e77ca0445ad4b8a7be6d91ec7"   # код базы alluz_pre (sohn.py тот же, что a516167 — предобучение sb/all)


def _sohn_at(commit: str, path: str = "src/mpk/sohn.py"):
    """Файл коммита (sohn.py, m13_train.py) — отдельным модулем (как uzsign_ai_v2/scripts/u33.py, _ref_sohn); __file__ — рабочего
    дерева (m13_train: ROOT, weekend_gate.sh)."""
    import subprocess
    import types
    root = Path(__file__).resolve().parents[1]
    src = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{path}"], capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("sohn_base")
    mod.__file__ = str(root / path)
    exec(compile(src, "sohn_base.py", "exec"), mod.__dict__)
    return mod


def test_stage1_default_path_bit_exact_vs_base():
    """Ревизия р3: путь по умолчанию (без токенов) = код базы ALL-UZ (BASE_COMMIT) бит в бит, без допусков: CFG и расписание;
    augment — 40 записей разной длины с NaN и absent (ветки ресэмплинга, масок, отражения), preprocess, AugSet m13_train;
    SohnNet (как в m13_train: channels = 708, флаги идей выключены) — state_dict и расход ГСЧ; train_step с AWP и late dropout
    (аргументы — как в m13_train). Допуск 1e-5 эталона выхода (test_uzsohn_default_is_sohn_bit_for_bit) таких правок не ловит."""
    old, T_ = _sohn_at(BASE_COMMIT), _m13()
    assert sohn.CFG == old.CFG and all(sohn.schedules(t, 13_800) == old.schedules(t, 13_800) for t in (0, 1, 999, 6_900, 13_799))
    rng0 = np.random.default_rng(0)
    for k in range(40):
        T = int(rng0.integers(5, 500))
        x = rng0.random((T, sohn.NUM_NODES, 2), dtype=np.float32)
        ab = rng0.random((T, 4)) < 0.2
        for p, s in enumerate(sohn.POINT_LANDMARKS):
            x[ab[:, sohn.part_of(s)], p] = np.nan
        a, b = sohn.augment(x, ab, np.random.default_rng([k, 1])), old.augment(x, ab, np.random.default_rng([k, 1]))
        assert a.shape == b.shape and np.array_equal(a, b, equal_nan=True), f"augment ≠ базе (случай {k})"
        assert np.array_equal(sohn.preprocess(a), old.preprocess(b)), f"preprocess ≠ базе (случай {k})"
        xf, af = old.filter_nans(x, ab)                                    # прежний AugSet: preprocess(augment(recs[i]))
        got = T_.AugSet(T_.Recs(x, ab, np.array([0, T])), np.array([0]), 7, True)[(0, k)][0]
        assert np.array_equal(got, old.preprocess(old.augment(xf, af, np.random.default_rng([7, k])))), f"AugSet ≠ базе ({k})"
    flags = {f: False for f in T_.IDEA.values()}
    torch.manual_seed(0)
    mn = sohn.SohnNet(250, sohn.CFG["dim"], channels=sohn.input_channels(()), **flags)
    rn = torch.get_rng_state()
    torch.manual_seed(0)
    mo = old.SohnNet(250, old.CFG["dim"])
    assert torch.equal(rn, torch.get_rng_state())
    sn, so = mn.state_dict(), mo.state_dict()
    assert list(sn) == list(so) and all(torch.equal(sn[k], so[k]) for k in sn)
    cfg = sohn.CFG
    parts = [(torch.randn(3, 40, sohn.CHANNELS), torch.rand(3, 40) > 0.1, torch.randint(0, 250, (3,))) for _ in range(2)]
    for mm, mod in ((mn, sohn), (mo, old)):
        opt = mod.RAdamLookahead(mm.parameters())
        mm.train()
        for step in range(6):
            mm.late_dropout_on = step >= 3
            torch.manual_seed(100 + step)
            mod.train_step(mm, opt, parts, 1e-3, 1e-4, awp_on=step >= 2, awp_lambda=cfg["awp_lambda"], ls=cfg["label_smoothing"],
                           amp=False)
    sn, so = mn.state_dict(), mo.state_dict()
    assert all(torch.equal(sn[k], so[k]) for k in sn), "train_step ≠ базе"


def test_stage1_seeds(tmp_path, monkeypatch):
    """п. 20 (к1 0123, к3 0031): весь отбор этапа 1 — затравка 48 (контроль sb/all/seed48, предобучения плеч, дообучение; её же
    читают uzsohn_sel и ворота), вне затравок подтверждения (предобучения 45–47 → дообучение 42–44); пара «дообучение k ←
    предобучение k» — одна переменная SEED цепочки, и её сверяет uzsohn_sel.scores() по metrics.json (seed, init_from своего
    входа); порог ворот U04 = порог отбора."""
    import sys
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import uzsohn_gates
    import uzsohn_sel
    ch = (Path(__file__).resolve().parents[1] / "scripts/uzsohn_chain.sh").read_text()
    assert uzsohn_sel.SEED == uzsohn_gates.SEED == _m13().UZSOHN_SEL_SEED == 48 and "\nSEED=48 " in ch
    assert ch.count("--seed $SEED") == 2 and "INIT0=runs/UzSohn/sb/all/seed$SEED/best.pt" in ch and 'pretrain ""' in ch
    assert 'U02) try U02-1 u02s; try U02-2 "${CUR:+$CUR,}u02c"' in ch      # U02 — два плеча всегда, без ворот (к1 0124 п. 2, к3 0032 п. 2)
    assert 'U01a) gate u01a $CURTAG || :' in ch and 'try U01a "${CUR:+$CUR,}u01a" ;;' in ch and 'U01a: ворота закрыты' not in ch   # U01a — плечо всегда, ворота — только печать (вариант (в), 12 п. 5)
    assert uzsohn_gates.THR == uzsohn_sel.THR == max(1.0, uzsohn_sel.DELTA)
    monkeypatch.setattr(uzsohn_sel, "RUNS", tmp_path)
    monkeypatch.setattr(uzsohn_sel, "FOLDS", [f"f{k}" for k in range(10)])

    def put(tag, init_from, seed=48, inp=(), **budget):
        full = {"steps": 4200, "steps_run": 4200, "limit_train": 0, "epochs": 300, "stop_epoch": None}   # как пишет m13_train
        for k in range(10):
            p = tmp_path / tag / f"f{k}" / "seed48"
            p.mkdir(parents=True)
            p.joinpath("metrics.json").write_text(json.dumps({"inner_val": f"f{(k + 1) % 10}", "mode": "all", "seed": seed, "top1": 0.3,
                                                              "input": list(inp), "init": {"init_from": init_from, "loaded": 1},
                                                              **full, **budget}))
    put("ok_ctrl", "runs/UzSohn/sb/all/seed48/best.pt")
    put("ok_arm", "runs/UzSohn/sb_in_u02s-u02c/all/seed48/best.pt", inp=("u02s", "u02c"))
    assert len(uzsohn_sel.scores("ok_ctrl")) == len(uzsohn_sel.scores("ok_arm")) == 10
    put("pre42", "runs/UzSohn/sb/all/seed42/best.pt")                       # готовое предобучение базы — запрещено п. 20
    put("seed42", "runs/UzSohn/sb/all/seed48/best.pt", seed=42)
    put("wrong_in", "runs/UzSohn/sb/all/seed48/best.pt", inp=("u02s",))      # веса контроля у плеча
    # урезанный бюджет (раунд 3 проверки р4): цепочка пропускает прогон с metrics.json — проба в путь этапа прошла бы молча
    ctl = "runs/UzSohn/sb/all/seed48/best.pt"
    put("max_steps", ctl, steps_run=50)                                      # --max-steps / --stop-epoch: steps_run < steps
    put("stop_epoch", ctl, steps_run=14, stop_epoch=1)
    put("limit", ctl, limit_train=512)
    put("epochs1", ctl, steps=14, steps_run=14, epochs=1)
    for tag in ("pre42", "seed42", "wrong_in", "max_steps", "stop_epoch", "limit", "epochs1"):
        with pytest.raises(AssertionError):
            uzsohn_sel.scores(tag)
    assert uzsohn_sel.EPOCHS == sohn.CFG["epoch"] and uzsohn_sel.full_budget({"steps": 13_800, "steps_run": 13_800, "limit_train": 0,
                                                                              "epochs": 300, "stop_epoch": None})


def test_stage1_chain_guards():
    """Цепочка (раунд 2 проверки р4): тело — функция main, вызов и exit — последней строкой (bash разбирает файл целиком, правка
    во время ожидания не подменит логику); после ожидания — сверка разобранного текста (H0) с HEAD; runs/UZSOHN_stage1.done —
    выход и до ожидания (раунд 3: иначе юнит висел бы, пока ГП занята), и после него; при стопе контроля — wait
    (фоновое предобучение u02s не гасится вместе с cgroup юнита). Поведение — песочница revision_r4/fix_r2/evidence/chain_race."""
    ch = (Path(__file__).resolve().parents[1] / "scripts/uzsohn_chain.sh").read_text()
    L = ch.rstrip("\n").split("\n")
    assert L[-1] == 'main "$@"; exit' and L[-2] == "}" and sum(s.startswith("main() {") for s in L) == 1
    assert ch.index("H0=$(git hash-object scripts/uzsohn_chain.sh)") < ch.index("until ") < ch.index('[ "$H0" = "$(git rev-parse HEAD:scripts/uzsohn_chain.sh')
    done = "[ -f runs/UZSOHN_stage1.done ] && {"                          # завершённый этап — выход до ожидания (4.4) и после него
    assert ch.index(done) < ch.index("until ") < ch.rindex(done) < ch.index("git status --porcelain")
    stop = next(s for s in L if "нет предобучения контроля" in s)
    assert "wait; exit 1" in stop and ch.index("pretrain $FIRST &") < ch.index(stop)


def test_stage1_code_list():
    """scripts/uzsohn_code.txt (один список кода этапа для цепочки, m13_train.git и uzsohn_sel.code_note): все пути есть."""
    om, v2 = _m13().uzsohn_code()
    root = Path(__file__).resolve().parents[1]
    assert {"src/mpk/sohn.py", "scripts/m13_train.py", "scripts/uzsohn_code.txt", "tests/test_sohn.py"} <= set(om)
    assert all((root / p).is_file() for p in om) and v2 and all((root.parent / "uzsign_ai_v2" / p).is_file() for p in v2)


# ---------------------------------------------------------------- UzSohn этап 2: U01b (UZSOHN_prereg_popravka2.md; 0153, к1 0136 п. 5, к3 0039 разд. 5)
def test_stage2_u01b_width_and_sohn_path():
    """u01b — только +84 столбца в конце (после u04); первые 708 = Sohn бит в бит; сеть — +84 × 192 параметров stem."""
    x, asp = _rec122(T=37), 0.5625
    u = sohn.preprocess_u(x, asp, ("u01b",))
    assert sohn.HAND_LOCAL == 84 and sohn.input_channels(("u01b",)) == 708 + 84 == u.shape[1]
    assert np.array_equal(u[:, :708], sohn.preprocess(x[:, :118]))
    assert np.array_equal(u[:, 708:], sohn.hand_local(x[:, :118] * np.array([1, asp], np.float32)))
    assert sohn.input_channels(("u01a", "u01b")) == 732 + 84 and sohn.input_channels(sohn.INPUT_TOKENS) == 732 + 450 + 84
    w = sohn.preprocess_u(x, asp, ("u04", "u01b"))
    assert np.array_equal(w[:, :1158], sohn.preprocess_u(x, asp, ("u04",))) and np.array_equal(w[:, 1158:], u[:, 708:])
    torch.manual_seed(0)
    m = sohn.SohnNet(250, channels=sohn.input_channels(("u01b",))).eval()
    assert sohn.keras_param_count(m)["total"] == 1_836_569 + 84 * 192
    with torch.no_grad():
        assert torch.isfinite(m(*sohn.collate([u]))).all()


def test_stage2_u01b_hand_local():
    """(точка − запястье) / ладонь; ладонь — медиана |9 − 0| только по кадрам с точками 0 и 9 (не среднее, не max, не покадрово),
    окно — первые 384 кадра; кисть без таких кадров — её 42 столбца 0; «запястье − запястье» (4 столбца) ≡ 0; NaN → 0;
    обрезка [−10; 10]; y · H/W (окружность в пикселях → все |точка − запястье| / ладонь = 1)."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0.3, 0.7, (4, 118, 2)).astype(np.float32)
    lh, rh = sohn.LH_LOC, sohn.RH_LOC
    x[:, lh[1:]] = x[:, lh[:1]] + rng.uniform(-0.04, 0.04, (4, 20, 2)).astype(np.float32)   # |точка − запястье| / ладонь ≤ 2,3
    u9 = np.array([0.6, 0.8], np.float32)
    x[:, lh[9]] = x[:, lh[0]] + np.array([0.01, 0.02, 0.03, 0.10], np.float32)[:, None] * u9   # медиана 0,025; ср. 0,04; max 0,1
    loc = lambda z, pal: ((z[:, lh] - z[:, lh[:1]]) / pal).reshape(len(z), -1)
    h = sohn.hand_local(x)
    assert h.shape == (4, 84) and np.abs(h).max() < 10 and np.allclose(h[:, :42], loc(x, 0.025), atol=1e-5)
    assert (h[:, [0, 1, 42, 43]] == 0).all()
    xw = x.copy()
    xw[3, lh[1:9]] = np.nan                                             # кадр 3: точки 1–8 закрыты, 0 и 9 видны — кадр годен
    hw = sohn.hand_local(xw)
    assert np.allclose(hw[:3, :42], h[:3, :42], atol=1e-6) and (hw[3, 2:18] == 0).all() and np.isfinite(hw).all()
    xm = x.copy()
    xm[3, lh[9]] = np.nan                                               # кадр 3 без точки 9 — не годен: медиана 0,01 / 0,02 / 0,03
    assert np.allclose(sohn.hand_local(xm)[:3, :42], loc(x, 0.02)[:3], atol=1e-5)
    xn = x.copy()
    xn[:, lh[9]] = np.nan                                               # точки 9 нет ни в одном кадре — 42 столбца кисти 0
    hn = sohn.hand_local(xn)
    assert (hn[:, :42] == 0).all() and np.array_equal(hn[:, 42:], h[:, 42:])
    xa = x.copy()
    xa[:, rh] = np.nan                                                  # кисти нет — 0
    assert (sohn.hand_local(xa)[:, 42:] == 0).all() and np.array_equal(sohn.hand_local(xa)[:, :42], h[:, :42])
    xc = x.copy()
    xc[:, lh[4]] = xc[:, lh[0]] + np.array([1.0, -1.0], np.float32)    # 40 ладоней: обрезка ±10
    assert (sohn.hand_local(xc)[:, 8:10] == [10, -10]).all()
    xl = np.repeat(x[:1], 400, 0)                                       # T = 400: ладонь 0,02 в кадрах 0–199, 0,04 дальше
    xl[:, lh[9]] = xl[:, lh[0]] + np.where(np.arange(400) < 200, 0.02, 0.04).astype(np.float32)[:, None] * u9
    fl = sohn.preprocess_u(np.concatenate([xl, np.full((400, 4, 2), 0.5, np.float32)], 1), 1.0, ("u01b",))
    assert len(fl) == 384 and np.allclose(fl[:, 708:750], loc(xl[:384], 0.02), atol=1e-4)   # всех 400 — 0,03
    W, H, asp = 16.0, 9.0, 9.0 / 16.0                                   # к1 0121 разд. 4: окружность 16:9
    phi = np.linspace(0, 2 * np.pi, 21)[:20]
    xi = x.copy()
    xi[:, lh[0]] = np.array([8 / W, 4.5 / H], np.float32)
    xi[:, lh[1:]] = (np.stack([8 + 3 * np.cos(phi), 4.5 + 3 * np.sin(phi)], -1) / [W, H]).astype(np.float32)
    r = np.linalg.norm(sohn.hand_local(xi * np.array([1.0, asp], np.float32))[:, 2:42].reshape(4, 20, 2), axis=-1)
    bad = np.linalg.norm(sohn.hand_local(xi * np.array([asp, 1.0], np.float32))[:, 2:42].reshape(4, 20, 2), axis=-1)
    assert np.allclose(r, 1, atol=1e-5) and np.ptp(bad) > 0.5


def test_stage2_u01b_after_augment_and_flip():
    """Считается по входу после аугментации (AugSet m13_train = preprocess_u(augment(x))): отражение меняет кисти местами —
    признаки левой кисти отражённого входа = признаки правой исходного с x → −x; кисть, бывшая только левой, после отражения
    оказывается в столбцах правой."""
    x, asp = _rec122(T=40, seed=8), 0.5625
    xf = x.copy()
    xf[..., 0] = 1 - xf[..., 0]
    xf = xf[:, sohn.FLIP_POSE]                                          # отражение augment (flip_lr)
    k = np.array([1.0, asp], np.float32)
    a, b = sohn.hand_local(x[:, :118] * k).reshape(40, 2, 21, 2), sohn.hand_local(xf[:, :118] * k).reshape(40, 2, 21, 2)
    assert np.allclose(b[:, 0], a[:, 1] * [-1, 1], atol=1e-5) and np.allclose(b[:, 1], a[:, 0] * [-1, 1], atol=1e-5)
    T_ = _m13()
    xl = x.copy()
    xl[:, sohn.RH_LOC] = np.nan                                         # только левая кисть
    ab = np.zeros((40, 4), bool)
    ab[:, 2] = True
    r = T_.Recs(xl[:, :118].copy(), ab, np.array([0, 40]), xl[:, 118:].copy(), np.array([asp], np.float32))
    r.tokens = ("u01b",)
    ds = T_.AugSet(r, np.array([0]), 7, True)
    left = right = 0
    for pos in range(40):
        g = sohn.augment(xl, ab, np.random.default_rng([7, pos]))
        f = ds[(0, pos)][0]
        assert np.array_equal(f, sohn.preprocess_u(g, asp, ("u01b",))) and np.array_equal(f[:, 708:], sohn.hand_local(g[:384, :118] * k))
        left += bool(np.abs(f[:, 708:750]).sum() > 0)
        right += bool(np.abs(f[:, 750:]).sum() > 0)
    assert left > 0 and right > 0                                       # с отражением и без


def test_stage2_u01b_gradient_and_palm_as_u04():
    """Градиент доходит до весов stem всех 80 нетождественных столбцов U01b (4 «запястье − запястье» ≡ 0 — градиент 0); ладонь
    U01b — та же, что у U04: ‖u(9)‖ = столбцу пары (0, 9) hand_feats у каждой кисти в каждом кадре; ладонь 0 (±∞) → 0."""
    tok = ("u01b",)
    f = [sohn.preprocess_u(_rec122(T=T, seed=T), 0.56, tok) for T in (21, 33)]
    torch.manual_seed(0)
    m = sohn.SohnNet(7, channels=sohn.input_channels(tok)).train()
    m(*sohn.collate(f)).sum().backward()
    g = m.stem.weight.grad.abs().sum(0)[708:].numpy()
    zero = [0, 1, 42, 43]
    assert len(g) == 84 and (g[zero] == 0).all() and (np.delete(g, zero) > 0).all()
    x, asp = _rec122(T=37, seed=11), 0.5625
    x[5, sohn.LH_LOC[9]] = np.nan                                       # кадр без точки 9: у обоих 0, ладонь — по остальным
    xp = x[:, :118] * np.array([1, asp], np.float32)
    h, u = sohn.hand_feats(xp), sohn.hand_local(xp).reshape(37, 2, 21, 2)
    k = int(np.flatnonzero((sohn.PAIRS == (0, 9)).all(1))[0])         # пара (0, 9): 210 расстояний + 15 углов на кисть
    assert np.allclose(np.linalg.norm(u[:, 0, 9], axis=-1), h[:, k], atol=1e-5)
    assert np.allclose(np.linalg.norm(u[:, 1, 9], axis=-1), h[:, 225 + k], atol=1e-5) and h[5, k] == 0
    xz = xp.copy()
    xz[:, sohn.LH_LOC[9]] = xz[:, sohn.LH_LOC[0]]                       # ладонь 0: (точка − запястье) / 0 = ±∞ или NaN → 0
    with np.errstate(all="raise"):
        hz = sohn.hand_local(xz)
    assert (hz[:, :42] == 0).all() and np.array_equal(hz[:, 42:], sohn.hand_local(xp)[:, 42:])


def test_stage2_u01b_plan_equal_budget(tmp_path):
    """m13_train --input u01b --inner-val: те же записи обучения, шаги и тест V_k, что у Sohn (равный бюджет)."""
    import pytest
    T_ = _m13()
    if not T_.SPLIT["alluz"].is_file():
        pytest.skip("нет данных ALL-UZ (только ПК автора)")
    f = sorted(json.loads(T_.SPLIT["alluz"].read_text())["folds"])[0]
    p = [T_.main(["--set", "alluz", "--fold", f, "--seed", "48", "--tag", "uzsohn_plan_test", "--input", inp, "--inner-val", "--plan-only",
                  "--out", str(tmp_path / (inp or "v0") / "seed48")]) for inp in ("", "u01b")]
    assert p[0] == p[1] and p[0]["n_train"] > 0


def test_stage2_report2(tmp_path, monkeypatch):
    """uzsohn_sel decide + report2 на синтетических metrics.json: правило этапа 1, итог — reports/UZSOHN_stage2.md, исполнители —
    только коды S.., прежний итог — в копию."""
    import sys
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import m13_build
    import uzsohn_sel as S
    folds = [f"fold_{k}" for k in range(10)]
    for k, v in (("RUNS", tmp_path / "runs"), ("OUT", tmp_path / "out"), ("ROOT", tmp_path), ("FOLDS", folds)):
        monkeypatch.setattr(S, k, v)
    (tmp_path / "codes.json").write_text(json.dumps({"signers": {f: f"S{k + 1:02d}" for k, f in enumerate(folds)}}))
    monkeypatch.setattr(S, "CODES", tmp_path / "codes.json")
    monkeypatch.setattr(m13_build, "load", lambda name: {"offsets": np.arange(0, 730, 73)})
    (tmp_path / "reports").mkdir()
    full = {"steps": 4200, "steps_run": 4200, "limit_train": 0, "epochs": 300, "stop_epoch": None, "train_sec": 3600.0, "n_classes": 50,
            "cfg": {"dim": 192}, "params_keras_count": {"total": 1}, "gpu_max_mem_gb": 3.0, "mode": "all", "seed": 48}

    def put(tag, pre, inp, top):
        p = tmp_path / "runs" / pre / "all/seed48"
        p.mkdir(parents=True)
        (p / "metrics.json").write_text(json.dumps({**full, "steps": 13_800, "steps_run": 13_800, "input": inp}))
        for k, f in enumerate(folds):
            q = tmp_path / "runs" / tag / f / "seed48"
            q.mkdir(parents=True)
            q.joinpath("metrics.json").write_text(json.dumps({**full, "inner_val": folds[(k + 1) % 10], "top1": top[k], "input": inp,
                                                              "channels": sohn.input_channels(inp),
                                                              "init": {"init_from": f"runs/UzSohn/{pre}/all/seed48/best.pt"}}))
    put("ctrl", "sb", [], [0.30] * 10)
    put("arm", "sb_in_u01b", ["u01b"], [0.33] * 6 + [0.29] * 4)          # +1,4 п. п., лучше у 6/10 — принята
    with pytest.raises(SystemExit) as e:
        S.decide("ctrl", "arm", "U01b")
    assert e.value.code == 0
    (tmp_path / "reports/UZSOHN_stage2.md").write_text("старый итог")
    S.report2("ctrl", "arm")
    t = (tmp_path / "reports/UZSOHN_stage2.md").read_text()
    assert "U01b ПРИНЯТА" in t and "| arm (u01b) | 31.4 | +1.400 | 6/10 | да |" in t and "S02 +3.00" in t and "S01 -1.00" in t
    assert not any(f in t for f in folds) and len(list((tmp_path / "reports").glob("UZSOHN_stage2_*.md"))) == 1
    assert S.RISK2 in t and "≈ 0,19–0,32" in t and "среднее по остальным 10 V_k +1.40" in t   # S11, S12 у синтетики нет
    assert "U01b (?) против контроля (?): РАЗЛИЧАЕТСЯ или неизвестен" in t
    js = (tmp_path / "out/stage2.json").read_text()
    assert not any(f in js for f in folds) and sorted(json.loads(js)["decision"]["per_vk"]) == [f"S{k:02d}" for k in range(1, 11)]


def test_stage2_chain_guards():
    """Цепочка этапа 2: тело — функция main (вызов и exit — последней строкой); trap EXIT (возврат ГП юниту M13) — до ожидания;
    ожидание — маркер группы 1 и 3 мин подряд без python на ГП (как m13_chain_v4.sh); окно (а) решается после ожидания (маркер
    сверки, M13 активна, M13 завершена), затем код = хешу маркера по предрег. и поправкам 1–2, текст = HEAD, селфтест, M13 активна —
    стоп перед ГП; U01b — затравка 48, своё предобучение, решение против контроля этапа 1."""
    ch = (Path(__file__).resolve().parents[1] / "scripts/uzsohn_stage2_chain.sh").read_text()
    L = ch.rstrip("\n").split("\n")
    assert L[-1] == 'main "$@"; exit' and L[-2] == "}" and sum(s.startswith("main() {") for s in L) == 1
    w = ch.index("while busy; do")
    assert ch.index("H0=$(git hash-object scripts/uzsohn_stage2_chain.sh)") < ch.index("trap m13_back EXIT") < w
    assert "busy() { [ -f runs/TURNIR_E1_g1.done ] || return 0; gpu_busy; }" in ch and "for i in 1 2 3; do sleep 60; busy" in ch
    ok = ch.index("[ -f runs/UZSOHN_STAGE2_OK ] ||")
    assert w < ok < ch.index("m13_on && {", ok) < ch.index("[ -f runs/UzSohn_M13.done ] &&", ok) < ch.index("git diff --quiet \"$OKH\"")
    assert ch.index("git diff --quiet \"$OKH\"") < ch.index('[ "$H0" = "$(git rev-parse HEAD:scripts/uzsohn_stage2_chain.sh') < ch.index("selftest_stage2.log")
    assert ch.rindex("m13_stop", 0, ch.index("pretrain()")) > ch.index("selftest_stage2.log")
    assert 'PREREG="reports/UZSOHN_prereg.md reports/UZSOHN_prereg_popravka1.md $P2"' in ch
    assert "SEED=48 " in ch and "--set sb --seed $SEED --tag $PRE --input $TOK" in ch and "decide $CTRL $TAG U01b" in ch
    assert "CTRL=uzsohn_sel_alluz_v0; PRE=sb_in_u01b; TAG=uzsohn_sel_alluz_in_u01b" in ch and "report2 $CTRL $TAG" in ch
    assert "--unit=m13-sohn-2" in ch and 'bash -c "bash scripts/m13_chain_v4.sh >> runs/m13_chain.log 2>&1"' in ch
    assert "--unit=uzsohn-stage2" in ch and "pgrep -f 'scripts/[m]13_train.py'" in ch


def test_stage2_chain_runs(tmp_path):
    """Цепочка этапа 2 исполняется в tmp с заглушками PATH (systemctl, systemd-run, pgrep, nvidia-smi, sleep) и UZSOHN_PY: ждёт
    маркер группы 1 (печать «жду» с M13 и маркером сверки), затем окно (а): нет маркера сверки → выход 0 и M13 сразу (trap); M13
    активна → выход 0 без U01b и без нового юнита; M13 завершена → выход 0, юнит не запускается; ошибка после маркера («!!!») →
    выход 1 и M13 (trap). Обучение не запускается ни в одной ветке; настоящие юниты и ГП не трогаются."""
    import shutil
    import subprocess
    src = Path(__file__).resolve().parents[1] / "scripts/uzsohn_stage2_chain.sh"
    stub, calls, act = tmp_path / "stub", tmp_path / "calls.log", tmp_path / "m13_active"

    def put(name, body):
        (stub / name).write_text("#!/usr/bin/env bash\n" + body + "\n")
        (stub / name).chmod(0o755)
    stub.mkdir()
    put("systemctl", f'echo "systemctl $*" >> {calls}\n[ "$2" = is-active ] && exit $(cat {act})\nexit 0')
    put("systemd-run", f'echo "systemd-run $*" >> {calls}')
    put("pgrep", "exit 1")
    put("nvidia-smi", "exit 0")                                        # ГП без python
    put("sleep", "touch runs/TURNIR_E1_g1.done")                       # первый сон — конец группы 1
    put("fakepy", f'echo "PY $*" >> {calls}\ncase "$1" in -c) exit 0;; esac\nexit 2')
    env = {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path), "UZSOHN_PY": str(stub / "fakepy")}
    assert all(shutil.which(t, path=env["PATH"]) == str(stub / t) for t in ("systemctl", "systemd-run", "pgrep", "nvidia-smi", "sleep"))
    for name, active, marker, done, rc, says, m13_started in (
            ("no_ok", 3, False, False, 0, "окно (а) пропущено: нет runs/UZSOHN_STAGE2_OK", True),
            ("m13_on", 0, True, False, 0, "окно (а) пропущено: юнит m13-sohn-2 активен", False),
            ("m13_done", 3, True, True, 0, "окно (а) пропущено: M13 уже завершена", False),
            ("error", 3, True, False, 1, "!!! нет списка кода этапа", True)):
        om = tmp_path / name
        (om / "scripts").mkdir(parents=True)
        (om / "runs").mkdir()
        shutil.copy(src, om / "scripts")
        if marker:
            (om / "runs/UZSOHN_STAGE2_OK").write_text("0" * 40 + "\n")
        if done:
            (om / "runs/UzSohn_M13.done").touch()
        act.write_text(str(active))
        calls.write_text("")
        r = subprocess.run(["bash", "scripts/uzsohn_stage2_chain.sh"], cwd=om, env=env, capture_output=True, text=True, timeout=60)
        c = calls.read_text()
        assert r.returncode == rc and says in r.stdout and "жду: TURNIR_E1_g1.done=нет" in r.stdout, (name, r.stdout, r.stderr)
        assert f"UZSOHN_STAGE2_OK={'да' if marker else 'нет'}, m13-sohn-2 активен={'да' if active == 0 else 'нет'}" in r.stdout, name
        assert c.count("systemd-run --user --unit=m13-sohn-2") == m13_started and "m13_train" not in c and "-m pytest" not in c, (name, c)
        assert ("юнит m13-sohn-2 запущен" in r.stdout) == m13_started and (om / "runs/TURNIR_E1_g1.done").is_file(), name


# ---------------------------------------------------------------- Э2 турнира: рычаг 0059 № 2 «токены частей» (поправка 4, 22.11; 0162)
COMBOS = [tuple(t for t, on in zip(("u01a", "u04", "u01b"), bits) if on) for bits in itertools.product((0, 1), repeat=3)]


def _feat2(x, tok, asp=0.5625):
    """Вход сети с № 2 — как AugSet m13_train: preprocess_u и маска частей в конце."""
    return np.concatenate([sohn.preprocess_u(x, asp, tok), sohn.part_mask(x, tok)], 1)


def test_e2_part_tokens_columns_by_points():
    """(б) 8 сочетаний U01a / U04 / U01b (и все токены с U02): каждый столбец preprocess_u — ровно в одной части; часть исчезла
    (все её точки NaN) → в 0 уходят ровно её ненулевые столбцы, т. е. владелец столбца — точка его части (проверка по выходу
    preprocess_u, не по раскладке кода); тождественно 0 — только «запястье − запястье» U01b; частей 3 без U01a, 4 с U01a, точки и
    порядок — как у МПК (кисть Л, кисть П, [тело], лицо 76)."""
    x, asp = _rec122(T=17, seed=21), 0.5625
    face = sorted(sohn.LOCAL[k] for k in sohn.LIP + sohn.NOSE + sohn.REYE + sohn.LEYE)
    for tok in COMBOS + [sohn.INPUT_TOKENS]:
        pts, cols, W = sohn.part_points(tok), sohn.part_cols(tok), sohn.input_channels(tok)
        assert len(pts) == len(cols) == 3 + ("u01a" in tok) and sorted(sum(cols, [])) == list(range(W))
        assert pts[:2] == [sohn.LH_LOC, sohn.RH_LOC] and sorted(pts[-1]) == face and len(face) == 76
        assert "u01a" not in tok or pts[2] == [118, 119, 120, 121]
        ref = sohn.preprocess_u(x, asp, tok)
        nz = (ref != 0).any(0)
        o = W - 84
        assert set(np.flatnonzero(~nz)) == ({o, o + 1, o + 42, o + 43} if "u01b" in tok else set()), tok
        for p, c in zip(pts, cols):
            y = x.copy()
            y[:, p] = np.nan
            gone = set(np.flatnonzero(nz & (sohn.preprocess_u(y, asp, tok) == 0).all(0)))
            assert gone == set(c) & set(np.flatnonzero(nz)), (tok, len(gone), len(c))


def test_e2_part_tokens_mask_and_flip():
    """(в) Маска — по NaN до предобработки: кадр без кисти Л — её вес 0 (сдвиг её токена кадр не меняет), пустой кадр (как после
    temporal_mask) — равные веса, без NaN; окно — первые 384 кадра. AugSet m13_train: маска в конце признаков, по x после
    аугментации — при отражении меняется вместе с кистями."""
    x, asp, tok = _rec122(T=12, seed=3), 0.5625, ("u04", "u01b")
    x[2, sohn.LH_LOC] = np.nan
    x[5] = np.nan
    pm = sohn.part_mask(x, tok)
    assert pm.shape == (12, 3) and (pm[2] == [0, 1, 1]).all() and (pm[5] == 0).all() and np.delete(pm, [2, 5], 0).all()
    assert len(sohn.part_mask(np.repeat(x, 40, 0), tok)) == sohn.MAX_LEN
    torch.manual_seed(0)
    pt = sohn.PartTokens(tok, 192)
    seen = []
    pt.fuse_k.register_forward_hook(lambda mod, i, o: seen.append(i[0]))     # токены частей [B, T, n_tok, D]
    xt = torch.from_numpy(_feat2(x, tok))[None]
    with torch.no_grad():
        h = pt(xt)
        pt.part_emb[0] += 5.0
        h2 = pt(xt)
    assert torch.isfinite(h).all() and torch.allclose(h[0, 5], seen[0][0, 5].mean(0), atol=1e-6)
    assert torch.equal(h[0, 2], h2[0, 2]) and not torch.equal(h[0, 3], h2[0, 3])
    T_ = _m13()
    xl = _rec122(T=40, seed=8)
    xl[:, sohn.RH_LOC] = np.nan                                         # только кисть Л
    ab = np.zeros((40, 4), bool)
    ab[:, 2] = True
    r = T_.Recs(xl[:, :118].copy(), ab, np.array([0, 40]), xl[:, 118:].copy(), np.array([asp], np.float32))
    r.tokens, r.part_tokens = tok, True
    ds = T_.AugSet(r, np.array([0]), 7, True)
    sides = set()
    for pos in range(40):
        g = sohn.augment(xl, ab, np.random.default_rng([7, pos]))
        f = ds[(0, pos)][0]
        assert np.array_equal(f, _feat2(g, tok, asp))
        sides.add(tuple(f[:, -3:-1].max(0)))                            # (кисть Л есть, кисть П есть) хоть в одном кадре
    assert {(1, 0), (0, 1)} <= sides                                    # без отражения и с ним
    r0 = T_.Recs(xl[:, :118].copy(), ab, np.array([0, 40]))            # вход Sohn (118 точек, без позы) — маска из 3 частей
    r0.tokens, r0.part_tokens = (), True
    f = T_.AugSet(r0, np.array([0]), 0, False)[(0, 0)][0]
    assert f.shape == (40, 708 + 3) and np.array_equal(f, np.concatenate([sohn.preprocess(xl[:, :118]), sohn.part_mask(xl, ())], 1))


def test_e2_part_tokens_grads_and_awp_steps():
    """(г) Градиент доходит до всех новых параметров и до всех столбцов входа (маска — без градиента); fuse_k.bias — общий сдвиг
    оценок всех частей, softmax его не видит: градиент 0 с точностью округления, как у МПК. (д) 3 шага sohn.train_step с AWP на ЦП:
    № 2 + U04 + U01b (3 токена) и + U01a (4 токена)."""
    for tok in (("u04", "u01b"), ("u01a", "u04", "u01b")):
        W = sohn.input_channels(tok)
        torch.manual_seed(0)
        m = sohn.SohnNet(7, channels=W, part_tokens=True, tokens=tok).train()
        x, mk = sohn.collate([_feat2(_rec122(T=T, seed=T), tok) for T in (21, 33)])
        x.requires_grad_(True)
        m(x, mk).sum().backward()
        new = {n: p for n, p in m.named_parameters() if n.startswith("tok.")}
        assert len(new) == 4 * m.tok.n_tok + 4 and all(p.grad is not None for p in new.values())
        assert all(p.grad.abs().sum() > 0 for n, p in new.items() if n != "tok.fuse_k.bias")
        g = x.grad.abs().sum((0, 1))
        assert (g[:W] > 0).all() and (g[W:] == 0).all()
        opt = sohn.RAdamLookahead(m.parameters())
        parts = []
        for p in range(2):
            xx, mm = sohn.collate([_feat2(_rec122(T=T, seed=p * 10 + T), tok) for T in (20, 30)])
            parts.append((xx, mm, torch.tensor([p, p + 1])))
        w0 = {n: q.detach().clone() for n, q in new.items()}
        rm0 = m.stem_bn.running_mean.clone()
        for _ in range(3):
            assert np.isfinite(sohn.train_step(m, opt, parts, 1e-3, 1e-4, awp_on=True))
        assert all(not torch.equal(w0[n], q) for n, q in new.items() if n != "tok.fuse_k.bias")
        assert not torch.equal(rm0, m.stem_bn.running_mean) and m.stem_bn.acc == {}


def test_e2_part_tokens_net():
    """(е) № 2 — только замена stem: новые модули — MLP частей, вложение типа, fuse_k, fuse_q (нет pos, голов частей, графа); выход —
    логиты [B, n], потеря train_step прежняя; прочие слои — те же веса, что у сети без № 2 при той же затравке (с косинусной головой
    № 4 — тоже); выход не зависит от длины дополнения; без маски во входе — отказ, а не молча."""
    import pytest
    tok = ("u01a", "u04", "u01b")
    W = sohn.input_channels(tok)
    torch.manual_seed(0)
    c = sohn.SohnNet(33, channels=W, cos_head=True)
    torch.manual_seed(0)
    m = sohn.SohnNet(33, channels=W, cos_head=True, part_tokens=True, tokens=tok).eval()
    sc, sm = c.state_dict(), m.state_dict()
    assert set(sc) - set(sm) == {"stem.weight"} and all(k.startswith("tok.") for k in set(sm) - set(sc))
    assert all(torch.equal(sc[k], sm[k]) for k in sc if k != "stem.weight")
    assert {n.split(".")[1] for n, _ in m.named_parameters() if n.startswith("tok.")} == {"mlp", "part_emb", "fuse_k", "fuse_q"}
    f = [_feat2(_rec122(T=T, seed=T), tok) for T in (17, 40)]
    with torch.no_grad():
        y, y2 = m(*sohn.collate(f)), m(*sohn.collate(f, pad_to=384))
        with pytest.raises(AssertionError):
            m(*sohn.collate([a[:, :W] for a in f]))
    assert isinstance(y, torch.Tensor) and y.shape == (2, 33) and torch.allclose(y, y2, atol=1e-5)
    with pytest.raises(AssertionError):
        sohn.SohnNet(33, channels=W, part_tokens=True, tokens=tok, parts=True)
    with pytest.raises(AssertionError):
        sohn.SohnNet(33, channels=708, part_tokens=True, tokens=tok)


def test_e2_part_tokens_m13_flags_and_init(tmp_path):
    """m13_train: --variant 9 (№ 2) идёт с --input (прочие идеи 0107 — нет); --init — № 2 у весов (metrics.json, flags.part_tokens;
    нет ключа — нет № 2) = у прогона (поправка 4, 22.10 п. 1а). Проверки — до замка и данных."""
    import pytest
    T_ = _m13()
    assert T_.IDEA[9] == "part_tokens"
    w = tmp_path / "sb" / "best.pt"
    w.parent.mkdir()
    w.write_bytes(b"")
    done = tmp_path / "done"                                                 # готовый прогон: main выходит после проверок
    done.mkdir()
    (done / "metrics.json").write_text("{}")
    full = {"steps_run": 13800, "steps": 13800, "limit_train": 0, "epochs": 300, "stop_epoch": None, "input": ["u01b"]}

    def run(var, out=done):
        return T_.main(["--set", "alluz", "--fold", "x", "--seed", "48", "--input", "u01b", "--variant", var, "--init", str(w),
                        "--plan-only", "--out", str(out)])
    with pytest.raises(AssertionError, match="не смешиваются"):
        run("1")
    for pt_w, var, ok in ((True, "9", True), (False, "", True), (False, "9", False), (True, "", False)):
        (w.parent / "metrics.json").write_text(json.dumps({**full, **({"flags": {"part_tokens": True}} if pt_w else {})}))
        if ok:
            assert run(var) is None
        else:
            with pytest.raises(AssertionError, match="№ 2"):
                run(var, tmp_path / "o")
    assert not (tmp_path / "o").exists() and not list(tmp_path.glob("*.lock*"))


# ---------------------------------------------------------------- Э2 турнира: рычаг 0059 № 3 «EMA с прогревом» (поправка 4, 22.11)
MASTER_E2 = "f6a5a7291446be8c4b9f35aab696e1b4e9621bf5"   # master, от которого ветка кода Э2 (turnir-e2-levers)


def test_e2_ema_decay_by_steps_and_warmup():
    """(б) decay — по полному бюджету прогона в шагах: 0,999 при total ≥ 3 000, иначе 0,99 (= configs/common.yaml, где прогрев
    выключен); прогрев M9.7 включён: 1 000 обновлений = ручная рекурсия с mpk.train.ema_decay_at (шаг 1 — копия, t — число уже
    усреднённых шагов) и ≠ рекурсии с другим decay (различаются с t = 890)."""
    import yaml
    from mpk.train import ema_decay_at
    T_ = _m13()
    tc = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/common.yaml").read_text())["train"]
    assert (tc["ema_decay"], tc["ema_decay_short"], tc["ema_short_below"], tc["ema_warmup"]) == (0.999, 0.99, 3000, False)
    w = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    for total, d in ((1500, 0.99), (2999, 0.99), (3000, 0.999), (10_500, 0.999)):
        lin = torch.nn.Linear(1, 1, bias=False)
        e = T_.sohn_ema(lin, total)
        ref = {0.99: None, 0.999: None}
        for t in range(1000):
            with torch.no_grad():
                lin.weight.fill_(w[t])
            e.update_parameters(lin)
            for k, r in ref.items():
                ref[k] = lin.weight.detach().clone() if r is None else torch.lerp(r, lin.weight.detach(), 1 - ema_decay_at(k, t))
        assert torch.equal(e.module.weight, ref[d]) and not torch.equal(ref[0.99], ref[0.999]), total


def _tiny_run(mod, monkeypatch, out, *extra, gloss=lambda i: f"g{i % 4}"):
    """mod.main (m13_train) на 96 синтетических записях без данных ПК: Bukva, режим fold (val каждую эпоху, best.pt по val_loss),
    пакет 64 = 8 × 8, расписание на 4 эпохи по шагу, обрыв после 3 шагов (--max-steps), AWP с шага 1, late dropout с шага 2; ЦП.
    gloss(i) — глосса записи i (train — 0…63, val — 64…79, тест — 80…95)."""
    def records(set_, fold, pose=False, inp=False):
        rng = np.random.default_rng(0)
        off = np.concatenate([[0], np.cumsum(rng.integers(8, 40, 96))])
        xy = rng.uniform(0.2, 0.8, (off[-1], sohn.NUM_NODES, 2)).astype(np.float32)
        clips = [{"sample_id": f"s{i}", "signer_id": f"p{i % 6}", "gloss": gloss(i)} for i in range(96)]
        return (mod.Recs(xy, np.zeros((off[-1], 4), bool), off), [c["gloss"] for c in clips], clips,
                (list(range(64)), list(range(64, 80)), list(range(80, 96))))
    monkeypatch.setattr(mod, "records", records)
    for k, v in (("batch_size", 64), ("awp_start_epoch", 1), ("dropout_start_epoch", 2)):
        monkeypatch.setitem(sohn.CFG, k, v)
    monkeypatch.setenv("WEEKEND_GATE_NOW", "2026-11-10 10:00")              # будний день: weekend_gate.sh не ждёт
    mod.main(["--set", "bukva", "--fold", "fold1", "--seed", "1", "--epochs", "4", "--max-steps", "3", "--workers", "1", "--out", str(out),
              *extra])
    return out


def test_e2_ema_m13_loop(tmp_path, monkeypatch):
    """№ 3 в цикле m13_train (3 шага, 2 с AWP, синтетика): (а) без --ema main = main master бит в бит — состояние после каждого
    шага, best.pt, last.pt, логиты и предсказания теста, log.csv (кроме времени); с --ema сырые веса по шагам те же (EMA обучение не
    меняет). (в) EMA обновляется один раз за шаг, после полного sohn.train_step: веса и буферы EMA = ручная рекурсия по состояниям
    модели после шагов (шаг 1 — копия, далее lerp с 1 − ema_decay_at(0,99, t): бюджет 4 < 3 000); decay — от полного бюджета (4),
    не от числа сделанных шагов (3). (г) бегущие средние MaskedBN усредняются (≠ модели). (д) val каждой эпохи, best.pt (эпоха
    best_epoch), last.pt и тест — по EMA-модели."""
    import csv
    from mpk.train import ema_decay_at
    T_, base = _m13(), _sohn_at(MASTER_E2, "scripts/m13_train.py")
    made, seen, after, totals = [], [], [], []

    class Spy(torch.optim.swa_utils.AveragedModel):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    step0, pred0, ema0 = sohn.train_step, T_.predict, T_.sohn_ema

    def step(model, *a, **k):
        r = step0(model, *a, **k)
        after.append({n: t.detach().clone() for n, t in itertools.chain(model.named_parameters(), model.named_buffers())})
        return r
    monkeypatch.setattr(torch.optim.swa_utils, "AveragedModel", Spy)
    monkeypatch.setattr(sohn, "train_step", step)
    monkeypatch.setattr(T_, "predict", lambda model, *a: (seen.append(model), pred0(model, *a))[1])
    monkeypatch.setattr(T_, "sohn_ema", lambda model, total: (totals.append(total), ema0(model, total))[1])
    git0, gp = T_.git, []
    monkeypatch.setattr(T_, "git", lambda root, paths: (gp.append(tuple(paths)), git0(root, paths))[1])
    a, b = _tiny_run(base, monkeypatch, tmp_path / "master"), _tiny_run(T_, monkeypatch, tmp_path / "new")
    eq = lambda s, t: list(s) == list(t) and all(torch.equal(s[k], t[k]) for k in s)
    for f in ("best.pt", "last.pt"):
        assert eq(*(torch.load(d / f)["model"] for d in (a, b))), f
    za, zb = np.load(a / "logits.npz"), np.load(b / "logits.npz")
    assert za.files == zb.files and all(np.array_equal(za[k], zb[k]) for k in za.files)
    for f in ("predictions.csv", "predictions_best.csv", "predictions_last.csv"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    log = lambda d: [r[:-1] for r in csv.reader(open(d / "log.csv"))]       # без sec
    assert log(a) == log(b) and len(log(a)) == 4
    assert not made and len(after) == 6 and all(eq(s, t) for s, t in zip(after[:3], after[3:]))
    seen.clear()
    c = _tiny_run(T_, monkeypatch, tmp_path / "ema", "--ema")
    assert ["src/mpk/train.py" in p for p in gp] == [False, True]          # commit/dirty: № 3 исполняет mpk.train (затравка ≠ 48)
    (ema,), raw = made, after[6:]
    assert int(ema.n_averaged) == len(raw) == 3 and all(eq(s, t) for s, t in zip(after[3:6], raw))
    refs = []
    for t, s in enumerate(raw):
        refs.append(s if t == 0 else {k: torch.lerp(refs[-1][k], v, 1 - ema_decay_at(0.99, t)) for k, v in s.items()})
    sd = lambda d, f: torch.load(d / f)["model"]
    m = json.loads((c / "metrics.json").read_text())
    assert m["ema"] is True and json.loads((b / "metrics.json").read_text())["ema"] is False
    assert totals == [m["steps"]] == [4] and m["steps_run"] == 3
    last, best = sd(c, "last.pt"), sd(c, "best.pt")
    assert all(torch.equal(last[k], refs[2][k]) and torch.equal(best[k], refs[m["best_epoch"] - 1][k]) for k in last)
    assert m["best_epoch"] > 1                                               # на эпохе 1 EMA = копия: best.pt сырой не отличить
    assert not torch.equal(last["classifier.weight"], raw[2]["classifier.weight"])
    rv = "stem_bn.running_var"
    assert not torch.equal(last[rv], raw[2][rv]) and not torch.equal(raw[2][rv], torch.ones_like(raw[2][rv]))
    assert len(seen) == 5 and all(x is ema.module for x in seen)            # val × 3 эпохи, тест: last и best
    assert log(c)[1:] != log(b)[1:]                                          # val_loss по EMA ≠ по сырым весам


def test_e2_ema_m13_flag_and_init(tmp_path):
    """(е) --init: EMA у весов (metrics.json, ключ ema; нет ключа — нет EMA) = у прогона (поправка 4, 22.10 п. 1а); --ema с U33 и с
    весами U30 (--save-from-epoch) — отказ. Проверки — до замка и данных."""
    import pytest
    T_ = _m13()
    w = tmp_path / "sb" / "best.pt"
    w.parent.mkdir()
    w.write_bytes(b"")
    done = tmp_path / "done"                                                 # готовый прогон: main выходит после проверок
    done.mkdir()
    (done / "metrics.json").write_text("{}")
    full = {"steps_run": 13800, "steps": 13800, "limit_train": 0, "epochs": 300, "stop_epoch": None, "input": ["u01b"]}
    args = ["--set", "alluz", "--fold", "x", "--seed", "48", "--init", str(w), "--plan-only"]

    def run(ema, out=done, extra=("--input", "u01b")):
        return T_.main(args + list(extra) + ["--out", str(out)] + (["--ema"] if ema else []))
    for ema_w, ema, ok in ((True, True, True), (None, False, True), (None, True, False), (True, False, False), (False, True, False)):
        (w.parent / "metrics.json").write_text(json.dumps({**full, **({} if ema_w is None else {"ema": ema_w})}))
        if ok:
            assert run(ema) is None
        else:
            with pytest.raises(AssertionError, match="№ 3"):
                run(ema, tmp_path / "o")
    for extra in (("--arch", "sohn", "--recipe", "a1"), ("--input", "u01b", "--save-from-epoch", "200")):
        with pytest.raises(AssertionError, match="№ 3"):
            run(True, tmp_path / "o", extra)
    assert not (tmp_path / "o").exists() and not list(tmp_path.glob("*.lock*"))


# ---------------------------------------------------------------- Э2 турнира: рычаг 0059 № 4 «длинный хвост» (поправка 4, 22.11)
def test_e2_long_tail_sampling():
    """(б) № 4, выборка — вариант (II) (к1 0142, к3 0043): 50 000 выборок потока (затравка 48) — частоты классов внутри набора равны
    (|z| < 4 от биномиальной), доля набора в S+B — как без № 4, т. е. доля записей train (|z| < 4 у обоих потоков); n и число классов —
    по записям train (записи вне train — 100 записей хвостового класса и класс без записей train — не в счёт); без № 4 хвостовой класс
    в потоке в десятки раз реже; не S+B — один набор. (в) Шагов, пакетов и позиций (затравок аугментаций) — столько же, что без № 4.
    (а) Без p поток = Stream master бит в бит."""
    import math
    from collections import Counter
    import pytest
    T_, base = _m13(), _sohn_at(MASTER_E2, "scripts/m13_train.py")
    cnt = {"slovo": [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200], "bukva": [10, 15, 20, 30, 50]}   # хвост 1…200 / 10…50
    gl = [f"{d}:c{k}" for d, ns in cnt.items() for k, n in enumerate(ns) for _ in range(n)]
    N = len(gl)
    gl += ["slovo:c0"] * 100 + ["slovo:x"] * 5                                  # вне train (как val)
    names = sorted(set(gl))
    labels = np.array([names.index(g) for g in gl])
    train = [int(i) for i in np.random.default_rng(1).permutation(N)]
    assert list(T_.Stream(train, 7, 48, 64, 300)) == list(base.Stream(train, 7, 48, 64, 300))
    p = T_.balanced_p(train, labels, gl, "sb")
    tot = np.bincount(labels[train], weights=p, minlength=len(names))
    for d, ns in cnt.items():                                                   # точно: класс — доля набора / число его классов
        assert np.allclose(tot[[names.index(f"{d}:c{k}") for k in range(len(ns))]], sum(ns) / N / len(ns), rtol=1e-12, atol=0)
    one = np.bincount(labels[train], weights=T_.balanced_p(train, labels, gl, "alluz"), minlength=len(names))
    assert np.allclose(one[tot > 0], 1 / 17, rtol=1e-12, atol=0)                # не S+B — один набор: 17 классов поровну
    with pytest.raises(AssertionError):                                         # S+B без префикса набора — отказ, не молча
        T_.balanced_p([0, 1], np.array([0, 1]), ["a", "b"], "sb")
    S = 50_000
    st, plain = T_.Stream(train, 100, 48, 500, 32768, p), T_.Stream(train, 100, 48, 500, 32768)
    draw, d0 = list(st), list(plain)
    assert len(st) == len(draw) == len(d0) == 100 and all(len(b) == 500 for b in draw)
    assert [q for b in draw for _, q in b] == [q for b in d0 for _, q in b] == list(range(S))
    c, c0 = Counter(gl[i] for b in draw for i, _ in b), Counter(gl[i] for b in d0 for i, _ in b)
    for d, ns in cnt.items():
        share = sum(ns) / N
        for cc in (c, c0):
            got = sum(v for g, v in cc.items() if g.startswith(d))
            assert abs(got - S * share) < 4 * math.sqrt(S * share * (1 - share)), (d, got, S * share)
        e = S * share / len(ns)
        z = [(c[f"{d}:c{k}"] - e) / math.sqrt(e * (1 - e / S)) for k in range(len(ns))]
        assert max(map(abs, z)) < 4, (d, z)
    assert c0["slovo:c0"] * 20 < c["slovo:c0"] and "slovo:x" not in c


def test_e2_long_tail_cos_head_awp():
    """(г) № 4, косинусная голова: s = 16 со старта и обучается; без отступа и смещения — classifier.bias не обучается (нет в RAdam и
    AWP) и не меняется (0,5 до и после); |логит| ≤ s; 3 шага sohn.train_step (2 с AWP) на ЦП без падения — на входе Sohn и поверх
    № 2 (токены частей, U04 + U01b). Регрессия А4 (levers_code.out): в master шаг AWP с cos_head падал; без AWP — веса как в master
    бит в бит."""
    import pytest
    for kw in ({}, {"part_tokens": True, "tokens": ("u04", "u01b")}):
        tok = kw.get("tokens", ())
        feat = (lambda x: _feat2(x, tok)) if kw else (lambda x: sohn.preprocess(x[:, :118]))
        parts = []
        for p in range(2):
            xx, mm = sohn.collate([feat(_rec122(T=T, seed=p * 10 + T)) for T in (20, 30)])
            parts.append((xx, mm, torch.tensor([p, p + 1])))
        torch.manual_seed(0)
        m = sohn.SohnNet(7, channels=sohn.input_channels(tok), cos_head=True, **kw).train()
        assert float(m.cos_scale.detach()) == 16.0 and not m.classifier.bias.requires_grad and m.classifier.weight.requires_grad
        with torch.no_grad():
            m.classifier.bias.fill_(0.5)                     # не 0: затухание весов RAdam сдвинуло бы его, будь он в оптимизаторе
        opt = sohn.RAdamLookahead(m.parameters())
        assert all(q is not m.classifier.bias for q in opt.params)
        w0 = m.classifier.weight.detach().clone()
        for s in range(3):
            assert np.isfinite(sohn.train_step(m, opt, parts, 1e-3, 1e-4, awp_on=s > 0))
        assert torch.equal(m.classifier.bias, torch.full((7,), 0.5)) and float(m.cos_scale.detach()) != 16.0
        assert not torch.equal(w0, m.classifier.weight)
        with torch.no_grad():
            y = m.eval()(*parts[0][:2])
        assert y.abs().max() <= float(m.cos_scale.detach()) + 1e-4
    old = _sohn_at(MASTER_E2)
    x, mk = sohn.collate([sohn.preprocess(_rec122(T=T, seed=T)[:, :118]) for T in (20, 30)])
    parts = [(x, mk, torch.tensor([0, 1]))] * 2
    nets = []
    for mod in (old, sohn):
        torch.manual_seed(0)
        mm = mod.SohnNet(7, cos_head=True).train()
        opt = mod.RAdamLookahead(mm.parameters())
        for step in range(2):
            torch.manual_seed(100 + step)
            mod.train_step(mm, opt, parts, 1e-3, 1e-4, awp_on=False)
        nets.append((mm, opt))
    so, sn = nets[0][0].state_dict(), nets[1][0].state_dict()
    assert list(so) == list(sn) and all(torch.equal(so[k], sn[k]) for k in so)
    with pytest.raises(RuntimeError, match="not have been used in the graph"):
        old.train_step(*nets[0], parts, 1e-3, 1e-4, awp_on=True)


def test_e2_long_tail_m13_loop(tmp_path, monkeypatch):
    """№ 4 в цикле m13_train (S+B, синтетика, 3 шага, 2 с AWP): --balanced — поток Stream по balanced_p(train, …, "sb") (n — по
    записям train, наборы — по префиксу глоссы: в train у класса доля набора / число его классов), сеть с косинусной головой; без
    флага — прежний поток. (в) Шагов, шагов на эпоху, записей обучения и позиций — столько же, что без флага. (г) Шаги AWP с
    косинусной головой не падают; classifier.bias в best.pt и last.pt — 0, как создан; s обучается. metrics.json: balanced,
    flags.cos_head."""
    T_ = _m13()
    seen = []

    class Spy(T_.Stream):
        def __init__(self, *a):
            super().__init__(*a)
            seen.append(self)
    monkeypatch.setattr(T_, "Stream", Spy)
    gl = lambda i: f"bukva:b{i % 3}" if i % 4 == 0 else f"slovo:s{int(i % 8 == 1)}"   # в train: s0 — 40 записей, s1 — 8; b0 6, b1 и b2 5
    a = _tiny_run(T_, monkeypatch, tmp_path / "plain", "--set", "sb", gloss=gl)
    b = _tiny_run(T_, monkeypatch, tmp_path / "bal", "--set", "sb", "--balanced", gloss=gl)
    ma, mb = (json.loads((d / "metrics.json").read_text()) for d in (a, b))
    keys = ("steps", "steps_run", "steps_per_epoch", "n_train", "awp_start_step")
    assert [ma[k] for k in keys] == [mb[k] for k in keys] == [4, 3, 1, 64, 1]
    assert (ma["balanced"], mb["balanced"], ma["flags"]["cos_head"], mb["flags"]["cos_head"]) == (False, True, False, True)
    glosses = [gl(i) for i in range(96)]
    names = sorted(set(glosses))
    labels = np.array([names.index(g) for g in glosses])
    sa, sb = seen
    assert sa.p is None and np.array_equal(sb.p, T_.balanced_p(list(range(64)), labels, glosses, "sb"))
    tot = np.bincount(labels[:64], weights=sb.p)
    assert np.allclose(tot[[names.index(f"bukva:b{k}") for k in range(3)]], 16 / 64 / 3) and \
        np.allclose(tot[[names.index("slovo:s0"), names.index("slovo:s1")]], 48 / 64 / 2)
    assert [[q for _, q in d] for d in sb] == [[q for _, q in d] for d in sa] == [list(range(k * 64, k * 64 + 64)) for k in range(3)]
    for f in ("best.pt", "last.pt"):
        sd = torch.load(b / f)["model"]
        assert torch.equal(sd["classifier.bias"], torch.zeros(len(names))) and float(sd["cos_scale"]) != 16.0, f
    assert "cos_scale" not in torch.load(a / "last.pt")["model"]


def test_e2_long_tail_m13_flag_and_init(tmp_path):
    """(д) --init: № 4 у весов (metrics.json, ключ balanced; нет ключа — нет № 4) = у прогона (поправка 4, 22.10 п. 1а); --balanced с
    U33 (обе клетки) — отказ. Проверки — до замка и данных."""
    import pytest
    T_ = _m13()
    w = tmp_path / "sb" / "best.pt"
    w.parent.mkdir()
    w.write_bytes(b"")
    done = tmp_path / "done"                                                 # готовый прогон: main выходит после проверок
    done.mkdir()
    (done / "metrics.json").write_text("{}")
    full = {"steps_run": 13800, "steps": 13800, "limit_train": 0, "epochs": 300, "stop_epoch": None, "input": ["u01b"]}
    args = ["--set", "alluz", "--fold", "x", "--seed", "48", "--init", str(w), "--plan-only"]

    def run(bal, out=done, extra=("--input", "u01b")):
        return T_.main(args + list(extra) + ["--out", str(out)] + (["--balanced"] if bal else []))
    for bal_w, bal, ok in ((True, True, True), (None, False, True), (None, True, False), (True, False, False), (False, True, False)):
        (w.parent / "metrics.json").write_text(json.dumps({**full, **({} if bal_w is None else {"balanced": bal_w})}))
        if ok:
            assert run(bal) is None
        else:
            with pytest.raises(AssertionError, match="№ 4"):
                run(bal, tmp_path / "o")
    for extra in (("--arch", "sohn", "--recipe", "a1"), ("--arch", "a1", "--recipe", "sohn")):
        with pytest.raises(AssertionError, match="№ 4"):
            run(True, tmp_path / "o", extra)
    assert not (tmp_path / "o").exists() and not list(tmp_path.glob("*.lock*"))


# ---------------------------------------------------------------- Э2 турнира: правки по проверке кода рычагов № 2–4
def test_e2_init_levers_need_full_pretraining(tmp_path):
    """--init у прогона с рычагом без входа (Э1 UzSohn, если № 2–4 примут): веса без metrics.json (предобучение оборвано или идёт —
    best.pt пишется по ходу) и урезанное предобучение — стоп, как у входа и отбора (22.10 п. 1а); без рычагов (M13) — как было.
    Проверки — до замка и данных."""
    import pytest
    T_ = _m13()
    done = tmp_path / "done"                                                 # готовый прогон: main выходит после проверок
    done.mkdir()
    (done / "metrics.json").write_text("{}")

    def weights(name, m=None):
        w = tmp_path / name / "best.pt"
        w.parent.mkdir()
        w.write_bytes(b"")
        if m is not None:
            (w.parent / "metrics.json").write_text(json.dumps(m))
        return w
    run = lambda w, lev, out=done: T_.main(["--set", "uzsl", "--fold", "x", "--seed", "42", "--init", str(w), "--plan-only",
                                            "--out", str(out), *lev])
    w0 = weights("cut_off")
    assert run(w0, []) is None
    full = {"steps_run": 13800, "steps": 13800, "limit_train": 0, "epochs": 300, "stop_epoch": None}
    for k, (lev, key) in enumerate(((["--variant", "9"], {"flags": {"part_tokens": True}}), (["--ema"], {"ema": True}),
                                    (["--balanced"], {"balanced": True}))):
        with pytest.raises(AssertionError, match="нет metrics.json"):
            run(w0, lev, tmp_path / "o")
        assert run(weights(f"full{k}", {**full, **key}), lev) is None
        with pytest.raises(AssertionError, match="урезанное предобучение"):
            run(weights(f"cut{k}", {**full, **key, "steps_run": 100}), lev, tmp_path / "o")
    assert not (tmp_path / "o").exists() and not list(tmp_path.glob("*.lock*"))


def test_e2_long_tail_init_resets_scale(tmp_path, monkeypatch):
    """№ 4 с --init (вне Э2, вариант (II): предобучение с № 4 → дообучение с № 4): s косинусной головы на старте дообучения — 16
    (22.11 «s = 16 со старта»: масштаб — часть головы, а голова новая), остальное — из весов; у прежнего флага идеи 7 (--variant 7)
    s — из весов, как в master."""
    T_ = _m13()
    pre = _tiny_run(T_, monkeypatch, tmp_path / "pre", "--balanced")
    w = torch.load(pre / "best.pt")["model"]
    assert float(w["cos_scale"]) != 16.0
    m0 = json.loads((pre / "metrics.json").read_text())
    (pre / "metrics.json").write_text(json.dumps({**m0, "steps_run": 13800, "steps": 13800, "epochs": 300}))   # бюджет — как полный
    old = tmp_path / "old" / "best.pt"                                       # без metrics.json: у идеи 7 проверки --init нет
    old.parent.mkdir()
    old.write_bytes((pre / "best.pt").read_bytes())
    st, step0 = [], sohn.train_step

    def step(model, *a, **k):
        st.append({n: t.detach().clone() for n, t in model.state_dict().items()})
        return step0(model, *a, **k)
    monkeypatch.setattr(sohn, "train_step", step)
    _tiny_run(T_, monkeypatch, tmp_path / "ft", "--balanced", "--init", str(pre / "best.pt"))
    _tiny_run(T_, monkeypatch, tmp_path / "v7", "--variant", "7", "--init", str(old))
    ft, v7 = st[0], st[3]                                                    # до первого шага каждого прогона (3 шага)
    assert float(ft["cos_scale"]) == 16.0 and float(v7["cos_scale"]) == float(w["cos_scale"])
    assert all(torch.equal(s[k], w[k]) for s in (ft, v7) for k in w if not k.startswith(("classifier.", "cos_scale")))


def test_e2_input_on_slovo_bukva(tmp_path, monkeypatch):
    """Э2 (поправка 4, 22.10 п. 1; № 2 поверх входа (а′)): --input идёт на --set slovo|bukva (фолд, с нуля) и на корпус uzsl (UzSohn
    в Э1, 22.8; режим all — train + val) — records с позой и H/W (inp=True); у прочих наборов (alluz_x10) — отказ. Только план."""
    import pytest
    T_ = _m13()
    seen = []

    class Recs(list):   # плану нужна только длина записей
        pass

    def records(set_, fold, pose=False, inp=False):
        seen.append((set_, fold, inp))
        g = [f"g{i % 4}" for i in range(96)]
        return Recs(range(96)), g, [{"sample_id": f"s{i}", "gloss": x} for i, x in enumerate(g)], \
            (list(range(64)), list(range(64, 80)), list(range(80, 96)))
    monkeypatch.setattr(T_, "records", records)
    monkeypatch.setitem(sohn.CFG, "batch_size", 64)
    for s in ("slovo", "bukva"):
        p = T_.main(["--set", s, "--fold", "fold1", "--seed", "48", "--input", "u01a,u04,u01b", "--variant", "9", "--plan-only",
                     "--out", str(tmp_path / s / "seed48")])
        assert (p["n_train"], p["steps"], seen[-1]) == (64, 300, (s, "fold1", True))
    p = T_.main(["--set", "uzsl", "--fold", "fold1", "--seed", "42", "--tag", "uzsohn_e1_test", "--input", "u01a,u04,u01b", "--variant",
                 "9", "--plan-only", "--out", str(tmp_path / "uzsl" / "seed42")])
    assert (p["n_train"], p["steps"], seen[-1]) == (80, 300, ("uzsl", "fold1", True))
    with pytest.raises(AssertionError, match="--input"):
        T_.main(["--set", "alluz_x10", "--fold", "fold1", "--seed", "48", "--input", "u01b", "--plan-only", "--out", str(tmp_path / "u")])


def test_e2_uzsl_records_loud(tmp_path, monkeypatch):
    """Корпус с входом (поправка 4, 22.10 п. 1; к1 0147, к3 0047 разд. 2) на синтетике: records отдаёт все записи с позой и H/W;
    нет файла позы, нет записи в позе, другая длина T позы у записи, нет записи в H/W, H/W NaN или 0 — громкий отказ, не сужение."""
    import pytest
    T_ = _m13()
    off = np.array([0, 5, 12, 16])
    rng = np.random.default_rng(0)
    xy = rng.uniform(0.2, 0.8, (16, sohn.NUM_NODES, 2)).astype(np.float32)
    clips = [{"sample_id": f"s{i}", "signer_id": "S01", "gloss": f"g{i}"} for i in range(3)]
    monkeypatch.setattr(T_.m13_build, "load", lambda name: {"xy": xy.copy(), "absent": np.zeros((16, 4), bool), "offsets": off,
                                                             "fps_src": np.full(3, 30.0, np.float32), "clips": clips})
    pose = rng.uniform(0.2, 0.8, (16, 4, 2)).astype(np.float32)

    def put(pose_off=off, asp=(0.5625, 0.5625, 1.0), ids=("s0", "s1", "s2")):
        np.savez(tmp_path / "pose.npz", xy=pose[:pose_off[-1]], offsets=pose_off)
        np.savez(tmp_path / "asp.npz", aspect=np.array(asp, np.float32),
                 clips=np.array(json.dumps([{"sample_id": s} for s in ids])))
    monkeypatch.setitem(T_.POSE_NPZ, "uzsl", tmp_path / "pose.npz")
    monkeypatch.setitem(T_.ASPECT_NPZ, "uzsl", tmp_path / "asp.npz")
    put()
    recs, _, c, _ = T_.records("uzsl", None, inp=True)
    assert len(recs) == 3 and c == clips and np.array_equal(recs.extra, pose) and np.allclose(recs.aspect, [0.5625, 0.5625, 1.0])
    for kw, err, msg in ((dict(pose_off=off[:3]), AssertionError, "кадры позы"),                  # нет записи в позе
                         (dict(pose_off=np.array([0, 5, 13, 16])), AssertionError, "кадры позы"),  # T позы ≠ T кэша (к3, (а))
                         (dict(asp=(0.5625, 0.5625), ids=("s0", "s1")), AssertionError, "uzsl"),   # нет записи в H/W
                         (dict(asp=(0.5625, np.nan, 1.0)), AssertionError, "нет H/W у 1"),
                         (dict(asp=(0.5625, 0.0, 1.0)), AssertionError, "нет H/W у 1")):
        put(**kw)
        with pytest.raises(err, match=msg):
            T_.records("uzsl", None, inp=True)
    (tmp_path / "pose.npz").unlink()
    with pytest.raises(FileNotFoundError):
        T_.records("uzsl", None, inp=True)


def test_e2_uzsl_elbow_check():
    """к3 0047 разд. 2 (б): uzsohn_pose.elbow_check — локоть ближе к запястью своей кисти (медиана по записям, кадры с обеими
    кистями и локтем); поза, отражённая относительно кистей (локти Л и П местами), — громкий отказ."""
    import pytest
    _m13()
    import uzsohn_pose
    rng = np.random.default_rng(0)
    off = np.array([0, 30, 70])
    sx = np.full((70, sohn.NUM_NODES, 2), np.nan, np.float32)
    wl, wr = rng.uniform(0.6, 0.7, (70, 2)), rng.uniform(0.3, 0.4, (70, 2))
    sx[:, sohn.LH_LOC[0]], sx[:, sohn.RH_LOC[0]] = wl, wr
    sx[10:20, sohn.RH_LOC[0]] = np.nan                    # нет правой кисти: кадры не считаются (иначе медиана NaN)
    pose = np.full((70, 4, 2), np.nan, np.float32)
    pose[:, 2], pose[:, 3] = wl + 0.05, wr - 0.05
    pose[40:45, 2] = np.nan                               # нет локтя Л
    e = uzsohn_pose.elbow_check(pose, sx, off)
    assert e["L"]["records"] == e["R"]["records"] == 2 and all(e[k]["own"] < e[k]["other"] for k in "LR")
    with pytest.raises(AssertionError, match="зеркальность"):
        uzsohn_pose.elbow_check(pose[:, [0, 1, 3, 2]], sx, off)


def test_e2_uzsl_pose_cover_real():
    """Покрытие корпуса на настоящих кэшах (только ПК; поправка 4, 22.10 п. 1; к1 0147, к3 0047 разд. 2): records (inp=True) отдаёт
    все записи cache/M13/uzsl.npz с позой и H/W (отказы — в records: (а) T позы = T кэша uzsl у каждой записи, H/W есть); каждая
    запись фолдов uzsl_loso (обучение, валидация и тест — в том числе вне теста ALL-UZ, П21) есть в кэше; (б) зеркальность; у каждой
    записи поза найдена хоть в одном кадре (к1 0147: «не заменяется молча» — поза из одних NaN дала бы u01a нули). Пропуск — только
    не на ПК (нет кэша M13 корпуса): на ПК без позы, H/W или разбиения — провал, селфтест цепочки Э2 не проходит."""
    import pytest
    T_ = _m13()
    if not (T_.m13_build.OUT / "uzsl.npz").is_file():
        pytest.skip("нет кэша корпуса (данные только на ПК)")
    for q in (T_.POSE_NPZ["uzsl"], T_.ASPECT_NPZ["uzsl"], T_.SPLIT["uzsl"]):
        assert q.is_file(), f"нет {q} (поза — scripts/uzsohn_pose.py uzsl): UzSohn в Э1 на корпусе не пойдёт"
    import uzsohn_pose
    recs, _, clips, _ = T_.records("uzsl", None, inp=True)
    ids = {c["sample_id"] for c in clips}
    assert len(recs) == len(clips) == len(ids) == len(recs.aspect) and recs.extra is not None
    fin = np.isfinite(recs.extra[:, :, 0]).any(1).astype(int)
    assert np.add.reduceat(fin, recs.off[:-1]).min() > 0, "запись корпуса без позы во всех кадрах"
    for f in json.loads(T_.SPLIT["uzsl"].read_text())["folds"].values():
        assert set(f["train"]) | set(f["val"]) | set(f["test"]) <= ids
    e = uzsohn_pose.elbow_check(recs.extra, recs.xy, recs.off)
    assert all(e[k]["own"] < e[k]["other"] for k in "LR")


def test_e2_uzsohn_pose_rebuild_equals_cache(tmp_path, monkeypatch):
    """uzsohn_pose.real_sb: пересборка = кэш побайтно (только ПК) — bukva (путь slovo/bukva после правки uzsl бит в бит прежний) и
    uzsl (кэш позы корпуса собран этим кодом)."""
    import pytest
    _m13()
    import uzsohn_pose as P
    monkeypatch.setattr(P, "OUT", tmp_path)
    for n in ("bukva", "uzsl"):
        ref = P.ROOT / f"cache/UZSOHN/{n}_pose.npz"
        if not (P.ROOT / f"cache/M13/{n}.npz").is_file():
            pytest.skip(f"нет кэша M13 {n} (только ПК)")
        assert ref.is_file(), f"нет {ref} (на ПК — провал, не пропуск)"
        P.real_sb(n)
        assert (tmp_path / f"{n}_pose.npz").read_bytes() == ref.read_bytes(), n


def test_e2_part_tokens_ms_per_record():
    """uzsohn_sel.ms_per_record (цена записи, 22.10 пп. 2, 5) строит сеть прогона с № 2: tokens в SohnNet, маска частей в конце входа
    (как AugSet); без № 2 вход прежний."""
    _m13()
    import uzsohn_sel
    n = torch.get_num_threads()
    try:
        for tok in ((), ("u01b",), ("u01a", "u04", "u01b")):
            assert uzsohn_sel.ms_per_record({"part_tokens": True}, 33, 16, n=1, tokens=tok) > 0
    finally:
        torch.set_num_threads(n)


# Тесты рецензента (проверка кода № 2–4, Workflow wf_fdda4e1c-bed): закрывают 8 мутаций, которые прежние тесты пропускали.
def test_x_part_tokens_mpk_formula_and_init():
    """№ 2 = механизм токенов model.py: Linear → GELU (точный) → Linear, part_emb и fuse_q ~ randn·0,02, оценка / √192;
    часть есть в кадре, если есть хоть одна её точка."""
    import torch.nn.functional as F
    tok = ("u04", "u01b")
    torch.manual_seed(0)
    pt = sohn.PartTokens(tok, 192)
    assert all([type(l) for l in s] == [torch.nn.Linear, torch.nn.GELU, torch.nn.Linear] and s[1].approximate == "none"
               for s in pt.mlp)
    assert abs(float(pt.part_emb.std()) - 0.02) < 0.004 and abs(float(pt.fuse_q.std()) - 0.02) < 0.005
    x = _rec122(T=12, seed=3)
    x[4, sohn.LH_LOC[1:]] = np.nan                                     # у кисти Л осталась одна точка
    assert sohn.part_mask(x, tok)[4, 0] == 1
    xt = torch.from_numpy(_feat2(x, tok))[None]
    cols = sohn.part_cols(tok)
    with torch.no_grad():
        t = torch.stack([s[2](F.gelu(s[0](xt[..., c]))) + pt.part_emb[i] for i, (s, c) in enumerate(zip(pt.mlp, cols))], 2)
        a = torch.softmax((pt.fuse_k(t) @ pt.fuse_q / 192 ** 0.5).masked_fill(xt[..., -3:] <= 0, -1e4), 2)
        assert torch.allclose(pt(xt), (a[..., None] * t).sum(2), atol=1e-6)


def _tiny_run_inp(mod, monkeypatch, out, *extra):
    """_tiny_run с позой и H/W в записях (вход preprocess_u, --set sb)."""
    def records(set_, fold, pose=False, inp=False):
        rng = np.random.default_rng(0)
        off = np.concatenate([[0], np.cumsum(rng.integers(8, 40, 96))])
        xy = rng.uniform(0.2, 0.8, (off[-1], sohn.NUM_NODES_POSE, 2)).astype(np.float32)
        clips = [{"sample_id": f"s{i}", "signer_id": f"p{i % 6}", "gloss": f"bukva:g{i % 4}"} for i in range(96)]
        r = mod.Recs(xy[:, :118].copy(), np.zeros((off[-1], 4), bool), off, xy[:, 118:].copy() if (pose or inp) else None,
                     np.full(96, 0.5625, np.float32) if inp else None)
        return r, [c["gloss"] for c in clips], clips, (list(range(64)), list(range(64, 80)), [])
    monkeypatch.setattr(mod, "records", records)
    for k, v in (("batch_size", 64), ("awp_start_epoch", 1), ("dropout_start_epoch", 2)):
        monkeypatch.setitem(sohn.CFG, k, v)
    monkeypatch.setenv("WEEKEND_GATE_NOW", "2026-11-10 10:00")
    mod.main(["--set", "sb", "--seed", "1", "--epochs", "4", "--max-steps", "3", "--workers", "1", "--out", str(out), *extra])
    return out


def test_x_part_tokens_m13_loop(tmp_path, monkeypatch):
    """№ 2 через m13_train.main: --variant 9 без входа и с --input u01b (сеть с tokens, маска в AugSet)."""
    T_ = _m13()
    for d in (_tiny_run(T_, monkeypatch, tmp_path / "plain", "--variant", "9"),
              _tiny_run_inp(T_, monkeypatch, tmp_path / "u01b", "--input", "u01b", "--variant", "9")):
        m = json.loads((d / "metrics.json").read_text())
        sd = torch.load(d / "last.pt")["model"]
        assert m["flags"]["part_tokens"] and m["variant"] == [9] and "stem.weight" not in sd and "tok.part_emb" in sd, d


def test_x_ema_every_step_not_every_epoch(tmp_path, monkeypatch):
    """№ 3: EMA обновляется на КАЖДОМ шаге — при 2 шагах на эпоху (пакет 32 = 8 × 4) n_averaged = числу шагов."""
    T_ = _m13()
    made = []

    class Spy(torch.optim.swa_utils.AveragedModel):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    monkeypatch.setattr(torch.optim.swa_utils, "AveragedModel", Spy)
    monkeypatch.setitem(sohn.CFG, "batch_size", 32)
    for k, v in (("awp_start_epoch", 1), ("dropout_start_epoch", 2)):
        monkeypatch.setitem(sohn.CFG, k, v)
    def records(set_, fold, pose=False, inp=False):
        rng = np.random.default_rng(0)
        off = np.concatenate([[0], np.cumsum(rng.integers(8, 40, 96))])
        xy = rng.uniform(0.2, 0.8, (off[-1], sohn.NUM_NODES, 2)).astype(np.float32)
        clips = [{"sample_id": f"s{i}", "signer_id": f"p{i % 6}", "gloss": f"g{i % 4}"} for i in range(96)]
        return (T_.Recs(xy, np.zeros((off[-1], 4), bool), off), [c["gloss"] for c in clips], clips,
                (list(range(64)), list(range(64, 80)), list(range(80, 96))))
    monkeypatch.setattr(T_, "records", records)
    monkeypatch.setenv("WEEKEND_GATE_NOW", "2026-11-10 10:00")
    T_.main(["--set", "bukva", "--fold", "fold1", "--seed", "1", "--epochs", "4", "--max-steps", "5", "--workers", "1",
             "--out", str(tmp_path / "ema"), "--ema"])
    m = json.loads((tmp_path / "ema" / "metrics.json").read_text())
    (ema,) = made
    assert m["steps_per_epoch"] == 2 and m["steps_run"] == 5 and int(ema.n_averaged) == 5


def test_e2_long_tail_cos_head_dropout_after_norm():
    """№ 4, вариант (Б) (0163; сводка дебатов UzSohn, разд. 3.1, К-3): LateDropout(0,8) — после нормировки признака, поэтому логит
    при обучении в среднем равен логиту оценки. При dropout до нормировки он был ≈ √0,2 = 0,447 от него (потолок p при s = 16 и
    1 001 классе — 0,56)."""
    torch.manual_seed(0)
    m = sohn.SohnNet(5, cos_head=True)
    f = torch.nn.functional.silu(torch.randn(1, 384) * 1.5)
    with torch.no_grad():
        m.classifier.weight[0] = f[0]                                   # прототип класса 0 = признак: на оценке логит = s
    m.features = lambda x, mk: f.expand(4000, -1)
    m.late_dropout_on = True
    with torch.no_grad():
        ev = m.eval()(None, None)[0]
        tr = m.train()(None, None).mean(0)
    assert abs(float(ev[0]) - 16.0) < 1e-4 and abs(float(tr[0] / ev[0]) - 1) < 0.03, (ev, tr)


# ---------------------------------------------------------------- Э2 турнира: --val-only (поправка 4, 22.8, 22.10 п. 1)
OUT_TEST = {"predictions.csv", "predictions_best.csv", "predictions_last.csv", "probs.npz", "logits.npz"}   # выходы оценки режима fold
OUT_RUN = {"best.pt", "last.pt", "log.csv", "metrics.json", "labels.json"}


def test_e2_val_only_m13_loop(tmp_path, monkeypatch, capsys):
    """--val-only на синтетике _tiny_run (валидация — записи 64…79, тест — 80…95). (а) Без флага main = main master бит в бит: набор
    файлов, байты CSV и labels.json, массивы npz, веса, log.csv (без времени), значения metrics.json (без времени и ключей ветки: ema,
    balanced, флаг part_tokens), последняя строка вывода (без шаг/с). (б) С флагом обучение то же (веса и log.csv = без флага); predict
    — только на валидации (тест не предсказывается); выходы оценки — только *_val, по записям валидации; top1, top1_best, top1_last —
    точность на валидации (= val_top1 лучшей и последней эпохи в log.csv); "score_on": "val" — в metrics.json и в последней строке
    вывода (её печатает цепочка)."""
    import csv
    T_, base = _m13(), _sohn_at(MASTER_E2, "scripts/m13_train.py")
    seen, line = [], {}
    pred0 = T_.predict
    monkeypatch.setattr(T_, "predict", lambda model, recs, labels, idx, *a: (seen.append(list(idx)), pred0(model, recs, labels, idx, *a))[1])
    for name, mod, extra in (("master", base, ()), ("new", T_, ()), ("val", T_, ("--val-only",))):
        seen.clear()
        _tiny_run(mod, monkeypatch, tmp_path / name, *extra)
        line[name] = json.loads(capsys.readouterr().out.splitlines()[-1])
    a, b, c = (tmp_path / n for n in line)
    files = lambda d: {p.name for p in d.iterdir()}
    log = lambda d: [r[:-1] for r in csv.reader(open(d / "log.csv"))]       # без sec

    def same(f, x, y):   # npz и .pt — по массивам (в zip — время записи)
        if f.endswith(".npz"):
            zx, zy = np.load(x / f), np.load(y / f)
            return zx.files == zy.files and all(np.array_equal(zx[k], zy[k]) for k in zx.files)
        if f.endswith(".pt"):
            sx, sy = (torch.load(d / f)["model"] for d in (x, y))
            return list(sx) == list(sy) and all(torch.equal(sx[k], sy[k]) for k in sx)
        if f == "log.csv":
            return log(x) == log(y)
        return (x / f).read_bytes() == (y / f).read_bytes()
    assert files(a) == files(b) == OUT_RUN | OUT_TEST
    for f in files(a) - {"metrics.json"}:
        assert same(f, a, b), f
    ma, mb, mc = (json.loads((d / "metrics.json").read_text()) for d in (a, b, c))
    t = {"train_sec", "steps_per_sec", "total_sec"}
    assert {k: v for k, v in mb.items() if k not in t | {"ema", "balanced"}} == \
        {k: v for k, v in ma.items() if k not in t} | {"flags": ma["flags"] | {"part_tokens": False}}
    assert {k: v for k, v in line["new"].items() if k != "steps_per_sec"} == {k: v for k, v in line["master"].items() if k != "steps_per_sec"}
    assert files(c) == OUT_RUN | {f.replace(".", "_val.") for f in OUT_TEST}
    for f in ("best.pt", "last.pt", "labels.json", "log.csv"):
        assert same(f, b, c), f
    assert seen == [list(range(64, 80))] * 5                                # val × 3 эпохи, last и best — тест ни разу
    with open(c / "predictions_val.csv", newline="", encoding="utf-8") as fh:
        pr = list(csv.DictReader(fh))
    z, p = np.load(c / "logits_val.npz"), np.load(c / "probs_val.npz")
    assert [r["sample_id"] for r in pr] == list(z["sample_ids"]) == list(p["ids"]) == [f"s{i}" for i in range(64, 80)]
    ep = {int(r[0]): float(r[4]) for r in log(c)[1:]}                      # эпоха → val_top1
    assert mc["score_on"] == "val" and "score_on" not in mb
    assert mc["top1"] == mc["top1_best"] == ep[mc["best_epoch"]] == float((z["logits"].argmax(1) == z["labels"]).mean()) \
        == np.mean([int(r["correct"]) for r in pr])
    assert mc["top1_last"] == ep[3] == float((z["last"].argmax(1) == z["labels"]).mean())
    assert line["val"] == {k: mc[k] for k in ("tag", "fold", "seed", "top1", "score_on", "best_epoch", "steps", "steps_per_sec")}


def test_e2_val_only_guards(tmp_path, monkeypatch):
    """22.10 п. 1 (проверка ред. 3): тег uzsohn_e2_* — только с --val-only, uzsohn_e1_* — без него; --val-only вне режима fold
    (корпус, ALL-UZ: валидация в обучении) — отказ. Отказ — до данных, замка и каталога прогона. План с флагом: оценка — записи
    валидации; голова — классы фолда, как без флага (класс только теста — тоже)."""
    import pytest
    T_ = _m13()
    seen = []

    class Recs(list):   # плану нужна только длина записей
        pass

    def records(set_, fold, pose=False, inp=False):
        seen.append(set_)
        g = [f"g{i % 4}" for i in range(95)] + ["g_test"]
        return Recs(range(96)), g, [{"sample_id": f"s{i}", "gloss": x} for i, x in enumerate(g)], \
            (list(range(64)), list(range(64, 80)), list(range(80, 96)))
    monkeypatch.setattr(T_, "records", records)
    monkeypatch.setitem(sohn.CFG, "batch_size", 64)
    run = lambda out, *x: T_.main(["--fold", "fold1", "--seed", "48", "--plan-only", "--out", str(tmp_path / out), *x])
    for x, msg in ((("--set", "slovo", "--tag", "uzsohn_e2_slovo_v0"), "только с --val-only"),
                   (("--set", "bukva", "--tag", "uzsohn_e2_bukva_in_u01b-r2"), "только с --val-only"),
                   (("--set", "slovo", "--tag", "uzsohn_e1_slovo", "--val-only"), "без --val-only"),
                   (("--set", "uzsl", "--val-only"), "режим fold"),
                   (("--set", "alluz", "--tag", "uzsohn_e2_alluz_v0", "--val-only"), "режим fold")):
        with pytest.raises(AssertionError, match=msg):
            run("o", *x)
    assert not seen and not (tmp_path / "o").exists() and not list(tmp_path.glob("*.lock*"))
    p = run("e2", "--set", "slovo", "--tag", "uzsohn_e2_slovo_v0", "--val-only")
    q = run("e1", "--set", "slovo", "--tag", "uzsohn_e1_slovo")
    assert p["test_ids"] == [f"s{i}" for i in range(64, 80)] and q["test_ids"] == [f"s{i}" for i in range(80, 96)]
    assert p["n_classes"] == q["n_classes"] == 5 and seen == ["slovo", "slovo"]


# ---------------------------------------------------------------- Э2 турнира: отбор uzsohn_sel.py e2 (поправка 4, 22.3–22.7, 22.10 п. 2)
def _e2_sel(tmp_path, monkeypatch):
    """uzsohn_sel с RUNS, OUT, ROOT во временном каталоге; группы теста Slovo (splits/slovo_p5.json): a — 1, b — 2, c — 3."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import uzsohn_sel as S
    for k, v in (("RUNS", tmp_path / "runs"), ("OUT", tmp_path / "out"), ("ROOT", tmp_path)):
        monkeypatch.setattr(S, k, v)
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/slovo_p5.json").write_text(json.dumps({"groups": {"a": 0, "b": 1, "c": 2}}))
    return S


def _e2_put(S, suf, ok_a, ok_b, inp=(), extra=(), **over):
    """10 ячеек прогона --val-only (выходы *_val, metrics.json — ключи m13_train): в каждой исполнитель a — 90 записей (ok_a
    верных), b — 10 (ok_b); over — правка metrics.json, extra — лишние файлы в каталогах."""
    import csv
    for c in S.E2_CELLS:
        s, f = c.split("/")
        d = S.RUNS / f"uzsohn_e2_{s}_{suf}" / f / "seed48"
        d.mkdir(parents=True)
        r = [(f"{s}{i}", "a" if i < 90 else "b", int(i < ok_a or 90 <= i < 90 + ok_b)) for i in range(100)]
        with open(d / "predictions_val.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "sample_id", "signer_id", "gloss", "pred", "correct", "top5"])
            w.writerows([s, i, g, "x", "x" if ok else "y", ok, "x"] for i, g, ok in r)
        top1 = sum(x[2] for x in r) / len(r)
        u02 = {"train_examples": 600 * 512, "train_sohn_branch": 3072, "eval_records": 100, "eval_sohn_branch": 1}
        m = {"set": s, "fold": f, "seed": 48, "score_on": "val", "top1": top1, "top1_last": top1, "init": None, "input": list(inp),
             "variant": [], "flags": {"part_tokens": False, "cos_head": False}, "ema": False, "balanced": False, "steps": 600,
             "steps_run": 600, "limit_train": 0, "epochs": 300, "stop_epoch": None, "channels": sohn.input_channels(inp),
             "cfg": {"dim": 192, "batch_size": 512}, "params_keras_count": {"total": 1000 + len(s)},
             "u02_sohn_branch": u02 if {"u02s", "u02c"} & set(inp) else None}
        (d / "metrics.json").write_text(json.dumps(m | over))
        for n in ("predictions_best_val.csv", "predictions_last_val.csv", "probs_val.npz", "logits_val.npz", *extra):
            (d / n).touch()


def test_e2_sel_rule_micro_and_greedy(tmp_path, monkeypatch, capsys):
    """22.4: правило этапа 1 (judge) — Δ̄ = THR принят, Δ̄ = 1,008 нет, лучше у 6/10 да, у 5/10 нет; счёт ячейки — micro по записям
    predictions_val.csv: в примере micro +2,0 (принят), а macro по исполнителям −3,33 (правило по нему не приняло бы) — решает micro,
    macro только в печати. 22.3: CAND = текущая + рычаг шага (по metrics.json), текущая — итог прошлого шага; Δ̄ = +1,0 (одна
    запись из 100) < THR — не принят. Решение не перезаписывается."""
    import pytest
    S = _e2_sel(tmp_path, monkeypatch)
    z = {c: 0.0 for c in S.E2_CELLS}
    assert S.THR == max(1.0, S.DELTA) and S.judge(z, {c: S.THR for c in z})[3] and not S.judge(z, {c: 1.008 for c in z})[3]
    assert S.judge(z, {c: 3.0 if i < 6 else -1.0 for i, c in enumerate(z)})[3]          # +1,4, лучше у 6/10
    assert not S.judge(z, {c: 5.0 if i < 5 else -1.0 for i, c in enumerate(z)})[3]      # +2,0, лучше у 5/10
    _e2_put(S, "v0", 45, 5)                                       # micro 50,0; macro 50,0
    _e2_put(S, "in_u02s", 48, 4, ("u02s",), top1_last=0.3)       # micro 52,0 (+2,0); macro (53,33 + 40) / 2 = 46,67 (−3,33)
    with pytest.raises(SystemExit) as e:
        S.e2("v0", "in_u02s", "U02-1")
    assert e.value.code == 0 and json.loads(capsys.readouterr().out.splitlines()[-1])["accepted"]
    p = tmp_path / "out/decide_e2_U02-1.json"
    d = json.loads(p.read_text())
    assert d["accepted"] and d["micro"]["accepted"] and (d["micro"]["diff"], d["micro"]["better"]) == (2.0, "10/10")
    assert not d["macro_ref"]["accepted"] and (d["macro_ref"]["diff"], d["macro_ref"]["better"]) == (-3.333, "0/10")
    assert (d["last_ref"]["diff"], d["last_ref"]["accepted"]) == (-20.0, False)   # last.pt (top1_last 0,3) — печать, не решение
    assert (d["levers_current"], d["levers_candidate"]) == ([], ["u02s"])
    assert sorted(d["micro"]["per_cell"]) == sorted(S.E2_CELLS) and d["threshold"] == round(S.THR, 4)
    before = p.read_bytes()
    with pytest.raises(SystemExit, match="!!!.*не перезаписывается"):
        S.e2("v0", "in_u02s", "U02-1")
    assert p.read_bytes() == before
    with pytest.raises(AssertionError, match="поверх итога прошлого шага"):                # U02-1 принята → текущая in_u02s
        S.e2("v0", "in_u02s", "U02-2")
    _e2_put(S, "in_u02c", 49, 4, ("u02c",))                       # u02c поверх Sohn, а текущая — u02s
    with pytest.raises(AssertionError, match="22.3"):
        S.e2("in_u02s", "in_u02c", "U02-2")
    _e2_put(S, "in_u02s-u02c", 49, 4, ("u02s", "u02c"))           # micro 53,0: +1,0 < THR
    with pytest.raises(SystemExit) as e:
        S.e2("in_u02s", "in_u02s-u02c", "U02-2")
    d2 = json.loads((tmp_path / "out/decide_e2_U02-2.json").read_text())
    assert e.value.code == 10 and not d2["accepted"] and d2["micro"]["diff"] == 1.0 and d2["micro"]["better"] == "10/10"
    with pytest.raises(AssertionError, match="поверх итога прошлого шага"):                # U02-2 не принята → текущая in_u02s
        S.e2("in_u02s-u02c", "in_u01a", "U01a")
    with pytest.raises(ValueError):
        S.e2("v0", "in_x", "r9")
    assert sorted(f.name for f in (tmp_path / "out").iterdir()) == ["decide_e2_U02-1.json", "decide_e2_U02-2.json"]


def test_e2_sel_run_dirs_loud(tmp_path, monkeypatch):
    """22.10 п. 2: в каждом каталоге — "score_on": "val" и ни одного файла предсказаний без _val, иначе «!!!» и стоп (код ≠ 0);
    прогон пробы (--stop-epoch), с --init, с идеей 0107 кроме № 2 или с predictions_val.csv ≠ top1 — отказ; решение не пишется."""
    import pytest
    S = _e2_sel(tmp_path, monkeypatch)
    _e2_put(S, "v0", 45, 5)
    for suf, extra, over in (("t1", (), {"score_on": None}), ("t2", ("predictions.csv",), {}), ("t3", ("probs.npz",), {}),
                             ("t4", ("logits.npz",), {})):
        _e2_put(S, suf, 48, 4, ("u02s",), extra, **over)
        with pytest.raises(SystemExit, match="!!!") as e:
            S.e2("v0", suf, "U02-1")
        assert e.value.code != 0
    for suf, over in (("p1", {"stop_epoch": 17, "steps_run": 17}), ("p2", {"init": {"init_from": "x"}}), ("p3", {"variant": [3]}),
                      ("p4", {"top1": 0.9}), ("p5", {"seed": 99})):
        _e2_put(S, suf, 48, 4, ("u02s",), **over)
        with pytest.raises(AssertionError):
            S.e2("v0", suf, "U02-1")
    monkeypatch.setattr(S, "RUNS", tmp_path / "runs2")           # рычаг шага уже в «контроле» — плечо = текущая, не проба
    _e2_put(S, "v0", 45, 5, ("u02s",))
    _e2_put(S, "in_u02s", 48, 4, ("u02s",))
    with pytest.raises(AssertionError, match="22.3"):
        S.e2("v0", "in_u02s", "U02-1")
    assert not (tmp_path / "out").exists()


def test_e2_sel_step_and_data_guards(tmp_path, monkeypatch):
    """22.3: первый шаг — только поверх контроля v0; плечо = текущая + ровно рычаг шага (лишний рычаг — отказ). Данные: записи
    валидации плеча = записям текущей (подменён один sample_id, top1 тот же); metrics.json — своей ячейки (набор, фолд). Отказ —
    до записи решения (рецензия Э2: мутанты L06–L09)."""
    import csv
    import pytest
    S = _e2_sel(tmp_path, monkeypatch)

    def case(k, puts, args, msg=None, edit=None):
        monkeypatch.setattr(S, "RUNS", tmp_path / f"runs{k}")
        for p in puts:
            _e2_put(S, *p)
        if edit:
            edit(S.RUNS)
        with pytest.raises(AssertionError, match=msg):
            S.e2(*args)

    def swap_id(runs):
        p = runs / "uzsohn_e2_bukva_in_u02s/fold3/seed48/predictions_val.csv"
        rows = list(csv.reader(open(p, encoding="utf-8")))
        rows[1][1] = "chuzhaya_zapis"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)

    def meta(key, val):
        def f(runs):
            p = runs / "uzsohn_e2_slovo_in_u02s/fold2/seed48/metrics.json"
            p.write_text(json.dumps(json.loads(p.read_text()) | {key: val}))
        return f

    std = [("v0", 45, 5), ("in_u02s", 48, 4, ("u02s",))]
    case(1, [("in_u01a", 45, 5, ("u01a",)), ("in_u01a-u02s", 48, 4, ("u01a", "u02s"))], ("in_u01a", "in_u01a-u02s", "U02-1"),
         "поверх итога прошлого шага")
    case(2, [("v0", 45, 5), ("in_u02s-u01a", 48, 4, ("u02s", "u01a"))], ("v0", "in_u02s-u01a", "U02-1"), "22.3")
    case(3, std, ("v0", "in_u02s", "U02-1"), "записи валидации", swap_id)
    case(4, std, ("v0", "in_u02s", "U02-1"), None, meta("fold", "fold3"))
    case(5, std, ("v0", "in_u02s", "U02-1"), None, meta("set", "bukva"))
    assert not (tmp_path / "out").exists()


def test_e2_sel_code_note(tmp_path, monkeypatch):
    """Код 20 прогонов шага — в решении (code_note этапа 1): один коммит без dirty — без пометки; плечо с dirty — «ВНИМАНИЕ»
    (печать, решение не меняет; рецензия Э2: F5)."""
    import pytest
    S = _e2_sel(tmp_path, monkeypatch)
    g = {"commit": "a" * 40, "dirty": False}
    _e2_put(S, "v0", 45, 5, git_osnovnaya_model=g)
    _e2_put(S, "in_u02s", 48, 4, ("u02s",), git_osnovnaya_model=g)
    _e2_put(S, "in_u02s-u02c", 49, 4, ("u02s", "u02c"), git_osnovnaya_model=g | {"dirty": True})
    for cur, cand, step, rc in (("v0", "in_u02s", "U02-1", 0), ("in_u02s", "in_u02s-u02c", "U02-2", 10)):
        with pytest.raises(SystemExit) as e:
            S.e2(cur, cand, step)
        assert e.value.code == rc
    a, b = (json.loads((tmp_path / f"out/decide_e2_{s}.json").read_text())["code"] for s in ("U02-1", "U02-2"))
    assert a.startswith("код прогонов этапа (20): коммиты aaaaaaa;") and a.endswith("(dirty) — 0")
    assert b.startswith("**ВНИМАНИЕ:**") and b.endswith("(dirty) — 10")


def test_e2_sel_prints(tmp_path, monkeypatch):
    """Печать рядом с решением (на него не влияет): «без группы j» (22.7) — коды группы теста Slovo j убраны из валидации всех
    ячеек; разброс val top-1 M13 на лучшей эпохе (22.4: первая эпоха min val_loss; разница затравок 42–44 по среднему наборов >
    порога — пометка; затравка без всех 5 log.csv выпадает); доля ветки Sohn у u02*; параметры входа: stem или tok у № 2."""
    import csv
    import pytest
    S = _e2_sel(tmp_path, monkeypatch)
    for s in ("slovo", "bukva"):
        for k, v in zip(range(42, 47), (0.50, 0.505, 0.52, 0.51, 0.49)):
            for i in range(1, 6):
                (S.RUNS / s / f"fold{i}" / f"seed{k}").mkdir(parents=True)
                if (s, k, i) == ("bukva", 46, 5):
                    continue
                with open(S.RUNS / s / f"fold{i}" / f"seed{k}/log.csv", "w", newline="") as fh:   # эпоха 2 — первая с min val_loss
                    csv.writer(fh).writerows([["epoch", "step", "loss", "val_loss", "val_top1", "lr", "sec"], [1, 5, 3, 2.0, 0.1, 1, 1],
                                              [2, 10, 2, 1.0, v, 1, 2], [3, 15, 1, 1.0, 0.9, 1, 3]])
    _e2_put(S, "v0", 45, 5)
    _e2_put(S, "in_u02s", 48, 4, ("u02s",))
    with pytest.raises(SystemExit):
        S.e2("v0", "in_u02s", "U02-1")
    d = json.loads((tmp_path / "out/decide_e2_U02-1.json").read_text())
    wg = d["without_group"]                                       # без a: только b (50 → 40); без b: только a (+3,33); 3–5 — пусто
    assert (wg["1"]["diff"], wg["1"]["accepted"], wg["2"]["diff"], wg["2"]["accepted"]) == (-10.0, False, 3.333, True)
    assert all(wg[j]["diff"] == 2.0 and wg[j]["accepted"] for j in "345")
    assert "совпало у 4/5 групп" in d["without_group_line"] and "не совпало у групп 1 — " in d["without_group_line"]
    assert "«отбор не вложенный»" in d["without_group_line"]
    m = d["m13_seed_spread"]
    assert m["val_top1"]["slovo"] == {"42": 50.0, "43": 50.5, "44": 52.0, "45": 51.0, "46": 49.0} and "46" not in m["val_top1"]["bukva"]
    assert m["range"] == {"slovo": 3.0, "bukva": 2.0} and m["gap_42_44"] == 2.0 and m["note"] == "порог ниже шума затравок M13"
    assert "slovo: обучение 15360/1536000 (1.00 %), оценка 5/500" in d["u02_sohn_branch"] and "ВНИМАНИЕ" not in d["u02_sohn_branch"]
    assert d["params"]["v0"] == {"total": {"slovo": 1005, "bukva": 1005}, "params_stem": 708 * 192}
    assert d["params"]["in_u02s"]["params_stem"] == sohn.input_channels(("u02s",)) * 192
    for i in range(1, 6):                                         # 42–44 ближе порога — без пометки
        (S.RUNS / "slovo" / f"fold{i}" / "seed44/log.csv").write_text("epoch,step,loss,val_loss,val_top1,lr,sec\n1,5,1,1.0,0.505,1,1\n")
        (S.RUNS / "bukva" / f"fold{i}" / "seed44/log.csv").write_text("epoch,step,loss,val_loss,val_top1,lr,sec\n1,5,1,1.0,0.505,1,1\n")
    assert S.m13_spread()["gap_42_44"] == 0.5 and S.m13_spread()["note"] is None
    import shutil
    shutil.rmtree(S.RUNS / "slovo")
    assert S.m13_spread()["gap_42_44"] is None and S.m13_spread()["range"]["slovo"] is None


def test_e2_sel_tok_params_and_default_path(tmp_path, monkeypatch):
    """0163 разд. 6: params_stem у № 2 — параметры tok (PartTokens SohnNet прогона): +149 568 к stem при 3 токенах, +187 008 при 4
    (с U01a), как в 0163; без № 2 — прежнее выражение. Путь по умолчанию: report2 (этап 2) — бит в бит uzsohn_sel master."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import uzsohn_sel as S
    m = {"cfg": {"dim": 192}, "flags": {"part_tokens": True}}
    for tok, add in (((), 149_568), (("u02s", "u01b"), 149_568), (("u01a", "u04"), 187_008)):
        net = sohn.SohnNet(33, channels=sohn.input_channels(tok), tokens=tok, part_tokens=True)
        k = sum(p.numel() for p in net.tok.parameters())
        assert S.params_stem(m | {"input": list(tok)}) == k == sohn.input_channels(tok) * 192 + add
    for x in ({"cfg": {"dim": 192}}, {"cfg": {"dim": 192}, "channels": 1266}, {"cfg": {"dim": 384}, "flags": {"pose": True}},
              {"cfg": {"dim": 192}, "channels": 792, "flags": {"part_tokens": False}}):
        assert S.params_stem(x) == x.get("channels", 708) * x["cfg"]["dim"]
    M, out = _sohn_at(MASTER_E2, "scripts/uzsohn_sel.py"), {}
    for name, mod in (("master", M), ("new", S)):
        monkeypatch.setattr(mod, "ms_per_record", lambda *a, **k: 1.0)   # время — не код
        monkeypatch.setitem(sys.modules, "uzsohn_sel", mod)
        (tmp_path / name).mkdir()
        test_stage2_report2(tmp_path / name, monkeypatch)
        out[name] = [(tmp_path / name / p).read_bytes() for p in ("reports/UZSOHN_stage2.md", "out/stage2.json")]
    assert out["master"] == out["new"]
