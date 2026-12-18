"""Отбраковка при выгрузке (П1; к3 0063, к1 0165 У1/Э3, к2 0190): прогон (фолд, затравка) без файла убирает затравку в своём
фолде, а не исполнителя. Без отбраковки — бит в бит со стендом 4fbb9a9. Только ЦП и синтетика.
CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_turnir_otbrakovka.py"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

OM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OM / "scripts"))
import turnir_eval as te  # noqa: E402

CLS = np.array([f"g{k}" for k in range(12)])
SIG = [f"S{k:02d}" for k in range(1, 11)] + ["other"]
PER = 30


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    p = tmp_path_factory.mktemp("old") / "turnir_eval_4fbb9a9.py"
    p.write_bytes(subprocess.run(["git", "-C", str(OM), "show", "4fbb9a9:scripts/turnir_eval.py"], capture_output=True, check=True).stdout)
    spec = importlib.util.spec_from_file_location("turnir_eval_old", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model(seed, drop=(), seeds=range(5)):
    """LOSO: фолд = исполнитель; drop — отбракованные (исполнитель, затравка)."""
    rng = np.random.default_rng(seed)
    gl = {s: CLS[np.random.default_rng(SIG.index(s)).integers(0, len(CLS), PER)] for s in SIG}
    parts = {}
    for k in seeds:
        q = [(s, np.array([f"{s}_{i}" for i in range(PER)]), rng.random((PER, len(CLS))).astype(np.float16)) for s in SIG if (s, k) not in drop]
        ids = np.concatenate([x[1] for x in q])
        o = np.argsort(ids)
        parts[k] = dict(ids=ids[o], probs=np.concatenate([x[2] for x in q])[o], classes=CLS,
                        signer=np.concatenate([np.full(PER, x[0]) for x in q])[o], gloss=np.concatenate([gl[x[0]] for x in q])[o])
    return parts


DROP = {("S03", 2), ("S07", 4), ("S07", 1)}


def test_bit_for_bit_without_drop(old):
    a, b = model(1), model(2)
    for f in (te, old):
        assert f.align([a, b])[0].tolist() == old.align([a, b])[0].tolist()
    ids, sg, gl = te.align([a, b])
    for N in (1, 2, 5):
        assert np.array_equal(te.correct_ens(a, N, ids, gl), old.correct_ens(a, N, ids, gl))
    for cb in ((1, 2), (3, 0), (2, 3)):
        assert np.array_equal(te.correct_mixed([a, b], cb, ids, gl), old.correct_mixed([a, b], cb, ids, gl))
    for N in (3, 5):
        x, y = te.correct_mixed_nested([a, b], ["a", "b"], N, ids, gl, sg), old.correct_mixed_nested([a, b], ["a", "b"], N, ids, gl, sg)
        assert np.array_equal(x[0], y[0]) and x[1] == y[1]
    assert te.kmin(a, ids) == 5 and te.first_k(a, ids, 5).keys() == a.keys()


def test_drop_keeps_signers(old):
    a, b = model(1), model(2, DROP)
    assert len(set(old.align([a, b])[1]) - {"other"}) == 8  # ошибка, найденная к3 0063
    ids, sg, gl = te.align([a, b])
    assert len(set(sg) - {"other"}) == 10 and len(ids) == len(SIG) * PER
    assert te.paired(te.correct_ens(a, 1, ids, gl), te.correct_ens(b, 1, ids, gl), sg, 0.95, "UzSL", True, 200)["n_signers"] == 10
    assert te.kmin(b, ids) == 3


def test_correct_ens_per_fold_seeds():
    b = model(2, DROP)
    ids, sg, gl = te.align([b])
    c = te.correct_ens(b, 1, ids, gl)
    for s in SIG:  # среднее по затравкам, что есть у фолда
        r = sg == s
        have = [k for k in range(5) if (s, k) not in DROP]
        hit = [CLS[b[k]["probs"][np.searchsorted(b[k]["ids"], ids[r])].astype(np.float32).argmax(1)] == gl[r] for k in have]
        assert np.allclose(c[r], np.mean(hit, 0))
    assert np.isnan(te.correct_ens(b, 4, ids, gl)[sg == "S07"]).all() and not np.isnan(te.correct_ens(b, 3, ids, gl)).any()


def test_first_k_equal_k():
    b = model(2, DROP)
    ids, sg, gl = te.align([b])
    e = te.first_k(b, ids, 3)
    assert (te.avail(e, ids).sum(0) == 3).all()
    assert set(e[0]["ids"]) == set(ids)  # затравка 0 есть у всех — она первая
    assert 4 not in e and not np.isin(ids[sg == "S01"], e[3]["ids"]).any()  # первые 3 затравки фолда: у S01 — 0–2, у S07 — 0, 2, 3


def test_mixed_with_drop():
    a, b = model(1), model(2, DROP)
    ids, sg, gl = te.align([a, b])
    c = te.correct_mixed([a, b], (2, 3), ids, gl)
    assert not np.isnan(c).any() and len(c) == len(ids)
    x, name = te.correct_mixed_nested([a, b], ["a", "b"], 5, ids, gl, sg)
    assert x is not None and len(set(sg)) == 11


def test_probs_on_rejects_missing():
    b = model(2, DROP)
    with pytest.raises(AssertionError, match="не у этой затравки"):
        te.probs_on(b[2], np.array(["S03_0"]), CLS)


def test_guards(tmp_path, monkeypatch):
    """Условия слияния (к1 0168, к3 0065): NaN, состав больше затравок (C4), фолд без затравок (C3) — стоп, а не молча."""
    b = model(2, DROP)
    ids, sg, gl = te.align([b])
    with pytest.raises(AssertionError, match="NaN"):
        te.per_signer(te.correct_ens(b, 4, ids, gl), sg)
    with pytest.raises(AssertionError, match="C4"):
        te.correct_mixed([model(1), b], (0, 4), ids, gl)
    for cell, folds in (("A/native/scratch", ("f1", "f2")), ("B/native/scratch", ("f1",))):
        d = tmp_path / "X" / cell
        d.mkdir(parents=True)
        for f in folds:
            np.savez(d / f"{f}__seed0.npz", role=np.array(["test"]))
    monkeypatch.setattr(te, "PRED", tmp_path)
    with pytest.raises(AssertionError, match="наборы фолдов"):
        te.same_folds("X")
    np.savez(tmp_path / "X/B/native/scratch/f2__seed0.npz", role=np.array(["val"]))  # без теста — не в счёт
    with pytest.raises(AssertionError, match="наборы фолдов"):
        te.same_folds("X")
    np.savez(tmp_path / "X/B/native/scratch/f2__seed0.npz", role=np.array(["test"]))
    te.same_folds("X")


def test_m10_tolerance_in_whole_records():
    """2 записи из 118 — в допуске (в дробных было 2,0000000000000013 > 2 → 7 прогонов отбракованы зря); 3 — нет."""
    import m10_cache
    assert (45 / 118 - 47 / 118) * 118 != 2 and m10_cache.within_tol(45 / 118, 47 / 118, 118)
    assert not m10_cache.within_tol(44 / 118, 47 / 118, 118)
    assert m10_cache.within_tol(548 / 1095, 551 / 1095, 1095) and not m10_cache.within_tol(548 / 1095, 554 / 1095, 1095)
    with pytest.raises(AssertionError, match="не кратна"):  # страж к3 0075: опорное с 4 знаками (47,40 из 118) — отказ, не «проходит»
        m10_cache.within_tol(45 / 118, 0.4017, 118)
