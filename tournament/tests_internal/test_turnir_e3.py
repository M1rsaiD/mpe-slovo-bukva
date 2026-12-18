"""Пары Э3 (к1 0172): параметры — из предрег. (П6: 95 %, macro, BOOT; толпа = строка ens_mixed сводки; Sohn×N при «≡»);
Δ пары = разность top-1 соответствующих строк сводки. Только ЦП и синтетика.
CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_turnir_e3.py"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pytest

OM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OM / "scripts"))
import turnir_eval as te  # noqa: E402

K, PER = 10, 12
SIG = [f"s{k:02d}" for k in range(8)]
SKILL = {"A1": 1.6, "A2": 1.5, "MPK_large": 1.7, "ST-GCN": 1.4, "SL-GCN": 1.9, "Sohn": 2.3}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e3")
    mp = pytest.MonkeyPatch()
    mp.setattr(te, "PRED", tmp / "preds")
    mp.setattr(te, "OUT", tmp)
    mp.setattr(te, "e2_state", lambda: ("≡", "ничего не принято"))
    rng = np.random.default_rng(7)
    cls = np.array([f"c{k}" for k in range(K)])
    for ds, folds in (("Slovo", ["fold1", "fold2"]), ("UzSL", SIG)):
        ids = np.array([f"{ds}{i:04d}" for i in range(len(SIG) * PER)])
        sg = np.repeat(SIG, PER)
        y = rng.integers(0, K, len(ids))
        fold_of = sg if ds == "UzSL" else np.array(folds)[np.arange(len(ids)) % 2]
        for name, sk in SKILL.items():
            cond = "transfer" if ds == "UzSL" else "scratch"
            for s in range(5):
                if ds == "UzSL" and name == "A1" and s == 4:
                    fl = [f for f in folds if f != "s03"]  # отбракован (s03, затравка 4): kmin A1 = 4 → N = 5 нет
                else:
                    fl = folds
                for f in fl:
                    k = fold_of == f
                    lg = rng.normal(0, 1, (k.sum(), K))
                    lg[np.arange(k.sum()), y[k]] += sk
                    lv = rng.normal(0, 1, (k.sum(), K))
                    lv[np.arange(k.sum()), y[k]] += sk
                    both = ds == "Slovo"
                    te.save(te.PRED / ds / name / te.MAIN_RECIPE.get(name, "native") / cond / f"{f}__seed{s}.npz",
                            ids=np.concatenate([ids[k], np.char.add("v", ids[k])]) if both else ids[k],
                            probs=te.softmax16(np.concatenate([lg, lv]) if both else lg), classes=cls,
                            signer=np.concatenate([sg[k]] * (2 if both else 1)), gloss=np.concatenate([cls[y[k]]] * (2 if both else 1)),
                            role=np.array(["test"] * k.sum() + (["val"] * k.sum() if both else [])), run="синтетика")
    te.summary(0.99)
    md = te.e3_md()
    rows = list(csv.DictReader(open(tmp / "turnir_summary.csv", encoding="utf-8")))
    yield md, rows
    mp.undo()


def top1(rows, ds, model, kind, N):
    r = [x for x in rows if (x["dataset"], x["model"], x["kind"], x["members"]) == (ds, model, kind, str(N))
         and x["condition"] == ("transfer" if ds == "UzSL" else "scratch")]
    assert len(r) == 1, (ds, model, kind, N, r)
    return float(r[0]["top1"])


def delta(md, ds, name):
    m = re.search(rf"^\| {ds} \| {re.escape(name)}[^|]* \| ([+-]\d+\.\d\d) \|", md, re.M)
    assert m, (ds, name)
    return float(m.group(1))


def test_level_and_both_datasets(built):
    md, _ = built
    assert te.E3_LEVEL == 0.95 and "ДИ 95 %" in md  # П6: Э3 — справочно, 95 % (заменяет 99,85 % разд. 4)
    assert md.count("| Slovo | ") > 15 and md.count("| UzSL | ") > 15


def test_homo_pairs_equal_summary_rows(built):
    md, rows = built
    for a, b in (("SL-GCN", "Sohn"), ("A2", "MPK_large"), ("ST-GCN", "Sohn")):
        for ds in ("Slovo", "UzSL"):
            d = top1(rows, ds, a, "ens_homo", 5) - top1(rows, ds, b, "ens_homo", 5)
            assert abs(delta(md, ds, f"{a}×5 − {b}×5") - d) < 0.006, (a, b, ds)


def test_mixed_equals_summary_crowd(built):
    md, rows = built
    for ds in ("Slovo", "UzSL"):
        for N in (3, 5):
            crowd = [x for x in rows if x["dataset"] == ds and x["kind"] == "ens_mixed" and x["members"] == str(N)
                     and not x["model"].startswith("Sohn×")]
            assert len(crowd) == 1
            name = crowd[0]["model"]
            assert f"наша толпа N = {N} [{name};" in md  # тот же состав, что в сводке (к1 0172)
            d = float(crowd[0]["top1"]) - top1(rows, ds, f"Sohn×{N}", "ens_mixed", N)
            assert abs(delta(md, ds, f"наша толпа N = {N}") - d) < 0.006


def test_drop_gives_no_row_and_n4(built):
    md, rows = built
    assert re.search(r"\| UzSL \| A1×5 − A2×5 \| нет: .*kmin A1 4", md)
    assert "| Slovo | A1×5 − A2×5 | " in md and "при N = 4 на обоих наборах" in md
    d = top1(rows, "UzSL", "A1", "ens_homo", 4) - top1(rows, "UzSL", "A2", "ens_homo", 4)
    assert abs(delta(md, "UzSL", "A1×4 − A2×4") - d) < 0.006


def test_pair_is_stand_paired():
    ca, cb, sg = np.array([1., 1, 0, 1]), np.array([0., 1, 0, 0]), np.array(["s1", "s1", "s2", "s2"])
    ver = {}
    row = te.e3_rows("Slovo", "x − y", "x", "y", ca, cb, sg, ver)[0]
    r = te.paired(ca, cb, sg, 0.95, "Slovo", True)
    assert f"{r['delta']:+.2f} | [{r['lo']:+.2f}; {r['hi']:+.2f}]" in row and ver == {"x − y": {"Slovo": te.verdict(r["lo"], r["hi"])}}


def test_cost_budgets(built):
    md, _ = built
    assert "## Равная стоимость" in md  # цены в синтетике нет → строк нет, но раздел и счёт строк без цены — есть


def test_both_absent_is_not_undetermined(built):
    md, _ = built
    assert "| A1×5 − A2×5 | " in md and re.search(r"^\| A1×5 − A2×5 \| [^|]+ \| — \| нет \(П1\) \|$", md, re.M)


def test_n4_is_exploratory_not_in_both(built):
    md, _ = built  # В1 (а): раздел N = 4 — без «оба»
    both = md.split("## Оба набора")[1].split("## Равная")[0]
    assert "×4" not in both and "вне предрегистрации" in md
