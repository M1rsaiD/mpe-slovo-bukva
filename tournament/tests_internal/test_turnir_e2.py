"""Поправка 4 к предрег. турнира (22.7, 22.8, 22.10 п. 5, П23, П25): стенд turnir_eval (ячейки и строки UzSohn, печать 22.7 (Б),
строка Э3, ворота заморозки), turnir_cost (UzSohn по metrics.json прогона) и turnir_train (UzSohn не планируется); цепочка Э2
scripts/turnir_e2_chain.sh (22.1, 22.10 п. 3) — с подменёнными командами. Только ЦП и синтетика во временных каталогах (runs/** не
читается); прежнее поведение — бит в бит со стендом master f6a5a72 (git show).
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:../uzsign_e1/src python -m pytest -q tests/test_turnir_e2.py"""
import inspect
import csv
import hashlib
import importlib.util
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

OM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OM / "scripts"))
import turnir_eval as te  # noqa: E402

BASE = "f6a5a72"  # master до поправки 4: этот стенд зовёт идущая цепочка турнира (turnir_e1_chain.sh, строки 51, 67–69)
PRE_G3 = "84eaf0b"  # ветка инструментов до порта группы 3 (П28–П33): план групп 1 и 2 — бит в бит с ней
K, REC = 6, 6
CLS = np.array([f"c{k}" for k in range(K)])
SIG = [f"S{k:02d}" for k in range(1, 11)]  # тест Slovo (по 2 на фолд) и исполнители LOSO корпуса
FOLDS_P = [f"fold{k}" for k in range(1, 6)]
OUTSIDE = {"S02", "S04", "S06", "S07", "S08", "S09", "S10"}  # вне валидаций: Slovo — S01, S03; Bukva — S05, S11, S12
UZ = {"input": ["u01b"], "flags": {"part_tokens": True, "cos_head": True}, "ema": True, "balanced": True}
UZ_NAME = "UzSohn (Э2: U01b, № 2, № 3, № 4)"


def base_module(tmp_path, name, rev=BASE):
    """Скрипт master f6a5a72 (или rev; git show) — отдельным модулем, для сравнения бит в бит."""
    p = tmp_path / f"{name}_{rev}.py"
    p.write_bytes(subprocess.run(["git", "-C", str(OM), "show", f"{rev}:scripts/{name}.py"], capture_output=True, check=True).stdout)
    spec = importlib.util.spec_from_file_location(f"{name}_base", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recs(prefix, signers, rng):
    ids = np.array([f"{prefix}{s}_{i}" for s in signers for i in range(REC)])
    return ids, np.repeat(signers, REC), CLS[rng.integers(0, K, len(ids))]


def logits(gloss, skill, rng):
    lg = rng.normal(0, 1, (len(gloss), K))
    lg[np.arange(len(gloss)), np.searchsorted(CLS, gloss)] += skill
    return lg


def m13_run(d, ids, signer, gloss, lg, meta):
    """Каталог m13_train: probs.npz + predictions.csv + metrics.json."""
    d.mkdir(parents=True)
    np.savez(d / "probs.npz", ids=ids, probs=te.softmax16(lg), classes=CLS)
    with open(d / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "sample_id", "signer_id", "gloss", "pred", "correct", "top5"])
        w.writerows([["x", i, s, g, "", "", ""] for i, s, g in zip(ids, signer, gloss)])
    (d / "metrics.json").write_text(json.dumps(meta or {}))


def mpk_run(d, cache, exp, cond, fold, seed, parts):
    """Прогон mpk.train: best.pt + metrics.json; вероятности — кэш M10 (как m10_cache)."""
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"")
    (d / "metrics.json").write_text(json.dumps({"config": {"data": {"fold": fold}, "seed": seed, "experiment": exp, "condition": cond}}))
    ids, signer, gloss, role, lg = (np.concatenate(x) for x in zip(*parts))
    p = cache / exp / cond / f"{fold}_seed{seed}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, sample_id=ids, logits=lg, labels=CLS, signer=signer, gloss=gloss, role=role, top1_test=0.5)


def build(base: Path, rng, uz=None, g3=False) -> None:
    """Синтетический турнир: Slovo (5 фолдов; валидация — S01 / S03) и корпус (LOSO S01…S10 + other); A1 и SL-GCN — прогоны
    mpk.train, Sohn (и UzSohn в Э1 при uz) — каталоги M13; разбиения и опись кэша M13 — для печати 22.7. g3 — ещё группа 3
    (П32: прогоны раннера в формате m13, затравки 0–4; Slovo, корпус перенос и с нуля; Bukva нет) и Sohn (родной) корпуса с
    нуля (M13, 42–46) — своей затравкой ГСЧ: прочие данные те же, что без g3."""
    runs, v2 = base / "OM/runs", base / "uzsign_ai_v2/runs"
    tests = {}  # (набор, фолд) → записи теста (для g3)
    cache = runs / "M10/cache"
    sk = {"A1": 1.5, "SL-GCN": 1.8, "Sohn": 1.6, "UzSohn": 2.0}
    clips = {"slovo": [], "bukva": []}
    split = {"slovo": {"folds": {}}, "bukva": {"folds": {"fold1": {"train": [], "val": [], "test": []}}}}
    for k, fold in enumerate(FOLDS_P):
        t, v = recs(f"t{k}", SIG[2 * k: 2 * k + 2], rng), recs(f"v{k}", ["S03" if k == 0 else "S01"], rng)
        tests["Slovo", fold] = t
        clips["slovo"] += [dict(sample_id=i, signer_id=s, gloss=g) for x in (t, v) for i, s, g in zip(*x)]
        split["slovo"]["folds"][fold] = {"train": [], "val": list(v[0]), "test": list(t[0])}
        for model, path in (("A1", "M7/slovo_a_ema"), ("SL-GCN", "M11G2/g2_slovo_slgcn_orig_mpkrec")):
            for s in range(3):
                mpk_run(runs / path / fold / f"seed{s}", cache, *path.split("/"), fold, s,
                        [(*x, np.full(len(x[0]), r), logits(x[2], sk[model], rng)) for x, r in ((t, "test"), (v, "val"))])
        for model, tag in (("Sohn", "slovo"),) + ((("UzSohn", "uzsohn_e1_slovo"),) if uz else ()):
            for s in range(42, 47):
                m13_run(runs / "UzSohn" / tag / fold / f"seed{s}", *t, logits(t[2], sk[model], rng), uz if model == "UzSohn" else None)
    b = recs("b", ["S05", "S11", "S12", "S07"], rng)
    clips["bukva"] = [dict(sample_id=i, signer_id=s, gloss=g) for i, s, g in zip(*b)]
    split["bukva"]["folds"]["fold1"] |= {"val": list(b[0][:3 * REC]), "test": list(b[0][3 * REC:])}
    # корпус: Sohn сильнее SL-GCN — ветка продолжается; A1 и SL-GCN — одни логиты во всех затравках: все составы «нашей толпы»
    # равны, вложенный выбор един (без «*», на котором стенд master падает — summary, разбор состава)
    sk = {"Sohn": 2.5, "UzSohn": 2.8}
    for f in SIG + ["other"]:
        t = recs("u", [f], rng)
        tests["UzSL", f] = t
        lg = logits(t[2], 0.8, rng)
        for path in (v2 / "loso", v2 / "M12_slgcn_loso"):
            for s in range(3):
                mpk_run(path / f / f"seed{s}", cache, "V2", path.name, f, s, [(*t, np.full(len(t[0]), "test"), lg)])
        for model, tag in (("Sohn", "uzsl_pre"),) + ((("UzSohn", "uzsohn_e1_uzsl_pre"),) if uz else ()):
            for s in range(42, 47):
                m13_run(runs / "UzSohn" / tag / f / f"seed{s}", *t, logits(t[2], sk[model], rng), uz if model == "UzSohn" else None)
    if uz:  # итог Э2, как пишет turnir_e2_chain.sh: принятые рычаги (токены прогонов UzSohn) и маркер Э1 UzSohn
        tok = list(uz["input"]) + [r for r, k in (("r2", uz["flags"].get("part_tokens")), ("r3", uz["ema"]), ("r4", uz["balanced"])) if k]
        (runs / "UzSohn_E2.done").write_text(",".join(tok))
        (runs / "UzSohn_E2_E1.done").touch()
        (runs / "UZSOHN").mkdir(parents=True, exist_ok=True)   # решения 8 шагов 22.3 (uzsohn_sel.py e2); без них not_nested — отказ (Б7-д)
        for s in ("U02-1", "U02-2", "U01a", "U04", "U01b", "r2", "r3", "r4"):
            (runs / f"UZSOHN/decide_e2_{s}.json").write_text(json.dumps({"accepted": True, "without_group": {
                str(j): {"accepted": True} for j in range(1, 6)}}))
    r3 = np.random.default_rng(3)
    for (ds, f), t in tests.items() if g3 else ():
        for cond in ("scratch",) if ds == "Slovo" else ("transfer", "scratch"):
            for s in range(5):
                m13_run(runs / f"TURNIR/train/{ds}/Sohn/shared/{cond}/{f}/seed{s}", *t, logits(t[2], 1.7, r3), None)
        for s in range(42, 47) if ds == "UzSL" else ():
            m13_run(runs / f"UzSohn/uzsl_scratch/{f}/seed{s}", *t, logits(t[2], 2.2, r3), None)
    for d in ("slovo", "bukva"):
        for sub in ("splits", "cache/M13", "reports"):
            (base / "OM" / sub).mkdir(parents=True, exist_ok=True)
        (base / f"OM/splits/{d}_p5.json").write_text(json.dumps(split[d]))
        np.savez(base / f"OM/cache/M13/{d}.npz", clips=np.array(json.dumps(clips[d])))


def point(set_, base: Path) -> None:
    root = base / "OM"
    for k, v in dict(ROOT=root, UZ=base / "uzsign_ai_v2", RUNS=root / "runs", OUT=root / "runs/TURNIR", PRED=root / "runs/TURNIR/preds",
                     M10C=[root / "runs/M10/cache", base / "uzsign_ai_v2/runs/M10/cache"]).items():
        set_(k, v)


def run_stand(mod):
    """Что зовёт цепочка после M13 и в конце Э1 (кроме check — его тело не менялось): export, stoprule, summary, пары."""
    for c in mod.C:
        mod.export_cell(c, 1)
    mod.stoprule()
    mod.summary(0.99)
    return mod.pairs_table(mod.MAIN_PAIRS, True), mod.pairs_table(mod.REF_PAIRS, False)


def snapshot(out: Path) -> dict:
    snap = {}
    for p in sorted(out.rglob("*")):
        if p.suffix == ".npz":
            with np.load(p) as z:
                snap[p.relative_to(out)] = {k: z[k] for k in z.files}
        elif p.is_file():
            snap[p.relative_to(out)] = p.read_bytes()
    return snap


@pytest.fixture
def stand(tmp_path, monkeypatch):
    def make(uz=None, g3=False):
        base = (tmp_path / "base").resolve()
        build(base, np.random.default_rng(0), uz, g3)
        point(lambda k, v: monkeypatch.setattr(te, k, v), base)
        return base
    return make


G3 = lambda c: c["model"] == "Sohn" and c["recipe"] == "shared"  # noqa: E731  ячейки группы 3 (П28–П33)
G3_NOTE = "~ группа 3: порт scripts/turnir_sohn_shared.py (П28–П33)"


def test_stand_bit_exact_vs_master(tmp_path, stand, capsys):
    """Ячейки, выгрузка (npz и metrics.json), stoprule, сводка, пары и печать — как у master f6a5a72; новое — только строки UzSohn
    и у 4 ячеек группы 3 вид m13 и примечание по факту порта (П28–П33: источник, часы, условия — как были)."""
    old = base_module(tmp_path, "turnir_eval")
    base = stand()
    point(lambda k, v: setattr(old, k, v), base)
    assert [c for c in te.C if c["model"] != "UzSohn" and not G3(c)] == [c for c in old.C if not G3(c)]
    assert [dict(c, kind="none", note="") for c in te.C if G3(c)] == [dict(c, note="") for c in old.C if G3(c)]
    assert [(c["kind"], c["note"]) for c in te.C if G3(c)] == [("m13", G3_NOTE)] * 4
    assert [(c["ds"], c["cond"], c["kind"], c["src"][0]) for c in te.C if c["model"] == "UzSohn"] == [
        ("Slovo", "scratch", "m13", "UzSohn/uzsohn_e1_slovo/fold*/seed*"), ("Bukva", "scratch", "m13", "UzSohn/uzsohn_e1_bukva/fold*/seed*"),
        ("UzSL", "transfer", "m13", "UzSohn/uzsohn_e1_uzsl_pre/*/seed*"), ("UzSL", "scratch", "m13", "UzSohn/uzsohn_e1_uzsl_scratch/*/seed*")]
    out = base / "OM/runs/TURNIR"
    capsys.readouterr()
    om, orf = run_stand(old)
    o_print, s_old = capsys.readouterr().out, snapshot(out)
    shutil.rmtree(out)
    nm, nrf = run_stand(te)
    n_print, s_new = capsys.readouterr().out, snapshot(out)
    assert s_old.keys() == s_new.keys() and len(s_old) > 60
    for k, v in s_old.items():
        if isinstance(v, dict):
            assert v.keys() == s_new[k].keys() and all(np.array_equal(v[a], s_new[k][a]) and v[a].dtype == s_new[k][a].dtype for a in v), k
        else:
            assert v == s_new[k], k
    assert o_print == n_print and "ветка UzSohn продолжается" in (out / "stoprule.md").read_text(encoding="utf-8")
    assert nm == om and any("наша реализация Sohn − A1" in r for r in nm)
    assert nrf[:len(orf)] == orf and nrf[len(orf):] == [f"| {ds} | UzSohn − Sohn | ждёт | | | | |" for ds in ("Slovo", "UzSL")]
    inv = base / "OM/reports/TURNIR_inventory.md"  # инвентаризация: суммы «Э1 итого» — как в master; новые — только 4 строки UzSohn
    old.inventory()
    o_inv = inv.read_text(encoding="utf-8").splitlines()
    te.inventory()
    n_inv = inv.read_text(encoding="utf-8").splitlines()
    g3 = lambda x: "| Sohn | shared |" in x  # noqa: E731  строки группы 3: всё, кроме примечания, — как в master
    assert [x for x in n_inv if "| UzSohn |" not in x and not g3(x)] == [x for x in o_inv if not g3(x)]
    assert [x.split(" | ")[:-1] for x in n_inv if g3(x)] == [x.split(" | ")[:-1] for x in o_inv if g3(x)] and \
        [x.split(" | ")[-1] for x in n_inv if g3(x)] == [f"{G3_NOTE} |"] * 4
    assert [x.split(" | ")[10:12] for x in n_inv if "| UzSohn |" in x] == [["0.0", "0.0"]] * 4


def test_uzsohn_equiv_sohn_rows(stand):
    """22.8: ничего не принято / ветка закрыта → строки UzSohn − X «≡ …» без чисел; печати 22.7 нет; строка Э3 (П25) — есть."""
    base = stand()
    run_stand(te)
    assert te.e2_state() == ("", "")
    (base / "OM/runs/UzSohn_E2.done").touch()
    eq = "≡ наша реализация Sohn (M13): Э2 — ничего не принято"
    main = te.pairs_table(te.MAIN_PAIRS, True)
    assert [r for r in main if "UzSohn" in r] == [f"| {ds} | UzSohn − {b} | {eq} | | | | |" for ds in ("Slovo", "UzSL") for b in ("A1", "SL-GCN")]
    assert "ДИ 99.88 %" in main[0]  # m = 8 не меняется (П6)
    tail = te.e2_tail()
    assert not any("вне валидаций" in r for r in tail) and tail[1].startswith("## Э3")
    sm = te.load_model(te.PRED / "Slovo/Sohn/native/scratch")
    assert tail[-2] == te.e3_row("Slovo", sm) and tail[-1].startswith("| UzSL | Sohn×3 − Sohn") and "ждёт" not in tail[-1]
    (base / "OM/runs/TURNIR/stoprule.md").write_text("**верхняя граница < 0: ветка UzSohn ЗАКРЫТА**", encoding="utf-8")
    assert te.e2_state() == ("≡", "ветка закрыта") and "Э2 — ветка закрыта" in te.pairs_table(te.MAIN_PAIRS, True)[-1]
    p = te.PRED / "Slovo/Sohn/native/scratch"
    shutil.copy(p / "fold1__seed42.npz", p / "fold1__seed48.npz")  # чужая затравка в ячейке: строка Э3 — только 42–46
    assert te.e3_table()[2] == te.e3_row("Slovo", sm)


def test_e2_state_by_done_file(stand):
    """22.8 по runs/UzSohn_E2.done (цепочка пишет туда принятые рычаги): принято, а прогонов UzSohn в Э1 нет, Э1 не завершён (нет
    UzSohn_E2_E1.done) или итога Э2 нет при прогонах; рычаги прогонов ≠ принятым — отказ, не ложная строка «≡ … ничего не принято»
    в главных парах (рецензия Э2: V2, F2)."""
    base = stand(UZ)
    runs = base / "OM/runs"
    assert te.e2_state() == ("Э2", UZ_NAME)
    for acc, e1, msg in (("u01b,r3", True, "≠ принятым"), ("u01b,r2,r3,r4", False, "не завершён"), (None, True, "не завершён")):
        (runs / "UzSohn_E2.done").unlink(missing_ok=True)
        if acc:
            (runs / "UzSohn_E2.done").write_text(acc)
        (runs / "UzSohn_E2_E1.done").unlink(missing_ok=True)
        if e1:
            (runs / "UzSohn_E2_E1.done").touch()
        with pytest.raises(AssertionError, match=msg):
            te.e2_state()
    for d in runs.glob("UzSohn/uzsohn_e1_*"):
        shutil.rmtree(d)
    (runs / "UzSohn_E2.done").write_text("u01b,r3")  # принято, прогонов UzSohn в Э1 нет
    with pytest.raises(AssertionError, match="не завершён"):
        te.e2_state()
    (runs / "UzSohn_E2.done").write_text("")
    assert te.e2_state() == ("≡", "ничего не принято")


def test_not_nested_mark(stand):
    """22.7: решение хоть одного шага Э2 без группы теста Slovo j ≠ общему (runs/UZSOHN/decide_e2_*.json) → у пар UzSohn − X на
    Slovo (главные и справочная) пометка «отбор не вложенный»; на корпусе — нет; все решения совпали — нет (рецензия Э2: V1)."""
    base = stand(UZ)
    run_stand(te)
    d = base / "OM/runs/UZSOHN"
    d.mkdir(exist_ok=True)
    wg = {str(j): {"accepted": True} for j in range(1, 6)}
    for s in ("U02-1", "U02-2", "U01a", "U04", "U01b", "r2", "r3", "r4"):   # 8 шагов 22.3 (Б7-д: иначе отказ)
        (d / f"decide_e2_{s}.json").write_text(json.dumps({"accepted": True, "without_group": wg}))
    rows = lambda: te.pairs_table(te.MAIN_PAIRS, True) + te.pairs_table(te.REF_PAIRS, False)  # noqa: E731
    assert not any("не вложенный" in r for r in rows())
    (d / "decide_e2_r4.json").write_text(json.dumps({"accepted": True, "without_group": wg | {"3": {"accepted": False}}}))
    mark = [r for r in rows() if "; отбор не вложенный (22.7) |" in r]
    assert sorted(r.split(" | ")[1] for r in mark) == sorted(f"{UZ_NAME} − {b}" for b in ("A1", "SL-GCN", "наша реализация Sohn"))
    assert all(r.startswith("| Slovo | ") for r in mark)
    (d / "decide_e2_r3.json").unlink()   # Б7-д (к1 0150): 7 решений из 8 — громкий отказ, а не молчаливое «вложенный»
    with pytest.raises(AssertionError, match="нужны 8 шагов"):
        rows()


def test_both_rule_needs_t_too():
    """П25, «оба»: перцентильный 99 % ДИ > 0, а t-ДИ (n = 10, t₉) захватывает 0 → «не установлено»."""
    z = np.array([-1.5, -1, -0.5, -0.2, 0, 0, 0.2, 0.5, 1, 1.5])
    d = 1 + z / z.std(ddof=1)  # Δ = 1 п. п., sd = 1: Δ/(sd/√10) = 3,16 < t(0,995; 9) = 3,25; при ddof = 0 было бы 3,33
    r = te.both(0.5 + d / 200, 0.5 - d / 200, np.array(SIG), "UzSL")
    assert r["lo"] > 0 > r["t_lo"] and r["verdict"] == "не установлено", r


def test_uzsohn_accepted_rows_and_outside_print(stand, monkeypatch):
    """22.8, П21: подпись «UzSohn (Э2: <рычаги>)» в парах и сводке; «UzSohn − Sohn» без +2,71; печать 22.7 (Б) — пары на исполнителях
    вне валидаций Э2, список сверен с sha256; разные рычаги у прогонов UzSohn — отказ."""
    base = stand(UZ)
    run_stand(te)
    assert te.e2_state() == ("Э2", UZ_NAME)
    main, ref = te.pairs_table(te.MAIN_PAIRS, True), te.pairs_table(te.REF_PAIRS, False)
    for ds in ("Slovo", "UzSL"):
        for b in ("A1", "SL-GCN"):
            i = next(i for i, r in enumerate(main) if r.startswith(f"| {ds} | {UZ_NAME} − {b} | "))
            assert main[i + 1].startswith(f"| {ds} | ↳ устойчивость: +2.71 к точности {UZ_NAME} |")
        i = next(i for i, r in enumerate(ref) if r.startswith(f"| {ds} | {UZ_NAME} − наша реализация Sohn | "))
        assert i + 1 == len(ref) or "↳" not in ref[i + 1]
    rows = list(csv.DictReader(open(base / "OM/runs/TURNIR/turnir_summary.csv", encoding="utf-8")))
    assert {r["model"] for r in rows if r["kind"] == "single" and "UzSohn" in r["model"]} == {UZ_NAME}
    assert not any(r["model"] == "UzSohn" for r in rows) and any(r["model"] == UZ_NAME for r in rows if r["kind"] == "ens_homo")
    note = "; общий рецепт UzSohn не обучался (поправка 4, 22.8)"  # 22.8: пометка «в таблицах» — и в сводке
    assert {r["source"].endswith(note) for r in rows if "UzSohn" in r["model"]} == {True} and not any(note in r["source"]
                                                                                                       for r in rows if "UzSohn" not in r["model"])
    monkeypatch.setattr(te, "E2_OUT_SHA", hashlib.sha256("\n".join(sorted(OUTSIDE)).encode()).hexdigest())
    assert te.e2_outside() == OUTSIDE
    tail = te.e2_tail()
    assert tail[1] == f"{UZ_NAME}: общий рецепт UzSohn не обучался (поправка 4, 22.8 — отступление от правила 3)."
    ma, mb = (te.load_model(te.PRED / p) for p in ("Slovo/UzSohn/native/scratch", "Slovo/A1/native/scratch"))
    ids, signer, gloss = te.align([ma, mb])
    ca, cb, k = te.correct_ens(ma, 1, ids, gloss), te.correct_ens(mb, 1, ids, gloss), np.isin(signer, sorted(OUTSIDE))
    r = te.paired(ca[k], cb[k], signer[k], te.bonf(8), "Slovo", True, te.B_MAIN)
    i = tail.index(next(x for x in tail if x.startswith(f"| Slovo | {UZ_NAME} − A1 — вне валидаций Э2 (7 исп.) |")))
    assert tail[i].split(" | ")[2:4] == [f"{r['delta']:+.2f}", f"[{r['lo']:+.2f}; {r['hi']:+.2f}]"] and "ДИ 99.88 %" in tail[i - 4]
    assert tail[i - 2] == next(x for x in main if x.startswith(f"| Slovo | {UZ_NAME} − A1 |"))  # полная строка — рядом
    assert tail[i + 1].startswith(f"| Slovo | ↳ устойчивость: +2.71 к точности {UZ_NAME} |")
    j = tail.index(next(x for x in tail if x.startswith(f"| Slovo | {UZ_NAME} − наша реализация Sohn — вне валидаций Э2 (7 исп.) |")))
    assert "ДИ 95 %" in tail[j - 3] and not tail[j + 1].startswith("| Slovo | ↳")
    te.inventory()  # цепочка зовёт её после summary (строка 69)
    assert "по итогу Э2 (поправка 4, 22.8; часы — 22.9)" in (base / "OM/reports/TURNIR_inventory.md").read_text(encoding="utf-8")
    monkeypatch.setattr(te, "E2_OUT_SHA", "0" * 64)
    with pytest.raises(AssertionError, match="22.7"):
        te.e2_outside()
    (base / "OM/runs/UzSohn/uzsohn_e1_slovo/fold1/seed42/metrics.json").write_text(json.dumps(UZ | {"ema": False}))
    with pytest.raises(AssertionError, match="не один набор"):
        te.e2_state()


@pytest.mark.parametrize("comp, cost", [("Sohn×2+UzSohn×3", ("8", "80", "13")), ("Sohn×2+UzSohn×3*", ("нет данных",) * 3),
                                        ("Sohn×4+UzSohn*", ("нет данных",) * 3)])
def test_summary_nested_star_composition(stand, monkeypatch, comp, cost):
    """Вложенный состав корпуса, разный у исполнителей («…×3*»): сводка не падает, цена — по частям без «*» (с UzSohn «толпа Sohn»
    на корпусе впервые не пуста; стенд master падал на int("3*")); Б8 (б): у всякого состава с «*» цена — «нет данных»."""
    base = stand(UZ)
    for c in te.C:
        te.export_cell(c, 1)
    monkeypatch.setattr(te, "correct_mixed_nested", lambda models, names, N, ids, gloss, signer: (
        (np.ones(len(ids)), comp) if names == ["Sohn", "UzSohn"] and N == 5 else (None, None)))
    monkeypatch.setattr(te, "cost_table", lambda: {"UzSL": {"Sohn": dict(gflops=1, latency_ms=10, params_m=2),
                                                            "UzSohn": dict(gflops=2, latency_ms=20, params_m=3)}})
    te.summary(0.99)
    rows = list(csv.DictReader(open(base / "OM/runs/TURNIR/turnir_summary.csv", encoding="utf-8")))
    r = next(r for r in rows if r["kind"] == "ens_mixed" and r["dataset"] == "UzSL")
    assert r["model"] == comp.replace("UzSohn", UZ_NAME) and (r["gflops"], r["latency_ms"], r["params_m"]) == cost


@pytest.mark.skipif(not all((OM / f"cache/M13/{d}.npz").is_file() for d in ("slovo", "bukva")), reason="нет кэша M13")
def test_e2_outside_registered_list():
    """22.7 (Б) на настоящих разбиениях и описи кэша M13: 116 из 188, sha256 = записанному в поправке 4 (assert внутри)."""
    assert len(te.e2_outside()) == 116


def test_sources_skip_e2_selection_and_probe(tmp_path, monkeypatch):
    """22.8, 22.10 п. 2: ни один шаблон стенда не читает отбор Э2 (uzsohn_e2_*) и пробу памяти; uzsohn_e1_* — только UzSohn;
    каталог с --val-only (лишь *_val) export_cell не выгружает."""
    runs = tmp_path / "runs"
    monkeypatch.setattr(te, "RUNS", runs)
    monkeypatch.setattr(te, "PRED", tmp_path / "preds")
    for p in ("UzSohn/uzsohn_e2_slovo_v0/fold1/seed48", "UzSohn/uzsohn_e2_bukva_in_u01b-r2-r3/fold2/seed48",
              "UzSohn/uzsohn_e2_slovo_in_u02s/fold5/seed48", "UZSOHN/e2_probe/fold1/seed99", "UZSOHN/e2_probe/fold2/seed99"):
        (runs / p).mkdir(parents=True)
    assert not [d for c in te.C for d in te.src_dirs(c)]
    for p in ("uzsohn_e1_slovo/fold1", "uzsohn_e1_bukva/fold1", "uzsohn_e1_uzsl_pre/S01", "uzsohn_e1_uzsl_scratch/S01"):
        (runs / "UzSohn" / p / "seed42").mkdir(parents=True)
    hit = sorted((c["ds"], c["model"], c["cond"]) for c in te.C for d in te.src_dirs(c))
    assert hit == [("Bukva", "UzSohn", "scratch"), ("Slovo", "UzSohn", "scratch"), ("UzSL", "UzSohn", "scratch"), ("UzSL", "UzSohn", "transfer")]
    d = runs / "UzSohn/uzsohn_e2_slovo_v0/fold1/seed48"
    (d / "metrics.json").write_text(json.dumps({"score_on": "val"}))
    np.savez(d / "probs_val.npz", ids=np.array(["a"]), probs=np.ones((1, 1), np.float16), classes=np.array(["c0"]))
    (d / "predictions_val.csv").write_text("dataset,sample_id,signer_id,gloss,pred,correct,top5\nx,a,S01,c0,c0,1,c0\n")
    te.export_cell(dict(ds="Slovo", model="UzSohn", recipe="native", cond="scratch", kind="m13",
                        src=["UzSohn/uzsohn_e2_slovo_v0/fold*/seed*"]), 1)
    assert not (tmp_path / "preds").exists()


def _git(root, *a):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                          capture_output=True, text=True, check=True).stdout.strip()


def test_freeze_gate(tmp_path, monkeypatch, capsys):
    """П23: маркер заморозки — полный хеш коммита в 1-й строке, предрегистрация в HEAD = в нём; иначе — отказ со строкой «!!!»."""
    root = tmp_path / "OM"
    (root / "reports").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "reports/TURNIR_prereg.md").write_text("предрег.\n", encoding="utf-8")
    _git(root, "add", "reports/TURNIR_prereg.md")
    _git(root, "commit", "-qm", "предрег.")
    (root / "reports/TURNIR_prereg.md").write_text("предрег.\nпоправка «заморозка»\n", encoding="utf-8")
    _git(root, "commit", "-qam", "заморозка")
    h = _git(root, "rev-parse", "HEAD")
    monkeypatch.setattr(te, "ROOT", root)
    monkeypatch.setattr(te, "RUNS", root / "runs")
    assert not te.frozen() and "!!! ворота заморозки" in capsys.readouterr().out
    (root / "runs").mkdir()
    for bad in ("", h[:12], "x" * 40, "0" * 40, h.upper()):
        (root / "runs/TURNIR_FREEZE").write_text(bad + "\n")
        assert not te.frozen(), bad
    (root / "runs/TURNIR_FREEZE").write_text(h + "\nзаморозка — к2, после сверки\n")
    assert te.frozen()
    (root / "x.txt").write_text("x")
    _git(root, "add", "x.txt")
    _git(root, "commit", "-qm", "не поправка")
    (root / "runs/TURNIR_FREEZE").write_text(_git(root, "rev-parse", "HEAD") + "\n")
    assert not te.frozen()  # хеш коммита без правки предрег. (HEAD) — не коммит поправки (рецензия Э2: V3)
    (root / "runs/TURNIR_FREEZE").write_text(h + "\n")
    assert te.frozen()
    (root / "reports/TURNIR_prereg.md").write_text("поправка «заморозка»\nпоправка после неё\n", encoding="utf-8")
    assert not te.frozen()  # предрегистрация ≠ замороженной (незакоммиченная правка)
    _git(root, "commit", "-qam", "после заморозки")
    assert not te.frozen()


def test_freeze_gate_commands(tmp_path):
    """Ворота — в разборе команд: check и summary — код 1 и строка «!!!» в журнал; export и stoprule (П15) — без ворот."""
    sc = tmp_path / "OM/scripts"
    sc.mkdir(parents=True)
    shutil.copy(OM / "scripts/turnir_eval.py", sc)  # копия: ROOT — пустое дерево во временном каталоге
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run = lambda cmd: subprocess.run([sys.executable, str(sc / "turnir_eval.py"), cmd], capture_output=True, text=True, env=env)  # noqa: E731
    for cmd in ("check", "summary"):
        r = run(cmd)
        assert r.returncode == 1 and r.stdout.startswith("!!! ворота заморозки (поправка 4, П23)"), (cmd, r.stdout, r.stderr)
    r = run("export")
    assert r.returncode == 0 and "ворота" not in r.stdout + r.stderr
    r = run("stoprule")  # пустое дерево: падает на своём assert (M13 нет), не на воротах
    assert "ворота" not in r.stdout + r.stderr and "M13: корпус с переносом готов 0 из 55" in r.stderr


def test_plan_skips_uzsohn(tmp_path, monkeypatch):
    """UzSohn в Э1 обучает цепочка Э2 (22.8): раннер турнира его не планирует (без правки — AttributeError на шаблоне S+B);
    план прежних ячеек групп 1 и 2 — бит в бит с master f6a5a72 и с PRE_G3; группа 3 — порт (П28): 165 заданий вместо 4 строк
    «нет порта Sohn» (подробно — tests/test_turnir_sohn_shared.py)."""
    import turnir_train as tt
    old, prev = base_module(tmp_path, "turnir_train"), base_module(tmp_path, "turnir_train", PRE_G3)
    cfg = {"model": {"T": 32}, "train": {"steps": 3000}, "finetune": {}, "data": {}}
    tpl = tmp_path / "tpl.yaml"
    tpl.write_text(json.dumps(cfg))
    monkeypatch.setattr(te, "RUNS", tmp_path / "runs")  # прогонов нет: план из шаблонов-заглушек, runs/** не читается
    for mod in (tt, old, prev):
        monkeypatch.setattr(mod, "pre_tpl", lambda model: tpl)
        monkeypatch.setattr(mod, "fold_tpl", lambda c, f: (cfg, "tpl"))
        monkeypatch.setattr(mod, "stgcn_block", lambda: {})
    is3 = lambda j: "/Sohn/shared/" in j["cell"] or j["cell"] == "pretrain/Sohn_shared"
    rest = lambda J: [j for j in J if not is3(j)]
    new, before, full = tt.plan((1, 3, 2)), prev.plan((1, 3, 2)), te.C
    assert rest(new) == rest(before) and len(rest(new)) > 100
    assert [j["missing"] for j in before if is3(j)] == ["группа 3: нет порта Sohn в build_model"] * 4
    assert len([j for j in new if is3(j)]) == 165 and not any(j.get("missing") for j in new if is3(j))
    monkeypatch.setattr(te, "C", [c for c in full if c["model"] != "UzSohn"])  # старый план — на прежних ячейках (old.te — тот же te)
    assert rest(new) == rest(old.plan((1, 3, 2)))
    monkeypatch.setattr(te, "C", [c for c in full if c["model"] == "UzSohn"])
    assert len(te.C) == 4 and tt.plan((1, 3, 2)) == []


def test_cost_dispatch_default_path(tmp_path, monkeypatch):
    """Стоимость прежних ячеек — те же функции, что у master f6a5a72; UzSohn — uzsohn_cell (3 ячейки главного рецепта); Sohn
    (общий, группа 3) — sohn_shared_cell (П33; 3 ячейки — условие главной строки)."""
    import turnir_cost as tc
    old = base_module(tmp_path, "turnir_cost")
    calls = {tc: [], old: []}
    (tmp_path / "reports").mkdir()
    for mod in (tc, old):
        monkeypatch.setattr(mod, "idle_or_die", lambda: 0.0)
        monkeypatch.setattr(mod, "ROOT", tmp_path)  # turnir_cost.json — во временный каталог
        for f in ("sohn_cell", "mpk_cell", "uzsohn_cell", "sohn_shared_cell"):
            monkeypatch.setattr(mod, f, lambda c, f=f, mod=mod: calls[mod].append((f, c["ds"], c["model"])), raising=False)
    tc.main()
    monkeypatch.setattr(te, "C", [c for c in te.C if c["model"] != "UzSohn"])  # old.te — тот же te
    old.main()
    assert [x for x in calls[tc] if x[2] != "UzSohn" and x[0] != "sohn_shared_cell"] == calls[old] and len(calls[old]) > 10
    assert [x for x in calls[tc] if x[0] == "sohn_shared_cell"] == [("sohn_shared_cell", ds, "Sohn") for ds in ("Slovo", "Bukva", "UzSL")]
    assert [x for x in calls[tc] if x[2] == "UzSohn"] == [("uzsohn_cell", ds, "UzSohn") for ds in ("Slovo", "Bukva", "UzSL")]


def _cost_run(tmp_path, monkeypatch, meta):
    import turnir_cost as tc
    root = tmp_path.resolve() / "OM"
    d = root / "runs/UzSohn/uzsohn_e1_slovo/fold1/seed42"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps(meta))
    monkeypatch.setattr(te, "RUNS", root / "runs")
    monkeypatch.setattr(tc, "ROOT", root)
    return tc, next(c for c in te.C if c["model"] == "UzSohn" and c["ds"] == "Slovo")


def test_cost_uzsohn_input_contract(tmp_path, monkeypatch):
    """22.10 п. 5: сеть — по metrics.json (channels, input, включённые flags); при № 2 — вход preprocess_u и маска part_mask
    последними n_tok столбцами (как uzsohn_sel.ms_per_record). Проверка на подмене mpk.sohn (в этой ветке № 2 ещё нет)."""
    seen = {}

    class Net(torch.nn.Module):
        def __init__(self, n_classes, channels, **kw):
            super().__init__()
            seen.update(n=n_classes, channels=channels, kw=kw)
            self.w = torch.nn.Linear(1, 1)

        def forward(self, x, m):
            seen["x"], seen["m"] = x, m
            return x.sum(-1)

    fake = types.SimpleNamespace(SohnNet=Net, NUM_NODES=118, NUM_NODES_POSE=122, keras_param_count=lambda n: {"trainable": 7},
                                 preprocess_u=lambda x, a, t: np.full((len(x), 792), 0.5, np.float32),
                                 part_mask=lambda x, t: np.ones((len(x), 3), np.float32))
    import mpk
    monkeypatch.setitem(sys.modules, "mpk.sohn", fake)
    monkeypatch.setattr(mpk, "sohn", fake, raising=False)
    flags = {k: False for k in ("parts", "hand_gcn", "pose", "hand_cross", "ms_conv", "attn_pool", "aux_shape")}
    tc, c = _cost_run(tmp_path, monkeypatch, {"input": ["u01b"], "channels": 792, "flags": flags | {"cos_head": True, "part_tokens": True},
                                              "ema": True, "balanced": True})
    monkeypatch.setattr(tc, "bench", lambda fn: (fn(), (0.5, 1.5))[1])
    r = tc.uzsohn_cell(c)
    assert seen["n"] == 1001 and seen["channels"] == 792 and seen["kw"] == {"cos_head": True, "part_tokens": True, "tokens": ("u01b",)}
    assert seen["x"].shape == (1, 47, 795) and (seen["x"][0, :, 792:] == 1).all() and seen["m"].all()
    assert r == {"gflops": 0.5, "latency_ms": 1.5, "params_m": 7e-6, "T": 47, "src": "OM/runs/UzSohn/uzsohn_e1_slovo/fold1/seed42"}
    (tmp_path / "OM/runs/UzSohn/uzsohn_e1_slovo/fold1/seed42/metrics.json").write_text(
        json.dumps({"input": ["u01b"], "channels": 792, "flags": flags | {"cos_head": True}}))  # без № 2 (и прогон до слияния)
    tc.uzsohn_cell(c)
    assert seen["kw"] == {"cos_head": True} and seen["x"].shape == (1, 47, 792)
    (tmp_path / "OM/runs/UzSohn/uzsohn_e1_slovo/fold1/seed42/metrics.json").write_text(
        json.dumps({"input": [], "channels": 708, "flags": flags | {"pose": True}}))
    with pytest.raises(AssertionError, match="флаги вне Э2"):
        tc.uzsohn_cell(c)


@pytest.mark.parametrize("n2", [False, True])
def test_cost_uzsohn_real_net(tmp_path, monkeypatch, n2):
    """Настоящий SohnNet: U01b + № 4 (cos_head) — в любой ветке; с № 2 (PartTokens) — после слияния ветки рычагов."""
    from mpk import sohn
    if n2 and not hasattr(sohn, "PartTokens"):
        pytest.skip("№ 2 (PartTokens) — в ветке turnir-e2-levers, не здесь")
    flags = {"cos_head": True} | ({"part_tokens": True} if n2 else {})
    tc, c = _cost_run(tmp_path, monkeypatch, {"input": ["u01b"], "channels": sohn.input_channels(("u01b",)), "flags": flags})
    r = tc.uzsohn_cell(c)
    torch.manual_seed(0)
    kw = {"tokens": ("u01b",)} if n2 else {}
    net = sohn.SohnNet(1001, channels=sohn.input_channels(("u01b",)), **flags, **kw)
    assert r["gflops"] > 0 and r["latency_ms"] > 0 and r["T"] == 47
    assert r["params_m"] == sohn.keras_param_count(net)["trainable"] / 1e6


# ---------------------------------------------------------------- цепочка Э2 scripts/turnir_e2_chain.sh (22.1, 22.10 п. 3)
CHAIN = OM / "scripts/turnir_e2_chain.sh"
FAKE_PY = r'''
"""Подмена python цепочки Э2: m13_train, uzsohn_sel и turnir_eval — заглушки (журнал вызовов $E2T/calls.log, с придержкой);
-c с torch — «есть», прочий -c — настоящий python."""
import argparse, json, os, sys
from pathlib import Path
T, a = Path(os.environ["E2T"]), sys.argv[1:]
hold = Path("runs/TURNIR_HOLD_E2")
with open(T / "calls.log", "a") as f:
    f.write("PY " + " ".join(a) + (" HOLD=" + hold.read_text().strip() if hold.is_file() else "") + "\n")
if a[0] == "-c":
    if "torch" in a[1]:
        sys.exit(0)
    os.execv(sys.executable, [sys.executable, *a])
if a[0] == "-m":
    sys.exit(0)
name = Path(a[0]).name
if name == "turnir_eval.py":
    mode = (T / "stoprule").read_text()
    if mode == "fail":
        sys.exit(1)
    Path("runs/TURNIR/stoprule.md").write_text("ветка UzSohn ЗАКРЫТА" if mode == "closed" else "ветка UzSohn продолжается")
    print("Δ = +1.00 (вывод правила)", os.environ.get("PYTHONPATH"), os.environ.get("OMP_NUM_THREADS"), os.environ["CUDA_VISIBLE_DEVICES"] == "")
    sys.exit(0)
if name == "uzsohn_sel.py":
    if a[1] == "selftest":
        sys.exit(0)
    cur, cand, step = a[2:5]
    p = Path(f"runs/UZSOHN/decide_e2_{step}.json")
    if p.exists():
        sys.exit("!!! решение уже есть")
    ok = step in (T / "accept").read_text().split()
    p.write_text(json.dumps({"step": step, "current": cur, "candidate": cand, "accepted": ok}))
    print(json.dumps({"step": step, "accepted": ok}))
    sys.exit(0 if ok else 10)
assert name == "m13_train.py", a
assert (os.environ["PYTHONPATH"], os.environ["OMP_NUM_THREADS"]) == ("src:../uzsign_e1/src:../uzsign_ai_v2/src", "1"), "окружение M13"
ap = argparse.ArgumentParser()
for k in ("--set", "--fold", "--seed", "--tag", "--out", "--input", "--variant", "--init", "--stop-epoch"):
    ap.add_argument(k)
for k in ("--val-only", "--ema", "--balanced"):
    ap.add_argument(k, action="store_true")
o = ap.parse_args(a[1:])
fail = T / f"fail_{o.tag}_{o.fold}_{o.seed}"
if fail.is_file() and int(fail.read_text()) > 0:
    fail.write_text(str(int(fail.read_text()) - 1))
    sys.exit(1)
if o.out and (T / "oom").is_file():   # проба памяти: OOM в cgroup
    ev = T / "cg/memory.events"
    ev.write_text("oom 1\noom_kill %d\n" % (int(ev.read_text().split()[-1]) + 1))
    sys.exit(137)
if o.out and (T / "probe_rc").is_file():   # проба: падение без OOM в cgroup; текст — в журнал прогона (нехватка памяти ГП)
    print((T / "probe_rc").read_text())
    sys.exit(1)
out = Path(o.out or f"runs/UzSohn/{o.tag}/{o.fold}/seed{o.seed}")
out.mkdir(parents=True, exist_ok=True)
(out / "metrics.json").write_text("{}")
print(json.dumps({"tag": o.tag, "top1": 0.5, "score_on": "val", "steps_per_sec": 2.2}) if o.val_only else "ТЕСТ top1 0.42")
'''
STUBS = {  # systemctl/systemd-run — журнал и состояние юнита ($E2T/active_<юнит>); ГП без python; sleep — без ожидания (+ крючок)
    "systemctl": 'echo "systemctl $*" >> "$E2T/calls.log"\n[ "$2" = is-active ] && { [ -f "$E2T/active_${@: -1}" ]; exit; }\nexit 0',
    "systemd-run": 'echo "systemd-run $*" >> "$E2T/calls.log"\nfor x; do case $x in --unit=*) touch "$E2T/active_${x#--unit=}" ;; esac; done',
    "pgrep": "exit 1",
    "nvidia-smi": 'case "$*" in *query-gpu*) echo 1000 ;; esac\nexit 0',
    "sleep": '[ -f "$E2T/sleep_hook" ] && bash "$E2T/sleep_hook"\nexit 0'}
LEV = {"v0": ("", ""), "in_u02s": ("u02s", ""), "in_u02c": ("u02c", ""), "in_u01a": ("u01a", ""), "in_u04": ("u04", ""),
       "in_u01b": ("u01b", ""), "in_u01b-r2": ("u01b", "--variant 9 "), "in_u01b-r3": ("u01b", "--ema "),
       "in_u01b-r3-r4": ("u01b", "--ema --balanced ")}  # плечи при принятых U01b и № 3 (вход и флаги m13_train, 22.11)
PROBE = ["--set slovo --fold {0} --seed 99 --tag probe_e2 --out runs/UZSOHN/e2_probe/{0}/seed99 --input u01a,u04,u01b --variant 9 "
         "--ema --balanced --val-only --stop-epoch 17".format(f) for f in ("fold1", "fold2")]  # 22.10 п. 3, дословно


def _chain_case(tmp_path, accept=""):
    """Дерево OM во временном каталоге: git (цепочка, список кода, предрег.; runs/TURNIR_E2_OK = HEAD), runs/UzSohn_M13.done,
    корпус LOSO из 2 фолдов; заглушки в PATH, cgroup (пик 20 ГиБ, OOM 0) — в $E2T/cg. Настоящие юниты и ГП не трогаются."""
    T, om, stub = tmp_path, tmp_path / "OM", tmp_path / "stub"
    for d in ("scripts", "src/mpk", "reports", "runs/TURNIR", "runs/UzSohn", "runs/UZSOHN", "../uzsign_ai_v2/splits", "../stub", "../cg"):
        (om / d).mkdir(parents=True, exist_ok=True)
    (T / "uzsign_ai_v2/splits/uzsl_loso.json").write_text(json.dumps({"folds": {"S02": {}, "S01": {}}}))
    shutil.copy(CHAIN, om / "scripts")
    (om / "scripts/uzsohn_code.txt").write_text("# код этапа\nsrc/mpk/sohn.py\nscripts/m13_train.py   # прогоны\nv2:scripts/alluz.py\n")
    for p in ("src/mpk/sohn.py", "scripts/m13_train.py", "scripts/uzsohn_sel.py", "scripts/turnir_eval.py"):
        (om / p).write_text("# заглушка\n")
    (om / "scripts/turnir_train.py").write_text('HOLD = RUNS / "TURNIR_HOLD_E2"\n')
    (om / "reports/TURNIR_prereg.md").write_text("поправка 4\n", encoding="utf-8")
    (om / ".gitignore").write_text("runs/\n")
    _git(om, "init", "-q")
    _git(om, "add", ".")
    _git(om, "commit", "-qm", "Э2")
    (T / "ok").write_text(_git(om, "rev-parse", "HEAD") + "\n")
    shutil.copy(T / "ok", om / "runs/TURNIR_E2_OK")
    (om / "runs/UzSohn_M13.done").touch()
    (T / "accept").write_text(accept)
    (T / "stoprule").write_text("go")
    (T / "cg/memory.peak").write_text(str(20 << 30))
    (T / "cg/memory.events").write_text("oom 0\noom_kill 0\n")
    (T / "calls.log").write_text("")
    for n, body in {**STUBS, "python": FAKE_PY}.items():
        (stub / n).write_text(("#!" + sys.executable if n == "python" else "#!/usr/bin/env bash") + "\n" + body + "\n")
        (stub / n).chmod(0o755)
    return om, {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(T), "E2T": str(T), "E2_CGROUP": str(T / "cg"), "LANG": "C.UTF-8",
                "E2_MODE": "ii"}


def _run_chain(om, env, *args, **extra):
    r = subprocess.run(["bash", "scripts/turnir_e2_chain.sh", *args], cwd=om, env={**env, **extra}, capture_output=True, text=True,
                       timeout=300)
    calls = (om.parent / "calls.log").read_text().splitlines()
    return r, calls, [c[len("PY scripts/m13_train.py "):] for c in calls if c.startswith("PY scripts/m13_train.py ")]


def _ups(calls):
    return [c for c in calls if c.startswith("systemd-run")]


def test_e2_chain_static():
    """bash -n; тело — функция main (вызов и exit — последней строкой, правка файла во время ожидания логику не подменит);
    шапка — юнит turnir-e2 для (ii′) с ExecStopPost= и для (а), снятие turnir-e1 с проверкой (22.1), подъём после перезагрузки;
    журналы турнира и M13, их таблицы и metrics.json цепочка не читает (тест до заморозки, 22.1) — только пишет «>>»."""
    ch = CHAIN.read_text()
    L = ch.rstrip("\n").split("\n")
    assert subprocess.run(["bash", "-n", str(CHAIN)]).returncode == 0
    assert L[-1] == 'main "$@"; exit' and L[-2] == "}" and sum(s.startswith("main() {") for s in L) == 1
    assert ("-p MemorySwapMax=0 -p OOMPolicy=continue -p ExecStopPost='-/usr/bin/bash scripts/turnir_e2_chain.sh turnir_up' \\\n"
            "#     -E PATH=\"$PATH\" -E HOME=\"$HOME\" -E E2_MODE=ii "
            "bash -c \"bash scripts/turnir_e2_chain.sh >> runs/turnir_e2_chain.log 2>&1\"") in ch
    assert ("-p MemorySwapMax=0 -p OOMPolicy=continue -E PATH=\"$PATH\" -E HOME=\"$HOME\" -E E2_MODE=a \\\n"
            "#     bash -c \"bash scripts/turnir_e2_chain.sh >> runs/turnir_e2_chain.log 2>&1\"") in ch
    assert ("systemctl --user is-active --quiet turnir-e2 && [ -f runs/TURNIR_E1_g1.done ] && \\\n#     [ ! -f runs/UzSohn_M13.done ] && "
            "! pgrep -f 'scripts/[t]urnir_train.py' > /dev/null && systemctl --user stop turnir-e1") in ch
    assert "cd ~/uzsign/osnovnaya_model && bash scripts/turnir_e2_chain.sh turnir_up" in ch
    assert ch.index("[ \"${1:-}\" = turnir_up ] && { turnir_up 2>&1 | tee -a runs/turnir_e2_chain.log; exit 0; }") < \
        ch.index("trap turnir_up EXIT") < ch.index("until ")
    code = "\n".join(s for s in L if not s.lstrip().startswith("#"))
    for name in ("turnir_e1_chain.log", "m13_chain.log", "stoprule.log", "export.log", "export_failed.tsv", "train_journal.csv",
                 "pairs.md", "turnir_summary.csv", "tables.out", "m13_tables", "M13_report", "metrics.json"):
        assert not re.search(r"\b(cat|tail|head|grep|awk|sed|cut|jq|less|open)\b[^|;&>\n]*" + re.escape(name), code), name
        assert not re.search(r"<\s*\S*" + re.escape(name), code), name
    assert code.count("tail -1") == 2 and "uzsohn_e2_*) say \"$tag $f: $(tail -1 $log)\"" in code  # вывод Э1 (тест) — не в журнал


def test_e2_chain_ii_full(tmp_path):
    """(ii′), нормальный путь: turnir-e1 снят → правило «продолжается» (вывод — в stoprule.log, не в журнал Э2) → код = хешу →
    проба (команда 22.10 п. 3, 2 процесса) → контроль и 8 шагов 22.3 (затравка 48, --val-only, флаги рычагов, упавший прогон — ещё
    раз по одному) → решения uzsohn_sel e2 по цепочке текущих → UzSohn в Э1 (22.8: uzsohn_e1_*, 42–46, без --val-only, вывод теста —
    не в журнал; корпус с переносом — от своего S+B) → маркеры; при выходе turnir-e1 пересоздаётся один раз (J = 1 + 1); второй
    подъём (ExecStopPost=) охрана is-active не пускает; повтор юнита после маркеров — выход без прогонов."""
    om, env = _chain_case(tmp_path, accept="U01b r3")
    (tmp_path / "fail_uzsohn_e2_bukva_v0_fold2_48").write_text("1")
    r, calls, m13 = _run_chain(om, env)
    out = r.stdout
    assert r.returncode == 0, out + r.stderr
    assert "правило остановки: ветка UzSohn продолжается" in out and "Δ" not in out
    assert "Δ = +1.00 (вывод правила) src:../uzsign_e1/src None True" in (om / "runs/TURNIR/stoprule.log").read_text()  # строка 51
    i_sr = calls.index("PY scripts/turnir_eval.py stoprule")
    assert calls.index("systemctl --user is-active --quiet turnir-e1") < i_sr < calls.index("PY -m pytest -q -p no:cacheprovider tests/test_sohn.py tests/test_turnir_e2.py")
    assert sorted(m13[:2]) == PROBE and "параллельность: 2" in out and (om / "runs/UZSOHN/e2_probe/J").read_text() == "2\n"
    want = Counter(f"--set {s} --fold {f} --seed 48 --tag uzsohn_e2_{s}_{k} --input {i} {x}--val-only"
                   for k, (i, x) in LEV.items() for s in ("slovo", "bukva") for f in FOLDS_P)
    want["--set bukva --fold fold2 --seed 48 --tag uzsohn_e2_bukva_v0 --input  --val-only"] += 1  # упал → ещё раз, по одному
    assert Counter(c for c in m13 if "uzsohn_e2_" in c) == want and "!!! ОШИБКА uzsohn_e2_bukva_v0 fold2 seed48" in out
    sel = [c[len("PY scripts/uzsohn_sel.py "):] for c in calls if c.startswith("PY scripts/uzsohn_sel.py ")]
    assert sel == ["selftest", "e2 v0 in_u02s U02-1", "e2 v0 in_u02c U02-2", "e2 v0 in_u01a U01a", "e2 v0 in_u04 U04",
                   "e2 v0 in_u01b U01b", "e2 in_u01b in_u01b-r2 r2", "e2 in_u01b in_u01b-r3 r3", "e2 in_u01b-r3 in_u01b-r3-r4 r4"]
    want1 = Counter()
    for s in range(42, 47):
        for d in ("bukva", "slovo"):
            want1.update(f"--set {d} --fold {f} --seed {s} --tag uzsohn_e1_{d} --input u01b --ema" for f in FOLDS_P)
        want1[f"--set sb --fold all --seed {s} --tag uzsohn_e1_sb --input u01b --ema"] += 1
        for f in ("S01", "S02"):
            want1[f"--set uzsl --fold {f} --seed {s} --tag uzsohn_e1_uzsl_pre --input u01b --ema --init "
                  f"runs/UzSohn/uzsohn_e1_sb/all/seed{s}/best.pt"] += 1
            want1[f"--set uzsl --fold {f} --seed {s} --tag uzsohn_e1_uzsl_scratch --input u01b --ema"] += 1
    assert Counter(c for c in m13 if "uzsohn_e1_" in c) == want1 and len(m13) == 2 + 91 + 75
    at = lambda t: [j for j, c in enumerate(m13) if f"--tag {t} " in c]  # noqa: E731
    assert max(at("uzsohn_e1_sb")) < min(at("uzsohn_e1_uzsl_pre")) and max(at("uzsohn_e2_slovo_in_u01b-r3-r4")) < min(at("uzsohn_e1_bukva"))
    assert "ТЕСТ" not in out and "uzsohn_e1_uzsl_pre S01 seed42: готово" in out
    assert (om / "runs/UzSohn_E2.done").read_text() == "u01b,r3" and (om / "runs/UzSohn_E2_E1.done").is_file()
    assert not any(" HOLD=" in c for c in calls) and not (om / "runs/TURNIR_HOLD_E2").exists()
    up = _ups(calls)
    assert len(up) == 1 and up[0].startswith(f"systemd-run --user --unit=turnir-e1 --collect -p WorkingDirectory={om} -p MemoryMax=40G "
                                             "-p MemorySwapMax=0 -E PATH=") and "юнит turnir-e1 пересоздан" in out
    assert up[0].endswith("-E TURNIR_JOBS=1 -E TURNIR_JOBS_SMALL=1 bash -c bash scripts/turnir_e1_chain.sh >> runs/turnir_e1_chain.log 2>&1")
    r, calls, m13 = _run_chain(om, env, "turnir_up")  # ExecStopPost= после trap: turnir-e1 уже активен
    assert r.returncode == 0 and len(_ups(calls)) == 1 and calls[-1] == "systemctl --user is-active --quiet turnir-e1"
    n = len(m13)
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == 0 and "Э2 уже завершён" in r.stdout and len(m13) == n and len(_ups(calls)) == 1


@pytest.mark.parametrize("case, rc, says, n_m13, n_up", [
    ("no_ok_12h", 1, "!!! нет runs/TURNIR_E2_OK через 12 ч после UzSohn_M13.done", 0, 1),
    ("stoprule_fail", 1, "!!! правило остановки не посчитано", 0, 1),
    ("closed", 0, "ветка UzSohn ЗАКРЫТА — Э2 не начинается", 0, 1),
    ("hash", 1, "≠ сверенному хешу", 0, 1),
    ("e1_active", 1, "!!! юнит turnir-e1 активен", 0, 0),
    ("run_fails_twice", 1, "!!! uzsohn_e2_slovo_v0: готово 4 из 5", 2 + 11, 1)])
def test_e2_chain_ii_stops(tmp_path, case, rc, says, n_m13, n_up):
    """(ii′), выходы без Э2 или стоп: нет хеша 12 ч после M13 (время — mtime маркера M13), правило не посчитано («!!!»), ветка
    закрыта, код ≠ хешу маркера, turnir-e1 не снят (правило не считается, ГП — турниру), прогон упал дважды; при каждом выходе,
    кроме «turnir-e1 активен», turnir-e1 пересоздаётся ровно один раз."""
    om, env = _chain_case(tmp_path)
    if case == "no_ok_12h":
        (om / "runs/TURNIR_E2_OK").unlink()
        t = time.time() - 13 * 3600
        os.utime(om / "runs/UzSohn_M13.done", (t, t))
    elif case in ("stoprule_fail", "closed"):
        (tmp_path / "stoprule").write_text("fail" if case == "stoprule_fail" else "closed")
    elif case == "hash":
        (om / "src/mpk/sohn.py").write_text("# правка после сверки\n")
        _git(om, "commit", "-qam", "после сверки")
    elif case == "e1_active":
        (tmp_path / "active_turnir-e1").touch()
    else:
        (tmp_path / "fail_uzsohn_e2_slovo_v0_fold3_48").write_text("2")
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == rc and says in r.stdout, (r.stdout, r.stderr)
    assert len(m13) == n_m13 and len(_ups(calls)) == n_up and not (om / "runs/UzSohn_E2.done").exists()
    assert ("PY scripts/turnir_eval.py stoprule" in calls) == (case != "e1_active")
    assert not any(c.startswith("PY scripts/uzsohn_sel.py e2") for c in calls)


def test_e2_chain_mode_a(tmp_path):
    """(а), E2_MODE=a: придержка runs/TURNIR_HOLD_E2 («PID boot_id turnir-e2» этой загрузки) — по маркеру группы 1, стоит во всех
    прогонах; правило считает turnir-e1 (цепочка ждёт stoprule.md новее маркера M13); нет хеша 12 ч → (б): придержка снимается,
    хеш ждётся дальше, затем придержка снова; при выходе снята переименованием; turnir-e1 не трогается; проба: OOM → по 1 процессу."""
    om, env = _chain_case(tmp_path)
    (om / "runs/TURNIR_E2_OK").unlink()
    (om / "runs/TURNIR_E1_g1.done").touch()
    t = time.time() - 13 * 3600
    os.utime(om / "runs/UzSohn_M13.done", (t, t))
    (om / "runs/TURNIR/stoprule.md").write_text("ветка UzSohn продолжается", encoding="utf-8")
    (tmp_path / "sleep_hook").write_text(f"[ -f runs/TURNIR_E2_OK ] || cp {tmp_path / 'ok'} runs/TURNIR_E2_OK\n")  # хеш — позже 12 ч
    (tmp_path / "oom").touch()
    r, calls, m13 = _run_chain(om, env, E2_MODE="a")
    out = r.stdout
    assert r.returncode == 0, out + r.stderr
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    holds = {c.partition(" HOLD=")[2] for c in calls if c.startswith("PY scripts/m13_train.py ")}
    assert len(holds) == 1 and holds.pop().split()[1:] == [boot, "turnir-e2"] and len(m13) == 2 + 90
    assert out.count("придержка поставлена") == 2 and out.count("придержка снята") == 2 and "вариант (б)" in out
    assert out.index("вариант (б)") < out.rindex("придержка поставлена") < out.index("проба памяти")
    assert not (om / "runs/TURNIR_HOLD_E2").exists() and list((om / "runs").glob("TURNIR_HOLD_E2.snyat_*"))
    assert "параллельность: 1" in out and (om / "runs/UZSOHN/e2_probe/J").read_text() == "1\n"
    assert not any(c.startswith(("systemd-run", "systemctl")) for c in calls) and "PY scripts/turnir_eval.py stoprule" not in calls
    assert (om / "runs/UzSohn_E2.done").read_text() == "" and not (om / "runs/UzSohn_E2_E1.done").exists()


def test_run_job_hold(tmp_path, monkeypatch, capsys):
    """22.10 п. 4 (только при (а)): run_job ждёт придержку Э2 перед weekend_gate; в силе — та же загрузка и юнит активен, иначе —
    строка в журнал и прогон идёт; без файла — прежний путь (ни строки, ни systemctl)."""
    import turnir_train as tt
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "systemctl").write_text(f'#!/usr/bin/env bash\necho "$*" >> {tmp_path}/sc.log\n[ -f {tmp_path}/active ]\n')
    (stub / "systemctl").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    monkeypatch.setattr(tt, "HOLD", tmp_path / "TURNIR_HOLD_E2")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert not tt.held() and capsys.readouterr().out == "" and not (tmp_path / "sc.log").exists()
    tt.HOLD.write_text(f"123 {boot} turnir-e2\n")
    assert not tt.held() and "придержка устарела" in capsys.readouterr().out  # юнит неактивен (SIGKILL цепочки)
    (tmp_path / "active").touch()
    assert tt.held() and capsys.readouterr().out == "" and (tmp_path / "sc.log").read_text().endswith("--user is-active --quiet turnir-e2\n")
    for bad in ("123 другая-загрузка turnir-e2", "123", ""):  # перезагрузка; испорченный файл
        tt.HOLD.write_text(bad)
        assert not tt.held() and "придержка устарела" in capsys.readouterr().out, bad
    seq, calls = iter([True, True, False]), []
    monkeypatch.setattr(tt, "held", lambda: next(seq))
    monkeypatch.setattr(tt.time, "sleep", calls.append)

    class Gate(Exception):
        pass

    def gate(cmd, **kw):
        calls.append(Path(cmd[1]).name)
        raise Gate

    monkeypatch.setattr(tt.subprocess, "run", gate)
    with pytest.raises(Gate):
        tt.run_job({"out": str(tmp_path / "cell/fold1/seed0")})
    assert calls == [60, 60, "weekend_gate.sh"]



# ---------------------------------------------------------------- рецензия Э2: строки и печать стенда, стоимость, цепочка
def test_e3_row_is_three_of_five(stand):
    """П25: «Sohn×3» — среднее softmax 3 затравок по всем C(5, 3), против одиночки; Δ — независимо от correct_ens (сочетания,
    argmax, macro по исполнителям) — рецензия Э2: мутант T01 (N = 4)."""
    stand()
    for c in te.C:
        if c["model"] == "Sohn" and c["ds"] == "Slovo":
            te.export_cell(c, 1)
    sm = te.load_model(te.PRED / "Slovo/Sohn/native/scratch")
    ids, signer, gloss = te.align([sm])
    seeds, cls = sorted(sm), sm[42]["classes"]
    P = {s: sm[s]["probs"][np.searchsorted(sm[s]["ids"], ids)].astype(np.float32) for s in seeds}
    c3 = np.mean([cls[sum(P[s] for s in cb).argmax(1)] == gloss for cb in itertools.combinations(seeds, 3)], 0)
    c1 = np.mean([cls[P[s].argmax(1)] == gloss for s in seeds], 0)
    d = 100 * np.mean([c3[signer == s].mean() - c1[signer == s].mean() for s in sorted(set(signer) - {"other"})])
    assert te.e3_row("Slovo", sm).split(" | ")[2] == f"{d:+.2f}"


def test_outside_print_both_main_pairs(stand, monkeypatch):
    """22.7 (Б): обе главные пары П6 на Slovo (UzSohn − A1 и UzSohn − SL-GCN, рецепт SL-GCN — общий) на исполнителях вне
    валидаций, 99,875 % — рецензия Э2: мутант T02 (SL-GCN выпал из печати)."""
    stand(UZ)
    run_stand(te)
    monkeypatch.setattr(te, "E2_OUT_SHA", hashlib.sha256("\n".join(sorted(OUTSIDE)).encode()).hexdigest())
    tail = te.e2_tail()
    for b, rec in (("A1", "native"), ("SL-GCN", "shared")):
        ma, mb = (te.load_model(te.PRED / f"Slovo/{x}/{r}/scratch") for x, r in (("UzSohn", "native"), (b, rec)))
        ids, signer, gloss = te.align([ma, mb])
        k = np.isin(signer, sorted(OUTSIDE))
        r = te.paired(te.correct_ens(ma, 1, ids, gloss)[k], te.correct_ens(mb, 1, ids, gloss)[k], signer[k], te.bonf(8), "Slovo",
                      True, te.B_MAIN)
        row = next(x for x in tail if x.startswith(f"| Slovo | {UZ_NAME} − {b} — вне валидаций Э2 (7 исп.) |"))
        assert row.split(" | ")[2:4] == [f"{r['delta']:+.2f}", f"[{r['lo']:+.2f}; {r['hi']:+.2f}]"], b


def test_lever_names_match_steps():
    """П21: подпись «UzSohn (Э2: …)» — имена шагов 22.3 (U02-1 = u02s, U02-2 = u02c, …); после слияния — одна таблица имён с
    uzsohn_sel.E2_STEPS — рецензия Э2: мутант T07 (U02-1 ↔ U02-2)."""
    m = {"input": ["u02s", "u02c", "u01a", "u04", "u01b"], "flags": {"part_tokens": True}, "ema": True, "balanced": True}
    assert te.levers(m) == "U02-1, U02-2, U01a, U04, U01b, № 2, № 3, № 4"
    import uzsohn_sel
    if hasattr(uzsohn_sel, "E2_STEPS"):  # дерево после слияния веток
        assert te.LEVER == {t: s for s, t in uzsohn_sel.E2_STEPS.items() if not t.startswith("r")}
        assert te.E2_TOK == {t: s.replace("r", "№ ") if s.startswith("r") else s for s, t in uzsohn_sel.E2_STEPS.items()}


@pytest.mark.parametrize("flags", [{"cos_head": True}, {}, {"part_tokens": True}])
def test_cost_uzsohn_without_input_tokens(tmp_path, monkeypatch, flags):
    """Входа (а′) нет — приняты только № 2–4: сеть на 118 точках и preprocess (708 столбцов; при № 2 — и маска частей), без отказа
    — рецензия Э2: мутант T08 (всегда 122 точки); № 2 — после слияния ветки рычагов."""
    from mpk import sohn
    if "part_tokens" in flags and not hasattr(sohn, "PartTokens"):
        pytest.skip("№ 2 (PartTokens) — в ветке turnir-e2-levers, не здесь")
    fl = {k: False for k in ("parts", "hand_gcn", "pose", "hand_cross", "ms_conv", "attn_pool", "cos_head", "aux_shape")} | flags
    tc, c = _cost_run(tmp_path, monkeypatch, {"input": [], "channels": 708, "flags": fl, "ema": True, "balanced": "cos_head" in flags})
    r = tc.uzsohn_cell(c)
    torch.manual_seed(0)
    net = sohn.SohnNet(1001, channels=708, **flags, **({"tokens": ()} if "part_tokens" in flags else {}))
    assert r["T"] == 47 and r["gflops"] > 0 and r["params_m"] == sohn.keras_param_count(net)["trainable"] / 1e6


def test_e2_chain_mode_explicit_and_up_log(tmp_path):
    """22.1: режим — только явно (ii — (ii′) при «да» автора, a — (а)): пусто или иное — «!!!» в самом начале, без подъёма turnir-e1
    и без придержки (рецензия Э2: V4). Подъём аргументом turnir_up (ExecStopPost=, вручную) — строка и в журнал Э2 (F6)."""
    om, env = _chain_case(tmp_path)
    for mode in ("", "b"):
        r, calls, _ = _run_chain(om, env, E2_MODE=mode)
        assert r.returncode == 1 and f"!!! E2_MODE={mode}: нужно ii" in r.stdout and calls == [], r.stdout
    r, calls, _ = _run_chain(om, env, "turnir_up")
    assert r.returncode == 0 and len(_ups(calls)) == 1 and "юнит turnir-e1 пересоздан" in r.stdout
    assert "юнит turnir-e1 пересоздан" in (om / "runs/turnir_e2_chain.log").read_text()


@pytest.mark.parametrize("case", ["interrupted", "failed", "gpu_oom"])
def test_e2_chain_probe_cases(tmp_path, case):
    """22.10 п. 3: каталог пробы без итога J (оборвалась: юнит убит systemd-oomd, перезагрузка) — по 1 процессу без повтора пробы;
    упала без OOM — «!!!», стоп, каталог в сторону, повтор юнита пробует заново; нехватка памяти ГП в журнале пробы — как OOM: по 1
    процессу (рецензия Э2: F1, F3)."""
    om, env = _chain_case(tmp_path)
    if case == "interrupted":
        (om / "runs/UZSOHN/e2_probe/fold1/seed99").mkdir(parents=True)
    else:
        (tmp_path / "probe_rc").write_text("" if case == "failed" else "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    r, calls, m13 = _run_chain(om, env)
    probe = [c for c in m13 if "--tag probe_e2" in c]
    if case == "failed":
        assert r.returncode == 1 and "!!! проба упала без OOM" in r.stdout and len(probe) == 2 and len(_ups(calls)) == 1
        assert not (om / "runs/UZSOHN/e2_probe").exists() and len(list((om / "runs/UZSOHN").glob("e2_probe.upala_*/fold1.log"))) == 1
        (tmp_path / "probe_rc").unlink()
        (tmp_path / "active_turnir-e1").unlink()
        r, calls, m13 = _run_chain(om, env)
        assert r.returncode == 0 and "параллельность: 2" in r.stdout and len([c for c in m13 if "--tag probe_e2" in c]) == 4
    else:
        assert r.returncode == 0 and "параллельность: 1" in r.stdout and (om / "runs/UZSOHN/e2_probe/J").read_text() == "1\n"
        assert len(probe) == (0 if case == "interrupted" else 2) and ("!!! проба памяти оборвана" in r.stdout) == (case == "interrupted")


def test_e2_chain_ii_e1_back_before_probe(tmp_path):
    """(ii′): turnir-e1 снова активен после правила остановки (поднят вручную) → до пробы и прогонов «!!!», выход, второго подъёма нет
    (охрана is-active) — рецензия Э2: мутант C01."""
    om, env = _chain_case(tmp_path)
    (tmp_path / "sleep_hook").write_text(f"[ -f runs/TURNIR/stoprule.md ] && touch {tmp_path}/active_turnir-e1\n")
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == 1 and "!!! юнит turnir-e1 активен" in r.stdout and m13 == [] and _ups(calls) == []


@pytest.mark.parametrize("gib, j", [(37, 1), (36, 2)])
def test_e2_chain_probe_peak_threshold(tmp_path, gib, j):
    """22.10 п. 3: проба без OOM, пик cgroup > 36 ГиБ → по 1 процессу; ровно 36 ГиБ → 2 — рецензия Э2: мутант C02."""
    om, env = _chain_case(tmp_path)
    (tmp_path / "cg/memory.peak").write_text(str(gib << 30))
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == 0 and f"параллельность: {j}" in r.stdout and (om / "runs/UZSOHN/e2_probe/J").read_text() == f"{j}\n"


def test_e2_chain_ii_waits_for_ok_up_to_12h(tmp_path):
    """(ii′): хеш пришёл через 11 ч после UzSohn_M13.done (< 12 ч) → Э2 идёт, не выход — рецензия Э2: мутант C03."""
    om, env = _chain_case(tmp_path)
    (om / "runs/TURNIR_E2_OK").unlink()
    t = time.time() - 11 * 3600
    os.utime(om / "runs/UzSohn_M13.done", (t, t))
    (tmp_path / "sleep_hook").write_text(f"[ -f runs/TURNIR_E2_OK ] || cp {tmp_path / 'ok'} runs/TURNIR_E2_OK\n")
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == 0 and "через 12 ч" not in r.stdout and (om / "runs/UzSohn_E2.done").is_file(), r.stdout


def _b10_case(tmp_path):
    """Б10: master — коммит Э2 без рычагов; коммит рычагов сверх него (ветка lev) сверен заранее — его хеш в runs/TURNIR_E2_PREOK."""
    om, env = _chain_case(tmp_path)
    _git(om, "branch", "-M", "master")
    _git(om, "checkout", "-q", "-b", "lev")
    with open(om / "src/mpk/sohn.py", "a", encoding="utf-8") as f:
        f.write("# рычаги\n")
    _git(om, "commit", "-qam", "рычаги")
    lev = _git(om, "rev-parse", "HEAD")
    _git(om, "checkout", "-q", "master")
    (om / "runs/TURNIR_E2_PREOK").write_text(lev + "\n")
    (om / "runs/TURNIR_E2_OK").unlink()
    return om, env, lev


def test_e2_chain_b10_preok_fast_forward(tmp_path):
    """Б10: после UzSohn_M13.done цепочка сама перематывает master на сверенный заранее коммит и пишет TURNIR_E2_OK — Э2 идёт
    без человека; код Э2 = сверенному (проверка строк 117–121 проходит на перемотанном дереве)."""
    om, env, lev = _b10_case(tmp_path)
    h0 = _git(om, "hash-object", "scripts/turnir_e2_chain.sh")
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == 0 and "master перемотан на сверенный заранее" in r.stdout, r.stdout
    assert f"старт; блоб цепочки {h0}" in r.stdout   # к3 0049: блоб запущенной цепочки — в журнал, для сверки с коммитом PREOK
    assert _git(om, "rev-parse", "HEAD") == lev and _git(om, "symbolic-ref", "--short", "HEAD") == "master"
    assert (om / "runs/TURNIR_E2_OK").read_text().split()[0] == lev and (om / "runs/UzSohn_E2.done").is_file()


@pytest.mark.parametrize("case", ["not_ff", "dirty", "not_master", "chain_differs", "short"])
def test_e2_chain_b10_falls_back(tmp_path, case):
    """Б10: master сдвинулся после сверки (не fast-forward), правка отслеживаемого файла, не ветка master, цепочка в коммите
    ≠ запущенной (к3 0049) или в PREOK не полный хеш (к1 0150, Б10-д) → «!!!», HEAD не трогается, обычный путь: ждём
    runs/TURNIR_E2_OK (приходит позже — Э2 идёт)."""
    om, env, lev = _b10_case(tmp_path)
    say = "!!! перемотка на " + lev
    if case == "short":
        (om / "runs/TURNIR_E2_PREOK").write_text(_git(om, "rev-parse", "--short", lev) + "\n")
        say = "!!! runs/TURNIR_E2_PREOK: в 1-й строке нет полного хеша"
    elif case == "chain_differs":   # коммит PREOK сверх рычагов меняет файл цепочки: перемотка прошла бы, а затем стоп по H0
        _git(om, "checkout", "-q", "lev")
        with open(om / "scripts/turnir_e2_chain.sh", "a", encoding="utf-8") as f:
            f.write("# правка цепочки после старта юнита\n")
        _git(om, "commit", "-qam", "цепочка иная")
        lev = _git(om, "rev-parse", "HEAD")
        _git(om, "checkout", "-q", "master")
        (om / "runs/TURNIR_E2_PREOK").write_text(lev + "\n")
        say = "!!! перемотка на " + lev
    elif case == "not_ff":
        (om / "notes.txt").write_text("правка master после сверки\n")
        _git(om, "add", "notes.txt")
        _git(om, "commit", "-qm", "master сдвинулся")
    elif case == "dirty":
        with open(om / ".gitignore", "a", encoding="utf-8") as f:
            f.write("# правка без коммита\n")
    elif case == "not_master":
        _git(om, "checkout", "-q", "--detach")
    head = _git(om, "rev-parse", "HEAD")
    (tmp_path / "sleep_hook").write_text(f"[ -f runs/TURNIR_E2_OK ] || cp {tmp_path / 'ok'} runs/TURNIR_E2_OK\n")
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == 0 and say in r.stdout and "перемотан" not in r.stdout, r.stdout
    assert _git(om, "rev-parse", "HEAD") == head != lev and (om / "runs/UzSohn_E2.done").is_file()


@pytest.mark.parametrize("stale", [False, True])
def test_e2_chain_a_no_stoprule_2h(tmp_path, stale):
    """(а): stoprule.md нет (или он старше UzSohn_M13.done) через 2 ч после маркера M13 → «!!!», выход, придержка снята (trap);
    бесконечное ожидание — провал по таймауту — рецензия Э2: мутант C04."""
    om, env = _chain_case(tmp_path)
    (om / "runs/TURNIR_E1_g1.done").touch()
    t = time.time() - 3 * 3600
    os.utime(om / "runs/UzSohn_M13.done", (t, t))
    if stale:
        (om / "runs/TURNIR/stoprule.md").write_text("ветка UzSohn продолжается", encoding="utf-8")
        os.utime(om / "runs/TURNIR/stoprule.md", (t - 3600, t - 3600))
    r = subprocess.run(["bash", "scripts/turnir_e2_chain.sh"], cwd=om, env={**env, "E2_MODE": "a"}, capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 1 and "!!! нет runs/TURNIR/stoprule.md через 2 ч" in r.stdout, r.stdout
    assert not (om / "runs/TURNIR_HOLD_E2").exists() and list((om / "runs").glob("TURNIR_HOLD_E2.snyat_*"))


def test_e2_chain_dirty_code_stops(tmp_path):
    """Незакоммиченная правка файла кода Э2 (HEAD = хешу маркера) — «!!!», стоп до пробы и прогонов — рецензия Э2: мутант C05."""
    om, env = _chain_case(tmp_path)
    with open(om / "scripts/m13_train.py", "a", encoding="utf-8") as f:
        f.write("# правка без коммита\n")
    r, calls, m13 = _run_chain(om, env)
    assert r.returncode == 1 and "!!! незакоммиченный код" in r.stdout and m13 == []


# ---------------------------------------------------------------- Б9: выгрузка валидации M13 / UzSohn (scripts/turnir_val_m13.py)
import builtins  # noqa: E402
import io  # noqa: E402

import turnir_val_m13 as tv  # noqa: E402

SENT = 0.987654  # «top-1 теста» в metrics.json прогонов: не должен попасть ни в печать, ни в файлы выгрузки


def _fake_val(base, skill, bad=()):
    """Подмена val_logits: валидация фолда из разбиения синтетики; сверка с log.csv сходится, кроме прогонов bad."""
    split = json.loads((base / "OM/splits/slovo_p5.json").read_text())["folds"]
    clips = {c["sample_id"]: c for c in json.loads(str(np.load(base / "OM/cache/M13/slovo.npz")["clips"]))}

    def f(d, threads):
        va = split[d.parent.name]["val"]
        gloss = np.array([clips[i]["gloss"] for i in va])
        lg = logits(gloss, skill["UzSohn" if "uzsohn_e1" in str(d) else "Sohn"], np.random.default_rng(int(d.name[4:])))
        t = float((CLS[lg.argmax(1)] == gloss).mean())
        return dict(ids=np.array(va), logits=lg, names=list(CLS), signer=np.array([clips[i]["signer_id"] for i in va]), gloss=gloss,
                    top1=t, top1_log=t + (0.5 if str(d).endswith(bad) else 0), epoch=7)
    return f


def test_b9_val_export_feeds_sohn_crowd(stand, monkeypatch, capsys):
    """Б9: без выгрузки «толпы Sohn» на Slovo нет; после — есть (состав по валидации), прежние строки сводки — бит в бит; файлы
    теста прогонов (probs.npz, predictions*.csv, logits.npz) не открываются, «top-1 теста» нигде не печатается и не пишется."""
    base = stand(UZ)
    runs = base / "OM/runs/UzSohn"
    for d in runs.glob("*/*/seed*"):
        (d / "best.pt").write_bytes(b"x")
        (d / "metrics.json").write_text(json.dumps({"top1": SENT, "top1_best": SENT} | json.loads((d / "metrics.json").read_text())))
    run_stand(te)
    rows0 = (base / "OM/runs/TURNIR/turnir_summary.csv").read_text().splitlines()
    assert not any(",ens_mixed," in r and r.startswith("Slovo,") and "Sohn" in r for r in rows0)
    seen = []
    for mod, name in ((builtins, "open"), (io, "open"), (np, "load")):
        real = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda p, *a, _r=real, **k: (seen.append(str(p)), _r(p, *a, **k))[1])
    capsys.readouterr()
    bad = tv.export(1, logits_fn=_fake_val(base, {"Sohn": 1.6, "UzSohn": 2.0}, bad=("uzsohn_e1_slovo/fold2/seed44",)))
    out = capsys.readouterr().out
    monkeypatch.undo()
    point(lambda k, v: monkeypatch.setattr(te, k, v), base)
    assert bad == 1 and "!!! сверка валидации не пройдена" in out and str(SENT)[:6] not in out
    assert tv.check() == 1   # к1 0154: несошедшийся прогон — пропуск полноты, не молча
    assert any(p.endswith("best.pt") for p in seen) and not [p for p in seen if Path(p).name.startswith(("probs", "predictions", "logits"))]
    vf = sorted((base / "OM/runs/TURNIR/preds").rglob("*__val__seed*.npz"))
    assert len(vf) == 2 * 25 - 1 and not (te.PRED / "Slovo/UzSohn/native/scratch/fold2__val__seed44.npz").exists()
    assert all({*np.load(f)["role"]} == {"val"} for f in vf)
    assert not any("UzSL" in str(f) for f in vf)  # корпус — вложенный LOSO, валидация не нужна
    meta = (te.PRED / "Slovo/Sohn/native/scratch/val_export.json").read_text()
    assert str(SENT)[:6] not in meta and "best_pt_sha256" in meta
    assert set(te.load_model(te.PRED / "Slovo/Sohn/native/scratch")) == set(range(42, 47))  # тестовые затравки — прежние
    run_stand(te)
    rows1 = (base / "OM/runs/TURNIR/turnir_summary.csv").read_text().splitlines()
    mix = [r for r in rows1 if r.startswith("Slovo,") and ",ens_mixed," in r and "Sohn" in r]
    assert len(mix) == 2 and all("val-состав" in r for r in mix)  # N = 3 и 5


@pytest.mark.parametrize("pt", [False, True])
def test_b9_val_logits_real_net_reads_only_val(tmp_path, monkeypatch, pt):
    """pt — № 2 (part_tokens; есть только в ветке рычагов / слитом дереве, иначе пропуск; к1 0154, к3 0053). Настоящий SohnNet и m13_train.predict на синтетике: предсказывается только валидация (индексы va), тест — никогда; логиты =
    логитам той же сети; val_top1 эпохи best.pt — из log.csv."""
    import m13_train as mt
    from mpk import sohn
    rng = np.random.default_rng(0)
    n, T = 9, 6
    xy = rng.normal(0.5, 0.1, (n * T, sohn.NUM_NODES, 2)).astype(np.float32)
    recs = mt.Recs(xy, np.zeros((n * T, 4), bool), np.arange(0, n * T + 1, T))
    glosses = [str(CLS[k % 3]) for k in range(n)]
    clips = [dict(sample_id=f"r{k}", signer_id=f"S{k % 3:02d}", gloss=g) for k, g in enumerate(glosses)]
    tr, va, tst = [0, 1, 2], [3, 4, 5], [6, 7, 8]
    monkeypatch.setattr(mt, "records", lambda *a, **k: (recs, glosses, clips, (tr, va, tst)))
    tv._records.cache_clear()
    calls = []
    real = mt.predict
    monkeypatch.setattr(mt, "predict", lambda model, r, lab, idx, *a: (calls.append(list(idx)), real(model, r, lab, idx, *a))[1])
    if pt and "part_tokens" not in inspect.signature(sohn.SohnNet).parameters:
        pytest.skip("№ 2 нет в этом дереве")
    torch.manual_seed(0)
    names = sorted(set(glosses))
    net = sohn.SohnNet(len(names), sohn.CFG["dim"], **({"part_tokens": True} if pt else {}))
    d = tmp_path / "slovo/fold1/seed42"
    d.mkdir(parents=True)
    torch.save({"model": net.state_dict(), "epoch": 2, "names": names}, d / "best.pt")
    (d / "metrics.json").write_text(json.dumps({"set": "slovo", "fold": "fold1", "seed": 42, "flags": {"part_tokens": True} if pt else {},
                                                "input": [], "top1": SENT}))
    with open(d / "log.csv", "w", newline="") as f:
        csv.writer(f).writerows([["epoch", "step", "loss", "val_loss", "val_top1", "lr", "sec"], [1, 1, 0, 0, 0.1, 0, 0], [2, 2, 0, 0, 0.25, 0, 0]])
    r = tv.val_logits(d, 1)
    assert calls == [va]
    assert list(r["ids"]) == ["r3", "r4", "r5"] and r["top1_log"] == 0.25 and r["epoch"] == 2 and r["names"] == names
    lab = np.array([names.index(glosses[i]) for i in va])
    ref, _ = real(net, recs, np.concatenate([np.full(3, -1), lab, np.full(3, -1)]), va, torch.device("cpu"), 0.1)
    assert np.allclose(r["logits"], ref, atol=1e-5) and r["top1"] == float((ref.argmax(1) == lab).mean())


@pytest.mark.parametrize("first", ["mismatch", "no_best"])
def test_b9_first_dir_only(tmp_path, monkeypatch, capsys, first):
    """к3 0053 разд. 1.2: у пары (фолд, затравка) — только первый каталог с probs.npz (как export_cell); его отказ — «!!!», файла нет,
    ко второму каталогу (полному, сходящемуся) не переходим; check() видит пропуск."""
    dirs = []
    for src in ("A", "B"):
        d = tmp_path / src / "slovo/fold1/seed42"
        d.mkdir(parents=True)
        for f in ("probs.npz", "metrics.json", "best.pt"):
            if not (src == "A" and first == "no_best" and f == "best.pt"):
                (d / f).write_text("x")
        dirs.append(d)
    od = tmp_path / "cell"
    od.mkdir()
    monkeypatch.setattr(te, "C", [dict(kind="m13", ds="Slovo", model="Sohn", recipe="native")])
    monkeypatch.setattr(te, "src_dirs", lambda c: list(dirs))
    monkeypatch.setattr(te, "cell_dir", lambda c: od)
    used = []
    def fake(d, threads):
        used.append(d)
        n = 20   # сдвиг 0,5 · 20 = 10 записей > допуска max(2; 0,5 % n)
        return dict(ids=np.array([f"r{k}" for k in range(n)]), logits=np.zeros((n, 3), np.float32), names=["x", "y", "z"],
                    signer=np.full(n, "S1"), gloss=np.full(n, "x"), top1=0.0 if d == dirs[0] else 0.5, top1_log=0.5, epoch=1)
    assert tv.export(1, logits_fn=fake) == 1
    assert "!!!" in capsys.readouterr().out
    assert dirs[1] not in used and not list(od.glob("*__val__*.npz"))
    assert tv.check() == 1



@pytest.mark.parametrize("fn", ["check", "export"])
def test_b9_native_recipe_only(tmp_path, monkeypatch, fn):
    """к1 0155 разд. 3, к3 0054 разд. 3.6: если П30 запишет ячейки Sohn/shared (порт группы 3) как kind = m13, Б9 и --check их
    не берут — толпа Sohn только из родных рецептов (MAIN_RECIPE); у порта в metrics.json нет set/arch, в best.pt — names/epoch."""
    shared = [dict(c, kind="m13") for c in te.C if c["model"] == "Sohn" and c["recipe"] == "shared" and c["ds"] != te.LO]
    native = [c for c in te.C if c["kind"] == "m13" and c["recipe"] == "native" and c["ds"] != te.LO]
    assert shared and native  # не пустая проверка: обе стороны фильтра есть
    seen = []
    monkeypatch.setattr(te, "PRED", tmp_path)
    monkeypatch.setattr(te, "C", shared + native)
    monkeypatch.setattr(tv, "first_dirs", lambda c: (seen.append((c["model"], c["recipe"], c["ds"])), [])[1])
    assert (tv.check() if fn == "check" else tv.export(1)) == 0
    assert sorted(seen) == sorted((c["model"], "native", c["ds"]) for c in native)
    assert not any(tmp_path.iterdir())  # ничего не записано


# ---------------------------------------------------------------- группа 3 в стенде (П30, П32, П33; косметика инвентаризации)
NN, NS, SLS = ("Sohn", "native"), ("Sohn", "shared"), ("SL-GCN", "shared")


def _g3_row(ds, a, b, cond, v):
    """Ожидаемая строка пары с явным рецептом сторон: одиночки, macro (micro рядом), 95 %, бутстреп BOOT набора (справочно)."""
    ma, mb = (te.load_model(te.PRED / ds / m / r / cond) for m, r in (a, b))
    ids, signer, gloss = te.align([ma, mb])
    ca, cb = te.correct_ens(ma, 1, ids, gloss), te.correct_ens(mb, 1, ids, gloss)
    r, q = (te.paired(ca, cb, signer, .95, ds, mac) for mac in (True, False))
    name = " − ".join(f"{te.label(m)} ({te.RECIPE_RU[rc]})" for m, rc in (a, b))
    return r, (f"| {ds} | {name} | {r['delta']:+.2f} | [{r['lo']:+.2f}; {r['hi']:+.2f}] | {v(r)} | "
               f"{q['delta']:+.2f} [{q['lo']:+.2f}; {q['hi']:+.2f}] | {100 * r['worse_share']:.0f} % |")


def test_g3_export_inventory_pairs(tmp_path, stand, monkeypatch):
    """П32 и косметика инвентаризации: ячейки группы 3 — вид m13, источник — каталоги раннера; стенд выгружает их как m13
    (исполнитель Slovo — из predictions.csv, корпуса — фолд), инвентаризация считает их затравки (M13 — как была). П30: рецепт
    сторон явный, 95 %, BOOT; «Sohn (родной) − Sohn (общий)» — без строки +2,71 и без sohn_verdict (и корпус с нуля — своей
    таблицей), «Sohn (общий) − SL-GCN (общий)» — с ними; pairs.md = прежний текст (стенд PRE_G3) + раздел группы 3."""
    base = stand(g3=True)
    assert [(c["ds"], c["cond"], c["kind"], c["src"]) for c in te.C if G3(c)] == [
        (ds, cond, "m13", [f"TURNIR/train/{ds}/Sohn/shared/{cond}/*/seed*"])
        for ds, cond in (("Slovo", "scratch"), ("Bukva", "scratch"), ("UzSL", "transfer"), ("UzSL", "scratch"))]
    for c in te.C:
        te.export_cell(c, 1)
    for ds, cond, folds in (("Slovo", "scratch", FOLDS_P), ("UzSL", "transfer", SIG + ["other"]), ("UzSL", "scratch", SIG + ["other"])):
        d = te.PRED / ds / "Sohn/shared" / cond
        assert sorted(p.name for p in d.glob("*.npz")) == sorted(f"{f}__seed{s}.npz" for f in folds for s in range(5))
        for k, f in enumerate(folds):
            p = te.load_pred(d / f"{f}__seed4.npz")
            assert set(p["role"]) == {"test"} and set(p["signer"]) == ({f} if ds == "UzSL" else set(SIG[2 * k: 2 * k + 2]))
    assert not (te.PRED / "Bukva/Sohn/shared").exists()
    te.inventory()
    inv = [x.split(" | ") for x in (base / "OM/reports/TURNIR_inventory.md").read_text(encoding="utf-8").splitlines()]
    g = [r[4:8] + r[9:11] for r in inv if r[1:3] == ["Sohn", "shared"]]
    run = ["0,1,2,3,4", "порт группы 3", "код — runs/TURNIR/g3_code.txt (П32)", "**есть**", "0.0"]
    assert g == [["25", *run], ["0", "—", "—", "—", "**обучить 5 з.**", "1.0"], ["55", *run], ["55", *run]], g
    assert [r[9] for r in inv if r[:4] == ["| UzSL", "Sohn", "native", "scratch"]] == ["**M13 идёт → +1 з.**"]  # M13 — как была

    old = base_module(tmp_path, "turnir_eval", PRE_G3)  # стенд до правки П30/П33 (ветка инструментов) — на тех же данных
    point(lambda k, v: setattr(old, k, v), base)
    new = te.pairs_md()
    head = new.split("\n")[:4]
    prev = "\n".join(head + old.pairs_table(old.MAIN_PAIRS, True) + ["", "## Справочно (95 %)", ""] + old.pairs_table(old.REF_PAIRS, False)
                     + old.e2_tail())
    assert head[0].startswith("# Э1 — главные пары (одиночки; Sohn, A1, A2, MPK_large — родной рецепт, SL-GCN, ST-GCN — общий") and len(prev) > 2000
    assert new == prev + "\n" + "\n".join(te.g3_tail()) + "\n"

    monkeypatch.setattr(te, "sohn_verdict", lambda a, b, r: f"0078: {a} − {b}")  # какие строки идут через правило 0078 п. 3
    main = te.pairs_table(te.MAIN_PAIRS, True)  # прежние пары «Sohn − X» — тоже через него (строка pairs_table общая)
    assert [x.split(" | ")[4] for x in main if x.startswith("| Slovo | наша реализация Sohn − ")] == ["0078: Sohn − A1", "0078: Sohn − SL-GCN"]
    g = te.g3_tail()
    plain = lambda r: te.verdict(r["lo"], r["hi"])  # noqa: E731
    assert g[1] == "## Группа 3, справочно (поправка 4, П30; 95 %; вне m = 8; корпус — перенос)" and g[13] == "Корпус с нуля:"
    assert "ДИ 95 %" in g[3] and g[15] == g[3] and len(g) == 18 and sum("↳" in x for x in g) == 2
    assert g[6] == "| Bukva | Sohn (родной) − Sohn (общий) | ждёт | | | | |"
    rows = {}
    for i, ds, a, b, cond, v in ((5, "Slovo", NN, NS, "scratch", plain), (7, "UzSL", NN, NS, "transfer", plain),
                                 (17, "UzSL", NN, NS, "scratch", plain), (8, "Slovo", NS, SLS, "scratch", lambda r: "0078: Sohn − SL-GCN"),
                                 (10, "UzSL", NS, SLS, "transfer", lambda r: "0078: Sohn − SL-GCN")):
        r, rows[i] = _g3_row(ds, a, b, cond, v)
        assert g[i] == rows[i], (i, g[i], rows[i])
        if b == SLS:  # строка устойчивости П18: +2,71 к точности Sohn (общий)
            assert g[i + 1] == (f"| {ds} | ↳ устойчивость: +2.71 к точности наша реализация Sohn (общий) | {r['delta'] + 2.71:+.2f} | "
                                f"[{r['lo'] + 2.71:+.2f}; {r['hi'] + 2.71:+.2f}] | {plain({k: r[k] + 2.71 for k in ('lo', 'hi')})} | | |")
    assert rows[7].split(" | ")[2:] != rows[17].split(" | ")[2:]  # корпус: перенос и с нуля — разные прогоны


@pytest.mark.parametrize("own", [False, True])
def test_g3_cost_key_in_summary(stand, own):
    """П33: сводка берёт цену по (модель, рецепт): строки Sohn (общий) — по ключу «Sohn/shared», без него — «нет данных» (цена
    родного Sohn не подставляется); прежний turnir_cost.json (без рецепта) читается, строки родного Sohn и прочих — как были."""
    base = stand(g3=True)
    for c in te.C:
        te.export_cell(c, 1)
    cost = {"load_avg_1min": 0.5, "cpu": "x", "Slovo": {"Sohn": dict(gflops=1, latency_ms=10, params_m=2, T=47),
                                                        "SL-GCN": dict(gflops=5, latency_ms=50, params_m=6, T=32)},
            "UzSL": {"Sohn": dict(gflops=1.5, latency_ms=15, params_m=2.5, T=61)}}
    if own:
        cost["Slovo"]["Sohn/shared"] = dict(gflops=3, latency_ms=30, params_m=4, T=32)
    (base / "OM/reports/turnir_cost.json").write_text(json.dumps(cost))
    te.summary(0.99)
    rows = list(csv.DictReader(open(base / "OM/runs/TURNIR/turnir_summary.csv", encoding="utf-8")))
    got = lambda ds, m, rec: {(r["kind"], r["condition"], int(r["members"])): (r["gflops"], r["latency_ms"], r["params_m"])  # noqa: E731
                              for r in rows if (r["dataset"], r["model"], r["recipe"]) == (ds, m, rec)}
    sh, nat = got("Slovo", "Sohn", "shared"), got("Slovo", "Sohn", "native")
    assert len(sh) == 5 and len(nat) == 5 and len(got("UzSL", "Sohn", "shared")) == 10
    assert sh == {k: tuple(str(round(x * k[2], 4)) for x in (3, 30, 4)) if own else ("нет данных",) * 3 for k in sh}
    assert nat == {k: tuple(str(round(x * k[2], 4)) for x in (1, 10, 2)) for k in nat}
    assert set(got("UzSL", "Sohn", "shared").values()) == {("нет данных",) * 3}  # на корпусе ключа нет — не цена родного Sohn
    assert set(got("Slovo", "SL-GCN", "shared").values()) == {tuple(str(round(x * n, 4)) for x in (5, 50, 6)) for n in range(1, 4)}


def test_cost_g3_own_key(tmp_path, monkeypatch):
    """П33: сеанс стоимости — Sohn (общий) через sohn_shared_cell (3 ячейки: условие главной строки) под ключом «Sohn/shared»;
    записи и ключи прочих моделей — как у master f6a5a72 (тот же список ячеек; новое — только этот ключ в каждом наборе)."""
    import turnir_cost as tc
    old = base_module(tmp_path, "turnir_cost")
    (tmp_path / "reports").mkdir()
    out = {}
    monkeypatch.setattr(te, "C", [c for c in te.C if c["model"] != "UzSohn"])  # у master UzSohn нет
    for mod in (old, tc):
        monkeypatch.setattr(mod, "idle_or_die", lambda: 0.0)
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        for f in ("sohn_cell", "mpk_cell", "uzsohn_cell", "sohn_shared_cell"):
            monkeypatch.setattr(mod, f, lambda c, f=f: dict(f=f, cell=[c["ds"], c["model"], c["recipe"], c["cond"]]), raising=False)
        mod.main()
        out[mod] = json.loads((tmp_path / "reports/turnir_cost.json").read_text())
    meta = {"load_avg_1min", "torch_threads", "cpu", "commit", "force", "when"}
    assert set(out[tc]) == set(out[old]) and {k: out[tc][k] for k in meta} == {k: out[old][k] for k in meta} | {"when": out[tc]["when"]}
    for ds, cond in (("Slovo", "scratch"), ("Bukva", "scratch"), ("UzSL", "transfer")):
        new = dict(out[tc][ds])
        g3 = new.pop("Sohn/shared")
        assert new == out[old][ds] and list(new) == list(out[old][ds]) and new["Sohn"]["f"] == "sohn_cell"
        h = next(c["h"] for c in te.C if G3(c) and (c["ds"], c["cond"]) == (ds, cond))
        assert g3 == dict(f="sohn_shared_cell", cell=[ds, "Sohn", "shared", cond], gpu_h_train_per_run=h)


@pytest.mark.parametrize("ds,name,ncls", [("Slovo", "slovo", 1001), ("Bukva", "bukva", 33), ("UzSL", "uzsl", 682)])
def test_cost_g3_real_net(monkeypatch, ds, name, ncls):
    """П33 на ЦП, на каждом наборе: сеть порта (SohnShared, Д-Т при T = 32, головы _Base на 2·dim) с головой своего набора (число
    классов задано здесь, не NCLS стоимости) — GFLOPs графа вывода Deploy (логиты + вложение; больше одного кодировщика), задержка,
    параметры — кодировщик + головы вывода (protos — только обучение); это не цена родного SohnNet (окно 47/61, classifier)."""
    import turnir_cost as tc
    import turnir_sohn_shared as ts
    import turnir_train as tt
    from torch.utils.flop_counter import FlopCounterMode
    from mpk import sohn
    from mpk.model import Deploy, param_counts
    real = tc.bench
    monkeypatch.setattr(tc, "bench", lambda fn: real(fn, 3))  # 3 замера вместо 100: проверка кода, не цена
    c = next(c for c in te.C if G3(c) and c["ds"] == ds)
    r = tc.sohn_shared_cell(c)
    m = ts.SohnShared({**tt.SOHN_MODEL, "T": 32}, {name: ncls}).eval()
    pc = param_counts(m)
    x, mk = torch.randn(1, 32, sohn.CHANNELS), torch.ones(1, 32, dtype=torch.bool)

    def gflops(fn):  # счётчик FLOPs детерминирован (по формам), веса не важны
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            fn()
        return fc.get_total_flops() / 1e9
    assert r["T"] == 32 and r["latency_ms"] > 0 and pc["train_only"] > 0
    assert r["params_m"] == (pc["encoder"] + pc["inference_heads"]) / 1e6
    assert r["gflops"] == gflops(lambda: Deploy(m, name)(x, mk, None)) > gflops(lambda: m.net(x, mk))
    n = tc.sohn_cell(c)
    assert n["T"] != 32 and n["params_m"] != r["params_m"] and abs(n["gflops"] - r["gflops"]) > 0.01


@pytest.mark.parametrize("T", [32, 48])
def test_cost_g3_T_from_run(tmp_path, monkeypatch, T):
    """к1 0158 разд. 4: цена Sohn (общий) считается при T = 32 (П29) — сверка с T обученной сети из metrics.json первой готовой
    затравки группы 3 (config.model.T, пишет порт); расхождение — отказ, а не молча другая сеть."""
    import turnir_cost as tc
    real = tc.bench
    monkeypatch.setattr(tc, "bench", lambda fn: real(fn, 3))
    monkeypatch.setattr(te, "RUNS", tmp_path)
    c = next(c for c in te.C if G3(c) and c["ds"] == "Bukva")
    d = tmp_path / "TURNIR/train/Bukva/Sohn/shared/scratch/fold1/seed0"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"config": {"model": {"T": T}}}))
    if T == 32:
        assert tc.sohn_shared_cell(c)["T"] == 32
    else:
        with pytest.raises(AssertionError, match="T прогона"):
            tc.sohn_shared_cell(c)


def test_cost_idle_sees_port(monkeypatch):
    """Сеанс стоимости (П33, разд. 2 п. 8) — на простаивающей машине: процесс порта группы 3 (раннер зовёт его подпроцессом,
    turnir_train.run_job) — занятость, как mpk.train и m13_train. Подставной процесс с той же командной строкой (exec -a), pgrep."""
    import turnir_cost as tc
    import turnir_train as tt
    cmd = f"{sys.executable} {tt.PORT} --config runs/x/seed0.yaml --seed 0 --out runs/x/seed0"
    p = subprocess.Popen(["bash", "-c", f'exec -a "{cmd}" sleep 30'])
    try:
        for _ in range(50):  # дождаться exec (командная строка — уже подставная)
            if Path(f"/proc/{p.pid}/cmdline").read_bytes().startswith(cmd.encode()):
                break
            time.sleep(0.02)
        monkeypatch.setattr(tc, "FORCE", False)
        monkeypatch.setattr(tc.os, "getloadavg", lambda: (0.0, 0.0, 0.0))
        with pytest.raises(AssertionError) as e:
            tc.idle_or_die()
        assert f"'{p.pid}'" in str(e.value), e.value
    finally:
        p.kill()
        p.wait()


def _g3_seed(runs: Path, seed: int, meta: dict | None, rel: str = "TURNIR/train/Slovo/Sohn/shared/scratch") -> Path:
    """Каталог затравки в формате m13 (Slovo, fold1; по умолчанию — раннер группы 3): probs.npz + predictions.csv; metrics.json —
    meta (None — не дописан)."""
    d = runs / rel / f"fold1/seed{seed}"
    d.mkdir(parents=True)
    np.savez(d / "probs.npz", ids=np.array(["a", "b"]), probs=te.softmax16(np.eye(2)), classes=np.array(["c0", "c1"]))
    (d / "predictions.csv").write_text("dataset,sample_id,signer_id,gloss,pred,correct,top5\nx,a,S01,c0,,,\nx,b,S01,c1,,,\n")
    if meta is not None:
        (d / "metrics.json").write_text(json.dumps(meta))
    return d


def test_g3_inventory_export_stale_partial(tmp_path, monkeypatch):
    """Группа 3 — одно правило готовой затравки у раннера (done_seeds), инвентаризации и выгрузки: metrics.json и данные = текущим
    (0063 п. 1). Затравка на иных данных (inputs_sha256 ≠ файлу) — «не допущено 1», не выгружается; недописанная (нет
    metrics.json: порт пишет его последним) — не считается и не выгружается; копия seed2.bak_… — не затравка (как done_seeds:
    isdigit); «ч ГП строго» — все 5 з. заново, как у ячеек run.
    Прежние ячейки m13 (M13, Sohn родной) — выгрузка как у master f6a5a72: такие каталоги берутся (проверка — только группы 3)."""
    import turnir_train as tt
    runs, root = tmp_path / "runs", tmp_path / "OM"
    (root / "reports").mkdir(parents=True)
    for k, v in dict(ROOT=root, RUNS=runs, OUT=runs / "TURNIR", PRED=runs / "TURNIR/preds",
                     FOLDS={"Slovo": ["fold1"], "Bukva": ["fold1"], "UzSL": ["F1"]}).items():
        monkeypatch.setattr(te, k, v)
    data = tmp_path / "x.npz"
    data.write_bytes(b"new")
    for s in range(5):
        _g3_seed(runs, s, {"inputs_sha256": {str(data): hashlib.sha256(b"new").hexdigest()}})
    _g3_seed(runs, 5, {"inputs_sha256": {str(data): "0" * 64}})
    _g3_seed(runs, 6, None)
    _g3_seed(runs, "2.bak_20261119", {"inputs_sha256": {str(data): hashlib.sha256(b"new").hexdigest()}})  # копия — не затравка
    _g3_seed(runs, 42, {"inputs_sha256": {str(data): "0" * 64}}, "M13/slovo")
    _g3_seed(runs, 43, None, "M13/slovo")
    c = next(c for c in te.C if G3(c) and c["ds"] == "Slovo")
    assert tt.done_seeds(c) == set(range(5))
    te.inventory()
    r = next(x for x in (root / "reports/TURNIR_inventory.md").read_text(encoding="utf-8").splitlines()
             if x.startswith("| Slovo | Sohn | shared |")).split(" | ")
    assert r[4:6] == ["5", "0,1,2,3,4"] and r[9] == "**есть (не допущено 1 прогонов: данные ≠ текущим)**", r
    assert r[10:12] == ["0.0", f"{5 * c['h']:.1f}"], r
    te.export_cell(c, 1)
    assert sorted(p.name for p in te.cell_dir(c).glob("*.npz")) == [f"fold1__seed{s}.npz" for s in range(5)]
    nat = next(c for c in te.C if (c["ds"], c["model"], c["recipe"]) == ("Slovo", "Sohn", "native"))
    te.export_cell(nat, 1)
    assert sorted(p.name for p in te.cell_dir(nat).glob("*.npz")) == ["fold1__seed42.npz", "fold1__seed43.npz"]


def test_g3_pairs_macro_not_micro(tmp_path, monkeypatch):
    """П30: Δ и вывод — по macro (micro — рядом), и у пар с явным рецептом, и у прежних (сторона — модель). Исполнители с разным
    числом записей (4…58), навык зависит от их числа: macro ≠ micro (в синтетике build — поровну, там macro ≡ micro); ожидание —
    счёт прямо по файлам, не кодом стенда."""
    rng = np.random.default_rng(7)
    cl = np.array([f"c{k}" for k in range(8)])
    sig = [f"s{k:02d}" for k in range(10)]
    n = {s: 4 + 6 * k for k, s in enumerate(sig)}
    signer = np.array([s for s in sig for _ in range(n[s])])
    ids = np.array([f"r{i:04d}" for i in range(len(signer))])
    gloss = cl[rng.integers(0, len(cl), len(ids))]
    for k, v in dict(PRED=tmp_path / "preds", RUNS=tmp_path / "runs", OUT=tmp_path / "out").items():
        monkeypatch.setattr(te, k, v)
    ok = {}
    for model, seeds, skill in (("Sohn/native", range(42, 47), lambda s: 3.0 if n[s] > 30 else 0.3),
                                ("Sohn/shared", range(5), lambda s: 1.5), ("SL-GCN/shared", range(5), lambda s: 0.3 if n[s] > 30 else 3.0)):
        hit = defaultdict(list)  # запись → верно ли (по затравкам); одиночная — среднее по затравкам
        for s in seeds:
            for f in (0, 1):
                k = np.arange(len(ids)) % 2 == f
                lg = rng.normal(0, 1, (k.sum(), len(cl)))
                lg[np.arange(k.sum()), np.searchsorted(cl, gloss[k])] += [skill(x) for x in signer[k]]
                p = te.softmax16(lg)
                te.save(te.PRED / "Slovo" / model / "scratch" / f"fold{f + 1}__seed{s}.npz", ids=ids[k], probs=p, classes=cl,
                        signer=signer[k], gloss=gloss[k], role=np.full(k.sum(), "test"), run="синтетика")
                for i, o in zip(ids[k], cl[p.astype(np.float32).argmax(1)] == gloss[k]):
                    hit[i].append(float(o))
        ok[model] = np.array([np.mean(hit[i]) for i in ids])

    def mm(a, b):
        d = ok[a] - ok[b]
        return 100 * np.mean([d[signer == s].mean() for s in sig]), 100 * d.sum() / len(d)
    t = te.pairs_table([("Slovo", ("Sohn", "native"), ("Sohn", "shared")), ("Slovo", ("Sohn", "shared"), ("SL-GCN", "shared")),
                        ("Slovo", "Sohn", "SL-GCN")], False)
    rows = [x.split(" | ") for x in t[2:]]
    assert len(rows) == 5 and "↳ устойчивость" in rows[2][1] and "↳ устойчивость" in rows[4][1], t
    for row, (a, b) in zip((rows[0], rows[1], rows[3]), (("Sohn/native", "Sohn/shared"), ("Sohn/shared", "SL-GCN/shared"),
                                                         ("Sohn/native", "SL-GCN/shared"))):
        mac, mic = mm(a, b)
        assert f"{mac:+.2f}" != f"{mic:+.2f}"  # данные различают macro и micro
        assert row[2] == f"{mac:+.2f}" and row[5].startswith(f"{mic:+.2f} ["), (row, mac, mic)
    assert rows[2][2] == f"{mm('Sohn/shared', 'SL-GCN/shared')[0] + 2.71:+.2f}" and rows[4][2] == f"{mm('Sohn/native', 'SL-GCN/shared')[0] + 2.71:+.2f}"


def test_b9_skips_group3_real_cells(stand, monkeypatch, capsys):
    """Б9 (к1 0155, к3 0054): ячейки группы 3 теперь вида m13 (П30) — при готовых прогонах группы 3 выгрузка валидации и --check
    по настоящему списку ячеек их не открывают (рецепт не native): толпа Sohn — только из родного Sohn."""
    stand(g3=True)
    assert [c["kind"] for c in te.C if G3(c)] == ["m13"] * 4
    seen, first = [], tv.first_dirs
    monkeypatch.setattr(tv, "first_dirs", lambda c: seen.extend(first(c)) or first(c))
    tv.check()
    tv.export(1, logits_fn=lambda d, t: pytest.fail(f"нет best.pt — валидация не считается: {d}"))
    out = capsys.readouterr().out
    assert len(seen) == 2 * 25 and all("/UzSohn/slovo/" in str(d) for d in seen)  # check и export: Sohn Slovo, 5 фолдов × 5 затравок
    assert "TURNIR/train" not in out and "shared" not in out and "!!! нет валидации" in out
