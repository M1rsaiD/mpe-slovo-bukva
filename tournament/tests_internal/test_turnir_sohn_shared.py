"""Порт группы 3 (Sohn в общем рецепте, путь (ii′), П28–П33 поправки 4): план раннера, запуск подпроцессом без torch в
родителе, окно и аугментации Д-Т, устройство модели, дымовые прогоны S+B → перенос и выгрузка стендом; T7 (а) EMA после
commit_bn, (б) λ_emb в потере, (в) быстрый след против mpk.train (scripts/turnir_g3_t7.py); по рецензиям T7 — формула потери
и свежий градиент, затравка, тест на EMA из best.pt, полнота G3_CODE, отбор S+B по среднему голов, граница decay. Только синтетика.

cd osnovnaya_model && CUDA_VISIBLE_DEVICES= PYTHONPATH=src:../uzsign_e1/src python -m pytest -q tests/test_turnir_sohn_shared.py
torch на верхнем уровне не импортируется: модуль импортирует и проба «родитель без torch» (подпроцесс).
"""
import ast
import copy
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

OM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OM / "scripts"))
import turnir_eval as te  # noqa: E402
import turnir_train as tt  # noqa: E402

STEPS = {("Slovo", "scratch"): 14488, ("Bukva", "scratch"): 2154, ("UzSL", "transfer"): 3802, ("UzSL", "scratch"): 26609}


def templates(tmp: Path) -> tuple[Path, list]:
    """Синтетические шаблоны группы 1: ячейки A1 (родной = общий рецепт) по фолдам и S+B A1 → (runs, te.C с их src)."""
    runs, C = tmp / "runs", []
    for c in te.C:
        if c["model"] == tt.G3_TPL and c["recipe"] == "native":
            tr, key = c["cond"] == "transfer", f"TPL/{c['ds']}_{c['cond']}"
            for k, f in enumerate(te.FOLDS[c["ds"]]):
                st = STEPS[(c["ds"], c["cond"])] + k  # у каждого фолда свой бюджет
                cfg = {"seed": 1, "model": {"arch": "mpk", "T": 32, "d_model": 192},
                       "train": {"steps": st, "eval_every": st // 20, "ema": True, "merge_val": c["ds"] == te.LO,
                                 "select": "last" if c["ds"] == te.LO else "best_val"},
                       "finetune": {"init_from": "A1_pre/best.pt" if tr else False, "freeze_steps": round(0.2 * st) if tr else 0,
                                    "unfreeze_every": round(st / 15) if tr else 0, "backbone_lr_mult": 0.1 if tr else 1.0},
                       "data": {"dataset": c["ds"].lower(), "fold": f}, "aug": {"boundary_inward_only": c["ds"] != "Bukva"}}
                d = runs / key / f / "seed1"
                d.mkdir(parents=True)
                (d / "config.yaml").write_text(yaml.safe_dump(cfg))
                (d / "metrics.json").write_text("{}")  # inputs_sha256 нет — data_ok истинно
            c = dict(c, src=[f"{key}/*/seed1"])
        C.append(c)
    d = runs / "M8/m83_pretrain_sb_a1/all/seed0"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"seed": 0, "model": {"arch": "mpk", "T": 32}, "train": {"steps": 18407, "eval_every": 920},
                                                   "data": {"sets": {"slovo": {"fold": "all"}, "bukva": {"fold": "all"}}}}))
    (d / "metrics.json").write_text("{}")
    return runs, C


def env3(tmp: Path, setattr) -> Path:
    runs, C = templates(tmp)
    for mod, k, v in ((te, "RUNS", runs), (te, "C", C), (tt, "RUNS", runs), (tt, "TR", runs / "TURNIR/train"),
                      (tt, "HOLD", tmp / "нет_придержки")):
        setattr(mod, k, v)
    return runs


def test_plan_group3(tmp_path, monkeypatch):
    """T1/T4: plan((3,)) — 165 заданий без «missing»; конфиг = шаблон A1 той же ячейки и фолда (with_defaults), меняется только
    model (Д-Т) и подписи; перенос — init_from предобучения той же затравки, after и его задание в списке; затравки 0–4."""
    runs = env3(tmp_path, monkeypatch.setattr)
    J = tt.plan((3,))
    assert len(J) == 165 and not any(j.get("missing") for j in J)
    sohn = {**tt.SOHN_MODEL, "T": 32}
    pre = {j["seed"]: j for j in J if "pretrain" in j["cell"]}
    assert sorted(pre) == [0, 1, 2, 3, 4] and {j["cell"] for j in pre.values()} == {"pretrain/Sohn_shared"}
    for s, j in pre.items():
        e = tt.with_defaults(yaml.safe_load((runs / "M8/m83_pretrain_sb_a1/all/seed0/config.yaml").read_text()))
        e["model"], e["experiment"], e["condition"] = sohn, "TURNIR", "pretrain_sb_Sohn_shared"
        assert j["cfg"] == e and j["out"] == tt.TR / "pretrain/Sohn_shared/all" / f"seed{s}" and not j["small"]
    rest = [j for j in J if "pretrain" not in j["cell"]]
    assert Counter(j["cell"] for j in rest) == {"Slovo/Sohn/shared/scratch": 25, "Bukva/Sohn/shared/scratch": 25,
                                                "UzSL/Sohn/shared/transfer": 55, "UzSL/Sohn/shared/scratch": 55}
    for j in rest:
        ds, _, _, cond = j["cell"].split("/")
        f, s = j["out"].parent.name, j["seed"]
        d = runs / f"TPL/{ds}_{cond}" / f / "seed1"
        e = copy.deepcopy(tt.with_defaults(yaml.safe_load((d / "config.yaml").read_text())))
        e["model"], e["experiment"], e["condition"] = sohn, "TURNIR", f"{ds}_Sohn_shared_{cond}"
        if cond == "transfer":
            e["finetune"]["init_from"] = str(pre[s]["out"] / "best.pt")
        assert j["cfg"] == e, (ds, cond, f, s)
        assert j["out"] == tt.TR / ds / "Sohn/shared" / cond / f / f"seed{s}" and s in range(5)
        assert j["after"] == (str(pre[s]["out"]) if cond == "transfer" else None)
        assert j["small"] == (e["train"]["steps"] <= tt.SMALL) and j["src"] == f"DERIVE(A1→Sohn) {d.resolve()}"


DRIVER = r"""
import json, sys, types
from pathlib import Path
sys.path[:0] = [sys.argv[2], sys.argv[3]]
import test_turnir_sohn_shared as T
tmp = Path(sys.argv[1])
T.env3(tmp, setattr)
tt = T.tt
J = tt.plan((3,))
pre = next(j for j in J if "pretrain" in j["cell"])
fold = next(j for j in J if j.get("after") == str(pre["out"]))
calls = []
def fake(cmd, **kw):
    calls.append({"cmd": [str(x) for x in cmd], "cwd": str(kw.get("cwd")), "pp": (kw.get("env") or {}).get("PYTHONPATH")})
    if tt.PORT in cmd:
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "metrics.json").write_text("{}")
    return types.SimpleNamespace(returncode=0, stderr="")
tt.subprocess.run = fake
msgs = [tt.run_job(pre), tt.run_job(fold)]
print(json.dumps({"torch": sorted(m for m in sys.modules if m == "torch" or m.startswith(("torch.", "mpk"))), "msgs": msgs,
                  "calls": calls, "pre": str(pre["out"]), "fold": str(fold["out"])}))
"""


def test_parent_has_no_torch_port_is_subprocess(tmp_path):
    """Условие к1 0151 (22.1, П28–П33): plan((3,)) и run_job группы 3 в процессе раннера не импортируют torch (значит, контекста
    CUDA у родителя нет — gpu_busy цепочки Э2 при придержке его не увидит); порт идёт подпроцессом той же командой, что
    mpk.train (тот же python, cwd, PYTHONPATH), дообучение — после своего предобучения, с его best.pt."""
    r = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path), str(OM / "tests"), str(OM / "scripts")],
                       capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr[-3000:]
    o = json.loads(r.stdout.splitlines()[-1])
    assert o["torch"] == [], o["torch"]
    assert [m.split()[0] for m in o["msgs"]] == ["ok", "ok"], o["msgs"]
    gate, job, gate2, job2 = o["calls"]
    assert gate["cmd"][0] == "bash" and gate["cmd"][1].endswith("scripts/weekend_gate.sh") and gate2 == gate
    for c, out in ((job, o["pre"]), (job2, o["fold"])):
        cfg = Path(c["cmd"][3])
        assert c["cmd"] == [sys.executable, tt.PORT, "--config", str(cfg), "--seed", "0", "--out", out]
        assert c["cwd"] == str(tt.ROOT) and c["pp"] == f"{tt.ROOT / 'src'}:{tt.ROOT.parent / 'uzsign_e1/src'}"
        assert yaml.safe_load(cfg.read_text())["model"]["arch"] == "sohn_shared"
    assert yaml.safe_load(Path(job2["cmd"][3]).read_text())["finetune"]["init_from"] == str(Path(o["pre"]) / "best.pt")


# ---------------------------------------------------------------- порт: окно, модель, прогоны (torch — внутри тестов)
def test_window_and_aug_d_t():
    """T2: при T = L — бит в бит m13_train.a1_aug_sohn; при T = 32 без пространственных аугментаций — кадры
    mpk.augment.window(0, L, L, 32, aug) того же генератора; аугментация записи — от (затравка, позиция в потоке), не от номера
    записи; пакеты одного набора = m13_train.EpochStream."""
    import torch
    import m13_train as mt
    import turnir_sohn_shared as ts
    from mpk.augment import window
    rng = np.random.default_rng(0)
    x = rng.random((40, 118, 2)).astype(np.float32)
    x[rng.random((40, 118)) < 0.1] = np.nan
    aug = {**tt.with_defaults({})["aug"], "boundary_inward_only": True}
    np.testing.assert_array_equal(ts.aug_t(x, 1.3, aug, np.random.default_rng(3), 40),
                                  mt.a1_aug_sohn(x, 1.3, aug, np.random.default_rng(3)))
    neu = {**aug, "p_hand_drop": [0.0, 0.0], "rot_deg": 0.0, "scale": [1.0, 1.0], "shift": 0.0, "hand_jitter": 0.0}
    a = ts.aug_t(x, 1.0, neu, np.random.default_rng(4), 32)
    g = torch.Generator().manual_seed(int(np.random.default_rng(4).integers(2 ** 62)))
    one = lambda v: torch.tensor([v])
    idx = window(one(0), one(40), one(40), 32, neu, g)[0].numpy()
    assert a.shape == (32, 118, 2) and len(set(idx)) > 1
    np.testing.assert_allclose(a, x[idx], atol=1e-6)
    S = [{"recs": [(x, None)], "asp": np.ones(1), "y": np.array([2])}]
    e, y = ts.Items(S, None, 0, 32)[(0, 0, 0)]  # проверка: 32 равномерных кадра → sohn.preprocess, без аугментаций
    np.testing.assert_array_equal(e, ts.sohn.preprocess(x[mt.a1_window(40, 32)]))
    assert y == 2 and e.shape == (32, 708)
    it = ts.Items(S, [aug], 5, 32)  # от номера записи — одна и та же аугментация каждую эпоху
    np.testing.assert_array_equal(it[(0, 0, 7)][0], ts.sohn.preprocess(ts.aug_t(x, 1.0, aug, np.random.default_rng([5, 7]), 32)))
    assert not np.array_equal(it[(0, 0, 7)][0], it[(0, 0, 9)][0], equal_nan=True)
    b = [[(i, p) for _, i, p in s] for s in ts.Batches([np.arange(10, 30)], [8], 7, 5)]
    assert b == list(mt.EpochStream(list(range(10, 30)), 7, 5, 8))


def test_model_d_t():
    """T1 (П29): от SohnNet — stem, блоки, top (classifier → Identity, LateDropout выключен); головы _Base на 384, emb_dim 256,
    emb_scale 16; layer_groups — 5 групп парами сверху по sohn_groups, не пусты, не пересекаются, с головами покрывают модель."""
    import torch
    import m13_train as mt
    import turnir_sohn_shared as ts
    from mpk.train import param_groups
    torch.manual_seed(0)
    m = ts.SohnShared({**tt.SOHN_MODEL, "T": 32}, {"a": 7, "b": 3})
    assert isinstance(m.net.classifier, torch.nn.Identity) and not m.net.late_dropout_on and m.emb_scale == 16.0
    assert m.heads["a"].in_features == 384 and m.emb.out_features == 256 and m.protos["b"].shape == (3, 256)
    g9 = [[p for mod in g for p in mod.parameters()] for g in mt.sohn_groups(m.net)]
    g5 = [[p for mod in g for p in mod.parameters()] for g in m.layer_groups()]
    assert [len(g) for g in g5] == [len(g9[0]) + len(g9[1]), len(g9[2]) + len(g9[3]), len(g9[4]) + len(g9[5]),
                                    len(g9[6]) + len(g9[7]), len(g9[8])] and all(g5)
    pg, groups = param_groups(m, {"backbone_lr_mult": 0.1, "freeze_steps": 5}, 1e-3)
    assert len(pg) == 6 and [g["lr"] for g in pg] == [1e-3] + [1e-4] * 5 and groups == m.layer_groups()
    assert {n.split(".")[0] for n, p in m.named_parameters() if any(p is q for q in pg[0]["params"])} == {"heads", "emb", "protos"}
    out = m(torch.randn(4, 32, 708), torch.ones(4, 32, dtype=torch.bool), None, (("a", 3), ("b", 1)))
    assert [o["logits"].shape for o in out] == [(3, 7), (1, 3)]


def _m13(d: Path, name: str, signers, rng) -> list[str]:
    """Синтетический кэш M13 (118 точек, NaN — нет точки) и кэш МПК (только clips, aspect) набора."""
    clips, xs = [], []
    for s in signers:
        for i in range(8):
            xs.append(rng.random((int(rng.integers(20, 45)), 118, 2)).astype(np.float32))
            clips.append({"sample_id": f"{name}_{s}_{i}", "signer_id": s, "gloss": f"c{i % 4}"})
    xy = np.concatenate(xs)
    xy[rng.random(xy.shape[:2]) < 0.1] = np.nan
    (d / "M13").mkdir(exist_ok=True)
    np.savez(d / "M13" / f"{name}.npz", xy=xy, absent=np.zeros((len(xy), 4), bool),
             offsets=np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int64),
             fps_src=np.full(len(clips), 30.0, np.float32), clips=np.array(json.dumps(clips)), info=np.array("{}"))
    np.savez(d / f"{name}_mpk.npz", clips=np.array(json.dumps([{"sample_id": c["sample_id"]} for c in clips])),
             aspect=rng.uniform(0.5, 2.0, len(clips)).astype(np.float32))
    return [c["sample_id"] for c in clips]


def _split(d: Path, name: str, ids, parts: dict) -> Path:
    p = d / f"{name}_{'_'.join(parts)}.json"
    p.write_text(json.dumps({"folds": {fold: {r: [i for i in ids if i.split("_")[1] in sig] for r, sig in rs.items()}
                                       for fold, rs in parts.items()}}))
    return p


def _cfg(d: Path, data: dict, steps: int, every: int, **kw) -> dict:
    """Конфиг так, как его строит план группы 3: with_defaults(шаблон) → swap_model(…, «Sohn»)."""
    tc = {"steps": steps, "eval_every": every, "batch_size": 16, "ema": True, **kw.pop("train", {})}
    cfg = {"model": {"arch": "mpk", "T": 32}, "train": tc, "data": data, "aug": kw.pop("aug", {"boundary_inward_only": True}), **kw}
    return tt.swap_model(tt.with_defaults(cfg), "Sohn")


@pytest.fixture
def port(tmp_path, monkeypatch):
    import torch
    import turnir_sohn_shared as ts
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # только ЦП
    monkeypatch.setattr(ts, "M13_DIR", tmp_path / "M13")
    rng = np.random.default_rng(0)
    ids = {n: _m13(tmp_path, n, sig, rng) for n, sig in (("slovo", ["S01", "S02", "S03", "S04"]), ("bukva", ["S05", "S06", "S07"]),
                                                         ("uzsl", ["U1", "U2", "U3", "U4", "U5"]))}
    return ts, tmp_path, ids


def _set(d, name, split, fold, has_test=True, disjoint=(("train", "val"), ("train", "test"), ("val", "test")), **kw):
    return {"dataset": name, "cache": str(d / f"{name}_mpk.npz"), "split": str(split), "fold": fold, "has_test": has_test,
            "disjoint": [list(x) for x in disjoint], "partial_split_ok": False, **kw}


def _bukva_cfg(d: Path, ids: dict) -> dict:
    """Bukva-подобный с нуля: 6 шагов, оценка каждые 3, best_val, тест."""
    pp = _split(d, "bukva", ids["bukva"], {"fold1": {"train": ["S05"], "val": ["S06"], "test": ["S07"]}})
    return _cfg(d, _set(d, "bukva", pp, "fold1"), 6, 3, aug={"boundary_inward_only": False})


def _sb_cfg(d: Path, ids: dict, steps: int = 6, every: int = 3) -> dict:
    """S+B: две головы, доли пакета 10 + 6, без теста."""
    sb = {"sets": {"slovo": _set(d, "slovo", _split(d, "slovo", ids["slovo"], {"all": {"train": ["S01", "S02", "S03"], "val": ["S04"],
                                                                                         "test": []}}), "all", False,
                                 [("train", "val")], boundary_inward_only=True),
                   "bukva": _set(d, "bukva", _split(d, "bukva", ids["bukva"], {"all": {"train": ["S05", "S06"], "val": ["S07"], "test": []}}),
                                 "all", False, [("train", "val")], boundary_inward_only=False)}}
    return _cfg(d, sb, steps, every, aug={"boundary_inward_only": "per_set"})


def test_smoke_sb_transfer_scratch_export(port, monkeypatch):
    """T3 + T7 (часть): S+B две головы (доли shares, отбор best_val по среднему val) → корпус-перенос с init от S+B (merge_val,
    last; заморозка и разморозка сверху вниз по шагам; замороженные группы, их MaskedBN и EMA = весам предобучения бит в бит;
    lr кодировщика × 0,1); Bukva-подобный с нуля (best_val, тест); выход читает turnir_eval.export_cell как m13."""
    import torch
    ts, d, ids = port
    code = d / "g3_code.txt"
    seen, used = {}, []

    class AM(torch.optim.swa_utils.AveragedModel):  # сырые веса и EMA — сохраняется и оценивается именно EMA
        def __init__(self, model, *a, **k):
            super().__init__(model, *a, **k)
            seen["raw"], seen["ema"] = model, self.module

    infer = ts.infer
    monkeypatch.setattr(torch.optim.swa_utils, "AveragedModel", AM)
    monkeypatch.setattr(ts, "infer", lambda model, *a: used.append(model is seen["ema"]) or infer(model, *a))
    pre = d / "runs/TURNIR/train/pretrain/Sohn_shared/all/seed0"
    m = ts.run(_sb_cfg(d, ids, 8, 4), 0, pre, None, 0, code)
    assert m["batch_share"] == {"slovo": 10, "bukva": 6} and set(m["labels"]) == {"slovo", "bukva"} and m["best_step"] in (4, 8)
    assert not (pre / "probs.npz").exists() and set(json.loads(code.read_text())) == set(ts.G3_CODE)
    ck = torch.load(pre / "best.pt")["model"]
    assert {"heads.slovo.weight", "heads.bukva.weight"} <= set(ck) and used == [True] * 4  # val двух голов на шагах 4 и 8

    lo = _split(d, "uzsl", ids["uzsl"], {"F1": {"train": ["U2", "U3", "U4"], "val": ["U5"], "test": ["U1"]}})
    out = d / "runs/TURNIR/train/UzSL/Sohn/shared/transfer/F1/seed0"
    cfg = _cfg(d, _set(d, "uzsl", lo, "F1", disjoint=(("train", "test"), ("val", "test"))), 12, 6,
               train={"merge_val": True, "select": "last"},
               finetune={"init_from": str(pre / "best.pt"), "freeze_steps": 4, "unfreeze_every": 2, "backbone_lr_mult": 0.1})
    m = ts.run(cfg, 0, out, 5, 0, code)
    assert m["ema_decay"] == 0.99 and m["n_groups"] == 5 and m["best_step"] == 5 and m["init_from"]["loaded"] > 0
    for step, lrs, fz in m["trace"]:
        assert fz == [k for k in range(5) if step <= 4 + 2 * k] and lrs[1:] == pytest.approx([lrs[0] * 0.1] * 5)
    net = ts.SohnShared({**tt.SOHN_MODEL, "T": 32}, {"uzsl": 4})
    name = {id(t): n for n, t in [*net.named_parameters(), *net.named_buffers()]}
    keys = lambda g: [name[id(t)] for mod in g for t in [*mod.parameters(), *mod.buffers()]]
    new = torch.load(out / "best.pt")["model"]
    for g in net.layer_groups()[1:]:  # на шаге 5 заморожены группы 1–4
        assert all(torch.equal(new[k], ck[k]) for k in keys(g))
    assert not all(torch.equal(new[k], ck[k]) for k in keys(net.layer_groups()[0]))
    assert not torch.equal(new["emb.weight"], ck["emb.weight"])  # вложение (λ_emb) учится: веса голов — с шага 1
    raw, ema = seen["raw"].state_dict(), seen["ema"].state_dict()
    assert all(torch.equal(new[k], ema[k].cpu()) for k in new) and not all(torch.equal(new[k], raw[k]) for k in new)
    z = np.load(out / "probs.npz")
    assert len(z["ids"]) == 8 and z["probs"].shape == (8, 4) and all(i.split("_")[1] == "U1" for i in z["ids"])

    pp = _split(d, "bukva", ids["bukva"], {"fold1": {"train": ["S05"], "val": ["S06"], "test": ["S07"]}})
    out2 = d / "runs/TURNIR/train/Bukva/Sohn/shared/scratch/fold1/seed0"
    m = ts.run(_cfg(d, _set(d, "bukva", pp, "fold1"), 6, 3, aug={"boundary_inward_only": False}), 0, out2, None, 0, code)
    assert m["best_step"] in (3, 6) and m["n_groups"] == 0 and "top1" in m

    monkeypatch.setattr(te, "ROOT", d / "om")  # выгрузка пишет пути относительно ROOT.parent
    monkeypatch.setattr(te, "RUNS", d / "runs")
    monkeypatch.setattr(te, "OUT", d / "TURNIR")
    monkeypatch.setattr(te, "PRED", d / "TURNIR/preds")
    for key, o, sig in ((("UzSL", "transfer"), out, {"F1"}), (("Bukva", "scratch"), out2, {"S07"})):
        c = next(c for c in te.C if (c["ds"], c["model"], c["recipe"], c["cond"]) == (key[0], "Sohn", "shared", key[1]))
        te.export_cell(c, 1)
        p = te.load_pred(te.cell_dir(c) / f"{o.parent.name}__seed0.npz")
        assert set(p["role"]) == {"test"} and set(p["signer"]) == sig and len(p["ids"]) == 8


def test_data_and_code_checks(port):
    """П32: проверки до обучения — общие исполнители частей, тест в обучении (merge_val), блобы кода группы 3 ≠ записанным."""
    ts, d, ids = port
    bad = _split(d, "bukva", ids["bukva"], {"x": {"train": ["S05", "S07"], "val": ["S06"], "test": ["S07"]}})
    with pytest.raises(AssertionError, match="части пересекаются"):
        ts.load_set("bukva", _set(d, "bukva", bad, "x"), False)
    leak = _split(d, "uzsl", ids["uzsl"], {"y": {"train": ["U2"], "val": ["U3", "U1"], "test": ["U1"]}})
    with pytest.raises(AssertionError, match="пересекаются"):
        ts.load_set("uzsl", _set(d, "uzsl", leak, "y", disjoint=(("train", "test"),)), True)
    half = json.loads(_split(d, "uzsl", ids["uzsl"], {"h": {"train": ["U2", "U1"], "val": ["U3"], "test": ["U1"]}}).read_text())
    u1 = [i for i in ids["uzsl"] if i.split("_")[1] == "U1"]
    half["folds"]["h"]["train"] = [i for i in half["folds"]["h"]["train"] if i not in u1[4:]]
    half["folds"]["h"]["test"] = u1[4:]  # записи не общие, исполнитель общий
    (d / "half.json").write_text(json.dumps(half))
    with pytest.raises(AssertionError, match="общие исполнители train∩test"):
        ts.load_set("uzsl", _set(d, "uzsl", d / "half.json", "h", partial_split_ok=True), False)
    sig = _split(d, "uzsl", ids["uzsl"], {"z": {"train": ["U2", "U3"], "val": ["U4"], "test": ["U1", "U5"]}})
    s = ts.load_set("uzsl", _set(d, "uzsl", sig, "z"), True)
    assert len(s["idx"]["val"]) == 0 and len(s["idx"]["train"]) == 24
    code = d / "code.txt"
    code.write_text(json.dumps({p: "0" * 40 for p in ts.G3_CODE}))
    with pytest.raises(AssertionError, match="код группы 3"):
        ts.code_check(code)


# ---------------------------------------------------------------- T7 (к1 0155 разд. 5, к3 0054 разд. 3.5)
def test_t7_ema_after_commit_bn(port, monkeypatch):
    """T7 (а): EMA берёт буферы MaskedBN после commit_bn — на шаге 1 (n_averaged = 0, копия) буферы EMA = буферам модели
    сразу после commit_bn, и commit_bn их менял; на шаге 2 буферы усредняются (use_buffers): EMA₂ = lerp(EMA₁, модель₂ после
    commit_bn, 1 − decay), не копия. Падает, если поменять местами commit_bn и ema.update_parameters или не усреднять буферы."""
    import torch
    ts, d, ids = port
    snap = {"post": [], "ema": []}
    commit, upd = ts.sohn.SohnNet.commit_bn, torch.optim.swa_utils.AveragedModel.update_parameters
    bufs = lambda net: [t.detach().clone() for b in net.bns() for t in (b.running_mean, b.running_var)]

    def commit_w(self):
        snap.setdefault("pre", bufs(self))
        commit(self)
        snap["post"].append(bufs(self))

    def upd_w(self, model):
        upd(self, model)
        snap["ema"].append(bufs(self.module.net))

    monkeypatch.setattr(ts.sohn.SohnNet, "commit_bn", commit_w)
    monkeypatch.setattr(torch.optim.swa_utils.AveragedModel, "update_parameters", upd_w)
    cfg = _bukva_cfg(d, ids)
    ts.run(cfg, 0, d / "a", 2, 0, d / "g3_code.txt")
    (m1, m2), (e1, e2), w = snap["post"], snap["ema"], 1 - cfg["train"]["ema_decay_short"]
    assert len(snap["pre"]) == len(m1) > 0 and not cfg["train"]["ema_warmup"] and cfg["train"]["ema_short_below"] > 6
    assert any(not torch.equal(a, b) for a, b in zip(snap["pre"], m1))  # не пустая проверка: commit на шаге 1 менял
    assert all(torch.equal(a, b) for a, b in zip(m1, e1))
    assert all(torch.allclose(b, torch.lerp(a, c, w), rtol=1e-6, atol=1e-7) for a, b, c in zip(e1, e2, m2))
    assert any(not torch.allclose(b, c, rtol=1e-6, atol=1e-7) for b, c in zip(e2, m2))  # усреднение, не копия


def test_t7_lambda_emb_in_loss(port, monkeypatch):
    """T7 (б): потеря шага 1 при λ_emb = 0, 0,5, 2: loss(λ) − loss(0) = λ·CE(emb_logits, y) с label smoothing (отн. 1e-5) — по
    перехваченным выходу forward, меткам пакета и потере. Падает, если слагаемое λ_emb убрать или сменить его коэффициент."""
    import torch
    import torch.nn.functional as F
    ts, d, ids = port
    fwd, coll, bwd = ts.SohnShared.forward, ts.collate, torch.Tensor.backward
    got, cur = {}, {}

    def fwd_w(self, *a):
        r = fwd(self, *a)
        if self.training:
            cur.setdefault("emb", r["emb_logits"].detach().clone())
        return r

    def coll_w(items):
        x, m, y = coll(items)
        cur.setdefault("y", y.clone())  # первый пакет — обучение (шаг 1), оценка — позже
        return x, m, y

    def bwd_w(self, *a, **k):
        cur.setdefault("loss", self.item())
        return bwd(self, *a, **k)

    monkeypatch.setattr(ts.SohnShared, "forward", fwd_w)
    monkeypatch.setattr(ts, "collate", coll_w)
    monkeypatch.setattr(torch.Tensor, "backward", bwd_w)
    pp = _split(d, "bukva", ids["bukva"], {"fold1": {"train": ["S05"], "val": ["S06"], "test": ["S07"]}})
    for lam in (0.0, 0.5, 2.0):
        cur = got[lam] = {}
        cfg = _cfg(d, _set(d, "bukva", pp, "fold1"), 6, 3, aug={"boundary_inward_only": False}, loss={"lambda_emb": lam})
        ts.run(cfg, 0, d / f"l{lam}", 1, 0, d / "g3_code.txt")
    b, ls = got[0.0], cfg["loss"]["label_smoothing"]
    assert ls > 0
    for lam in (0.5, 2.0):
        g = got[lam]
        assert torch.equal(g["emb"], b["emb"]) and torch.equal(g["y"], b["y"])  # тот же forward шага 1
        term = lam * F.cross_entropy(b["emb"].float(), b["y"], label_smoothing=ls).item()
        assert term > 0.1 and abs((g["loss"] - b["loss"]) - term) <= 1e-5 * term, (lam, g["loss"] - b["loss"], term)


def test_t7_quick():
    """T7 (в): scripts/turnir_g3_t7.py (те же функции, что на настоящих шаблонах) на синтетических конфигах ≈ 300 шагов:
    заморозка 6 / разморозка 4, × 0,1, оценка каждые 50, best_val, прогрев EMA; S+B — две головы; merge_val + last → 0
    расхождений по каждому шагу (lr, замороженные, BN в выводе, оценки, сохранения, EMA, состав пакета, порядок, trace)."""
    import turnir_g3_t7 as t7
    d = Path(".")
    ft = {"init_from": "pre/best.pt", "freeze_steps": 6, "unfreeze_every": 4, "backbone_lr_mult": 0.1}
    one = {"dataset": "uzsl", "fold": "F1"}
    sb = {"sets": {"slovo": {"fold": "all", "boundary_inward_only": True}, "bukva": {"fold": "all", "boundary_inward_only": False}}}
    jobs = [(_cfg(d, one, 300, 50, train={"ema_warmup": True}, finetune=ft), {"uzsl": (200, 60)}, 5, 6, 6),
            (_cfg(d, sb, 300, 50, aug={"boundary_inward_only": "per_set"}), {"slovo": (300, 50), "bukva": (70, 40)}, 0, 6, 6),
            (_cfg(d, one, 301, 50, train={"merge_val": True, "select": "last"}, finetune=ft), {"uzsl": (200, 1)}, 5, 0, 7)]  # без val: блоки оценки 50…300 и 301, infer нет
    for cfg, sizes, groups, infer, blocks in jobs:
        r = t7.check_job(cfg, 0, sizes)
        assert r["n_bad"] == 0, r["bad"][:5]
        assert (r["steps"], r["n_groups"], r["infer"]) == (cfg["train"]["steps"], groups, infer) and r["evals"] == blocks
        assert r["saves"] and (r["saves"] == [301]) == (infer == 0)


# ---------------------------------------------------------------- по рецензиям T7: то, чего след T7 не видит (заглушки, ЦП)
def _capture(ts, monkeypatch) -> dict:
    """Обучающие forward (logits, emb_logits, part_logits по головам), метки пакетов, потеря и свежий градиент к backward,
    grad к opt.step."""
    import torch
    rec, box = {"fwd": [], "y": [], "loss": [], "fresh": [], "grad": []}, {}
    fwd, coll, bwd = ts.SohnShared.forward, ts.collate, torch.Tensor.backward
    step, init = torch.optim.AdamW.step, torch.optim.AdamW.__init__

    def fwd_w(self, *a):
        r = fwd(self, *a)
        if self.training:
            rec["fwd"].append([(o["logits"].detach().clone(), o["emb_logits"].detach().clone(), o["part_logits"])
                               for o in (r if isinstance(r, list) else [r])])
        return r

    def coll_w(items):
        x, m, y = coll(items)
        rec["y"].append(y.clone())
        return x, m, y

    def bwd_w(self, *a, **k):
        ps = [p for g in box["opt"].param_groups for p in g["params"]]
        rec["loss"].append(self.item())
        rec["fresh"].append(torch.autograd.grad(self, ps, retain_graph=True, allow_unused=True))
        return bwd(self, *a, **k)

    def step_w(self, *a, **k):
        rec["grad"].append([None if p.grad is None else p.grad.clone() for g in self.param_groups for p in g["params"]])
        return step(self, *a, **k)
    step_w.hooked = True  # torch не оборачивает повторно (Optimizer._patch_step_function)

    def init_w(self, *a, **k):
        init(self, *a, **k)
        box["opt"] = self

    for o, n, v in ((ts.SohnShared, "forward", fwd_w), (ts, "collate", coll_w), (torch.Tensor, "backward", bwd_w),
                    (torch.optim.AdamW, "step", step_w), (torch.optim.AdamW, "__init__", init_w)):
        monkeypatch.setattr(o, n, v)
    return rec


@pytest.mark.parametrize("multi", [False, True])
def test_t7_loss_formula_and_fresh_grad(port, monkeypatch, multi):
    """Потеря шагов 1 и 2 = Σ_k n_k/bs · [CE_ls(logits_k, y_k) + λ·CE_ls(emb_k, y_k)] (один набор — без веса; part_logits у _Base
    пусты) — как mpk.train.run, по перехваченным выходам forward по головам, меткам пакета и потере (на ЦП след T7 потерь не
    сравнивает: mpk.train — под bf16); grad к opt.step шага 2 = градиенту потери шага 2 (zero_grad: без накопления с шага 1)."""
    import torch
    import torch.nn.functional as F
    ts, d, ids = port
    rec = _capture(ts, monkeypatch)
    cfg = _sb_cfg(d, ids) if multi else _bukva_cfg(d, ids)
    m = ts.run(cfg, 0, d / "o", 2, 0, d / "g3_code.txt")
    lam, ls, bs, share = cfg["loss"]["lambda_emb"], cfg["loss"]["label_smoothing"], cfg["train"]["batch_size"], list(m["batch_share"].values())
    ce = lambda lg, y: F.cross_entropy(lg.float(), y, label_smoothing=ls).item()
    assert lam > 0 and ls > 0 and len(rec["fwd"]) == len(rec["loss"]) == len(rec["grad"]) == 2 and (len(share) == 2) == multi
    for heads, y, loss in zip(rec["fwd"], rec["y"], rec["loss"]):  # первые пакеты — обучение (оценка — после шага 2)
        ys, w = (y.split(share), [n / bs for n in share]) if multi else ([y], [1.0])
        assert len(heads) == len(ys) and not any(p for *_, p in heads)
        exp = sum(wk * (ce(lg, yy) + lam * ce(e, yy)) for (lg, e, _), yy, wk in zip(heads, ys, w))
        assert abs(loss - exp) <= 1e-5 * abs(exp), (loss, exp)
    for g, f in zip(rec["grad"][1], rec["fresh"][1]):
        assert (g is None) == (f is None) and (g is None or torch.allclose(g, f, rtol=1e-6, atol=1e-9))


def test_t7_seed_sets_init(port, monkeypatch):
    """Начальные веса (до шага 1) задаёт затравка прогона: при той же — те же, при другой — другие (след T7 веса не сравнивает
    и идёт на одной затравке)."""
    import torch
    ts, d, ids = port
    got, AM = [], torch.optim.swa_utils.AveragedModel

    class AMw(AM):
        def __init__(self, model, *a, **k):
            got.append({n: v.detach().clone() for n, v in model.state_dict().items()})
            super().__init__(model, *a, **k)
    monkeypatch.setattr(torch.optim.swa_utils, "AveragedModel", AMw)
    for i, s in enumerate((0, 1, 0)):
        ts.run(_bukva_cfg(d, ids), s, d / f"o{i}", 1, 0, d / "g3_code.txt")
    same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
    assert same(got[0], got[2]) and not same(got[0], got[1])


def test_t7_test_on_best_ema(port, monkeypatch):
    """Тест — на EMA из best.pt (шаг лучшей val), не на сырых весах и не на EMA последнего шага: val 100 % на шаге 3 и 0 % на
    шаге 6 → best_step 3 < last 6; веса при оценке теста = снимку, сохранённому в best.pt на шаге 3."""
    import torch
    ts, d, ids = port
    infer, save, saved, at_test, n_val = ts.infer, torch.save, [], [], [0]

    def infer_w(model, S, k, idx, *a):
        if np.array_equal(idx, S[k]["idx"]["val"]):
            y, C = S[k]["y"][idx], len(S[k]["labels"])
            n_val[0] += 1
            return np.eye(C, dtype=np.float32)[y if n_val[0] == 1 else (y + 1) % C]
        at_test.append({n: v.detach().clone() for n, v in model.state_dict().items()})
        return infer(model, S, k, idx, *a)

    def save_w(obj, f, *a, **k):
        saved.append((obj["step"], {n: v.detach().clone() for n, v in obj["model"].items()}))
        return save(obj, f, *a, **k)
    monkeypatch.setattr(ts, "infer", infer_w)
    monkeypatch.setattr(torch, "save", save_w)
    m = ts.run(_bukva_cfg(d, ids), 0, d / "o", None, 0, d / "g3_code.txt")
    assert m["best_step"] == 3 and [s for s, _ in saved] == [3] and len(at_test) == 1
    assert all(torch.equal(at_test[0][n], saved[0][1][n]) for n in saved[0][1])


def test_t7_g3_code_covers_executed(port):
    """П32: каждый файл дерева (и ../uzsign_e1/src), чей код выполнялся в прогоне порта, — в G3_CODE (иначе его правка между
    заданиями группы 3 прошла бы мимо сверки блобов)."""
    ts, d, ids = port
    root, e1 = os.path.realpath(ts.ROOT), os.path.realpath(ts.ROOT.parent / "uzsign_e1/src")
    seen, cfg = set(), _bukva_cfg(d, ids)  # конфиг — до профиля: with_defaults раннера в прогон порта не входит
    sys.setprofile(lambda fr, ev, arg: ev == "call" and seen.add(fr.f_code.co_filename))
    try:
        ts.run(cfg, 0, d / "o", 2, 0, d / "g3_code.txt")
    finally:
        sys.setprofile(None)
    ran = {f for f in map(os.path.realpath, filter(os.path.isfile, seen))
           if f.startswith((root + os.sep, e1 + os.sep)) and os.sep + "tests" + os.sep not in f}
    pinned = {os.path.realpath(ts.ROOT / p) for p in ts.G3_CODE}
    assert ran and ran <= pinned, sorted(os.path.relpath(f, root) for f in ran - pinned)


def test_t7_sb_select_by_mean_of_heads(monkeypatch):
    """T7 (в), S+B: точности голов противоположны (голова 0 падает, 1 растёт, среднее растёт) — отбор best_val по среднему val
    голов сверяется с mpk.train не вслепую (отбор по одной голове дал бы другие сохранения)."""
    import turnir_g3_t7 as t7
    monkeypatch.setattr(t7, "acc_at", lambda s, k=0: round(20 * (max(0.05, 0.9 - s / 1000) if k == 0 else min(0.95, 0.05 + s / 250))) / 20)
    sb = {"sets": {"slovo": {"fold": "all", "boundary_inward_only": True}, "bukva": {"fold": "all", "boundary_inward_only": False}}}
    r = t7.check_job(_cfg(Path("."), sb, 300, 50, aug={"boundary_inward_only": "per_set"}), 0, {"slovo": (300, 50), "bukva": (70, 40)})
    assert r["n_bad"] == 0 and len(r["saves"]) > 1, r["bad"][:3] or r["saves"]


def test_t7_ema_boundary():
    """T7 (в), граница: steps = ema_short_below → длинный decay (≥, не >); 299 · 0,05 = 14,95 → прогрев round 15, не int 14
    (на плане группы 3 таких заданий нет)."""
    import turnir_g3_t7 as t7
    for steps, decay in ((300, 0.999), (299, 0.99)):
        r = t7.check_job(_cfg(Path("."), {"dataset": "uzsl", "fold": "F1"}, steps, 50, train={"ema_short_below": 300}), 0,
                         {"uzsl": (200, 60)})
        assert r["n_bad"] == 0 and r["ema"] == [(decay, False)], (steps, r["bad"][:3], r["ema"])


def test_port_autocast_bf16_on_gpu():
    """Мутант 31 рецензии T7: на ЦП autocast порта выключен по построению, поэтому сверка по тексту — оба вызова (обучение в run,
    проверка в infer) bf16 и включены на ГП, как mpk.train._autocast (src/mpk/train.py:71–72)."""
    want = "torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == 'cuda')"
    tree = ast.parse((OM / tt.PORT).read_text(encoding="utf-8"))
    calls = {f.name: [ast.unparse(c) for c in ast.walk(f) if isinstance(c, ast.Call) and ast.unparse(c.func) == "torch.autocast"]
             for f in tree.body if isinstance(f, ast.FunctionDef)}
    assert {k: v for k, v in calls.items() if v} == {"infer": [want], "run": [want]}, calls
