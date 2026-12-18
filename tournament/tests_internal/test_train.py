"""Тесты обучения без ГП: synth85 (A-синт), отражение A-доминант, многоязычное обучение, дообучение §4, пилот §5.0 п. 3,
A-EMA, A-без-аугм, метрики §8 — сквозные прогоны mpk.train.run на крошечном поддельном кэше (ЦП)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from uzsign_e1.train import load_config

from mpk import augment, data, synth85, train

ROOT = Path(__file__).parents[1]
SHA = yaml.safe_load((ROOT / "configs/data.yaml").read_text())["e0_model_sha256"]
SYN = load_config(ROOT / "configs/a0.yaml")["synth"]["params"]


def fake_cache(d: Path, name: str, n_signers=5, per_signer=6, n_cls=3, seed=0, left=()):
    """Кэш формата mpk.data + разбиение: исполнители 0..n−3 — train, n−2 — val, n−1 — test. left — левши (нет правой кисти)."""
    rng = np.random.default_rng(seed)
    xy, vis, pres, lens, clips = [], [], [], [], []
    for s in range(n_signers):
        for j in range(per_signer):
            L = int(rng.integers(20, 40))
            x = 0.5 + 0.05 * rng.standard_normal((L, 85, 2))
            x[:, 0], x[:, 1] = [0.6, 0.45], [0.4, 0.45]
            x[:, 6:48] += 0.03 * (j % n_cls)
            p = np.ones((L, 4), bool)
            if s in left:
                p[:, 2], x[:, 27:48] = False, 0
            xy.append(x), vis.append(np.ones((L, 6))), pres.append(p), lens.append(L)
            clips.append({"sample_id": f"{name}_{s}_{j}", "signer_id": f"{name}s{s}", "gloss": f"g{j % n_cls}", "split": "x"})
    n = len(clips)
    np.savez(d / f"{name}.npz", xy=np.concatenate(xy).astype(np.float16), vis=np.concatenate(vis).astype(np.float16),
             present=np.concatenate(pres), offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
             lo=np.zeros(n, np.int32), hi=np.array(lens, np.int32), aspect=np.full(n, 0.75, np.float32),
             pose_extra=np.full((sum(lens), 19, 2), 0.5, np.float16), e1_center=np.full((n, 2), 0.4, np.float32),
             e1_scale=np.full(n, 0.15, np.float32), face_partner=np.concatenate(xy)[:, 80:84].astype(np.float16), clips=np.array(json.dumps(clips)), info=np.array(json.dumps({"e0_model_sha256": SHA, "counts": {"cache": n}})))
    role = lambda c: "test" if c["signer_id"].endswith(f"s{n_signers - 1}") else "val" if c["signer_id"].endswith(
        f"s{n_signers - 2}") else "train"
    fold = {r: [c["sample_id"] for c in clips if role(c) == r] for r in ("train", "val", "test")}
    (d / f"{name}.json").write_text(json.dumps({"folds": {"main": fold}}))
    return {"dataset": name, "cache": str(d / f"{name}.npz"), "split": str(d / f"{name}.json"), "fold": "main",
            "disjoint": [["train", "val"], ["train", "test"], ["val", "test"]], "partial_split_ok": False}


def tiny_cfg(dc: dict, **over) -> dict:
    cfg = load_config(ROOT / "configs/a0.yaml")
    cfg.update(device="cpu", experiment="test", condition="test", data=dc)
    cfg["model"].update(d_model=32, n_layers=1, gc_channels=[8, 16], emb_dim=16)
    cfg["train"].update(steps=10, eval_every=5, batch_size=8, compile=False, warmup_frac=0.2)
    cfg["aug"]["boundary_inward_only"] = True
    cfg["eval"].update(n_bootstrap=50, latency_runs=3)
    for k, v in over.items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) else v
    return cfg


# ---------- synth85 ----------
def _clip(seed=0, L=7):
    rng = np.random.default_rng(seed)
    x = (0.5 + 0.1 * rng.standard_normal((L, 85, 2))).astype(np.float32)
    x[:, 0], x[:, 1] = [0.6, 0.45], [0.4, 0.45]
    x[2, 27:48] = 0  # правой кисти нет в кадре 2
    return x


def test_synth_identity_and_zeros():
    x = _clip()
    ident = {"shoulder_scale": 1.0, "arm_scale": 1.0, "hand_scale": 1.0, "rot_deg": 0.0}
    assert np.allclose(synth85.transform_clip(x, 0.75, ident), x, atol=1e-6)
    y = synth85.transform_clip(x, 0.75, {"shoulder_scale": 1.1, "arm_scale": 0.9, "hand_scale": 1.1, "rot_deg": 7.0})
    assert not y[2, 27:48].any() and (y != 0).any(-1).sum() == (x != 0).any(-1).sum()


def test_synth_geometry():
    """Как E1: плечи ×s, затем ÷s → ширина плеч та же; длина кисти ×h/s; поворот линии плеч на rot_deg."""
    x, asp = _clip(), 0.75
    iso = lambda a: a.astype(np.float64) * [1, asp]
    s, a, h, r = 1.1, 0.9, 1.2, 10.0
    y = synth85.transform_clip(x, asp, {"shoulder_scale": s, "arm_scale": a, "hand_scale": h, "rot_deg": r})
    p, q = iso(x), iso(y)
    w = lambda z: np.linalg.norm(z[:, 0] - z[:, 1], axis=-1)
    assert np.allclose(w(q), w(p), atol=1e-5)
    hl = lambda z, o: np.linalg.norm(z[:, o + 9] - z[:, o], axis=-1)
    assert np.allclose(hl(q, 6), hl(p, 6) * h / s, atol=1e-5)
    ang = lambda z: np.degrees(np.arctan2(*(z[:, 0] - z[:, 1])[:, ::-1].T))
    assert np.allclose(ang(q) - ang(p), r, atol=1e-3)
    # локоть: длина плечо–локоть ×a/s
    ul = lambda z: np.linalg.norm(z[:, 2] - z[:, 0], axis=-1)
    assert np.allclose(ul(q), ul(p) * a / s, atol=1e-5)


def test_synth_extend(tmp_path):
    dc = fake_cache(tmp_path, "b")
    c = data.load(dc["cache"])
    tr = np.array([i for i, cl in enumerate(c["clips"]) if cl["signer_id"] in ("bs0", "bs1")])
    out, new = synth85.extend(c, tr, 2, SYN, np.random.default_rng(0))
    assert len(new) == 2 * len(tr) and len(out["clips"]) == len(c["clips"]) + len(new)
    syn = [out["clips"][i] for i in new]
    assert {cl["signer_id"] for cl in syn} == {"syn_bs0_0", "syn_bs0_1", "syn_bs1_0", "syn_bs1_1"}
    assert all(cl["split"] == "train" for cl in syn) and [cl["gloss"] for cl in syn[:6]] == [c["clips"][i]["gloss"] for i in tr[:6]]
    L = np.diff(out["offsets"])
    t0, t1 = tr[:6], tr[6:]  # порядок: исполнитель, затем k
    assert np.array_equal(L[new], np.diff(c["offsets"])[np.concatenate([t0, t0, t1, t1])]) and out["xy"].shape[0] == L.sum()
    data_ok = {k: out[k] for k in ("xy", "vis", "present", "offsets", "lo", "hi", "aspect")}
    assert np.array_equal(out["xy"][:len(c["xy"])], c["xy"])  # реальные записи не тронуты
    assert all(np.isfinite(v).all() for v in data_ok.values() if v.dtype.kind == "f")


# ---------- A-доминант: отражение ----------
def test_mirror(tmp_path):
    c = data.load(fake_cache(tmp_path, "m")["cache"])
    flip = np.zeros(len(c["clips"]), bool)
    flip[0] = True
    ds0, ds1 = augment.GpuSet(c, torch.device("cpu")), augment.GpuSet(c, torch.device("cpu"), flip=flip)
    clip = torch.tensor([0, 1])
    (x0, m0, _), (x1, m1, _) = (augment.batch(d, clip, 32, None, None) for d in (ds0, ds1))
    assert torch.equal(x0[1], x1[1]) and torch.equal(m0[1], m1[1])           # неотражённая запись та же
    assert torch.allclose(x1[0, :, 6:27, 0], 1 - x0[0, :, 27:48, 0]) and torch.equal(x1[0, :, 6:27, 1], x0[0, :, 27:48, 1])
    assert torch.allclose(x1[0, :, 0, 0], 1 - x0[0, :, 1, 0]) and torch.equal(m1[0], m0[0][:, [0, 2, 1, 3]])
    assert torch.allclose(x1[0, :, 83, 0], 1 - x0[0, :, 84, 0])                # радужки меняются местами
    fm = list(data.FACE_MP)
    assert torch.allclose(x1[0, :, 48 + fm.index(33), 0], 1 - x0[0, :, 48 + fm.index(263), 0])  # пара углов глаз
    assert torch.allclose(x1[0, :, 48 + fm.index(0), 0], 1 - x0[0, :, 48 + fm.index(0), 0])     # средняя линия


def test_mirror_pairs_double_identity():
    """§10.9 п. 22: пары лица из канонической геометрии MediaPipe; двойное отражение = тождество."""
    perm = data.mirror_points()
    fm, ext = list(data.FACE_MP), [*data.FACE_MP, *data.FACE_PARTNER]
    pairs = {ext[k - 48] if k < 85 else ext[37 + k - 85]: ext[perm[k] - 48] if perm[k] < 85 else ext[37 + perm[k] - 85]
             for k in range(48, 89)}
    assert pairs[33] == 263 and pairs[61] == 291 and pairs[37] == 267 and pairs[468] == 473 and pairs[152] == 152
    assert sum(pairs[i] == i for i in fm) == 7                       # 7 точек средней линии
    x = torch.rand(3, 5, 89, 2)
    x[0, :, 10] = 0                                                  # отсутствующая точка остаётся 0
    assert torch.allclose(augment.mirror_xy(augment.mirror_xy(x)), x, atol=1e-6)
    assert (augment.mirror_xy(x)[0, :, perm[10]] == 0).all()


def test_dominant_detect(tmp_path):
    c = data.load(fake_cache(tmp_path, "d", left=(1,))["cache"])
    flip, n = train.dominant_flip(c, 1.25)
    assert n == {"left": 1, "right": 0, "unclear": 4}
    assert flip.tolist() == [cl["signer_id"] == "ds1" for cl in c["clips"]]


# ---------- метрики и доли батча ----------
def test_shares_and_bootstrap():
    assert train.shares([100, 50, 10], 16) == [10, 5, 1] and sum(train.shares([7, 3], 128)) == 128
    hit = np.array([1, 1, 0, 0, 1, 0], bool)
    sg = np.array(["a", "a", "b", "b", "c", "c"])
    r = train.bootstrap_acc(hit, sg, 200, 0.95, np.random.default_rng(0))
    assert r["mean"] == 0.5 and 0 <= r["ci_low"] <= 0.5 <= r["ci_high"] <= 1


# ---------- сквозные прогоны ----------
def test_run_single_refit(tmp_path):
    cfg = tiny_cfg(fake_cache(tmp_path, "p"), train={"refit_trainval": True})
    m = train.run(cfg, 0, tmp_path / "r", None)
    t = m["test"]["p"]
    for k in ("top1", "top5"):
        assert t[k]["ci_low"] <= t[k]["mean"] <= t[k]["ci_high"]
    assert {"macro_top1_by_signer", "macro_top1_by_class", "worst_signer", "seen_classes", "proto_top1"} <= set(t)
    assert m["top1"] == t["top1"]["mean"] and m["cost"]["gflops_per_window"] > 0 and m["cost"]["cpu_latency_ms_median"] > 0
    assert m["counts"]["p"]["train_real"] == 18 and m["counts"]["p"]["val"] == 6 and m["best_step"] in (5, 10)
    r = train.run(cfg, 0, tmp_path / "r" / "refit", None, refit_steps=m["best_step"])
    assert r["counts"]["p"]["train_real"] == 24 and r["counts"]["p"]["val"] == 0 and r["steps"] == m["best_step"]
    assert (tmp_path / "r/refit/best.pt").is_file() and math.isnan(float(open(tmp_path / "r/refit/log.csv").readlines()[1].split(",")[4]))
    assert 0 <= float(open(tmp_path / "r/log.csv").readlines()[1].split(",")[3]) <= 1  # train_top1
    assert set(m["code"]) == {"osnovnaya_model", "uzsign_e1"} and "dirty" in m["code"]["osnovnaya_model"]


def test_worst_signer_min_clips():
    import torch
    y = torch.tensor([0] * 12 + [1] * 2)
    lg = torch.nn.functional.one_hot(torch.tensor([0] * 11 + [1] + [0] * 2), 2).float()  # исполнитель b (2 записи) — 0 %
    signers = np.array(["a"] * 12 + ["b"] * 2)
    ec = {"n_bootstrap": 10, "ci": 0.95}
    w = train.eval_metrics(lg, y, signers, y, ec, 0)["worst_signer"]
    assert w["signer_id"] == "a" and abs(w["top1"] - 11 / 12) < 1e-9 and w["n_signers_eligible"] == 1


def test_run_multi_synth_dominant_ema(tmp_path):
    a = fake_cache(tmp_path, "a", left=(0,))
    b = fake_cache(tmp_path, "b", n_cls=5, per_signer=10, seed=1)
    sets = {"a": {**a, "boundary_inward_only": True}, "b": {**b, "boundary_inward_only": False}}
    cfg = tiny_cfg({"sets": sets}, train={"ema": True}, synth={"enabled": True, "n_per_signer": 2},
                   dominant={"mode": "detected"})
    cfg["aug"]["boundary_inward_only"] = "per_set"
    m = train.run(cfg, 0, tmp_path / "mm", None)
    assert set(m["test"]) == {"a", "b"} and m["ema"] and m["batch_share"] == {"a": 3, "b": 5}
    assert m["counts"]["a"]["train_synthetic"] == 2 * 18 and m["dominant_signers"]["a"]["left"] == 1
    assert json.loads((tmp_path / "mm/labels.json").read_text())["b"] == [f"g{k}" for k in range(5)]


def test_run_finetune_freeze(tmp_path):
    """§4: init_from + заморозка: на шагах заморозки кодировщик (и статистики BN) не меняется, головы учатся."""
    src = train.run(tiny_cfg(fake_cache(tmp_path, "s")), 0, tmp_path / "pre", None)
    assert src["best_step"] > 0
    ft = {"init_from": str(tmp_path / "pre/best.pt"), "freeze_steps": 5, "unfreeze_every": 1, "backbone_lr_mult": 0.1}
    cfg = tiny_cfg(fake_cache(tmp_path, "u", n_cls=4), finetune=ft)
    m = train.run(cfg, 0, tmp_path / "ft", 5)
    assert m["init_from"]["loaded"] > 0 and all(k.split(".")[0] in ("heads", "protos", "part_heads")
                                                for k in m["init_from"]["missing_heads"])
    pre = torch.load(tmp_path / "pre/best.pt")["model"]
    got = torch.load(tmp_path / "ft/best.pt")["model"]
    enc = [k for k in pre if not set(k.split(".")) & train.HEAD_PARTS]
    assert enc and all(torch.equal(pre[k], got[k]) for k in enc), [k for k in enc if not torch.equal(pre[k], got[k])][:3]


def test_run_no_aug_and_variant(tmp_path):
    cfg = tiny_cfg(fake_cache(tmp_path, "n"), train={"augment": False})
    cfg["model"].update(masked_bn=True, shared_hands=True)
    m = train.run(cfg, 0, tmp_path / "na", None)
    assert math.isfinite(m["top1"])


def test_baseline_through_train(tmp_path):
    """Реестр: базовая линия обучается тем же циклом (model.arch = имя из mpk.baselines)."""
    baselines = pytest.importorskip("mpk.baselines")
    cfg = tiny_cfg(fake_cache(tmp_path, "bl"))
    cfg["model"] = {k: cfg["model"][k] for k in ("T", "eps", "clip", "emb_dim", "emb_scale", "dropout")} | {
        "arch": "mlp_mean", "input": "mpk", "in_channels": [0, 1, 4], "hidden": 32}
    assert "mlp_mean" in baselines.REGISTRY
    m = train.run(cfg, 0, tmp_path / "bl", None)
    assert math.isfinite(m["top1"]) and m["n_params"]["train_only"] > 0


@pytest.mark.parametrize("arch", ["transformer_cls", "mpk"])
def test_run_e1_input(tmp_path, arch):
    """Мост M2: вход E1 у трансформера E1 (67 точек) и у МПК (norm: none) — тем же циклом и аугментациями."""
    cfg = tiny_cfg(fake_cache(tmp_path, "e"))
    if arch == "mpk":
        cfg["model"].update(input="e1", norm="none")
    else:
        cfg["model"] = {k: cfg["model"][k] for k in ("T", "eps", "clip", "emb_dim", "emb_scale", "dropout")} | {
            "arch": arch, "input": "e1", "d_model": 16, "n_layers": 1, "heads": 2, "d_ff": 32}
    m = train.run(cfg, 0, tmp_path / arch, None)
    assert math.isfinite(m["top1"]) and m["cost"]["gflops_per_window"] > 0


def test_merge_val_and_select_last(tmp_path):
    """M7 пилот: train ∪ val без выбора по val; select: last — последний шаг, val только в журнале."""
    cfg = tiny_cfg(fake_cache(tmp_path, "p"), train={"merge_val": True, "select": "last"})
    m = train.run(cfg, 0, tmp_path / "a", None)
    assert m["counts"]["p"]["train_real"] == 24 and m["counts"]["p"]["val"] == 0 and m["best_step"] == m["steps"]
    cfg = tiny_cfg(fake_cache(tmp_path, "q"), train={"select": "last"})
    m = train.run(cfg, 0, tmp_path / "b", None)
    assert m["counts"]["q"]["val"] == 6 and m["best_step"] == m["steps"] and 0 <= m["best_val_top1"] <= 1


def test_ema_warmup():
    """M9.7: decay_t = min(decay, (1+t)/(10+t)); при ema_warmup: false — прежняя EMA бит в бит."""
    assert train.ema_decay_at(0.99, 0) == pytest.approx(0.1)
    assert train.ema_decay_at(0.99, 10) == pytest.approx(11 / 20)
    assert train.ema_decay_at(0.99, 1000) == 0.99
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
    net.register_buffer("idx", torch.arange(200))  # целый буфер-индекс (как part_col/parent в МПК) не должен портиться
    mk = lambda f: torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=f, use_buffers=True)
    old, new, warm = mk(torch.optim.swa_utils.get_ema_multi_avg_fn(0.99)), mk(train.ema_avg_fn(0.99, False)), mk(train.ema_avg_fn(0.99, True))
    w = []
    for _ in range(3):
        net(torch.randn(8, 4))  # меняет буферы BN
        with torch.no_grad():
            net[0].weight.add_(torch.randn(3, 4))
        w.append(net[0].weight.detach().clone())
        for m in (old, new, warm):
            m.update_parameters(net)
    for a, b in zip(old.state_dict().values(), new.state_dict().values()):
        assert torch.equal(a, b)
    d1, d2 = train.ema_decay_at(0.99, 1), train.ema_decay_at(0.99, 2)
    exp = (w[0] * d1 + w[1] * (1 - d1)) * d2 + w[2] * (1 - d2)
    assert torch.allclose(warm.module[0].weight, exp, atol=1e-6)
    for _ in range(50):
        warm.update_parameters(net)
    assert torch.equal(warm.module.idx, net.idx)
