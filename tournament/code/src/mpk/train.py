"""Обучение и оценка МПК и базовых линий (SPEC_MPK §4–5, §8); соглашения цикла — как в uzsign_e1.train.

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src python -m mpk.train --config CFG --seed K [--out DIR] [--max-steps N]
Данные, окна и аугментации целиком на ГП (augment.GpuSet): ЦП в цикле не участвует; параллельные прогоны — отдельными процессами.

Конфиг (все ключи обязательны, null — ошибка; значения A0 — configs/a0.yaml):
  model.arch          mpk | имя базовой линии (model.build_model)
  data                один набор (ключи dataset, cache, split, fold, disjoint, partial_split_ok) или
                      data.sets: {голова: {те же ключи + boundary_inward_only}} — многоязычное обучение (§3.7):
                      батч делится между наборами пропорционально числу записей train, CE — по голове своего набора;
                      выбор контрольной точки — по среднему val top-1 наборов. has_test: false — набор без теста
                      (предобучение на всех записях, §5.0 п. 2).
  train.augment       false — A-без-аугм (проверочные окна при обучении)
  train.ema           A-EMA: веса для val/test — EMA (ema_decay; ema_decay_short при steps < ema_short_below)
  train.ema_warmup    M9.7: decay_t = min(decay, (1 + t)/(10 + t)) — прогрев EMA для коротких прогонов (false — как раньше)
  train.refit_trainval §5.0 п. 3 (пилот): после прогона — заново на train ∪ val с числом шагов best_step → <out>/refit
  train.merge_val     M7 (§10.3 п. 7): обучение сразу на train ∪ val (val нет), бюджет шагов задан заранее
  train.select        best_val — контрольная точка по val; last — последний шаг (val, если есть, только в log.csv)
  finetune            §4: init_from (false — с нуля), freeze_steps, unfreeze_every (послойно сверху вниз), backbone_lr_mult
  dominant.mode       none | detected — A-доминант (ведущая рука по доле кадров с кистью, как E1; не по QC-движению)
  synth.enabled       A-синт (synth85, только train; равный бюджет шагов)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.flop_counter import FlopCounterMode
from uzsign_e1.data import detect_dominant
from uzsign_e1.train import load_config, lr_factor, sha256, signer_bootstrap

from . import augment, data
from .model import Deploy, build_model, param_counts

ROOT = Path(__file__).resolve().parents[2]
E1_ROOT = ROOT.parent / "uzsign_e1"
MIN_WORST = 10  # «худший исполнитель» — только среди исполнителей с ≥ 10 тестовыми записями (SPEC_MPK §10.1 п. 3)


def repo_state(root: Path, paths: tuple[str, ...]) -> dict:
    """Коммит репозитория root и dirty — есть ли незакоммиченные изменения в paths (код, конфиги, разбиения)."""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    r = git("rev-parse", "HEAD")
    if r.returncode != 0:
        return {"commit": None, "dirty": None}
    return {"commit": r.stdout.strip()[:7], "dirty": bool(git("status", "--porcelain", "--", *paths).stdout.strip())}


def code_state() -> dict:
    """§10.1 п. 1: коммиты обоих репозиториев — модели (osnovnaya_model) и общих утилит (uzsign_e1)."""
    return {"osnovnaya_model": repo_state(ROOT, ("src", "scripts", "configs", "splits")),
            "uzsign_e1": repo_state(E1_ROOT, ("src",))}


HEAD_PARTS = {"heads", "emb", "protos", "part_heads"}  # имена модулей голов (как в model.param_counts)


def _autocast(dev: torch.device):
    return torch.autocast(dev.type, dtype=torch.bfloat16)


@torch.no_grad()
def infer(model, ds: augment.GpuSet, clips: torch.Tensor, T: int, bs: int, name: str) -> tuple[torch.Tensor, ...]:
    """Проверочные окна (T равномерных кадров) → логиты [N,C], вложения e [N,E] (float32)."""
    model.eval()
    out = [], []
    bs = max(1, bs * 32 // max(T, 32))  # M11-Г2: окно 150 — батч меньше (память ГП); при T ≤ 32 — как раньше
    for a in range(0, len(clips), bs):
        with _autocast(clips.device):
            r = model(*augment.batch(ds, clips[a:a + bs], T, None, None), name)
        out[0].append(r["logits"].float())
        out[1].append(r["e"].float())
    return torch.cat(out[0]), torch.cat(out[1])


def dominant_flip(cache: dict, ratio: float) -> tuple[np.ndarray, dict]:
    """A-доминант: ведущая рука исполнителя по числу кадров жеста [lo, hi) с найденной левой/правой кистью (как E1,
    uzsign_e1.data.detect_dominant; не по метрике движения qc.py:386) → flip [n] (левша) и счётчик рук."""
    cs = np.concatenate([np.zeros((1, 2)), np.cumsum(cache["present"][:, 1:3], 0)])
    st = cache["offsets"][:-1]
    per_clip = cs[st + cache["hi"]] - cs[st + cache["lo"]]
    hands: dict[str, np.ndarray] = {}
    for c, lr in zip(cache["clips"], per_clip):
        hands[c["signer_id"]] = hands.get(c["signer_id"], 0) + lr
    dom = {s: detect_dominant(int(lr[0]), int(lr[1]), ratio) for s, lr in hands.items()}
    flip = np.array([dom[c["signer_id"]] == "left" for c in cache["clips"]])
    real = [d for s, d in dom.items() if not s.startswith("syn_")]
    return flip, {k: real.count(k) for k in ("left", "right", "unclear")}


def prepare_set(name: str, dc: dict, cfg: dict, dev: torch.device, refit: bool) -> dict:
    """Кэш + фолд одного набора, обязательные проверки §5.0–5.1, синтетика, ведущая рука, кэш на устройстве."""
    cache = data.load(dc["cache"])
    # extractor — явное согласие на набор с другим экстрактором (asl-signs: scripts/build_asl_cache.EXTRACTOR)
    assert cache["info"]["e0_model_sha256"] == dc.get("extractor") or \
        cache["info"]["e0_model_sha256"] == yaml.safe_load((ROOT / "configs/data.yaml").read_text())["e0_model_sha256"]
    fold = json.loads(Path(dc["split"]).read_text())["folds"][dc["fold"]]
    pos = {c["sample_id"]: i for i, c in enumerate(cache["clips"])}
    assert len(pos) == len(cache["clips"]), "повтор sample_id в кэше"
    idx = {r: np.array([pos[s] for s in fold[r]], np.int64) for r in ("train", "val", "test")}
    used = np.concatenate(list(idx.values()))
    has_test = dc.get("has_test", True)  # структурный ключ (не экспериментальный): по умолчанию тест обязателен
    assert len(np.unique(used)) == len(used), f"{name}: части пересекаются"
    assert len(idx["train"]) and len(idx["val"]) and (len(idx["test"]) > 0) == has_test, \
        (name, {r: len(v) for r, v in idx.items()}, has_test)
    assert dc["partial_split_ok"] or len(used) == len(pos), f"{name}: разбиение покрывает {len(used)} из {len(pos)} записей"
    signer = np.array([c["signer_id"] for c in cache["clips"]])
    for a, b in dc["disjoint"]:
        assert not set(signer[idx[a]]) & set(signer[idx[b]]), f"{name}: общие исполнители {a}∩{b}"
    labels = sorted({cache["clips"][i]["gloss"] for i in used})
    n_val = len(idx["val"])
    if refit:  # §5.0 п. 3: обучение на train ∪ val, без выбора по val
        idx["train"], idx["val"] = np.concatenate([idx["train"], idx["val"]]), np.empty(0, np.int64)
    n_real = len(idx["train"])
    sc = cfg["synth"]
    if sc["enabled"]:
        from . import synth85
        assert not cfg["model"].get("use_z", False) and view(cfg["model"]) == "mpk", "A-синт — только вход МПК без z (synth85 — x, y 85 точек)"
        cache, new = synth85.extend(cache, idx["train"], sc["n_per_signer"], sc["params"],
                                    np.random.default_rng([cfg["seed"], 1]))
        idx["train"] = np.concatenate([idx["train"], new])
    flip, hands = None, None
    if cfg["dominant"]["mode"] == "detected":
        flip, hands = dominant_flip(cache, cfg["dominant"]["ratio"])
    else:
        assert cfg["dominant"]["mode"] == "none", cfg["dominant"]["mode"]
    lab = {g: k for k, g in enumerate(labels)}
    ds = augment.GpuSet(cache, dev, flip=flip, use_z=cfg["model"].get("use_z", False), view=view(cfg["model"]))
    if cfg["aug"]["window"] == "samslr":  # M11-Г2: окно SAM-SLR и при обучении, и при проверке (augment.samslr_window)
        ds.samslr = cfg["aug"]["samslr"]
    aug = None
    if cfg["train"]["augment"]:
        aug = dict(cfg["aug"])
        if "boundary_inward_only" in dc:
            assert aug["boundary_inward_only"] == "per_set", "при data.sets сдвиг границ задаётся в каждом наборе"
            aug["boundary_inward_only"] = dc["boundary_inward_only"]
        assert isinstance(aug["boundary_inward_only"], bool), aug["boundary_inward_only"]
    return {"name": name, "cache": cache, "idx": idx, "labels": labels, "signer": signer, "aug": aug,
            "y": torch.tensor([lab.get(c["gloss"], -1) for c in cache["clips"]], device=dev),
            "ds": ds,
            "tidx": {r: torch.as_tensor(v, device=dev) for r, v in idx.items()},
            "counts": {**cache["info"]["counts"], "train_real": n_real, "train_synthetic": len(idx["train"]) - n_real,
                       "val": len(idx["val"]), "val_before_refit": n_val, "test": len(idx["test"])},
            "dominant_signers": hands}


def view(mc: dict) -> str:
    """Вход модели (мост M2): mpk — 85 точек Н2; e1 — 67 точек E1 у трансформера; e1_mpk — значения E1 у МПК."""
    if mc["input"] == "mpk":
        return "mpk"
    assert mc["input"] == "e1", mc["input"]
    if mc["arch"] != "mpk":
        return "e1"
    assert mc["norm"] == "none" and not mc["use_z"], "МПК на входе E1: norm: none (значения уже в нормировке E1), без z"
    return "e1_mpk"


def shares(sizes: list[int], bs: int) -> list[int]:
    """Батч bs между наборами пропорционально sizes (наибольшие остатки) = равновероятный пример объединения."""
    q = np.array(sizes, np.float64) * bs / sum(sizes)
    n = np.floor(q).astype(int)
    n[np.argsort(-(q - n), kind="stable")[:bs - n.sum()]] += 1
    assert n.sum() == bs and (n >= 1).all(), (sizes, bs, n)
    return n.tolist()


def load_init(model, path: str) -> dict:
    """Веса предобучения: всё совпадающее по имени и форме; пропущены могут быть только головы (наборы другие)."""
    sd = torch.load(path, map_location="cpu")["model"]
    own = model.state_dict()
    take = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(take, strict=False)
    skipped = sorted(set(sd) - set(take))
    bad = [k for k in [*missing, *skipped] if not set(k.split(".")) & HEAD_PARTS]
    assert not unexpected and not bad, f"init_from: не загружены веса кодировщика {bad[:5]}"
    return {"path": path, "sha256": sha256(path), "loaded": len(take), "missing_heads": sorted(missing),
            "skipped_heads": skipped}


def ema_decay_at(decay: float, t: int) -> float:
    """M9.7 (письмо 0005 п. 1.1): decay с прогревом; t — число уже усреднённых шагов (шаг 1 — копия весов, t = 0)."""
    return min(decay, (1 + t) / (10 + t))


def ema_avg_fn(decay: float, warmup: bool):
    """multi_avg_fn для AveragedModel; warmup=False — ровно прежняя get_ema_multi_avg_fn(decay)."""
    if not warmup:
        return torch.optim.swa_utils.get_ema_multi_avg_fn(decay)

    @torch.no_grad()
    def fn(e: list, c: list, n: torch.Tensor) -> None:
        if torch.is_floating_point(e[0]):
            torch._foreach_lerp_(e, c, 1 - ema_decay_at(decay, int(n)))
        else:  # целые буферы (индексы графа, num_batches_tracked) — копия: x·d + x·(1 − d) с переменным d усекается до x − 1
            torch._foreach_copy_(e, c)
    return fn


def param_groups(model, ft: dict, lr: float) -> tuple[list[dict], list[list]]:
    """Головы — lr; группы кодировщика (сверху вниз, model.layer_groups) — lr·backbone_lr_mult (§4)."""
    heads = [p for n, p in model.named_parameters() if set(n.split(".")) & HEAD_PARTS]
    if ft["backbone_lr_mult"] == 1.0 and ft["freeze_steps"] == 0:
        return [{"params": list(model.parameters()), "lr": lr}], []
    assert hasattr(model, "layer_groups"), f"{type(model).__name__}: нет layer_groups — дообучение по §4 не поддержано"
    groups = model.layer_groups()
    gp = [[q for item in g for q in ([item] if isinstance(item, torch.nn.Parameter) else item.parameters())] for g in groups]
    ids = [id(p) for g in gp for p in g] + [id(p) for p in heads]
    assert len(ids) == len(set(ids)) == len({id(p) for p in model.parameters()}), "группы слоёв не покрывают модель"
    return ([{"params": heads, "lr": lr}] + [{"params": g, "lr": lr * ft["backbone_lr_mult"]} for g in gp]), groups


def bootstrap_acc(hit: np.ndarray, signers: np.ndarray, n_boot: int, ci: float, rng: np.random.Generator) -> dict:
    """Точность по всем записям и её ДИ бутстрепом по исполнителям (выборка исполнителей с возвращением, §8)."""
    ids, inv = np.unique(signers, return_inverse=True)
    s, n = np.bincount(inv, hit.astype(float)), np.bincount(inv)
    b = rng.integers(0, len(ids), (n_boot, len(ids)))
    lo, hi = np.quantile(s[b].sum(1) / n[b].sum(1), [(1 - ci) / 2, (1 + ci) / 2])
    return {"mean": float(hit.mean()), "ci_low": float(lo), "ci_high": float(hi), "ci": ci, "n_bootstrap": n_boot}


def eval_metrics(lg: torch.Tensor, y: torch.Tensor, signers: np.ndarray, train_y: torch.Tensor, ec: dict, seed: int) -> dict:
    top5 = lg.topk(min(5, lg.shape[1]), 1).indices
    hit1, hit5 = (top5[:, 0] == y).cpu().numpy(), (top5 == y[:, None]).any(1).cpu().numpy()
    yc = y.cpu().numpy()
    rng = np.random.default_rng(seed)
    by_signer = signer_bootstrap(hit1.astype(bool), signers, ec["n_bootstrap"], ec["ci"], rng)
    n_by = dict(zip(*np.unique(signers, return_counts=True)))
    big = {k: v for k, v in by_signer["per_signer"].items() if n_by[k] >= MIN_WORST}
    worst = min(big, key=big.get) if big else None
    seen = np.isin(yc, train_y.unique().cpu().numpy())
    n_seen = len(set(train_y.tolist()))
    return {"top1": bootstrap_acc(hit1, signers, ec["n_bootstrap"], ec["ci"], rng),
            "top5": bootstrap_acc(hit5, signers, ec["n_bootstrap"], ec["ci"], rng),
            "macro_top1_by_signer": by_signer,
            "macro_top1_by_class": float(np.mean([hit1[yc == k].mean() for k in np.unique(yc)])),
            "worst_signer": {"signer_id": worst, "top1": big[worst] if big else None, "min_clips": MIN_WORST,
                             "n_signers_eligible": len(big)},
            # пилот: потолок — классы теста, которых нет в обучении (§5.1); точность только по классам обучения
            "seen_classes": {"top1": float(hit1[seen].mean()) if seen.any() else None, "n_clips": int(seen.sum()),
                             "n_classes_train": n_seen, "chance": 1 / n_seen},
            "n_clips": len(yc), "n_signers": by_signer["n_signers"]}


def cost(model, name: str, T: int, n_ch: int, n_runs: int, vw: str = "mpk") -> dict:
    """GFLOPs на окно (torch.utils.flop_counter) и задержка на ЦП: batch 1, T кадров, медиана n_runs (§6 тест 6, §8)."""
    dep = Deploy(copy.deepcopy(model).float().cpu(), name).eval()
    if vw == "e1":
        args = (torch.rand(1, T, 67, 2), torch.ones(1, T, 3, dtype=torch.bool), torch.ones(1))
    else:
        args = (torch.rand(1, T, 85, n_ch), torch.ones(1, T, 4), torch.full((1,), 16 / 9))
    ts = []
    with torch.no_grad():
        dep.train()  # без «быстрого пути» nn.TransformerEncoder в eval (его ядро счётчик FLOPs не видит)
        with FlopCounterMode(display=False) as fc:
            dep(*args)
        dep.eval()
        for i in range(10 + n_runs):
            t = time.perf_counter()
            dep(*args)
            ts.append(time.perf_counter() - t)
    # nn.LSTM счётчик не видит: 2·4·H·(вход + H) умножений-сложений на шаг, слой и направление (E1.6 BiLSTM)
    lstm = sum(2 * 4 * m.hidden_size * ((m.input_size if k == 0 else m.hidden_size * (1 + m.bidirectional)) + m.hidden_size)
               * T * (1 + m.bidirectional) for m in dep.modules() if isinstance(m, torch.nn.LSTM) for k in range(m.num_layers))
    return {"gflops_per_window": (fc.get_total_flops() + lstm) / 1e9, "cpu_latency_ms_median": statistics.median(ts[10:]) * 1e3,
            "cpu_threads": torch.get_num_threads(), "T": T}


def run(cfg: dict, seed: int, out: Path, max_steps: int | None, refit_steps: int | None = None) -> dict:
    t0 = time.perf_counter()
    cfg = {**cfg, "seed": seed}
    nulls = lambda d, k="": [k] if d is None else sum((nulls(v, f"{k}.{kk}") for kk, v in d.items()), []) if isinstance(d, dict) else []
    assert not nulls(cfg), f"не заданы в конфиге: {nulls(cfg)}"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    mc, tc, lc, ft = cfg["model"], cfg["train"], cfg["loss"], cfg["finetune"]
    torch.use_deterministic_algorithms(tc["deterministic"], warn_only=True)
    torch.manual_seed(seed)
    dev = torch.device(cfg["device"])
    g = torch.Generator(dev).manual_seed(seed)
    code = code_state()  # в начале прогона: код, с которым он стартовал
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    # --- наборы (§3.7: у каждого своя голова)
    dcs = cfg["data"]["sets"] if "sets" in cfg["data"] else {cfg["data"]["dataset"]: cfg["data"]}
    S = [prepare_set(n, dc, cfg, dev, refit_steps is not None or tc["merge_val"]) for n, dc in dcs.items()]
    assert tc["select"] in ("best_val", "last"), tc["select"]
    (out / "labels.json").write_text(json.dumps({s["name"]: s["labels"] for s in S}, ensure_ascii=False))
    multi, T, bs = len(S) > 1, mc["T"], tc["batch_size"]
    # M11-Г2: рецепт SAM-SLR (train.optimizer: sgd_samslr) — SGD Nesterov, бюджет в эпохах (batch, drop_last), прогрев и
    # ступени по эпохам (их main.py: adjust_learning_rate в начале эпохи), оценка на val каждую эпоху
    assert tc["optimizer"] in ("adamw", "sgd_samslr"), tc["optimizer"]
    sam_opt, so = tc["optimizer"] == "sgd_samslr", tc["samslr_opt"]
    every = tc["eval_every"]
    if sam_opt:
        assert not multi and refit_steps is None and not tc["merge_val"] and not tc["ema"] and ft["init_from"] is False
        bs = so["batch_size"]
        spe = len(S[0]["idx"]["train"]) // bs
        every = spe
    T_tr = S[0]["ds"].samslr["win"] if S[0]["ds"].samslr else T  # окно обучения (SAM-SLR: 100 из буфера 150)
    assert not (multi and S[0]["ds"].samslr), "окно samslr — только один набор"
    share = shares([len(s["idx"]["train"]) for s in S], bs)
    segs = tuple((s["name"], n) for s, n in zip(S, share))

    # --- модель и оптимизация (бюджет в шагах, прогрев + косинус — как E1)
    model = build_model(mc, {s["name"]: len(s["labels"]) for s in S}).to(dev)
    init = None if ft["init_from"] is False else load_init(model, ft["init_from"])  # путь уже подставлен (main)
    counts = param_counts(model)
    if tc["compile"]:
        torch._dynamo.config.recompile_limit = 64  # разморозка групп меняет режим BN → перекомпиляции
    fwd = torch.compile(model) if tc["compile"] else model
    steps = tc["steps"] if refit_steps is None else refit_steps
    if sam_opt:
        steps = so["epochs"] * spe
        groups = []
        opt = torch.optim.SGD(model.parameters(), lr=so["lr"], momentum=so["momentum"], nesterov=so["nesterov"],
                              weight_decay=so["weight_decay"])  # их main.py:295–303 — weight decay на все параметры
        W, ms_ = so["warmup_epochs"], so["lr_steps"]
        # аргумент — номер шага с 0 → эпоха s // spe; (e + 1)/W при e < W, иначе 0,1^(число пройденных ступеней)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s // spe + 1) / W if s // spe < W else 0.1 ** sum(s // spe >= m for m in ms_))
    else:
        warmup = max(1, round(tc["warmup_frac"] * steps))  # ≥ 1: повтор пилота с малым best_step
        assert warmup < steps, (warmup, steps)
        pg, groups = param_groups(model, ft, tc["lr"])
        opt = torch.optim.AdamW(pg, lr=tc["lr"], weight_decay=tc["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warmup, steps))
    ema = None
    if tc["ema"]:  # A-EMA: усреднённые веса (и буферы BN) — для val/test и контрольной точки
        decay = tc["ema_decay"] if steps >= tc["ema_short_below"] else tc["ema_decay_short"]
        ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=ema_avg_fn(decay, tc["ema_warmup"]), use_buffers=True)
    evaluator = model if ema is None else ema.module
    ce = lambda lg, y: F.cross_entropy(lg.float(), y, label_smoothing=lc["label_smoothing"])

    def seg_loss(r: dict, y: torch.Tensor) -> torch.Tensor:
        loss = ce(r["logits"], y)
        if lc["lambda_emb"]:
            loss = loss + lc["lambda_emb"] * ce(r["emb_logits"], y)
        if lc["beta_part"] and r["part_logits"]:
            loss = loss + lc["beta_part"] * sum(ce(p, y) for p in r["part_logits"])
        return loss

    def frozen(step: int) -> list[int]:  # группы кодировщика (0 — верхняя), ещё замороженные на этом шаге
        return [k for k in range(len(groups)) if step <= ft["freeze_steps"] + k * ft["unfreeze_every"]]

    def save(step: int) -> None:
        torch.save({"model": evaluator.state_dict(), "labels": {s["name"]: s["labels"] for s in S}, "step": step,
                    "arch": mc["arch"]}, out / "best.pt")

    last = steps if max_steps is None else min(steps, max_steps)
    has_val = all(len(s["idx"]["val"]) for s in S)
    orders = [torch.empty(0, dtype=torch.long, device=dev) for _ in S]
    loss_sum, acc_sum, n_sum, best, best_step, t_train = torch.zeros((), device=dev), torch.zeros((), device=dev), 0, -1.0, 0, 0.0
    with open(out / "log.csv", "w", newline="") as flog:
        log = csv.writer(flog)
        per_set = [f"val_top1_{s['name']}" for s in S] if multi else []
        log.writerow(["step", "lr", "train_loss", "train_top1", "val_top1", "val_top5", *per_set, "steps_per_s", "elapsed_s"])
        sync()
        ts = time.perf_counter()
        for step in range(1, last + 1):
            if sam_opt and (step - 1) % spe == 0:  # новая эпоха: свежая перестановка, остаток прошлой отброшен (drop_last)
                orders = [torch.empty(0, dtype=torch.long, device=dev) for _ in S]
            xs, ms, as_, ys = [], [], [], []
            for k, (s, n) in enumerate(zip(S, share)):
                if len(orders[k]) < n:
                    tr = s["tidx"]["train"]
                    orders[k] = torch.cat([orders[k], tr[torch.randperm(len(tr), device=dev, generator=g)]])
                b, orders[k] = orders[k][:n], orders[k][n:]
                x, m, a = augment.batch(s["ds"], b, T_tr, s["aug"], g)
                xs.append(x), ms.append(m), as_.append(a), ys.append(s["y"][b])
            model.train()
            fz = frozen(step) if groups else []
            for k in fz:  # замороженные группы: без градиента и со скользящими статистиками BN
                for item in groups[k]:
                    if isinstance(item, torch.nn.Module):
                        for mod in item.modules():
                            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                                mod.eval()
            with _autocast(dev):
                if multi:
                    rs = fwd(torch.cat(xs), torch.cat(ms), torch.cat(as_), segs)
                    loss = sum(n / bs * seg_loss(r, y) for r, y, n in zip(rs, ys, share))
                else:
                    kw = {"t0": S[0]["ds"].last_t0} if S[0]["ds"].samslr else {}  # позиции окна в буфере SAM-SLR
                    rs = [fwd(xs[0], ms[0], as_[0], S[0]["name"], **kw)]
                    loss = seg_loss(rs[0], ys[0])
            # точность на обучающих батчах (с аугментациями) — диагностика переобучения (§10.1)
            acc_sum += sum((r["logits"].detach().argmax(1) == y).float().sum() for r, y in zip(rs, ys)) / bs
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for k in fz:
                for p in opt.param_groups[1 + k]["params"]:
                    p.grad = None  # AdamW пропускает параметры без градиента (и weight decay тоже)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            loss_sum += loss.detach()
            n_sum += 1
            if step % every == 0 or step == last:
                sync()
                t_train += time.perf_counter() - ts
                tl = loss_sum.item() / n_sum
                assert math.isfinite(tl), f"loss = {tl} на шаге {step}"
                v1s, v5s = [], []
                for s in S if has_val else []:
                    lg, _ = infer(evaluator, s["ds"], s["tidx"]["val"], T, 1024, s["name"])
                    yv = s["y"][s["tidx"]["val"]]
                    top = lg.topk(min(5, lg.shape[1]), 1).indices
                    v1s.append((top[:, 0] == yv).float().mean().item())
                    v5s.append((top == yv[:, None]).any(1).float().mean().item())
                v1, v5 = (float(np.mean(v1s)), float(np.mean(v5s))) if has_val else (float("nan"),) * 2
                log.writerow([step, lr, tl, acc_sum.item() / n_sum, v1, v5, *(v1s if multi else []), round(step / t_train, 2),
                              round(time.perf_counter() - t0, 1)])
                flog.flush()
                loss_sum.zero_()
                acc_sum.zero_()
                n_sum = 0
                if has_val and v1 > best and tc["select"] == "best_val":  # контрольная точка — только по val
                    best, best_step = v1, step
                    save(step)
                ts = time.perf_counter()
    if not has_val or tc["select"] == "last":  # refit / train ∪ val / select: last — веса последнего шага
        best_step, best = last, (v1 if has_val else best)
        save(last)

    # --- тест с лучшими весами; точность ближайшего прототипа (средние e по классам train, §3.7)
    evaluator.load_state_dict(torch.load(out / "best.pt", map_location=dev)["model"])
    ec, res = cfg["eval"], {}
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "sample_id", "signer_id", "gloss", "pred", "correct", "top5"])
        for s in S:
            if not len(s["idx"]["test"]):
                res[s["name"]] = None
                continue
            lg, e = infer(evaluator, s["ds"], s["tidx"]["test"], T, 1024, s["name"])
            _, e_tr = infer(evaluator, s["ds"], s["tidx"]["train"], T, 1024, s["name"])
            y_tr, yt = s["y"][s["tidx"]["train"]], s["y"][s["tidx"]["test"]]
            proto = F.normalize(torch.zeros(len(s["labels"]), e.shape[1], device=dev).index_add_(0, y_tr, e_tr), dim=-1)
            signers = s["signer"][s["idx"]["test"]]
            res[s["name"]] = {**eval_metrics(lg, yt, signers, y_tr, ec, seed),
                              "proto_top1": ((e @ proto.t()).argmax(1) == yt).float().mean().item()}
            top5 = lg.topk(min(5, lg.shape[1]), 1).indices.tolist()
            for i, p5, yy in zip(s["idx"]["test"], top5, yt.tolist()):
                c = s["cache"]["clips"][i]
                w.writerow([s["name"], c["sample_id"], c["signer_id"], c["gloss"], s["labels"][p5[0]], int(p5[0] == yy),
                            "|".join(s["labels"][k] for k in p5)])
    metrics = {
        "test": res,
        # §5.0: записи на каждом шаге
        "counts": {s["name"]: s["counts"] for s in S}, "dominant_signers": {s["name"]: s["dominant_signers"] for s in S},
        "batch_share": dict(segs), "best_step": best_step, "best_val_top1": best, "steps": steps, "steps_done": last,
        "max_steps": max_steps, "refit_steps": refit_steps, "train_steps_per_s": last / t_train, "n_params": counts,
        "cost": cost(evaluator, S[0]["name"], T, 3 + int(mc.get("use_z", False)), ec["latency_runs"], view(mc)),
        "init_from": init, "ema": ema is not None, "labels": {s["name"]: s["labels"] for s in S},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None},
        "code": code, "seed": seed, "config": cfg,
        "inputs_sha256": {str(p): sha256(p) for p in [*(v for dc in dcs.values() for v in (dc["cache"], dc["split"])),
                                                       *sorted(Path(__file__).parent.glob("*.py"))]},
        "wall_time_s": time.perf_counter() - t0,
    }
    if not multi and res[S[0]["name"]] is not None:  # один набор — ключи верхнего уровня, как в E1
        r = res[S[0]["name"]]
        metrics.update(top1=r["top1"]["mean"], top5=r["top5"]["mean"], macro_top1_by_signer=r["macro_top1_by_signer"],
                       proto_top1=r["proto_top1"])
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    return metrics


def run_dir(runs: str, cfg: dict, seed: int) -> Path:
    """runs/<experiment>/<condition>/<fold>/seed<k> (многоязычный — фолд all)."""
    fold = "all" if "sets" in cfg["data"] else cfg["data"]["fold"]
    return Path(runs) / cfg["experiment"] / cfg["condition"] / fold / f"seed{seed}"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", help="по умолчанию runs/<experiment>/<condition>/seed<k>")
    ap.add_argument("--max-steps", type=int, help="обрыв после N шагов (дымовой тест); расписание lr не меняется")
    ap.add_argument("--fold", help="фолд разбиения вместо data.fold (протокол П: fold1..fold5)")
    ap.add_argument("--runs", default="runs", help="корень прогонов: каталог по умолчанию и {runs} в finetune.init_from")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.fold is not None:
        assert "sets" not in cfg["data"], "--fold — только для одного набора"
        cfg["data"] = {**cfg["data"], "fold": a.fold}
    if isinstance(cfg["finetune"]["init_from"], str):  # §5.1: предобучение — своё для каждой затравки
        cfg["finetune"] = {**cfg["finetune"], "init_from": cfg["finetune"]["init_from"].format(seed=a.seed, runs=a.runs)}
    out = Path(a.out) if a.out else run_dir(a.runs, cfg, a.seed)
    m = run(cfg, a.seed, out, a.max_steps)
    if cfg["train"]["refit_trainval"]:  # §5.0 п. 3: в отчёт — оба результата
        m["refit"] = run(cfg, a.seed, out / "refit", a.max_steps, refit_steps=m["best_step"])
    return m


if __name__ == "__main__":
    main()
