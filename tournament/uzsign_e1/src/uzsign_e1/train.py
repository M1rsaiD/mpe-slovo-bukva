"""Обучение и оценка модели по точкам (SPEC_E1.md, раздел 5).

python -m uzsign_e1.train --config CFG [--seed K] [--out DIR] [--max-steps N]
Пути в конфиге — относительно текущего каталога (запуск из uzsign_e1/).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data
from .data import N_POINTS, Cache
from .model import SignTransformer

ROOT = Path(__file__).resolve().parents[2]
BLOCK_SIZES = [25, 21, 21]  # число точек позы, левой, правой кисти — по столбцам маски


def sample_clip(frames: np.ndarray, mask: np.ndarray, T_fix: int, rng: np.random.Generator | None,
                aug: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """Запись [T,67,2] → T_fix кадров (ближайший кадр: не смешивает точки с нулями пропусков).

    rng=None — оценка: равномерно по всей записи. Иначе окно случайной ширины
    s·(T−1), s ~ U[time_scale_min, time_scale_max]: s<1 — обрезка (жест медленнее),
    s>1 — поля повтором крайних кадров (жест быстрее); положение окна — равномерно.
    """
    L = len(frames)
    width = L - 1.0
    start = 0.0
    if rng is not None:
        width *= rng.uniform(aug["time_scale_min"], aug["time_scale_max"])
        start = rng.uniform(min(0.0, L - 1 - width), max(0.0, L - 1 - width))
    idx = np.rint(np.clip(start + np.linspace(0.0, width, T_fix), 0, L - 1)).astype(np.int64)
    return frames[idx], mask[idx]


def augment(x: np.ndarray, m: np.ndarray, rng: np.random.Generator, aug: dict) -> tuple[np.ndarray, np.ndarray]:
    """Онлайн-аугментация батча x [B,T,67,2], m [B,T,3]; одна функция для всех условий.

    Поворот и масштаб вокруг середины плеч (начало координат), сдвиг, гауссов шум — на запись;
    выпадение кисти — независимо по кадрам и кистям. Отсутствующие точки остаются ровно 0.
    """
    B, T = x.shape[:2]
    assert x.shape == (B, T, N_POINTS, 2) and m.shape == (B, T, 3), (x.shape, m.shape)
    a = np.deg2rad(rng.uniform(-aug["rot_deg"], aug["rot_deg"], B))
    s = rng.uniform(aug["scale_min"], aug["scale_max"], B)
    R = s[:, None, None] * np.stack([np.stack([np.cos(a), -np.sin(a)], -1),
                                     np.stack([np.sin(a), np.cos(a)], -1)], -2)  # [B,2,2]
    x = np.einsum("btpj,bij->btpi", x, R) + rng.uniform(-aug["shift"], aug["shift"], (B, 1, 1, 2))
    x = x + rng.normal(0.0, aug["noise_std"], x.shape)
    m = m.copy()
    m[..., 1:] &= rng.random((B, T, 2)) >= aug["p_hand_drop"]
    x = x * np.repeat(m, BLOCK_SIZES, axis=-1)[..., None]
    return x.astype(np.float32), m


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Множитель lr для шага step (0-based): линейный прогрев, затем косинус до 0 к шагу total."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def signer_bootstrap(correct: np.ndarray, signers: np.ndarray, n_boot: int, ci: float,
                     rng: np.random.Generator) -> dict:
    """Macro top-1 по исполнителям и бутстреп-ДИ: повторная выборка исполнителей с возвращением."""
    assert correct.shape == signers.shape and correct.dtype == bool, (correct.shape, signers.shape)
    ids = sorted(set(signers.tolist()))
    acc = np.array([correct[signers == s].mean() for s in ids])
    boot = acc[rng.integers(0, len(acc), (n_boot, len(acc)))].mean(1)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, (1 + ci) / 2])
    return {"mean": float(acc.mean()), "ci_low": float(lo), "ci_high": float(hi), "ci": ci,
            "n_bootstrap": n_boot, "n_signers": len(ids), "per_signer": dict(zip(ids, acc.tolist()))}


@torch.no_grad()
def predict(model: SignTransformer, X: np.ndarray, M: np.ndarray, batch_size: int, dev: torch.device) -> torch.Tensor:
    model.eval()
    out = []
    for a in range(0, len(X), batch_size):
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            out.append(model(torch.from_numpy(X[a:a + batch_size]).to(dev),
                             torch.from_numpy(M[a:a + batch_size]).to(dev)).float().cpu())
    return torch.cat(out)  # логиты [N,C]


def topk_acc(logits: torch.Tensor, y: np.ndarray, k: int) -> float:
    return (logits.topk(k, 1).indices == torch.from_numpy(y)[:, None]).any(1).float().mean().item()


def git_commit() -> str | None:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel", "HEAD"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    top, commit = r.stdout.split()
    return commit if Path(top).resolve() == ROOT else None  # не коммит объемлющего репозитория


def sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def merge(base: dict, over: dict) -> dict:
    """over поверх base; вложенный ключ, которого нет в base, — ошибка (опечатка в переопределении)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            assert set(v) <= set(base[k]), f"ключей {sorted(set(v) - set(base[k]))} нет в базовом {k}"
            out[k] = merge(base[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    """YAML-конфиг; ключ base — путь к базовому конфигу относительно этого файла (общие блоки условий)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" not in cfg:
        return cfg
    return merge(load_config(path.parent / cfg.pop("base")), cfg)


def run(cfg: dict, seed: int, out: Path, max_steps: int | None) -> dict:
    t_start = time.perf_counter()
    cfg = {**cfg, "seed": seed}  # сид из CLI записывается в конфиг прогона
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # детерминированный cuBLAS (до первого обращения)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(seed)  # init весов и nn.Dropout: им нужен глобальный генератор torch
    rng_train, rng_synth = np.random.default_rng(seed).spawn(2)
    dc, mc, tc, aug = cfg["data"], cfg["model"], cfg["train"], cfg["aug"]
    dev = torch.device(cfg["device"])
    out.mkdir(parents=True, exist_ok=False)  # не смешивать прогоны в одном каталоге
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    # --- данные: кэш + фолд сплита; split записи = её роль в этом прогоне (synth требует "train")
    cache = data.load_cache(dc["cache"])
    fold = json.loads(Path(dc["split"]).read_text())["folds"][dc["fold"]]
    pos = {c["sample_id"]: i for i, c in enumerate(cache.clips)}
    assert len(pos) == len(cache.clips), "повторяющиеся sample_id в кэше"
    idx = {r: np.array([pos[s] for s in fold[r]], np.int64) for r in ("train", "val", "test")}
    used = np.concatenate(list(idx.values()))
    assert len(np.unique(used)) == len(used), "train/val/test пересекаются"
    assert all(len(v) for v in idx.values()), {r: len(v) for r, v in idx.items()}
    role = {int(i): r for r, v in idx.items() for i in v}
    cache = Cache(cache.frames, cache.mask, cache.offsets,
                  [{**c, "split": role.get(i, "unused")} for i, c in enumerate(cache.clips)])
    labels = sorted({cache.clips[i]["gloss"] for i in used})
    lab = {g: k for k, g in enumerate(labels)}
    assert len(labels) >= 5, "top-5 требует ≥ 5 классов"

    n_syn = 0
    if cfg["synth"]["enabled"]:
        from . import synth  # лениво: модуль другого владельца нужен только этому условию
        syn = synth.make_synthetic(data.subset(cache, idx["train"]), cfg["synth"]["n_per_signer"],
                                   cfg["synth"]["params"], rng_synth)
        n0, n_syn = len(cache.clips), len(syn.clips)
        assert {c["gloss"] for c in syn.clips} <= set(labels)
        cache = data.concat_caches(cache, syn)
        idx["train"] = np.concatenate([idx["train"], np.arange(n0, n0 + n_syn)])

    # приведение руки — после синтетики: синтетический левша отражается так же, как реальный
    assert dc["dominant_source"] in ("detected", "none"), dc["dominant_source"]

    def get_clip(i: int) -> tuple[np.ndarray, np.ndarray]:
        f, m = cache.clip(i)
        return data.canonicalize(f, m, cache.clips[i]["dominant"]) if dc["dominant_source"] == "detected" else (f, m)

    def y_of(ix: np.ndarray) -> np.ndarray:
        return np.array([lab[cache.clips[i]["gloss"]] for i in ix], np.int64)

    def eval_set(ix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ms = zip(*(sample_clip(*get_clip(i), mc["T_fix"], None, None) for i in ix))
        return np.stack(xs), np.stack(ms), y_of(ix)

    Xv, Mv, yv = eval_set(idx["val"])

    # --- модель и оптимизация
    model = SignTransformer(len(labels), **mc).to(dev)
    if tc["init_from"] is not None:
        sd = torch.load(tc["init_from"], map_location=dev)["model"]
        missing, unexpected = model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("head.")},
                                                    strict=False)
        assert not unexpected and set(missing) == {"head.weight", "head.bias"}, (missing, unexpected)
    steps, bs = tc["steps"], tc["batch_size"]
    warmup = round(tc["warmup_frac"] * steps)
    assert 0 < warmup < steps, (warmup, steps)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warmup, steps))
    crit = torch.nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])
    last = steps if max_steps is None else min(steps, max_steps)

    order = np.empty(0, np.int64)
    loss_sum, n_sum, best, best_step = torch.zeros((), device=dev), 0, -1.0, 0
    with open(out / "log.csv", "w", newline="") as flog:
        log = csv.writer(flog)
        log.writerow(["step", "lr", "train_loss", "val_top1", "val_top5", "elapsed_s"])
        for step in range(1, last + 1):
            if len(order) < bs:  # эпохи: новая перестановка train
                order = np.concatenate([order, rng_train.permutation(idx["train"])])
            b, order = order[:bs], order[bs:]
            xs, ms = zip(*(sample_clip(*get_clip(i), mc["T_fix"], rng_train, aug) for i in b))
            x, m = augment(np.stack(xs), np.stack(ms), rng_train, aug)
            model.train()
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                loss = crit(model(torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev)),
                            torch.from_numpy(y_of(b)).to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            loss_sum += loss.detach()
            n_sum += 1
            if step % tc["eval_every"] == 0 or step == last:
                logits = predict(model, Xv, Mv, bs, dev)
                v1, v5 = topk_acc(logits, yv, 1), topk_acc(logits, yv, 5)
                tl = loss_sum.item() / n_sum
                assert math.isfinite(tl), f"loss = {tl} на шаге {step}"
                log.writerow([step, lr, tl, v1, v5, round(time.perf_counter() - t_start, 1)])
                flog.flush()
                loss_sum.zero_()
                n_sum = 0
                if v1 > best:  # выбор контрольной точки — только по val
                    best, best_step = v1, step
                    torch.save({"model": model.state_dict(), "labels": labels, "step": step}, out / "best.pt")

    # --- тест с лучшими весами
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev)["model"])
    Xt, Mt, yt = eval_set(idx["test"])
    logits = predict(model, Xt, Mt, bs, dev)
    top5 = logits.topk(5, 1).indices.numpy()
    correct = top5[:, 0] == yt
    signers = np.array([cache.clips[i]["signer_id"] for i in idx["test"]])
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "signer_id", "gloss", "pred", "correct", "top5"])
        for i, p5, ok in zip(idx["test"], top5, correct):
            c = cache.clips[i]
            w.writerow([c["sample_id"], c["signer_id"], c["gloss"], labels[p5[0]], int(ok),
                        "|".join(labels[k] for k in p5)])

    ec = cfg["eval"]
    metrics = {
        "top1": float(correct.mean()), "top5": topk_acc(logits, yt, 5),
        "macro_top1_by_signer": signer_bootstrap(correct, signers, ec["n_bootstrap"], ec["ci"],
                                                 np.random.default_rng(seed)),
        "n_test_clips": len(yt), "n_test_signers": len(set(signers.tolist())),
        "n_val_clips": len(yv), "n_train_clips_real": len(idx["train"]) - n_syn, "n_train_clips_synthetic": n_syn,
        "best_step": best_step, "best_val_top1": best, "steps_done": last, "max_steps": max_steps,
        "n_params": sum(p.numel() for p in model.parameters()), "labels": labels,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                     "numpy": np.__version__,
                     "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None},
        "git_commit": git_commit(), "seed": seed, "config": cfg,
        # хэши входов и кода: рабочее дерево может отличаться от git_commit
        "inputs_sha256": {str(p): sha256(p) for p in [dc["cache"], dc["split"]]
                          + ([tc["init_from"]] if tc["init_from"] is not None else [])
                          + sorted(Path(__file__).parent.glob("*.py"))},
        "wall_time_s": time.perf_counter() - t_start,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    return metrics


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, help="вместо seed из конфига")
    ap.add_argument("--out", help="по умолчанию runs/<experiment>/<condition>/seed<k>")
    ap.add_argument("--max-steps", type=int, help="обрыв после N шагов (дымовой тест); расписание lr не меняется")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    seed = cfg["seed"] if a.seed is None else a.seed
    out = Path(a.out) if a.out else Path("runs") / cfg["experiment"] / cfg["condition"] / f"seed{seed}"
    return run(cfg, seed, out, a.max_steps)


if __name__ == "__main__":
    main()
