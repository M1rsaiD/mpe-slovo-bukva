"""M13-Sohn: сверка переноса TF → PyTorch на синтетических данных (персональных данных нет).

1) TF-сторона (Python 3.10, TF 2.15 / Keras 2.15 через mise; код — ячейки 7, 8, 14–16 их ноутбука без правок):
   mise exec python@3.10 -- python scripts/m13_tf_check.py tf --out runs/M13/port_check
   → модель get_model(max_len=384, dim=192) при NUM_CLASSES ∈ {250, 1001, 33, 682}: веса, число параметров
     (model.count_params), выход (training=False) на входе с дополнением PAD; Preprocess и interp1d_ (3 метода), flip_lr.
2) PyTorch-сторона: cd osnovnaya_model && PYTHONPATH=src python scripts/m13_tf_check.py torch --out runs/M13/port_check
   → reports/m13_port_check.json (параметры TF против PyTorch, макс. |Δ| выхода, Preprocess, ресэмплинг, flip).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "third_party/sohn_islr/ISLR_1st_place_Hoyeol_Sohn.ipynb"
CLASSES = (250, 1001, 33, 682)


def fake_record(rng: np.random.Generator, T: int = 60) -> np.ndarray:
    """[T, 543, 3]: точки в долях кадра; части пропадают целиком (как MediaPipe): левая кисть в половине кадров,
    правая — в первых 5, лицо — в двух кадрах; поза — всегда (в наших точках не участвует, но соседи 488/522)."""
    x = rng.uniform(0.2, 0.8, (T, 543, 3)).astype(np.float32)
    x[rng.random(T) < 0.5, 468:489] = np.nan
    x[:5, 522:543] = np.nan
    x[[10, 11], :468] = np.nan
    x[[20, 21, 22], 489:522] = np.nan
    x[30] = np.nan                     # кадр без всего — filter_nans уберёт
    return x


def tf_side(out: Path) -> None:
    import tensorflow as tf
    nb = json.loads(NB.read_text())
    src = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"])}
    g = {"np": np, "tf": tf}
    exec(src[7], g)                                                    # константы, interp1d_, Preprocess
    c8 = src[8].split("ds = get_tfrec_dataset(")[0]                     # без чтения TFRecord
    exec(c8, g)
    exec(src[14], g)
    exec(src[15], g)
    res = {}
    rng = np.random.default_rng(0)
    rec = fake_record(rng)
    res["rec"] = rec
    f = g["filter_nans_tf"](tf.constant(rec))
    res["filtered"] = f.numpy()
    res["prep"] = g["Preprocess"](max_len=384)(f).numpy()[0]
    for m in ("bilinear", "bicubic", "nearest"):
        for n in (37, 60, 83):
            res[f"resize_{m}_{n}"] = g["interp1d_"](f, n, m).numpy()
    res["flip"] = g["flip_lr"](f).numpy()
    info = {"tf": tf.__version__}
    for K in CLASSES:
        g["NUM_CLASSES"] = K
        tf.keras.backend.clear_session()
        exec(src[16].split("model = get_model()")[0], g)
        model = g["get_model"](max_len=384, dim=192)
        w = [v.numpy() for v in model.weights]
        info[f"params_{K}"] = {"total": int(model.count_params()),
                               "trainable": int(sum(np.prod(v.shape) for v in model.trainable_weights)),
                               "names": [v.name for v in model.weights]}
        x = rng.normal(0, 1, (2, 384, 708)).astype(np.float32)
        x[1, 100:] = -100.0                                             # PAD, как padded_batch
        # «обученные» BN: ненулевые бегущие средние, чтобы сверка выхода проверяла и их
        for v in model.weights:
            if "moving_mean" in v.name:
                v.assign(rng.normal(0, 0.1, v.shape).astype(np.float32))
            if "moving_variance" in v.name:
                v.assign(rng.uniform(0.5, 1.5, v.shape).astype(np.float32))
        w = [v.numpy() for v in model.weights]
        res[f"x_{K}"] = x
        res[f"y_{K}"] = model(x, training=False).numpy()
        np.savez(out / f"weights_{K}.npz", *w)
    np.savez(out / "tf_side.npz", **res)
    (out / "tf_side.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "names"}) for k, v in info.items()}))


def torch_weights(model) -> list:
    """Параметры и буферы SohnNet в порядке model.weights Keras: на слой — kernel, bias / gamma, beta, mean, var."""
    from mpk import sohn
    seq = [("dense", model.stem), ("bn", model.stem_bn)]
    for b in model.blocks:
        if isinstance(b, sohn.Conv1DBlock):
            seq += [("dense", b.expand), ("dw", b.dw), ("bn", b.bn), ("eca", b.eca.conv), ("dense", b.project)]
        else:
            seq += [("bn", b.bn1), ("dense", b.attn.qkv), ("dense", b.attn.proj), ("bn", b.bn2), ("dense", b.fc1), ("dense", b.fc2)]
    seq += [("dense", model.top), ("late", None), ("dense", model.classifier)]
    return seq


def load_tf(model, ws: list[np.ndarray]) -> None:
    import torch
    it = iter(ws)
    with torch.no_grad():
        for kind, m in torch_weights(model):
            if kind == "dense":
                m.weight.copy_(torch.from_numpy(next(it).T))
                if m.bias is not None:
                    m.bias.copy_(torch.from_numpy(next(it)))
            elif kind == "bn":
                for t in (m.weight, m.bias, m.running_mean, m.running_var):
                    t.copy_(torch.from_numpy(next(it)))
            elif kind == "dw":                                    # [17, C, 1] → [C, 1, 17]
                m.weight.copy_(torch.from_numpy(next(it)[:, :, 0].T[:, None, :]))
            elif kind == "eca":                                   # [5, 1, 1] → [1, 1, 5]
                m.weight.copy_(torch.from_numpy(next(it)[:, 0, 0][None, None, :]))
            elif kind == "late":
                next(it)                                          # счётчик шагов LateDropout
    assert next(it, None) is None, "лишние веса TF"


def torch_side(out: Path) -> None:
    import torch
    from mpk import sohn
    z = np.load(out / "tf_side.npz")
    info = json.loads((out / "tf_side.json").read_text())
    res = {"tf_version": info["tf"], "models": {}}
    for K in CLASSES:
        m = sohn.SohnNet(K).eval()
        kp = sohn.keras_param_count(m)
        tfp = info[f"params_{K}"]
        ws = [np.load(out / f"weights_{K}.npz")[f"arr_{i}"] for i in range(len(tfp["names"]))]
        load_tf(m, ws)
        x = torch.from_numpy(z[f"x_{K}"])
        mask = torch.ones(2, 384, dtype=torch.bool)
        mask[1, 100:] = False
        with torch.no_grad():
            y_full = m(x, mask).numpy()
            y1 = m(x[1:2, :100], mask[1:2, :100]).numpy()            # дополнение не влияет
        d = np.abs(y_full - z[f"y_{K}"]).max()
        res["models"][K] = {"tf_total": tfp["total"], "tf_trainable": tfp["trainable"], "torch_keras_count": kp,
                            "params_equal": kp["total"] == tfp["total"] and kp["trainable"] == tfp["trainable"],
                            "max_abs_logit_diff_tf_vs_torch": float(d), "max_abs_logit": float(np.abs(z[f"y_{K}"]).max()),
                            "max_abs_diff_pad100_vs_pad384": float(np.abs(y1 - y_full[1:2]).max())}
    rec = z["rec"]
    loc = np.array(sohn.POINT_LANDMARKS)
    ab = np.stack([np.isnan(rec[:, 489:522]).all((1, 2)), np.isnan(rec[:, 468:489]).all((1, 2)),
                   np.isnan(rec[:, 522:543]).all((1, 2)), np.isnan(rec[:, :468]).all((1, 2))], 1)
    xf, af = sohn.filter_nans(rec[:, loc, :2], ab)
    res["filter_equal"] = bool(np.array_equal(np.isnan(xf), np.isnan(z["filtered"][:, loc, :2])) and
                               np.allclose(np.nan_to_num(xf), np.nan_to_num(z["filtered"][:, loc, :2])))
    p = sohn.preprocess(xf)
    res["preprocess_max_abs_diff"] = float(np.abs(p - z["prep"]).max())
    rs = {}
    for k in z.files:
        if k.startswith("resize_"):
            _, meth, n = k.split("_")
            y, _ = sohn.resize_time(xf, int(n), meth, af)
            t = z[k][:, loc, :2]
            rs[k] = {"nan_pattern_equal": bool(np.array_equal(np.isnan(y), np.isnan(t))),
                     "max_abs_diff": float(np.nanmax(np.abs(np.nan_to_num(y, nan=0) - np.nan_to_num(t, nan=0))))}
    res["resize"] = rs
    fx = xf.copy()
    fx[..., 0] = 1 - fx[..., 0]
    fx = fx[:, sohn.FLIP]
    res["flip_equal"] = bool(np.allclose(np.nan_to_num(fx), np.nan_to_num(z["flip"][:, loc, :2]), atol=1e-6)
                             and np.array_equal(np.isnan(fx), np.isnan(z["flip"][:, loc, :2])))
    (ROOT / "reports/m13_port_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__" and sys.argv[1:2] in (["tf"], ["torch"]):
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["tf", "torch"])
    ap.add_argument("--out", default=str(ROOT / "runs/M13/port_check"))
    a = ap.parse_args()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "src"))
    (tf_side if a.side == "tf" else torch_side)(o)


# ---- шаг обучения: их AWP (tf_utils) + tfa Lookahead(RectifiedAdam) + OneCycleLR против mpk.sohn.train_step
# mise exec python@3.10 -- python scripts/m13_tf_check.py tfstep;  PYTHONPATH=src python scripts/m13_tf_check.py torchstep
import os
STEPS, AWP_START, NB_ = 12, int(os.environ.get("AWP_START", 3)), 8


def tf_step(out: Path) -> None:
    import tensorflow as tf
    import tensorflow_addons as tfa
    sys.path.insert(0, str(ROOT / "third_party/tf_utils_hoyso48"))
    import types
    sys.modules.setdefault("matplotlib", types.ModuleType("matplotlib"))  # их schedules.py импортирует pyplot только для plot()
    sys.modules.setdefault("matplotlib.pyplot", types.ModuleType("matplotlib.pyplot"))
    from tf_utils.learners import AWP
    from tf_utils.schedules import OneCycleLR
    nb = json.loads(NB.read_text())
    src = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"])}
    g = {"np": np, "tf": tf}
    exec(src[7], g), exec(src[14], g), exec(src[15], g)
    g["NUM_CLASSES"] = 33
    exec(src[16].split("model = get_model()")[0], g)
    tf.keras.utils.set_random_seed(1)
    base = g["get_model"](max_len=64, dim=192)
    for l in base.submodules:                      # все Dropout → 0 (детерминированная сверка), LateDropout тоже
        if isinstance(l, tf.keras.layers.Dropout):
            l.rate = 0.0
    model = AWP(base.input, base.output, delta=0.2, eps=0.0, start_step=AWP_START)
    lr = OneCycleLR(4e-3, STEPS, warmup_epochs=0, steps_per_epoch=1, decay_epochs=STEPS, lr_min=1e-6, decay_type="cosine", warmup_type="linear")
    wd = OneCycleLR(4e-3 * 0.1, STEPS, warmup_epochs=0, steps_per_epoch=1, decay_epochs=STEPS, lr_min=1e-7, decay_type="cosine", warmup_type="linear")
    opt = tfa.optimizers.Lookahead(tfa.optimizers.RectifiedAdam(learning_rate=lr, weight_decay=wd, sma_threshold=4), sync_period=5)
    model.compile(optimizer=opt, loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1))
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (NB_, 64, 708)).astype(np.float32)
    lens = rng.integers(20, 65, NB_)
    for i, L in enumerate(lens):
        x[i, L:] = -100.0
    y = rng.integers(0, 33, NB_)
    w0 = [v.numpy() for v in model.weights]
    h = model.fit(x, tf.one_hot(y, 33), batch_size=NB_, epochs=STEPS, shuffle=False, verbose=0)
    np.savez(out / "step_tf.npz", x=x, y=y, lens=lens, loss=np.array(h.history["loss"]),
             **{f"w0_{i}": a for i, a in enumerate(w0)}, **{f"w1_{i}": v.numpy() for i, v in enumerate(model.weights)})
    print("tf losses", h.history["loss"])


def torch_step(out: Path) -> None:
    import torch
    from mpk import sohn
    z = np.load(out / "step_tf.npz")
    nw = len([k for k in z.files if k.startswith("w0_")])
    m = sohn.SohnNet(33)
    for b in m.modules():
        if isinstance(b, (sohn.Conv1DBlock, sohn.TransformerBlock)):
            b.drop = 0.0
        if isinstance(b, sohn.MHSA):
            b.drop.p = 0.0
    load_tf(m, [z[f"w0_{i}"] for i in range(nw)])
    m.train()
    opt = sohn.RAdamLookahead(m.parameters())
    x = torch.from_numpy(z["x"])
    mask = torch.from_numpy(np.arange(64)[None] < z["lens"][:, None])
    y = torch.from_numpy(z["y"]).long()
    losses = []
    for s in range(STEPS):
        lr, wd = sohn.schedules(s, STEPS)
        losses.append(sohn.train_step(m, opt, [(x, mask, y)], lr, wd, awp_on=s >= AWP_START))
    ref = sohn.SohnNet(33)
    load_tf(ref, [z[f"w1_{i}"] for i in range(nw)])
    sd, rd = m.state_dict(), ref.state_dict()
    diff = {k: float((sd[k] - rd[k]).abs().max() / (rd[k].abs().max() + 1e-12)) for k in sd}
    w0 = sohn.SohnNet(33)
    load_tf(w0, [z[f"w0_{i}"] for i in range(nw)])
    d0 = w0.state_dict()
    # ошибка обновления: ‖Δ_torch − Δ_tf‖ / ‖Δ_tf‖ по тензору (Δ = веса после 12 шагов − начальные)
    upd = {k: float((sd[k] - rd[k]).norm() / ((rd[k] - d0[k]).norm() + 1e-12)) for k in sd if (rd[k] - d0[k]).norm() > 0}
    worst = max(diff, key=diff.get)
    res = {"steps": STEPS, "awp_start": AWP_START, "tf_loss": z["loss"].tolist(), "torch_loss": losses,
           "max_rel_weight_diff": diff[worst], "worst_tensor": worst,
           "max_abs_loss_diff_before_awp": float(np.abs(np.array(losses) - z["loss"])[:AWP_START].max()),
           "update_rel_err_median": float(np.median(list(upd.values()))), "update_rel_err_max": max(upd.values()),
           "update_rel_err_worst": max(upd, key=upd.get),
           "note": "после старта AWP их history['loss'] — среднее двух вызовов compiled_loss (до и после сдвига весов), у нас — потеря до сдвига"}
    p = ROOT / "reports/m13_port_check.json"
    j = json.loads(p.read_text()) if p.is_file() else {}
    j["train_step"] = res
    p.write_text(json.dumps(j, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__" and sys.argv[1:2] and sys.argv[1] in ("tfstep", "torchstep"):
    o = ROOT / "runs/M13/port_check"
    o.mkdir(parents=True, exist_ok=True)
    (tf_step if sys.argv[1] == "tfstep" else torch_step)(o)
