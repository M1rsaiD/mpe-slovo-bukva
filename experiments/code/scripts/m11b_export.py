"""M11 Б: TFLite с динамической осью n_frames (M11_prereg_B.md §4, «Окружение конвертации», «Проверка TFLite»).

Ядро модели (МПК на фиксированном входе [32, 255] + маска [32, 4]) — litert-torch → core.tflite; препроцессинг
mpk.asl_graph.AslPreprocess переписан в tf.function со входом [None,543,3] → TFLiteConverter (только встроенные операции)
→ pre.tflite; оба графа склеены в один (merge_tflite: выходы x, mask препроцессинга = входы ядра). Путь через ONNX →
onnx2tf 1.20 не прошёл (ReduceL2 opset 18; Where с неверной трансляцией формы в opset 17). Три стадии в трёх Python
(mise, без venv):
  1) torch  (системный 3.14): core.tflite + проверочный набор (сырые parquet, логиты PyTorch с тем же препроцессингом)
     PYTHONPATH=src:../uzsign_e1/src python scripts/m11b_export.py torch --ckpt R/best.pt [--ckpt ...] --out DIR
  2) tf     (mise 3.10, tensorflow-cpu 2.15.1): pre.tflite + core.tflite → DIR/model.tflite (--fp16 — веса float16;
     включается сам, если ядро > 40 МБ)
     mise exec python@3.10 -- python scripts/m11b_export.py tf --out DIR [--fp16]
  3) check  (mise 3.9, tflite-runtime 2.9.1 — колёса x86_64 только cp37–cp39): ворота §4 → DIR/check.json
     mise exec python@3.9 -- python scripts/m11b_export.py check --out DIR
DIR — только на этом ПК (данные asl-signs не покидают ПК).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = 32


# ---------- 1. PyTorch (3.14) ----------
def encode_fast(self, x, mask, aspect, t0=None):
    """= mpk.model.MPK.encode при выводе (те же веса и операции), записанный без транспонирований для TFLite (--fast):
    ГС в [B,T,V,C] (свёртка 1×1 → linear, Σ_k Â_k — одно matmul по (v,k), BN — масштаб и сдвиг из running-статистик),
    пул токенов по узлам — matmul вместо MUL+SUM. Профиль A1 в 2.9.1: ГС-стеки + пул токенов ≈ 2/3 времени (TRANSPOSE
    5D и FC по оси узлов)."""
    import math
    import torch
    import torch.nn.functional as F
    from mpk.model import _masked_softmax
    assert not self.training and t0 is None
    B, T = x.shape[:2]
    X, mask, pm_pts = self.featurize(x, mask, aspect)
    nm = pm_pts[:, :, self.nodes]
    J = X[:, :, self.nodes]                                                     # [B,T,V,C]

    def gc(stack, h):
        for blk in stack:
            Kk, Vn = blk.A.shape[0], h.shape[2]
            if self.fast_mode == 1:   # свёртка, затем Σ_kv Â[k,w,v]·Y[v,k] — matmul на K·Co каналах
                y = F.linear(h, blk.conv.weight[:, :, 0, 0], blk.conv.bias)    # [B,T,V,K·Co], канал = k·Co + c
                y = y.reshape(B * T, Vn * Kk, -1)                               # строки (v, k)
                y = (blk.A.permute(1, 2, 0).reshape(Vn, Vn * Kk) @ y).reshape(B, T, Vn, -1)
            else:   # 2: Σ_k (Â_k H) W_k — сначала граф на C_in каналах (дешевле), затем одна linear по (k, c)
                Ci, Co = h.shape[-1], blk.bn.num_features
                z = (blk.A.permute(1, 0, 2).reshape(Vn * Kk, Vn) @ h.reshape(B * T, Vn, Ci)).reshape(B, T, Vn, Kk * Ci)
                Wc = blk.conv.weight[:, :, 0, 0].reshape(Kk, Co, Ci).permute(1, 0, 2).reshape(Co, Kk * Ci)
                y = F.linear(z, Wc) + torch.einsum("kwv,kc->wc", blk.A, blk.conv.bias.view(Kk, Co))   # смещение: Σ_v Â·b_k
            bn = blk.bn
            s = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
            y = y * s + (bn.bias - bn.running_mean * s)
            r = h if isinstance(blk.res, torch.nn.Identity) else F.linear(h, blk.res.weight[:, :, 0, 0], blk.res.bias)
            h = F.relu(y + r)
        return h

    toks = []
    if self.use_graph:
        h = sum(gc(self.gc[s], self._stream(J, s)) for s in self.streams)      # [B,T,27,D]
    for i in range(self.n_tok):
        t = self.rest_mlp[i](X[:, :, getattr(self, f"rest{i}")].flatten(2)) + self.part_emb[i]
        if self.use_graph:
            w = nm * self.tok_sel[i]
            t = t + (w[:, :, None, :] @ h)[:, :, 0] / w.sum(2, keepdim=True).clamp_min(self.eps)
        toks.append(t)
    tok = torch.stack(toks, 2)
    pm = (mask[:, :, self.part_col] if self.part_tokens else mask.amax(2, keepdim=True)).to(tok.dtype)
    a_ = _masked_softmax(self.fuse_k(tok) @ self.fuse_q / math.sqrt(tok.shape[-1]), pm, 2)
    s = (a_[..., None] * tok).sum(2) + self.pos[:T]
    fm = pm.amax(2)
    fm = torch.where(fm.sum(1, keepdim=True) > 0, fm, torch.ones_like(fm))
    if hasattr(self, "tconv"):
        s = s + F.silu(self.tbn(self.tconv(s.transpose(1, 2)))).transpose(1, 2)
    bias = ((fm <= 0).to(s.dtype) * -1e4)[:, None, None, :]
    for layer in self.conformer:
        s = layer(s, bias)
    if self.pool == "attention":
        al = _masked_softmax(self.pool_v(torch.tanh(self.pool_w(s))).squeeze(-1), fm, 1)
    else:
        al = fm / fm.sum(1, keepdim=True)
    return (al[..., None] * s).sum(1), tok, pm, fm


def stage_torch(a) -> None:
    import csv
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import m11b_tflite as m
    import pyarrow.parquet as pq
    from mpk.asl_graph import ASPECT, PART_ROWS

    torch.manual_seed(0)
    exp, names = m.build(a.ckpt)

    class Core(torch.nn.Module):  # x [32, 85·3], mask [32, 4] — стык с препроцессингом TF
        def __init__(self, e):
            super().__init__()
            self.e = e

        def forward(self, x, mask):
            xx, mm = x.reshape(1, T, 85, 3), mask[None]
            aa = torch.full((1,), ASPECT)
            lg = sum(md(xx, mm, aa, self.e.head)["logits"] for md in self.e.models) / len(self.e.models)
            return lg[0, self.e.perm]

    core = Core(exp).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    pre = exp.pre
    (a.out / "consts.json").write_text(json.dumps({"part_rows": PART_ROWS, **{k: getattr(pre, k).tolist() for k in
                                       ("ia", "ib", "point_part", "pose_idx", "vis_in", "vis_out")}}))
    x0, m0, _ = pre(torch.zeros(5, 543, 3))
    import litert_torch   # ядро на фиксированном входе — litert-torch (динамическую ось он не берёт, препроцессинг — в TF)
    from mpk.model import MPK
    enc0 = MPK.encode
    if a.fast:   # самопроверка: encode_fast = исходный encode (8 случайных входов с масками)
        g = torch.Generator().manual_seed(0)
        xs, ms = torch.rand(8, T, 255, generator=g), (torch.rand(8, T, 4, generator=g) > 0.3).float()
        with torch.no_grad():
            ref = torch.stack([core(xi, mi) for xi, mi in zip(xs, ms)])
            MPK.encode, MPK.fast_mode = encode_fast, a.fast
            new = torch.stack([core(xi, mi) for xi, mi in zip(xs, ms)])
        print("fast: max |Δlogit| vs encode", float((new - ref).abs().max()))
        assert torch.allclose(new, ref, atol=1e-4, rtol=0), float((new - ref).abs().max())
    try:
        litert_torch.signature("serving_default", core, sample_kwargs={"x": x0[0].reshape(T, -1), "mask": m0[0]}).convert() \
            .export(str(a.out / "core.tflite"))
    finally:
        MPK.encode = enc0   # эталонные логиты PyTorch — всегда исходным encode
    if a.only_core:
        return
    # проверочный набор: часть разбиения (случайная, затравка 0) + все записи 1–5 кадров и > 200 кадров из train.csv
    rows = {r["sequence_id"]: r for r in csv.DictReader(open(m.SRC / "train.csv"))}
    ids = json.loads((ROOT / a.split).read_text())["folds"][a.fold][a.part]
    ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))[:a.n_check]]
    raws = [m.load_raw(m.SRC / rows[i]["path"]) for i in ids]
    extra_short, extra_long = [], []
    keys = list(rows)
    for i in np.random.default_rng(1).permutation(len(keys)):
        if len(extra_short) >= a.n_extra and len(extra_long) >= a.n_extra:
            break
        n = pq.read_metadata(m.SRC / rows[keys[i]]["path"]).num_rows // 543
        if n <= 5 and len(extra_short) < a.n_extra:
            extra_short.append(keys[i])
        elif n > 200 and len(extra_long) < a.n_extra:
            extra_long.append(keys[i])
    ids += extra_short + extra_long
    raws += [m.load_raw(m.SRC / rows[i]["path"]) for i in extra_short + extra_long]
    raws += [np.full((1, 543, 3), np.nan, np.float32)]   # искусственная: 1 кадр, все NaN
    ids += ["all_nan_1"]
    y = np.array([names.index(rows[i]["sign"]) if i in rows else -1 for i in ids])
    with torch.no_grad():
        lg = np.stack([exp(torch.from_numpy(r))["outputs"].numpy() for r in raws])
    lens = np.array([len(r) for r in raws])
    np.savez(a.out / "check_set.npz", frames=np.concatenate(raws), lens=lens, y=y, logits_torch=lg,
             ids=np.array(ids))
    print(f"core.tflite; проверочный набор {len(raws)} (1–5 кадров: {(lens <= 5).sum()}, > 200: {(lens > 200).sum()})")


# ---------- 2. TensorFlow (3.10) ----------
def tf_preprocess(raw, consts):
    """= mpk.asl_graph.AslPreprocess на TF: [n,543,3] → x [32,255], mask [32,4]. Только float-операции (без bool-
    редукций и isnan: x != x), чтобы TFLite 2.9 имел ядра."""
    import tensorflow as tf
    n = tf.shape(raw)[0]
    k = tf.range(T, dtype=tf.float32) + 0.5
    idx = tf.minimum(tf.cast(tf.floor(k * tf.cast(n, tf.float32) / T), tf.int32), n - 1)
    s = tf.gather(raw, idx)                                                          # [T,543,3]
    nan = tf.not_equal(s, s)
    fin = 1.0 - tf.reduce_max(tf.cast(nan, tf.float32), -1)                          # [T,543] 1 — точка конечна
    r = tf.where(nan, tf.zeros_like(s), s)[..., :2]
    pf = tf.stack([tf.reduce_min(fin[:, s0:s0 + ln], -1) for s0, ln in consts["part_rows"]], -1)   # [T,4]
    xy = (tf.gather(r, consts["ia"], axis=1) + tf.gather(r, consts["ib"], axis=1)) / 2
    pp = tf.gather(pf, consts["point_part"], axis=1)                                 # [T,85]
    xy = xy * pp[..., None]
    p = tf.gather(r, consts["pose_idx"], axis=1)                                     # [T,6,2]
    inside = tf.reduce_min(tf.cast((p >= 0.0) & (p <= 1.0), tf.float32), -1)         # [T,6]
    vis = (inside * consts["vis_in"] + (1.0 - inside) * consts["vis_out"]) * pf[:, :1]
    c = tf.concat([vis, pp[:, 6:]], -1)
    x = tf.concat([xy, c[..., None]], -1)
    return tf.reshape(x, [T, 85 * 3]), pf


def merge_tflite(pre: bytes, core: bytes, fp16: bool = False, if_core: bool = False, int8: bool = False) -> bytes:
    """Один граф: выходы препроцессинга (сигнатура: x, mask) подаются на входы ядра (те же имена); сигнатура
    serving_default: inputs → outputs. Буферы, тензоры, коды операций ядра дописываются со сдвигом индексов."""
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as S
    P, C = (S.ModelT.InitFromObj(S.Model.GetRootAs(b, 0)) for b in (pre, core))
    assert len(P.subgraphs) == len(C.subgraphs) == 1 and len(P.signatureDefs) == len(C.signatureDefs) == 1
    ps, cs = P.subgraphs[0], C.subgraphs[0]
    name = lambda t: t.name.decode() if isinstance(t.name, bytes) else t.name
    p_out = {name(t): t.tensorIndex for t in P.signatureDefs[0].outputs}
    c_in = {t.tensorIndex: name(t) for t in C.signatureDefs[0].inputs}
    assert set(p_out) == set(c_in.values()) == {"x", "mask"}, (p_out, c_in)
    for ci, nm in c_in.items():   # формы и типы стыка совпадают
        a_, b_ = ps.tensors[p_out[nm]], cs.tensors[ci]
        assert list(a_.shape) == list(b_.shape) and a_.type == b_.type, (nm, a_.shape, b_.shape)
    boff, toff = len(P.buffers), len(ps.tensors)
    key = lambda o: (o.builtinCode, o.deprecatedBuiltinCode, o.version, o.customCode)
    codes = {key(o): k for k, o in enumerate(P.operatorCodes)}
    cmap = []
    for o in C.operatorCodes:
        if key(o) not in codes:
            codes[key(o)] = len(P.operatorCodes)
            P.operatorCodes.append(o)
        cmap.append(codes[key(o)])
    P.buffers += C.buffers
    for t in cs.tensors:
        t.buffer += boff
    (co,) = C.signatureDefs[0].outputs
    if if_core:   # ядро — отдельный подграф под IF (условие — константа true): при новой длине входа AllocateTensors
        # заново готовит только препроцессинг; подграф ядра со статическими формами не перепланируется (if.cc, 2.9)
        for op in cs.operators:
            op.opcodeIndex = cmap[op.opcodeIndex]
        P.subgraphs.append(cs)
        cb = S.BufferT()
        cb.data = np.array([1], np.uint8)
        P.buffers.append(cb)
        tc, to = S.TensorT(), S.TensorT()
        tc.shape, tc.type, tc.buffer, tc.name = [], S.TensorType.BOOL, len(P.buffers) - 1, "if_cond"
        to.shape, to.type, to.buffer, to.name = list(cs.tensors[co.tensorIndex].shape), S.TensorType.FLOAT32, 0, "outputs"
        ps.tensors += [tc, to]
        oc = S.OperatorCodeT()
        oc.builtinCode = oc.deprecatedBuiltinCode = S.BuiltinOperator.IF
        oc.version = 1
        P.operatorCodes.append(oc)
        io = S.IfOptionsT()
        io.thenSubgraphIndex = io.elseSubgraphIndex = 1
        op = S.OperatorT()
        op.opcodeIndex, op.outputs = len(P.operatorCodes) - 1, [len(ps.tensors) - 1]
        op.inputs = [len(ps.tensors) - 2] + [p_out[c_in[i]] for i in cs.inputs]
        op.builtinOptionsType, op.builtinOptions = S.BuiltinOptions.IfOptions, io
        ps.operators.append(op)
        ps.outputs = [len(ps.tensors) - 1]
        co.tensorIndex, co.name = len(ps.tensors) - 1, "outputs"
    else:
        ps.tensors += cs.tensors
        rm = lambda i: -1 if i < 0 else p_out[c_in[i]] if i in c_in else i + toff
        for op in cs.operators:
            op.opcodeIndex = cmap[op.opcodeIndex]
            op.inputs = [rm(i) for i in op.inputs]
            op.outputs = [rm(i) for i in op.outputs]
            if op.intermediates is not None:
                op.intermediates = [rm(i) for i in op.intermediates]
        ps.operators += cs.operators
        ps.outputs = [rm(co.tensorIndex)]
        co.tensorIndex, co.name = rm(co.tensorIndex), "outputs"
    sd = P.signatureDefs[0]
    sd.outputs, sd.signatureKey, sd.subgraphIndex = [co], "serving_default", 0
    g = cs if if_core else ps   # подграф с весами
    if fp16:   # постоянные float32 ≥ 1024 элементов → float16 + DEQUANTIZE v3 (ядро TFLite 2.9: v1–5) в начале графа
        dq = S.OperatorCodeT()
        dq.builtinCode = dq.deprecatedBuiltinCode = S.BuiltinOperator.DEQUANTIZE
        dq.version = 3
        P.operatorCodes.append(dq)
        new_ops, half = [], {}   # half: буфер float32 → буфер float16 (буферы могут делить несколько тензоров)
        # только веса (вход 1) FULLY_CONNECTED / CONV_2D / DEPTHWISE_CONV_2D — как fp16-квантование конвертера TF;
        # перевод всех постоянных float32 давал NaN на выходе (и в новом LiteRT)
        wops = {S.BuiltinOperator.FULLY_CONNECTED, S.BuiltinOperator.CONV_2D, S.BuiltinOperator.DEPTHWISE_CONV_2D}
        use = {}
        for op in g.operators:
            oc = P.operatorCodes[op.opcodeIndex]
            for k, ti in enumerate(op.inputs):
                use.setdefault(ti, []).append(max(oc.builtinCode, oc.deprecatedBuiltinCode) in wops and k == 1)
        big = [ti for ti, t in enumerate(g.tensors) if t.type == S.TensorType.FLOAT32 and all(use.get(ti, [False]))
               and P.buffers[t.buffer].data is not None and len(P.buffers[t.buffer].data) >= 4 * 1024]
        shared = {}
        for ti, t in enumerate(g.tensors):
            shared.setdefault(t.buffer, []).append(ti)
        bs = set(big)
        big = [ti for ti in big if all(u in bs for u in shared[g.tensors[ti].buffer])]   # буфер делят только веса
        for ti in big:
            t = g.tensors[ti]
            if t.buffer not in half:
                buf = P.buffers[t.buffer]
                w = np.frombuffer(np.asarray(buf.data, np.uint8).tobytes(), np.float32)
                hb = S.BufferT()
                hb.data = np.frombuffer(w.astype(np.float16).tobytes(), np.uint8)
                P.buffers.append(hb)
                half[t.buffer] = len(P.buffers) - 1
            h = S.TensorT()
            h.shape, h.type, h.buffer, h.name = t.shape, S.TensorType.FLOAT16, half[t.buffer], name(t) + "_fp16"
            g.tensors.append(h)
            op = S.OperatorT()
            op.opcodeIndex, op.inputs, op.outputs = len(P.operatorCodes) - 1, [len(g.tensors) - 1], [ti]
            new_ops.append(op)
        for bi in half:   # данные float32 больше не хранятся; тензоры стали вычисляемыми (выход DEQUANTIZE)
            P.buffers[bi].data = None
        g.operators = new_ops + g.operators
    if int8:   # справочно: динамическое int8 — веса FULLY_CONNECTED (вход 1) int8, симметрично по тензору (гибридное ядро)
        for op in g.operators:
            oc = P.operatorCodes[op.opcodeIndex]
            if max(oc.builtinCode, oc.deprecatedBuiltinCode) != S.BuiltinOperator.FULLY_CONNECTED:
                continue
            t = g.tensors[op.inputs[1]]
            buf = P.buffers[t.buffer]
            if t.type != S.TensorType.FLOAT32 or buf.data is None or len(buf.data) < 4 * 1024:
                continue
            w = np.frombuffer(np.asarray(buf.data, np.uint8).tobytes(), np.float32)
            sc = float(np.abs(w).max()) / 127 or 1.0
            nb = S.BufferT()
            nb.data = np.frombuffer(np.clip(np.round(w / sc), -127, 127).astype(np.int8).tobytes(), np.uint8)
            P.buffers.append(nb)
            q = S.QuantizationParametersT()
            q.scale, q.zeroPoint = [sc], [0]
            nt = S.TensorT()
            nt.shape, nt.type, nt.buffer, nt.name, nt.quantization = t.shape, S.TensorType.INT8, len(P.buffers) - 1, \
                name(t) + "_int8", q
            g.tensors.append(nt)
            old, op.inputs = op.inputs[1], [op.inputs[0], len(g.tensors) - 1, *op.inputs[2:]]
            if sum(u.buffer == t.buffer for u in g.tensors) == 1 and not any(old in o.inputs for o in g.operators):
                buf.data = None   # float32-копия больше никем не используется
    b = flatbuffers.Builder(1024)
    b.Finish(P.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def stage_tf(a) -> None:
    import tensorflow as tf
    consts = json.loads((a.out / "consts.json").read_text())

    class Pre(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec([None, 543, 3], tf.float32, name="inputs")])
        def serve(self, inputs):
            x, m = tf_preprocess(inputs, consts)
            return {"x": x, "mask": m}

    e = Pre()
    conv = tf.lite.TFLiteConverter.from_concrete_functions([e.serve.get_concrete_function()], e)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    (a.out / "pre.tflite").write_bytes(pre := conv.convert())
    core = (a.out / "core.tflite").read_bytes()
    fp16 = a.fp16 or (len(core) > 40 * 2**20 and not a.fp32)   # 4 × A1 ≈ 49 МБ в fp32 → веса fp16 (план §4)
    (a.out / "model.tflite").write_bytes(merge_tflite(pre, core, fp16 and not a.int8, a.if_core, a.int8))
    print("model.tflite", (a.out / "model.tflite").stat().st_size / 2**20, "МБ; TF", tf.__version__)


# ---------- 3. tflite-runtime 2.9.1 (3.9) ----------
def stage_check(a) -> None:
    import tflite_runtime
    from tflite_runtime.interpreter import Interpreter
    d = np.load(a.out / "check_set.npz")
    off = np.concatenate([[0], np.cumsum(d["lens"])])
    frames = d["frames"]   # один раз: каждое d["frames"] заново читает массив из npz (551 копия ≈ 60 ГБ — OOM 02.11)
    raws = [frames[off[i]:off[i + 1]] for i in range(len(d["lens"]))]
    sm = lambda z: (lambda e: e / e.sum(1, keepdims=True))(np.exp(z - z.max(1, keepdims=True)))
    p_pt = sm(d["logits_torch"])
    tfl = a.out / "model.tflite"
    res = {"tflite_runtime": tflite_runtime.__version__, "python": sys.version.split()[0], "n": len(raws),
           "n_len_le5": int((d["lens"] <= 5).sum()), "n_len_gt200": int((d["lens"] > 200).sum()),
           "size_mb": tfl.stat().st_size / 2**20}
    for threads in (1, None):
        it = Interpreter(model_path=str(tfl), num_threads=threads)
        run = it.get_signature_runner("serving_default")
        lg, ts = [], []
        for r in raws:
            t = time.perf_counter()
            lg.append(run(inputs=r)["outputs"])
            ts.append(time.perf_counter() - t)
        res[f"latency_ms_threads_{threads or 'default'}"] = {"mean": 1e3 * float(np.mean(ts)),
                                                             "median": 1e3 * statistics.median(ts),
                                                             "max": 1e3 * float(np.max(ts))}
    res["signatures"] = it.get_signature_list()
    p_tf = sm(np.stack(lg))
    y, lab = d["y"], d["y"] >= 0
    dp = np.abs(p_tf - p_pt).max(1)
    res |= {"max_abs_dlogit": float(np.abs(np.stack(lg) - d["logits_torch"]).max()), "max_abs_dp": float(dp.max()), "max_abs_dp_len_le5": float(dp[d["lens"] <= 5].max()),
            "max_abs_dp_len_gt200": float(dp[d["lens"] > 200].max()),
            "argmax_agree": float((p_tf.argmax(1) == p_pt.argmax(1)).mean()),
            "acc_torch": float((p_pt.argmax(1) == y)[lab].mean()), "acc_tflite": float((p_tf.argmax(1) == y)[lab].mean()),
            "finite": bool(np.isfinite(p_tf).all())}
    res["gates"] = {"dp_lt_1e-4": res["max_abs_dp"] < 1e-4, "argmax_ge_99.9": res["argmax_agree"] >= 0.999,
                    "acc_within_0.1pp": abs(res["acc_tflite"] - res["acc_torch"]) <= 0.001,
                    "size_le_40mb": res["size_mb"] <= 40, "latency_lt_100ms": res["latency_ms_threads_1"]["mean"] < 100}
    (a.out / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    sys.exit(0 if all(res["gates"].values()) else 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["torch", "tf", "check"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", action="append")
    ap.add_argument("--split", default="splits/asl_signs_cv5.json")
    ap.add_argument("--fold", default="fold1")
    ap.add_argument("--part", default="val")
    ap.add_argument("--n-check", type=int, default=500)
    ap.add_argument("--n-extra", type=int, default=25, help="записей 1–5 кадров и столько же > 200 кадров (из train.csv)")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="tf: не включать fp16 и при ядре > 40 МБ (справочно)")
    ap.add_argument("--int8", action="store_true", help="tf: справочно — веса FC в int8 (динамическое квантование)")
    ap.add_argument("--if-core", action="store_true", help="tf: ядро — подграф под IF (не перепланируется при новой длине)")
    ap.add_argument("--fast", type=int, default=0, choices=[0, 1, 2],
                    help="torch: ядро через encode_fast (без транспонирований; 2 — ещё и граф до свёртки)")
    ap.add_argument("--only-core", action="store_true", help="torch: только core.tflite (проверочный набор уже есть)")
    a = ap.parse_args()
    {"torch": stage_torch, "tf": stage_tf, "check": stage_check}[a.stage](a)


if __name__ == "__main__":
    main()
