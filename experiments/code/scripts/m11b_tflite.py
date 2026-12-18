"""M11 Б: PyTorch → TFLite (litert-torch, без TensorFlow) + проверки плана Б.3 п. 3 (M11_prereg_B.md §4).

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src python scripts/m11b_tflite.py --ckpt R/best.pt [--ckpt ...]
    --out DIR [--split splits/asl_signs_cv5.json --fold fold1 --part val] [--n-check 1000]
Выход: DIR/model.tflite, DIR/check.json — сигнатура serving_default (inputs [n,543,3] → outputs [250]), операции
TFLite с версиями против ядер TFLite 2.9 (kernels/register.cc r2.9), max |Δp| и совпадение argmax TFLite против PyTorch
(и ONNX Runtime — справочно), точность обеих, размер, задержка ЦП на видео. Вход проверки — сырые parquet записей части
разбиения (как load_relevant_data_subset соревнования). Данные не покидают ПК.
"""
import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from mpk.asl_graph import AslExport
from mpk.model import build_model

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "datasets/asl_signs"
REF = Path(__file__).resolve().parent / "m11b_ref"   # register.cc / schema.fbs r2.9 (github.com/tensorflow/tensorflow)
HEAD = "asl_signs"


def load_raw(path: Path) -> np.ndarray:
    """= load_relevant_data_subset соревнования: строки parquet подряд, 543 на кадр."""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["x", "y", "z"])
    a = np.stack([t[c].to_numpy(zero_copy_only=False) for c in "xyz"], -1).astype(np.float32)
    return a.reshape(-1, 543, 3)


def build(ckpts: list[str]) -> tuple[AslExport, list[str]]:
    models, labels = [], None
    for p in ckpts:
        sd = torch.load(p, map_location="cpu")
        cfg = yaml.safe_load((Path(p).parent / "config.yaml").read_text())
        lab = sd["labels"][HEAD]
        assert labels in (None, lab), "разные метки в ансамбле"
        labels = lab
        m = build_model(cfg["model"], {HEAD: len(lab)})
        m.load_state_dict(sd["model"])
        models.append(m.eval())
    imap = json.loads((SRC / "sign_to_prediction_index_map.json").read_text())
    names = sorted(imap, key=imap.get)
    assert sorted(names) == sorted(labels) and [imap[n] for n in names] == list(range(len(names)))
    return AslExport(models, HEAD, [labels.index(n) for n in names]).eval(), names


def r29_kernels() -> tuple[dict[str, tuple[int, int]], dict[int, str]]:
    """TFLite 2.9: {оп: (min, max)} из BuiltinOpResolver (register.cc) и код → имя (schema.fbs)."""
    reg = (REF / "register_r2.9.cc").read_text()
    ker = {}
    for m in re.finditer(r"AddBuiltin\(BuiltinOperator_(\w+),\s*Register_\w+\(\)(?:,\s*/\*[^*]*\*/\s*(\d+),\s*/\*[^*]*\*/\s*(\d+))?\)", reg):
        ker[m.group(1)] = (int(m.group(2) or 1), int(m.group(3) or 1))
    enum = re.search(r"enum BuiltinOperator : int32 \{(.*?)\}", (REF / "schema_r2.9.fbs").read_text(), re.S).group(1)
    codes = {int(v): k for k, v in re.findall(r"^\s*(\w+)\s*=\s*(-?\d+)", enum, re.M)}
    return ker, codes


def ops_of(path: Path) -> list[dict]:
    from ai_edge_litert import schema_py_generated as s
    m = s.Model.GetRootAsModel(path.read_bytes(), 0)
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if not k.startswith("_")}
    used = {}
    for g in range(m.SubgraphsLength()):
        sg = m.Subgraphs(g)
        for i in range(sg.OperatorsLength()):
            used[sg.Operators(i).OpcodeIndex()] = used.get(sg.Operators(i).OpcodeIndex(), 0) + 1
    out = []
    for i in range(m.OperatorCodesLength()):
        oc = m.OperatorCodes(i)
        code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        out.append({"op": names.get(code, str(code)), "code": code, "version": oc.Version(), "count": used.get(i, 0),
                    "custom": oc.CustomCode().decode() if oc.CustomCode() else None})
    return out, m.SubgraphsLength()


def check_r29(ops: list[dict]) -> list[dict]:
    ker, codes = r29_kernels()
    for o in ops:
        rng = ker.get(o["op"])
        o["r2.9_kernel_versions"] = rng
        o["r2.9_ok"] = o["custom"] is None and codes.get(o["code"]) == o["op"] and rng is not None \
            and rng[0] <= o["version"] <= rng[1]
    return ops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="splits/asl_signs_cv5.json")
    ap.add_argument("--fold", default="fold1")
    ap.add_argument("--part", default="val")
    ap.add_argument("--n-check", type=int, default=1000)
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--static", action="store_true",
                    help="вход [32,543,3] без динамической оси (litert-torch 0.10 её не конвертирует): кадры выбираются "
                         "заранее тем же правилом; проверка ядра модели и операций, не входа соревнования")
    a = ap.parse_args()
    import litert_torch
    from ai_edge_litert.interpreter import Interpreter
    torch.manual_seed(0)
    a.out.mkdir(parents=True, exist_ok=True)
    exp, names = build(a.ckpt)
    rows = {r["sequence_id"]: r for r in csv.DictReader(open(SRC / "train.csv"))}
    ids = json.loads((ROOT / a.split).read_text())["folds"][a.fold][a.part]
    ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))[:a.n_check]]
    raws = [load_raw(SRC / rows[i]["path"]) for i in ids]
    y = np.array([names.index(rows[i]["sign"]) for i in ids])
    sample = torch.from_numpy(raws[int(np.argmax([len(r) for r in raws]))])
    dyn = {"inputs": {0: torch.export.Dim("n_frames", min=1, max=4096)}}
    feed = raws
    if a.static:  # те же кадры, что выбирает AslPreprocess: floor((k + 0,5)·n/32)
        pick = lambda r: r[np.minimum(np.floor((np.arange(32) + 0.5) * len(r) / 32).astype(int), len(r) - 1)]
        feed = [pick(r) for r in raws]
        sample, dyn = torch.from_numpy(feed[0]), None
    t0 = time.perf_counter()
    lit = litert_torch.signature("serving_default", exp, sample_kwargs={"inputs": sample}, dynamic_shapes=dyn).convert()
    tfl = a.out / "model.tflite"
    lit.export(str(tfl))
    conv_s = time.perf_counter() - t0
    with torch.no_grad():
        p_pt = np.stack([torch.softmax(exp(torch.from_numpy(r))["outputs"], -1).numpy() for r in raws])
    res = {"static_input": a.static, "ckpts": a.ckpt, "n_check": len(ids), "check_set": f"{a.split}:{a.fold}:{a.part}", "convert_s": round(conv_s, 1),
           "litert_torch": litert_torch.__version__, "torch": torch.__version__, "size_mb": tfl.stat().st_size / 2**20}
    for threads in (1, None):
        it = Interpreter(model_path=str(tfl), num_threads=threads)
        sig = it.get_signature_list()
        run = it.get_signature_runner("serving_default")
        p_tf, ts = [], []
        for r in feed:
            t = time.perf_counter()
            o = run(inputs=r)["outputs"]
            ts.append(time.perf_counter() - t)
            p_tf.append(o)
        res[f"latency_ms_threads_{threads or 'default'}"] = {"mean": 1e3 * float(np.mean(ts)),
                                                             "median": 1e3 * statistics.median(ts),
                                                             "max": 1e3 * float(np.max(ts))}
    p_tf = np.stack(p_tf)
    p_tf = np.exp(p_tf - p_tf.max(1, keepdims=True))
    p_tf /= p_tf.sum(1, keepdims=True)
    res |= {"signatures": sig, "input": run.get_input_details(), "output": run.get_output_details(),
            "max_abs_dp_tflite_vs_torch": float(np.abs(p_tf - p_pt).max()),
            "argmax_agree": float((p_tf.argmax(1) == p_pt.argmax(1)).mean()),
            "acc_torch": float((p_pt.argmax(1) == y).mean()), "acc_tflite": float((p_tf.argmax(1) == y).mean())}
    if not a.no_onnx:  # справочно: путь плана через ONNX (onnx2tf требует TensorFlow — нет колёс для Python 3.14)
        try:
            import onnxruntime as ort
            onx = a.out / "model.onnx"
            torch.onnx.export(exp, (), str(onx), kwargs={"inputs": sample}, input_names=["inputs"],
                              output_names=["outputs"], dynamic_shapes=dyn, dynamo=True)
            s = ort.InferenceSession(str(onx), providers=["CPUExecutionProvider"])
            lg = np.stack([s.run(None, {"inputs": r})[0] for r in raws])
            p_ox = np.exp(lg - lg.max(1, keepdims=True))
            p_ox /= p_ox.sum(1, keepdims=True)
            res["onnx"] = {"max_abs_dp_vs_torch": float(np.abs(p_ox - p_pt).max()),
                           "argmax_agree": float((p_ox.argmax(1) == p_pt.argmax(1)).mean())}
        except Exception as e:  # noqa: BLE001 — ONNX только справочно, ошибка — в отчёт
            res["onnx"] = {"error": repr(e)[:500]}
    ops, n_sub = ops_of(tfl)
    res["subgraphs"] = n_sub
    res["ops"] = check_r29(ops)
    res["all_ops_r2.9_ok"] = all(o["r2.9_ok"] for o in ops)
    res["gates"] = {"dp_lt_1e-4": res["max_abs_dp_tflite_vs_torch"] < 1e-4, "argmax_ge_99.9": res["argmax_agree"] >= 0.999,
                    "acc_within_0.1pp": abs(res["acc_tflite"] - res["acc_torch"]) <= 0.001,
                    "size_le_40mb": res["size_mb"] <= 40,
                    "latency_lt_100ms": res["latency_ms_threads_1"]["mean"] < 100}
    (a.out / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("ops", "input", "output")}, ensure_ascii=False, indent=1,
                     default=str))
    for o in ops:
        print(f"  {o['op']:28s} v{o['version']:<3d} ×{o['count']:<4d} r2.9 {o['r2.9_kernel_versions']} "
              f"{'OK' if o['r2.9_ok'] else 'НЕТ'}")


if __name__ == "__main__":
    main()
