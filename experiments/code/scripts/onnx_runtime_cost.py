"""к3 0002 п. 2.2: задержка ONNX Runtime (CPU, батч 1, T = 32, 1 и 4 потока, медиана 100 после 10 прогревов, один сеанс на
число потоков) и размер ONNX для A1, A2, ориг. ST-GCN и ориг. SL-GCN (Slovo, протокол П, fold1; веса прогонов, не случайные).
ONNX — во временную папку (аргумент), наружу не выкладывается; выводит CSV в stdout. Без ГП.

cd osnovnaya_model && CUDA_VISIBLE_DEVICES= PYTHONPATH=src:../uzsign_e1/src python scripts/onnx_runtime_cost.py TMPDIR > out.csv
"""
import csv
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from mpk.model import Deploy, build_model, param_counts

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m10_cache_slgcn import CudaToCpu  # noqa: E402  (код SAM-SLR вызывает .cuda() в __init__)

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(sys.argv[1])
RUNS = {"A1": "M7/slovo_a_ema/fold1/seed1", "A2": "M8/m85_slovo_a1_bez_grafa/fold1/seed0",
        "ST-GCN_orig": "M11G3/g3_slovo_stgcn_orig_mpkrec/fold1/seed0", "SL-GCN_orig": "M11G2/g2_slovo_slgcn_orig_mpkrec/fold1/seed0"}
busy = len(subprocess.run(["pgrep", "-f", "mpk[.]train|m13_trai[n]|turnir|loso"], capture_output=True, text=True).stdout.split())
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["model", "run", "T", "params_inference_m", "onnx_mb", "max_abs_dlogit", "threads", "latency_ms_median",
            "latency_ms_p90", "load_avg_1min_before", "load_avg_1min_after", "busy_train_procs", "onnxruntime", "cpu"])
for name, run in RUNS.items():
    d = ROOT / "runs" / run
    mc = yaml.safe_load((d / "config.yaml").read_text())["model"]
    ck = torch.load(d / "best.pt", map_location="cpu")
    with CudaToCpu():
        model = build_model(mc, {k: len(v) for k, v in ck["labels"].items()})
    model.load_state_dict(ck["model"])
    dep = Deploy(model.float().eval(), "slovo").eval()
    T = mc["T"]
    assert T == 32, (name, T)
    g = torch.Generator().manual_seed(0)
    x = torch.cat([0.5 + 0.1 * torch.randn(1, T, 85, 2, generator=g), torch.ones(1, T, 85, 1)], -1)
    m, a = torch.ones(1, T, 4), torch.full((1,), 16 / 9)
    p = TMP / f"{name}.onnx"
    torch.onnx.export(dep, (x, m, a), str(p), opset_version=17, input_names=["x", "mask", "aspect"],
                      output_names=["logits", "e"], dynamo=False)
    with torch.no_grad():
        ref = dep(x, m, a)[0].numpy()
    pc = param_counts(model)
    feed = {"x": x.numpy(), "mask": m.numpy(), "aspect": a.numpy()}
    for th in (1, 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = th, 1
        s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        feed = {k: v for k, v in feed.items() if k in {i.name for i in s.get_inputs()}}  # неиспользуемые входы экспорт выбрасывает
        err = float(np.abs(s.run(["logits"], feed)[0] - ref).max())
        l0 = os.getloadavg()[0]
        ts = []
        for _ in range(110):
            t = time.perf_counter()
            s.run(["logits"], feed)
            ts.append(time.perf_counter() - t)
        ts = sorted(ts[10:])
        w.writerow([name, run, T, round((pc["encoder"] + pc["inference_heads"]) / 1e6, 4), round(p.stat().st_size / 2**20, 3),
                    f"{err:.2e}", th, round(statistics.median(ts) * 1e3, 3), round(ts[89] * 1e3, 3), round(l0, 2),
                    round(os.getloadavg()[0], 2), busy, ort.__version__, "i9-14900KF"])
        assert err < 1e-3, (name, err)
