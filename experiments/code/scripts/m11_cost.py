"""M11 А.5: стоимость — наши (A1, A2, A1-большая, официальное Slovo) и видеомодели авторов Slovo в одном сеансе
на простаивающей машине → reports/m11_cost.json.

PYTHONPATH=src:../uzsign_e1/src:~/uzsign/external/ort_gpu LD_LIBRARY_PATH=<nvidia/cu13/lib>:<nvidia/cudnn/lib> \
  python scripts/m11_cost.py [--force] [--gate-only]
Batch 1; медиана 100 замеров после 10 прогревов (видео на ЦП — медиана 20 после 3: ≈ 1 с на клип). ЦП — все потоки torch /
onnxruntime по умолчанию; ГП — RTX 5080, float32. Декодирование + предобработка видео — отдельно: среднее на 50 записей
TRAIN в одном процессе (decode всех кадров OpenCV + letterbox окна P0). GFLOPs видео — torch.utils.flop_counter на
TorchScript (если не считается — null); у ONNX — null.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

from mpk.model import build_model, param_counts
from mpk.train import cost, view

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m11_slovo_video as V  # noqa: E402

load = os.getloadavg()[0]
busy = subprocess.run(["pgrep", "-f", "mpk[.]train|run_[a]ll[.]py|m11_slovo_vide[o]|m11_samsl[r]"],
                      capture_output=True, text=True).stdout.split()
assert "--force" in sys.argv or (load < 3.0 and not busy), f"машина не простаивает: load {load:.1f}, процессы {busy}"
out = {"load_avg_1min": load, "torch_threads": torch.get_num_threads(), "ours": {}, "video": {}}


def med(f, n, warm):
    ts = []
    for i in range(warm + n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:]) * 1e3


for name, d in (("A1", "M9/slovo_official_a1"), ("A2", "M11/slovo_official_a2"), ("A1-большая", "M11/slovo_official_a1_big")):
    rd = ROOT / "runs" / d / "main/seed0"
    mc = yaml.safe_load((rd / "config.yaml").read_text())["model"]
    labels = json.loads((rd / "labels.json").read_text())
    model = build_model(mc, {k: len(v) for k, v in labels.items()}).eval()
    pc = param_counts(model)
    r = {"params_inference_m": (pc["encoder"] + pc["inference_heads"]) / 1e6,
         "best_pt_mb": (rd / "best.pt").stat().st_size / 1e6, "cpu": cost(model, "slovo", mc["T"], 3, 100, view(mc))}
    m = model.cuda()
    args = (torch.rand(1, mc["T"], 85, 3, device="cuda"), torch.ones(1, mc["T"], 4, device="cuda"),
            torch.full((1,), 16 / 9, device="cuda"))
    with torch.no_grad():
        r["gpu_latency_ms_median"] = med(lambda: (m(*args, "slovo"), torch.cuda.synchronize()), 100, 10)
    out["ours"][name] = r
    print(name, r, flush=True)

import onnxruntime as ort  # noqa: E402

ort.set_default_logger_severity(3)
vids = sorted((V.SLOVO / "train").glob("*.mp4"))[:50]
for name, (f, T, I) in V.MODELS.items():
    if "--gate-only" in sys.argv and name != "mvit32-2":  # ворота не пройдены — остальные модели авторов не запускаются
        continue
    p = V.PRE / f
    x = np.random.randn(1, 1, 3, T, 224, 224).astype(np.float32)
    r = {"file_mb": p.stat().st_size / 1e6, "T": T, "frame_interval": I}
    if f.endswith(".onnx"):
        import onnx
        g = onnx.load(str(p))
        r["params_m"] = sum(int(np.prod(t.dims)) for t in g.graph.initializer) / 1e6
        r["gflops"] = None
        cpu = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        gpu = ort.InferenceSession(str(p), providers=["CUDAExecutionProvider"])
        n = cpu.get_inputs()[0].name
        r["cpu_latency_ms_median"] = med(lambda: cpu.run(None, {n: x}), 20, 3)
        r["gpu_latency_ms_median"] = med(lambda: gpu.run(None, {n: x}), 100, 10)
    else:
        mc = torch.jit.load(str(p), map_location="cpu").eval()
        r["params_m"] = sum(t.numel() for t in mc.parameters()) / 1e6
        xt = torch.from_numpy(x)
        with torch.no_grad():
            try:
                with FlopCounterMode(display=False) as fc:
                    mc(xt)
                r["gflops"] = fc.get_total_flops() / 1e9 or None
            except Exception as e:  # noqa: BLE001
                r["gflops"], r["gflops_error"] = None, repr(e)[:200]
            r["cpu_latency_ms_median"] = med(lambda: mc(xt), 20, 3)
            mg, xg = mc.cuda(), xt.cuda()
            r["gpu_latency_ms_median"] = med(lambda: (mg(xg), torch.cuda.synchronize()), 100, 10)
    ts = []
    for v in vids:
        t = time.perf_counter()
        V.load((v, [(T, I, "P0")]))
        ts.append(time.perf_counter() - t)
    r["decode_preprocess_ms_mean_train50"] = float(np.mean(ts)) * 1e3
    out["video"][name] = r
    print(name, r, flush=True)
(ROOT / "reports/m11_cost.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
