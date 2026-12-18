"""M13-Sohn: стоимость в ОДНОМ сеансе — Sohn (одиночная и ансамбль 4), A1 (M8, T 32) и оригинальный SL-GCN (T 32 и 150)
→ reports/m13_cost.json (--force: машина занята → m13_cost_force.json, только проверка кода). Способ Г2-4: ЦП, float32,
batch 1, все потоки torch, медиана 100 замеров после 10 прогревов; GFLOPs — torch.utils.flop_counter.
Sohn: T 32 (окно A1), 47 (медиана длины Slovo/Bukva), 61 (медиана корпуса после 30 к/с), 384 (их max_len); 1 001 класс.

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src python scripts/m13_cost.py [--force]
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode
from uzsign_e1.train import load_config

from mpk import sohn
from mpk.model import build_model, param_counts
from mpk.train import cost

ROOT = Path(__file__).resolve().parents[1]
load = os.getloadavg()[0]
busy = subprocess.run(["pgrep", "-f", "mpk[.]train|run_[a]ll[.]py|m13_trai[n]|m11_samsl[r]"], capture_output=True, text=True).stdout.split()
assert "--force" in sys.argv or (load < 3.0 and not busy), f"машина не простаивает: load {load:.1f}, процессы {busy}"
out = {"load_avg_1min": load, "torch_threads": torch.get_num_threads(), "cpu": "i9-14900KF", "A1": {}, "slgcn_orig": {}, "sohn": {}}


def bench(fn, n: int = 100) -> tuple[float, float]:
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            fn()
        ts = []
        for i in range(10 + n):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
    return fc.get_total_flops() / 1e9, statistics.median(ts[10:]) * 1e3


mc = load_config(ROOT / "configs/M11G2/g2_slovo_a1_samslr.yaml")["model"] | {"T": 32}   # как m11_g2_cost «T32_m8»
m = build_model(mc, {"slovo": 1001}).eval()
pc = param_counts(m)
out["A1"]["T32_m8"] = {"params_inference_m": (pc["encoder"] + pc["inference_heads"]) / 1e6, **cost(m, "slovo", 32, 3, 100)}

sys.path[:0] = [str(ROOT / "scripts/m11_samslr"), str(Path.home() / "uzsign/external/sam-slr/SL-GCN")]
from model.decouple_gcn_attn import Model  # noqa: E402  (их код)

net = Model(num_class=1001, num_point=27, num_person=1, groups=16, block_size=41, graph="mpk27.Graph",
            graph_args={"labeling_mode": "spatial"}).cpu().float().eval()
for T in (32, 150):
    x = torch.rand(1, 3, T, 27, 1)
    g, ms = bench(lambda: net(x))
    out["slgcn_orig"][f"T{T}"] = {"params_m": sum(p.numel() for p in net.parameters()) / 1e6, "gflops_per_window": g,
                                  "cpu_latency_ms_median": ms, "T": T}

torch.manual_seed(0)
ens = [sohn.SohnNet(1001).eval() for _ in range(4)]
kp = sohn.keras_param_count(ens[0])
for T in (32, 47, 61, 384):
    x, mk = torch.randn(1, T, sohn.CHANNELS), torch.ones(1, T, dtype=torch.bool)
    g1, ms1 = bench(lambda: ens[0](x, mk))
    g4, ms4 = bench(lambda: torch.stack([e(x, mk).softmax(-1) for e in ens]).mean(0))
    out["sohn"][f"T{T}"] = {"params_m": kp["trainable"] / 1e6, "params_keras_total": kp["total"], "gflops_single": g1,
                            "cpu_latency_ms_single": ms1, "gflops_ens4": g4, "cpu_latency_ms_ens4": ms4, "T": T}
(ROOT / ("reports/m13_cost" + ("_force" if "--force" in sys.argv else "") + ".json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
