"""M11-Г2-4 (M11_prereg_G2.md): стоимость оригинального SL-GCN SAM-SLR (T 150 и 32) и A1 (T 150 — Г2-1, T 32 — M8) →
reports/m11_g2_cost.json (--force: машина занята → m11_g2_cost_force.json, только проверка кода). ЦП, float32, batch 1, все потоки torch, медиана 100 замеров после 10 прогревов;
GFLOPs — torch.utils.flop_counter (A1 — mpk.train.cost, как в M8/M11).

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src python scripts/m11_g2_cost.py [--force]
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

from mpk.model import build_model, param_counts
from mpk.train import cost

ROOT = Path(__file__).resolve().parents[1]
load = os.getloadavg()[0]
busy = subprocess.run(["pgrep", "-f", "mpk[.]train|run_[a]ll[.]py|m11_samsl[r]"], capture_output=True, text=True).stdout.split()
assert "--force" in sys.argv or (load < 3.0 and not busy), f"машина не простаивает: load {load:.1f}, процессы {busy}"
out = {"load_avg_1min": load, "torch_threads": torch.get_num_threads(), "cpu": "i9-14900KF", "A1": {}, "slgcn_orig": {}}

for name, T in (("T150_g2_1", 150), ("T32_m8", 32)):
    mc = load_config(ROOT / "configs/M11G2/g2_slovo_a1_samslr.yaml")["model"] | {"T": T}
    m = build_model(mc, {"slovo": 1001}).eval()
    pc = param_counts(m)
    out["A1"][name] = {"params_inference_m": (pc["encoder"] + pc["inference_heads"]) / 1e6, **cost(m, "slovo", T, 3, 100)}

sys.path[:0] = [str(ROOT / "scripts/m11_samslr"), str(Path.home() / "uzsign/external/sam-slr/SL-GCN")]
from model.decouple_gcn_attn import Model  # noqa: E402  (их код)

net = Model(num_class=1001, num_point=27, num_person=1, groups=16, block_size=41, graph="mpk27.Graph",
            graph_args={"labeling_mode": "spatial"}).cpu().float().eval()
for T in (150, 32):
    x = torch.rand(1, 3, T, 27, 1)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            net(x)
        ts = []
        for i in range(110):
            t = time.perf_counter()
            net(x)
            ts.append(time.perf_counter() - t)
    out["slgcn_orig"][f"T{T}"] = {"params_m": sum(p.numel() for p in net.parameters()) / 1e6,
                                  "gflops_per_window": fc.get_total_flops() / 1e9,
                                  "cpu_latency_ms_median": statistics.median(ts[10:]) * 1e3, "T": T}
(ROOT / ("reports/m11_g2_cost" + ("_force" if "--force" in sys.argv else "") + ".json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
