"""M11-Г3 стоимость (M11_prereg_G3.md; тот же способ, что Г2-4 scripts/m11_g2_cost.py): оригинальный ST-GCN (их Model,
1 001 класс) на T 300 (их тест: весь буфер, kinetics-skeleton/test.yaml) и T 32; наша ST-GCN (M8, T 32) и A1 (T 32, M8) —
в том же сеансе для сравнения → reports/m11_g3_cost.json (--force: машина занята → m11_g3_cost_force.json, только проверка
кода). ЦП, float32, batch 1, все потоки torch, медиана 100 замеров после 10 прогревов; GFLOPs — torch.utils.flop_counter
(наши модели — mpk.train.cost, как в M8/M11).

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src python scripts/m11_g3_cost.py [--force]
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
busy = subprocess.run(["pgrep", "-f", "mpk[.]train|run_[a]ll[.]py|m11_samsl[r]|m11_stgc[n]/run"], capture_output=True, text=True).stdout.split()
assert "--force" in sys.argv or (load < 3.0 and not busy), f"машина не простаивает: load {load:.1f}, процессы {busy}"
out = {"load_avg_1min": load, "torch_threads": torch.get_num_threads(), "cpu": "i9-14900KF", "ours_T32": {}, "stgcn_orig": {}}

for name, cfgp in (("A1_m8", "configs/M7/slovo_a_ema.yaml"), ("stgcn_m8", "configs/M8/m81_slovo_stgcn_mpkrec.yaml")):
    m = build_model(load_config(ROOT / cfgp)["model"], {"slovo": 1001}).eval()
    pc = param_counts(m)
    out["ours_T32"][name] = {"params_inference_m": (pc["encoder"] + pc["inference_heads"]) / 1e6, **cost(m, "slovo", 32, 3, 100)}

sys.path.insert(0, str(ROOT / "scripts/m11_stgcn"))
import stgcn_mpk  # noqa: E402,F401
from net.st_gcn import Model  # noqa: E402  (их код)

net = Model(in_channels=3, num_class=1001, edge_importance_weighting=True,
            graph_args={"layout": "mpk27", "strategy": "spatial"}).cpu().float().eval()
for T in (300, 32):
    x = torch.rand(1, 3, T, 27, 1)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            net(x)
        ts = []
        for i in range(110):
            t = time.perf_counter()
            net(x)
            ts.append(time.perf_counter() - t)
    out["stgcn_orig"][f"T{T}"] = {"params_m": sum(p.numel() for p in net.parameters()) / 1e6,
                                  "gflops_per_window": fc.get_total_flops() / 1e9,
                                  "cpu_latency_ms_median": statistics.median(ts[10:]) * 1e3, "T": T}
(ROOT / ("reports/m11_g3_cost" + ("_force" if "--force" in sys.argv else "") + ".json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
