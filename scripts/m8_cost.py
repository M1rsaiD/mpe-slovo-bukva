"""M8 (11.2 item 4, 11.3 item 4): parameters, GFLOPs, CPU latency (batch 1, model window T: 32, E1 Transformer — 64; median of 100) of the main-table models —
a separate measurement on an idle machine (in the runs the latency is distorted by parallel load) → reports/m8_cost.json.

PYTHONPATH=src python scripts/m8_cost.py [--force] [--a2]
--a2 (M9.0, SPEC 12.5 item 2): A1 and A2 (A1 + graph: false, M8.5) in one session → key a2_same_session of the same file
(the main table is not re-measured).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from mpk.model import build_model, param_counts
from mpk.train import cost, view

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m8_tables import a1, g, main_rows  # noqa: E402

load = os.getloadavg()[0]
busy = subprocess.run(["pgrep", "-f", "mpk[.]train|run_[a]ll[.]py"], capture_output=True, text=True).stdout.split()
assert "--force" in sys.argv or (load < 2.0 and not busy), f"machine is not idle: load {load:.1f}, training processes {busy}"
out = {"load_avg_1min": load, "torch_threads": torch.get_num_threads(), "models": {}}
A2 = "--a2" in sys.argv
rows = (lambda ds: [("MPE A1", a1(ds)), ("MPE A2 (A1 without graph)", g("M8", f"m85_{ds}_a1_bez_grafa"))]) if A2 else main_rows
for ds in ("slovo", "bukva"):
    for name, runs in rows(ds):
        if not runs:
            continue
        d = runs[0]["dir"]
        mc = yaml.safe_load((d / "config.yaml").read_text())["model"]
        labels = json.loads((d / "labels.json").read_text())
        model = build_model(mc, {k: len(v) for k, v in labels.items()}).eval()
        pc = param_counts(model)
        r = {"params_total_m": pc["total"] / 1e6, "params_inference_m": (pc["encoder"] + pc["inference_heads"]) / 1e6,
             # model window: 32 for all except the E1 Transformer (T = 64, fixed-length positional embeddings)
             "cost": cost(model, ds, mc["T"], 3 + int(mc.get("use_z", False)), 100, view(mc))}
        out["models"][f"{ds}/{name}"] = r
        print(ds, name, {k: v for k, v in r["cost"].items()}, flush=True)
path = ROOT / "reports/m8_cost.json"
if A2:
    out = {**json.loads(path.read_text()), "a2_same_session": out}
path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
