"""M12-2 (поправка 0052: + узкий гибрид; копия m12_2_cost.py, тот вызывает идущая цепочка m12-2) цена моделей (M12_2_prereg.md; правка 0046 п. 3; тот же способ, что Г2-4/Г3 — scripts/m11_g2_cost.py,
m11_g3_cost.py): все строки таблицы M12-2 (ориг. SL-GCN, гибрид ★, контроль «целый граф», абляция concat, гибрид с
rest_mlp) + A1 справочно, каждая — с головами своего набора (Slovo 1 001, Bukva 33 класса) → reports/m12_2n_cost.json
(--force: машина занята → m12_2n_cost_force.json, только проверка кода). ЦП, float32, batch 1, все потоки torch, T = 32,
медиана 100 замеров после 10 прогревов (mpk.train.cost: Deploy, torch.utils.flop_counter); параметры — model.param_counts
(вывод = кодировщик + головы классов и вложения; «всего» — с головами частей и прототипами, только обучение).

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src python scripts/m12_2n_cost.py [--force]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from uzsign_e1.train import load_config

from mpk.hybrid_narrow import register
from mpk.model import build_model, param_counts
from mpk.train import cost

ROOT = Path(__file__).resolve().parents[1]
FORCE = "--force" in sys.argv
load = os.getloadavg()[0]
busy = subprocess.run(["pgrep", "-f", "mpk[.]train|run_[a]ll[.]py|m12_2n?_trai[n]"], capture_output=True, text=True).stdout.split()
assert FORCE or (load < 3.0 and not busy), f"машина не простаивает: load {load:.1f}, процессы {busy}"
register()

def _freeze_drop(m):
    # cost() включает train() ради счёта FLOPs Transformer; DropGraph SAM-SLR в train() падает на случайном входе — держим его в eval
    import types
    for x in m.modules():
        if type(x).__name__ in ("DropBlock_Ske", "DropBlockT_1d"):
            x.train = types.MethodType(lambda self, mode=True: self, x); x.training = False
    return m
K = {"slovo": 1001, "bukva": 33}
ROWS = {"slgcn_orig": "configs/M12/m12_1_bukva_slgcn_orig_A3.yaml", "a1": "configs/M7/bukva_a_ema.yaml",
        **{v: f"configs/M12_2/m12_2_bukva_{v}.yaml" for v in ("hybrid", "whole", "hybrid_concat", "hybrid_rest", "hybrid_narrow")}}
out = {"load_avg_1min": load, "torch_threads": torch.get_num_threads(), "cpu": "i9-14900KF", "T": 32, "rows": {}}
for name, cfg in ROWS.items():
    mc = load_config(ROOT / cfg)["model"] | {"keep_ramp_steps": 1}
    for ds, k in K.items():
        torch.manual_seed(0)
        m = _freeze_drop(build_model(mc, {ds: k}).eval())
        pc = param_counts(m)
        out["rows"][f"{name}/{ds}"] = {"params_inference_m": (pc["encoder"] + pc["inference_heads"]) / 1e6,
                                      "params_total_m": pc["total"] / 1e6, **cost(m, ds, 32, 3, 100)}
        print(name, ds, out["rows"][f"{name}/{ds}"], flush=True)
(ROOT / f"reports/m12_2n_cost{'_force' if FORCE else ''}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
