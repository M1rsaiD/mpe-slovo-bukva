"""Турнир — сеанс стоимости в ОДНОМ сеансе (TURNIR_prereg.md разд. 2 п. 8) → reports/turnir_cost.json (читает turnir_eval.py).

cd osnovnaya_model && CUDA_VISIBLE_DEVICES= PYTHONPATH=src:../uzsign_e1/src python scripts/turnir_cost.py [--force]
Запуск — только на простаивающей машине (load < 3, нет mpk.train / m13_train / их кода / порта группы 3; иначе отказ; --force — проверка
кода → turnir_cost_force.json, не для текста). Способ — как Г2-4 / m13_cost.py: ЦП i9-14900KF, float32, batch 1, все
потоки torch, медиана 100 замеров после 10 прогревов; GFLOPs — torch.utils.flop_counter (mpk-модели — mpk.train.cost).
Окно при тесте: mpk.train-модели — их T (32; E1 — 64); Sohn — медиана длины записи набора (Slovo/Bukva 47, корпус 61 —
M13_sohn_prereg разд. 3). Модель — по config.yaml готового прогона ячейки (главный рецепт; UzSohn — по его metrics.json,
поправка 4, 22.10 п. 5); веса случайные (на цену не влияют). Sohn (общий, группа 3) — сеть порта (Д-Т при T = 32, головы _Base),
отдельный ключ turnir_eval.COST_KEY («Sohn/shared», П33); ключи и записи прочих моделей — как были.
Размер: ONNX (mpk-модели; export через torch.onnx во временный файл) — МБ = 10⁶ байт. Часы ГП на обучение — из журналов
(TURNIR_inventory: ч на прогон × прогонов) — отдельное поле gpu_h_train_per_run.
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "uzsign_e1/src"), str(ROOT / "scripts")]
import turnir_eval as te  # noqa: E402
from m10_cache_slgcn import CudaToCpu  # noqa: E402
from mpk.model import build_model, param_counts  # noqa: E402
from mpk.train import cost  # noqa: E402

FORCE = "--force" in sys.argv
NCLS = {"Slovo": 1001, "Bukva": 33, "UzSL": 682}
SOHN_T = {"Slovo": 47, "Bukva": 47, "UzSL": 61}


def idle_or_die() -> float:
    load = os.getloadavg()[0]
    busy = subprocess.run(["pgrep", "-f", "mpk[.]train|run_[a]ll[.]py|m13_trai[n]|turnir_thei[r]|m11_samsl[r]|turnir_sohn_share[d]"],
                          capture_output=True, text=True).stdout.split()
    assert FORCE or (load < 3.0 and not busy), f"машина не простаивает: load {load:.1f}, процессы {busy}"
    return load


def bench(fn, n: int = 100) -> tuple[float, float]:
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            fn()
        ts = []
        for _ in range(10 + n):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
    return fc.get_total_flops() / 1e9, statistics.median(ts[10:]) * 1e3


def onnx_mb(model, args) -> float | None:
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.onnx"
            torch.onnx.export(model, args, str(p), opset_version=17, dynamo=False)
            return p.stat().st_size / 1e6
    except Exception as e:  # размер — справочно; сбой экспорта не останавливает сеанс
        print("ONNX не вышел:", type(e).__name__, str(e)[:120], flush=True)
        return None


def mpk_cell(c: dict) -> dict | None:
    d = next((d for d in te.src_dirs(c) if (d / "config.yaml").is_file()), None)
    if d is None:
        return None
    mc = yaml.safe_load((d / "config.yaml").read_text())["model"]
    name = {"Slovo": "slovo", "Bukva": "bukva", "UzSL": "uzsl"}[c["ds"]]
    with CudaToCpu():
        m = build_model(mc, {name: NCLS[c["ds"]]}).eval()
    pc = param_counts(m)
    vw = "e1" if mc.get("input") == "e1" else "mpk"
    r = cost(m, name, mc["T"], 3, 100, vw)
    return {"gflops": r["gflops_per_window"], "latency_ms": r["cpu_latency_ms_median"],
            "params_m": (pc["encoder"] + pc["inference_heads"]) / 1e6, "T": mc["T"], "src": str(d.relative_to(ROOT.parent))}


def sohn_cell(c: dict) -> dict:
    from mpk import sohn
    torch.manual_seed(0)
    net = sohn.SohnNet(NCLS[c["ds"]]).eval()
    T = SOHN_T[c["ds"]]
    x, mk = torch.randn(1, T, sohn.CHANNELS), torch.ones(1, T, dtype=torch.bool)
    g, ms = bench(lambda: net(x, mk))
    return {"gflops": g, "latency_ms": ms, "params_m": sohn.keras_param_count(net)["trainable"] / 1e6, "T": T}


def sohn_shared_cell(c: dict) -> dict:
    """П33: Sohn (общий) — сеть порта группы 3 (turnir_sohn_shared.SohnShared: Д-Т при T = 32, головы _Base), вход порта [1, T, 708]
    + маска. Как mpk-модели: граф вывода Deploy (логиты + вложение), параметры — кодировщик + головы вывода (param_counts)."""
    import turnir_sohn_shared as ts
    import turnir_train as tt
    from mpk import sohn
    from mpk.model import Deploy
    name, T = {"Slovo": "slovo", "Bukva": "bukva", "UzSL": "uzsl"}[c["ds"]], 32
    d = next((d for d in te.src_dirs(c) if (d / "metrics.json").is_file()), None)  # к1 0158 разд. 4: T цены = T обученной сети
    if d is not None:
        assert json.loads((d / "metrics.json").read_text())["config"]["model"]["T"] == T, f"{d}: T прогона ≠ {T} (П29)"
    torch.manual_seed(0)
    m = ts.SohnShared({**tt.SOHN_MODEL, "T": T}, {name: NCLS[c["ds"]]}).eval()
    pc, dep = param_counts(m), Deploy(m, name).eval()
    x, mk = torch.randn(1, T, sohn.CHANNELS), torch.ones(1, T, dtype=torch.bool)
    g, ms = bench(lambda: dep(x, mk, None))
    return {"gflops": g, "latency_ms": ms, "params_m": (pc["encoder"] + pc["inference_heads"]) / 1e6, "T": T}


def uzsohn_cell(c: dict) -> dict | None:
    """UzSohn (поправка 4, 22.10 п. 5): сеть — по metrics.json прогона ячейки (input, channels, flags; № 3 — EMA весов — сеть не
    меняет, № 4 — cos_head уже во flags). Вход — как uzsohn_sel.ms_per_record: preprocess_u(tokens), при № 2 — и маска
    part_mask последними n_tok столбцами (PartTokens проверяет ширину). Прогонов нет — None («нет данных»)."""
    from mpk import sohn
    d = next((d for d in te.src_dirs(c) if (d / "metrics.json").is_file()), None)
    if d is None:
        return None
    m = json.loads((d / "metrics.json").read_text())
    tok = tuple(m["input"])
    fl = {k: v for k, v in m["flags"].items() if v}  # только включённые: у SohnNet без № 2 нет аргументов part_tokens и tokens
    assert set(fl) <= {"part_tokens", "cos_head"}, f"UzSohn: флаги вне Э2 {sorted(fl)} ({d})"
    torch.manual_seed(0)
    net = sohn.SohnNet(NCLS[c["ds"]], channels=m["channels"], **fl, **({"tokens": tok} if "part_tokens" in fl else {})).eval()
    T = SOHN_T[c["ds"]]
    x0 = np.random.default_rng(0).uniform(0.2, 0.8, (T, sohn.NUM_NODES_POSE if tok else sohn.NUM_NODES, 2)).astype(np.float32)
    f = sohn.preprocess_u(x0, 0.5625, tok) if tok else sohn.preprocess(x0)
    if "part_tokens" in fl:
        f = np.concatenate([f, sohn.part_mask(x0, tok)], 1)
    x, mk = torch.from_numpy(f)[None], torch.ones(1, T, dtype=torch.bool)
    g, ms = bench(lambda: net(x, mk))
    return {"gflops": g, "latency_ms": ms, "params_m": sohn.keras_param_count(net)["trainable"] / 1e6, "T": T,
            "src": str(d.relative_to(ROOT.parent))}


def main() -> None:
    out = {"load_avg_1min": idle_or_die(), "torch_threads": torch.get_num_threads(), "cpu": "i9-14900KF",
           "commit": os.popen(f"git -C {ROOT} rev-parse --short HEAD").read().strip(), "force": FORCE,
           "when": time.strftime("%F %T")}
    for c in te.C:
        rec = te.MAIN_RECIPE.get(c["model"], "native")
        key = te.COST_KEY.get((c["model"], c["recipe"]), c["model"])  # П33: Sohn (общий) — свой ключ; прочие — модель, как было
        if (c["recipe"] != rec and key == c["model"]) or (c["ds"] != te.LO and c["cond"] != "scratch") or \
                (c["ds"] == te.LO and c["cond"] != "transfer"):
            continue
        try:
            r = sohn_shared_cell(c) if key != c["model"] else sohn_cell(c) if c["model"] == "Sohn" else \
                uzsohn_cell(c) if c["model"] == "UzSohn" else mpk_cell(c)
        except Exception as e:
            print("!!!", c["ds"], key, type(e).__name__, e, flush=True)
            r = None
        if r:
            r["gpu_h_train_per_run"] = c["h"]
            out.setdefault(c["ds"], {})[key] = r
            print(c["ds"], key, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    p = ROOT / ("reports/turnir_cost" + ("_force" if FORCE else "") + ".json")
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("записано", p)


if __name__ == "__main__":
    main()
