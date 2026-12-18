"""LOSO оригинального SL-GCN на корпусе УзЖЯ (reports/M12_slgcn_loso_prereg.md): протокол шага 1 (loso.cfg_for, те же
11 фолдов × 3 затравки, бюджет 209,45 эпохи, последний шаг, ema_warmup как у шага 1 — выкл.), меняется только модель:
configs/models/slgcn_orig.yaml (как M11P), предобучение — osnovnaya_model/runs/M11P/pretrain_sb_slgcn_orig/all/seed{k}.

cd uzsign_ai_v2; export PYTHONPATH=../osnovnaya_model/src:../uzsign_e1/src:src
python scripts/loso_slgcn.py run --jobs 2      # → runs/M12_slgcn_loso/<фолд>/seed<k>; повтор продолжает с места
python scripts/loso_slgcn.py dry               # только конфиги (проверка), без обучения
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loso import OM, ROOT, SEEDS, SPLITS, _fresh, _train, cfg_for  # noqa: E402

OUT = ROOT / "runs/M12_slgcn_loso"
PRE = str(OM / "runs/M11P/pretrain_sb_slgcn_orig/all/seed{seed}/best.pt")
MODEL_CFG = OM / "configs/M11P/pilot_all_sb_ft_slgcn_orig@test002.yaml"  # модель — как M11P (keep_ramp — свой бюджет)


def cfg(fold: str, seed: int) -> dict:
    from mpk.train import load_config
    split = SPLITS / "uzsl_loso.json"
    f = json.loads(split.read_text())["folds"][fold]
    c = cfg_for(split, fold, len(f["train"]) + len(f["val"]), True, PRE.format(seed=seed), cond="_slgcn_orig",
                ema_warmup=False)
    a1 = c["model"]
    c["model"] = dict(load_config(MODEL_CFG)["model"], keep_ramp_steps=max(1, round(0.4 * c["train"]["steps"])))
    assert a1["arch"] == "mpk" and c["model"]["arch"] == "slgcn_orig" and c["model"]["feat"] == "orig"
    c["condition"] = c["condition"].replace("sb_ft_a1", "sb_ft")
    return c


def one(fold: str, seed: int) -> str:
    out = OUT / fold / f"seed{seed}"
    if not _fresh(out):
        return f"{fold}/{seed}: есть"
    assert Path(PRE.format(seed=seed)).is_file(), f"нет предобучения M11P seed{seed}"
    c = cfg(fold, seed)
    rc = _train(c, seed, out)
    return f"{time.strftime('[%F %T]')} {fold}/{seed}: код {rc}, шагов {c['train']['steps']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "dry"])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    fl = sorted(json.loads((SPLITS / "uzsl_loso.json").read_text())["folds"])
    tasks = [(f, s) for s in SEEDS for f in fl]  # затравка 0 по всем фолдам — первой
    if a.cmd == "dry":
        for f, s in tasks[:len(fl)]:
            c = cfg(f, s)
            print(f, c["train"]["steps"], c["finetune"]["freeze_steps"], c["model"]["keep_ramp_steps"], c["condition"])
        return
    with ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(lambda t: one(*t), tasks):
            print(msg, flush=True)
    bad = [f"{f}/{s}" for f, s in tasks if not (OUT / f / f"seed{s}/metrics.json").exists()]
    assert not bad, f"не готовы: {bad}"


if __name__ == "__main__":
    main()
