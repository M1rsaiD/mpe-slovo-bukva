"""Э0 турнира (поправка M13, 0059/0060): кривая val accuracy порта Sohn на asl-signs (их fold 0, CFG ячейки 19, остановка
после 83-й эпохи при расписании 300) против сохранённой в ноутбуке (reports/m13_sohn_ref_curve.json).
Правило (предрегистрация, поправка 1, п. 8): эпохи 20–83, скользящее среднее 5 эпох (назад) у обеих кривых; ПРОЙДЕНО, если
max |Δ| ≤ 1,5 п. п. Сырое max |Δ| по эпохам — справочно. Выход — reports/m13_e0_check.json; код выхода 1 — не пройдено.

cd osnovnaya_model && python scripts/m13_e0_check.py [каталоги прогонов; по умолчанию asl_e0/pf1–pf5/seed42]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# поправка 2 (к1 0063): их tfrecords «5fold» недоступны → СРЕДНЯЯ по нашим 5 фолдам кривая (pf1–pf5) против сохранённой
runs = [Path(a) for a in sys.argv[1:]] or [ROOT / f"runs/UzSohn/asl_e0/pf{k}/seed42" for k in range(1, 6)]
ref = np.array(json.loads((ROOT / "reports/m13_sohn_ref_curve.json").read_text())["val_categorical_accuracy"]) * 100
curves = []
for run in runs:
    ours = {int(r["epoch"]): float(r["val_top1"]) * 100 for r in csv.DictReader(open(run / "log.csv"))}
    assert all(e in ours for e in range(1, 84)), f"нет эпох 1–83 в {run}/log.csv"
    curves.append([ours[e] for e in range(1, 84)])
ep = np.arange(20, 84)
o = np.mean(curves, 0)
run = runs[0]
ma = lambda x: np.array([x[max(0, i - 4):i + 1].mean() for i in range(len(x))])
d_raw = o[ep - 1] - ref[ep - 1]
d_ma = ma(o)[ep - 1] - ma(ref)[ep - 1]
res = {"runs": [str(r.relative_to(ROOT)) for r in runs], "per_fold_ep83": [c[82] for c in curves], "epochs": [20, 83], "tol_pp": 1.5, "max_abs_diff_ma5_pp": float(np.abs(d_ma).max()),
       "mean_diff_pp": float(d_raw.mean()), "max_abs_diff_raw_pp": float(np.abs(d_raw).max()),
       "ours_max": float(o.max()), "ref_max": float(ref.max()), "ours_ep83": float(o[82]), "ref_ep83": float(ref[82]),
       "ref_epoch_to_epoch_sd_pp": float(np.diff(ref[19:83]).std())}
res["passed"] = res["max_abs_diff_ma5_pp"] <= 1.5
(ROOT / "reports/m13_e0_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, ensure_ascii=False))
sys.exit(0 if res["passed"] else 1)
