"""M11 Б (Kaggle `asl-signs`), подготовка до обучения (M11_prereg_B.md §1–2).

cd osnovnaya_model && PYTHONPATH=src:../uzsign_e1/src python scripts/m11b_prepare.py
→ cache/asl_signs_zero.npz — кэш asl_signs.npz, точки отсутствующих частей = 0 (препроцессинг в графе, mpk.asl_graph);
  splits/asl_signs_cv5.json — 5 фолдов по 21 исполнителю (mpk.data.signer_folds, затравка 0, val — 10 % исполнителей
  остальных групп); splits/asl_signs_final.json — все записи (1 исполнитель — формальный val, при merge_val уходит в train);
  счётчики — splits/sizes.json. Данные и производные — только на этом ПК, вне git (LICENSE_NOTE.md).
"""
import json
from pathlib import Path

import numpy as np
import yaml

from mpk import asl_graph, data

ROOT = Path(__file__).resolve().parents[1]
SEED = 0


def main() -> None:
    src, dst = ROOT / "cache/asl_signs.npz", ROOT / "cache/asl_signs_zero.npz"
    c = data.load(src)
    clips = c["clips"]
    if not dst.exists():
        z = asl_graph.zero_absent(c)
        info = {**c["info"], "zero_absent": "точки отсутствующих частей = 0 (mpk.asl_graph.zero_absent), без интерполяции",
                "source_cache": src.name}
        with np.load(src, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files if k not in ("xy", "info")}
        np.savez(dst, xy=z["xy"], info=np.array(json.dumps(info, ensure_ascii=False)), **arrays)
        data.load(dst)
        print("кэш", dst, "обнулено точек:", int((c["xy"] != 0).any(-1).sum() - (z["xy"] != 0).any(-1).sum()))
    sc = yaml.safe_load((ROOT / "configs/splits.yaml").read_text())
    folds, group, _ = data.signer_folds(clips, 5, None, sc["folds"]["val_frac"], SEED)
    cv = {"name": "asl_signs_cv5", "dataset": "asl_signs", "seed": SEED, "disjoint": [["train", "val"], ["train", "test"],
          ["val", "test"]], "n_folds": 5, "val_frac": sc["folds"]["val_frac"], "groups": group, "folds": folds}
    fin = {"name": "asl_signs_final", "dataset": "asl_signs", "seed": SEED, "disjoint": [["train", "val"]],
           "holdout_frac": sc["pretrain_holdout_frac"],
           "folds": data.pretrain_split(clips, None, sc["pretrain_holdout_frac"], SEED)}
    sizes = json.loads((ROOT / "splits/sizes.json").read_text())
    for s, empty_test in ((cv, False), (fin, True)):
        data.check_split(s, clips, s["disjoint"], empty_test)
        p = ROOT / f"splits/{s['name']}.json"
        if p.exists():  # разбиение фиксируется один раз (предрегистрация): повтор должен дать то же
            assert json.loads(p.read_text())["folds"] == s["folds"], f"{p} отличается от пересчёта"
        else:
            p.write_text(json.dumps(s, indent=1))
        sizes[s["name"]] = data.describe(s, clips)
    (ROOT / "splits/sizes.json").write_text(json.dumps(sizes, ensure_ascii=False, indent=1))
    print("группы исполнителей:", {g: sorted(k for k, v in group.items() if v == g) for g in range(5)})


if __name__ == "__main__":
    main()
