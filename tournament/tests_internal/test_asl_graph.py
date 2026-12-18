"""M11 Б: препроцессинг в графе (mpk.asl_graph) = кэш build_asl_cache + zero_absent + проверочное окно augment.batch.
Нужны данные asl-signs на этом ПК (иначе пропуск)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_asl_cache as bac  # noqa: E402
import m11b_tflite as tfl  # noqa: E402
from mpk import asl_graph, augment, data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "datasets/asl_signs"
pytestmark = pytest.mark.skipif(not (SRC / "train.csv").is_file(), reason="нет данных asl-signs")


def test_graph_matches_cache(tmp_path):
    rows = list(csv.DictReader(open(SRC / "train.csv")))
    rows = [rows[i] for i in np.random.default_rng(1).permutation(len(rows))[:48]]
    bac.build(rows, tmp_path / "mini.npz", 8)
    c = asl_graph.zero_absent(data.load(tmp_path / "mini.npz"))
    ds = augment.GpuSet(c, torch.device("cpu"))
    pre = asl_graph.AslPreprocess(32)
    for i, r in enumerate(rows):
        raw = torch.from_numpy(tfl.load_raw(SRC / r["path"]))
        x, m, a = pre(raw)
        xc, mc, ac = augment.batch(ds, torch.tensor([i]), 32, None, None)
        assert torch.equal(m, mc), i
        assert torch.allclose(a, ac)
        assert torch.allclose(x, xc, atol=2e-3, rtol=0), (i, (x - xc).abs().max())   # кэш — float16
        assert torch.equal(x[..., :2] == 0, xc[..., :2] == 0), i                       # нули отсутствующих — те же
    # NaN в целом кадре и короткая запись (1 кадр) не дают NaN на выходе
    raw = torch.full((1, 543, 3), float("nan"))
    x, m, _ = pre(raw)
    assert torch.isfinite(x).all() and m.sum() == 0
