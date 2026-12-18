"""M12-2 (0052): узкий гибрид (mpk.hybrid_narrow) — без ГП: стек их блоков с шириной (64, 128, 256) = их Model по числу
параметров; узкий ≈ ориг. SL-GCN (±5 %); формы, NaN без кистей, шаг обучения.
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:../uzsign_e1/src python -m pytest -q tests/test_hybrid_narrow.py"""
from pathlib import Path

import torch
import torch.nn.functional as F
from uzsign_e1.train import load_config

from mpk import baselines
from mpk.hybrid import their_maps, their_model
from mpk.hybrid_narrow import SLGCNHybridNarrow, narrow_stack, register
from mpk.model import param_counts
from test_model import fake_input

ROOT = Path(__file__).parents[1]
MC = load_config(ROOT / "configs/M12_2/m12_2_bukva_hybrid_narrow.yaml")["model"]
SLGCN_BUKVA_TOTAL = 4_896_945  # runs/M12/m12_1_bukva_slgcn_orig_A3/fold1/seed0/metrics.json n_params.total


def test_full_width_equals_their_model():
    g = ("mpk27.Graph", {"labeling_mode": "spatial"})
    torch.manual_seed(0)
    a, b = narrow_stack(MC | {"widths": [64, 128, 256]}, 27, *g), their_model(MC, 27, *g)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 3, 32, 27, 1)
    a.eval(), b.eval()
    with torch.no_grad():
        assert torch.allclose(their_maps(a, x, 1.0).mean((2, 3)), b(x, 1.0), atol=1e-5)


def test_narrow_size_and_step():
    register()
    assert baselines.REGISTRY["slgcn_hybrid_narrow"] is SLGCNHybridNarrow and MC["arch"] == "slgcn_hybrid_narrow"
    torch.manual_seed(0)
    m = SLGCNHybridNarrow(MC, {"bukva": 33})
    tot = param_counts(m)["total"]
    assert abs(tot / SLGCN_BUKVA_TOTAL - 1) < 0.05, tot
    x, mask, a = fake_input(3)
    m.eval()
    with torch.no_grad():
        assert m(x, mask, a, "bukva")["logits"].shape == (3, 33)
        x0, m0 = x.clone(), mask.clone()
        x0[:, :, 6:48], m0[:, :, 1:3] = 0, 0
        assert torch.isfinite(m(x0, m0, a, "bukva")["logits"]).all()
    m.train()
    r = m(x, mask, a, "bukva")
    y = torch.tensor([0, 1, 2])
    loss = F.cross_entropy(r["logits"], y) + 0.1 * sum(F.cross_entropy(p, y) for p in r["part_logits"])
    loss.backward()
    assert torch.isfinite(loss) and len(r["part_logits"]) == 4
