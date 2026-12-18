"""M12-2: гибрид SL-GCN по частям (mpk.hybrid) — без ГП: верность их forward, вход, формы, NaN без кистей, шаг обучения.
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:../uzsign_e1/src python -m pytest -q tests/test_hybrid.py"""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from mpk import baselines
from mpk.data import POINT_PART
from mpk.hybrid import PART_NODES, SLGCNHybrid, register, their_maps, their_model
from mpk.model import NODE_PART, NODES, PART_MASK_COL, Deploy, param_counts
from test_model import fake_input

ROOT = Path(__file__).parents[1]
MC = yaml.safe_load((ROOT / "configs/models/slgcn_hybrid.yaml").read_text())["model"] | {"keep_ramp_steps": 10}
VARIANTS = {"parts": {}, "rest": {"rest_mlp": True}, "concat": {"fusion_op": "concat"}, "whole": {"layout": "whole"}}
B, T, K = 3, 32, 50


@pytest.fixture(scope="module", params=list(VARIANTS))
def built(request):
    torch.manual_seed(0)
    return request.param, SLGCNHybrid(MC | VARIANTS[request.param], {"slovo": K, "bukva": 7})


def test_parts_cover_27_nodes():
    assert sorted(sum(PART_NODES, [])) == list(range(27)) and [len(p) for p in PART_NODES] == [10, 10, 4, 3]
    assert [POINT_PART[NODES[v]] for v in range(27)] == [PART_MASK_COL[p] for p in NODE_PART]  # маска как у SLGCNOrig


def test_their_maps_equals_their_forward():
    torch.manual_seed(0)
    for net in (their_model(MC, 27, "mpk27.Graph", {"labeling_mode": "spatial"}),
                their_model(MC, 10, "mpk.hybrid.PartGraph", {"labeling_mode": "spatial", "part": 0})):
        net.eval()
        x = torch.randn(2, 3, T, net.l1.gcn1.num_point, 1)
        with torch.no_grad():
            assert torch.allclose(their_maps(net, x, 1.0).mean((2, 3)), net(x, 1.0), atol=1e-5)


def test_register_only_on_call():
    register()
    assert baselines.REGISTRY["slgcn_hybrid"] is SLGCNHybrid


def test_shapes_counts_and_eval(built):
    name, m = built
    x, mask, a = fake_input(B)
    m.eval()
    with torch.no_grad():
        r = m(x, mask, a, "slovo")
        r2 = m(x, mask, a, "slovo")
    assert r["logits"].shape == (B, K) and r["e"].shape == (B, MC["emb_dim"]) and "part_logits" not in r
    assert torch.equal(r["logits"], r2["logits"])
    lo, e = Deploy(m, "bukva")(x, mask, a)
    assert lo.shape == (B, 7)
    pc = param_counts(m)
    assert pc["total"] == sum(p.numel() for p in m.parameters()) and pc["train_only"] > 0
    print(name, pc)


def test_missing_hands_finite(built):
    _, m = built
    x, mask, a = fake_input(B)
    x[:, :, 6:48], mask[:, :, 1:3] = 0, 0
    x[2], mask[2] = 0, 0
    m.eval()
    with torch.no_grad():
        assert torch.isfinite(m(x, mask, a, "slovo")["logits"]).all()


def test_train_step(built):
    name, m = built
    m.train()
    x, mask, a = fake_input(B)
    y = torch.tensor([0, 1, 2])
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    outs = m(x, mask, a, (("slovo", 2), ("bukva", 1)))
    loss = sum(F.cross_entropy(o["logits"], yy) + 0.1 * sum(F.cross_entropy(p, yy) for p in o["part_logits"])
               for o, yy in zip(outs, (y[:2], y[2:] % 7)))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    opt.step()
    assert len(outs[0]["part_logits"]) == (1 if name == "whole" else 4) and m.n_fwd >= 1


def test_whole_net_matches_slgcn_orig_size():
    torch.manual_seed(0)
    whole = SLGCNHybrid(MC | VARIANTS["whole"], {"slovo": K})
    ref = their_model(MC, 27, "mpk27.Graph", {"labeling_mode": "spatial"})
    assert sum(p.numel() for p in whole.nets[0].parameters()) == sum(p.numel() for p in ref.parameters())
