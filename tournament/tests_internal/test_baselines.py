"""Тесты базовых линий (mpk.baselines), без ГП: формы, отсутствие NaN без кистей, число параметров, совместимость с MPK."""
from pathlib import Path

import pytest
import torch
import yaml

from mpk.baselines import REGISTRY, build
from mpk.model import Deploy, param_counts
from test_model import fake_input  # тесты лежат в sys.path (pytest rootdir)

A0 = yaml.safe_load((Path(__file__).parents[1] / "configs/a0.yaml").read_text())["model"]
COMMON = {k: A0[k] for k in ("T", "eps", "clip", "emb_dim", "emb_scale", "dropout")} | {"input": "mpk"}
GCN = {"blocks": [[64, 1], [64, 1], [64, 1], [64, 1], [128, 2], [128, 1], [128, 1], [256, 2], [256, 1], [256, 1]],
       "t_kernel": 9, "in_channels": [0, 1, 2, 3, 4, 5]}
E16 = {"in_channels": [0, 1, 4]}  # канал тела x, y + маска
# значения статей / E1 — образец для YAML владельца конфигов (в коде умолчаний нет)
CFGS = {
    "e16_bilstm": COMMON | E16 | {"arch": "bilstm_attn", "hidden": 512, "n_layers": 2, "attn_dim": 256},
    "e16_transformer": COMMON | E16 | {"arch": "transformer_cls", "d_model": 256, "n_layers": 2, "heads": 4, "d_ff": 1024},
    "e16_mlp": COMMON | E16 | {"arch": "mlp_mean", "hidden": 1024},
    "stgcn": COMMON | GCN | {"arch": "stgcn"},
    "slgcn": COMMON | GCN | {"arch": "slgcn", "groups": 8, "stc_ratio": 2, "keep_prob": 0.9, "drop_block_t": 9},
    "slgcn_orig": COMMON | {"arch": "slgcn_orig", "groups": 16, "block_size": 41, "keep_rate": 0.9, "keep_ramp_steps": 10},
    "stgcn_orig": COMMON | {"arch": "stgcn_orig"},
    "slgcn_orig_mpk6": COMMON | {"arch": "slgcn_orig", "groups": 16, "block_size": 41, "keep_rate": 0.9,
                                 "keep_ramp_steps": 10, "feat": "mpk6"},  # M12-1 (B)
    "stgcn_orig_mpk6": COMMON | {"arch": "stgcn_orig", "feat": "mpk6"},
    "m2_e1tr_mpkin": COMMON | {"arch": "transformer_cls", "in_channels": [0, 1, 2, 3, 4, 5],
                               "d_model": 256, "n_layers": 4, "heads": 4, "d_ff": 1024},
    "m2_e1tr_e1in": COMMON | {"arch": "transformer_cls", "input": "e1", "d_model": 256, "n_layers": 4, "heads": 4, "d_ff": 1024},
}
B, T, K = 3, A0["T"], 1001


def inputs(name, missing_hands=False):
    if CFGS[name]["input"] == "e1":
        x, m = torch.randn(B, T, 67, 2), torch.ones(B, T, 3, dtype=torch.bool)
        if missing_hands:
            x[:, :, 25:], m[:, :, 1:] = 0, False
        return x, m, torch.full((B,), 16 / 9)
    x, m, a = fake_input(B)
    if missing_hands:
        x[:, :, 6:48], m[:, :, 1:3] = 0, 0
        x[2], m[2] = 0, 0  # пустой клип целиком
    return x, m, a


@pytest.fixture(scope="module", params=list(CFGS))
def built(request):
    torch.manual_seed(0)
    return request.param, build(CFGS[request.param], {"slovo": K})


def test_registry():
    assert {c["arch"] for c in CFGS.values()} == set(REGISTRY)


def test_shapes_and_counts(built):
    name, model = built
    c = param_counts(model)  # функция MPK работает без изменений
    print(f"\n{name}: {c}")
    lo, hi = (1e6, 10e6) if name == "e16_bilstm" else (0.2e6, 8e6) if name == "e16_mlp" else (1e6, 8e6)
    assert lo <= c["encoder"] <= hi, c
    model.train()
    out = model(*inputs(name), "slovo")
    assert out["logits"].shape == (B, K) and out["emb_logits"].shape == (B, K) and out["e"].shape == (B, A0["emb_dim"])
    assert out["part_logits"] == []
    model.eval()
    logits, e = Deploy(model, "slovo")(*inputs(name))
    assert logits.shape == (B, K) and e.shape == (B, A0["emb_dim"])


def test_missing_hands_finite(built):
    name, model = built
    model.train()
    out = model(*inputs(name, missing_hands=True), "slovo")
    loss = out["logits"].logsumexp(1).mean() + out["emb_logits"].logsumexp(1).mean()
    model.zero_grad()
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(*inputs(name, missing_hands=True), "slovo")["logits"]).all()


def test_eval_deterministic(built):
    """DropGraph/Dropout — только при обучении."""
    name, model = built
    model.eval()
    x = inputs(name)
    with torch.no_grad():
        assert torch.equal(model(*x, "slovo")["logits"], model(*x, "slovo")["logits"])


def test_e1_input_only_transformer():
    with pytest.raises(AssertionError):
        build(CFGS["stgcn"] | {"input": "e1"}, {"slovo": K})


def test_slgcn_orig_layer_groups():
    """M11P: послойная разморозка оригинального SL-GCN — 5 групп покрывают кодировщик (проверка — mpk.train.param_groups)."""
    from mpk.train import param_groups
    m = build(CFGS["slgcn_orig"], {"slovo": K, "pilot": 29})
    g, groups = param_groups(m, {"backbone_lr_mult": 0.1, "freeze_steps": 5}, 1e-3)
    assert len(groups) == 5 and len(g) == 6
