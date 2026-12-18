"""M0 tests (SPEC_MPK §6), no GPU."""
import math
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from mpk.model import (MPK, BASE_EDGES, FAR_EDGES, NODES, Deploy, GCBlock, LateMPK, adjacency, bfs, build_model,
                       normalize, param_counts)

MC = yaml.safe_load((Path(__file__).parents[1] / "configs/a0.yaml").read_text())["model"]
B, T, K = 2, MC["T"], 1001  # K — Slovo classes


def fake_input(b=B, seed=0, dtype=torch.float32):
    """Plausible pose in frame fractions: shoulders, hands, face around the center; aspect 16:9."""
    g = torch.Generator().manual_seed(seed)
    x = 0.5 + 0.1 * torch.randn(b, T, 85, 2, generator=g, dtype=dtype)
    x[:, :, 0], x[:, :, 1] = torch.tensor([0.6, 0.45], dtype=dtype), torch.tensor([0.4, 0.45], dtype=dtype)
    c = torch.rand(b, T, 85, 1, generator=g, dtype=dtype) * 0.5 + 0.5
    return torch.cat([x, c], -1), torch.ones(b, T, 4, dtype=dtype), torch.full((b,), 16 / 9, dtype=dtype)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MPK(MC, {"slovo": K}).eval()


def test_shapes(model):
    x, m, a = fake_input()
    X = normalize(x, m, a, MC["eps"], MC["clip"])
    assert X.shape == (B, T, 85, 6)
    J = X[:, :, model.nodes].permute(0, 3, 1, 2)
    assert J.shape == (B, 6, T, 27) and model.gc["J"](J, X[:, :, model.nodes, 4]).shape == (B, MC["d_model"], T, 27)
    z, tok, pm, fm = model.encode(x, m, a)
    assert z.shape == (B, MC["d_model"]) and tok.shape == (B, T, 4, MC["d_model"]) and pm.shape == (B, T, 4) and fm.shape == (B, T)
    out = model(x, m, a, "slovo")
    assert out["logits"].shape == (B, K) and out["e"].shape == (B, MC["emb_dim"]) and out["emb_logits"].shape == (B, K)
    assert "part_logits" not in out
    model.train()
    out = model(x, m, a, "slovo")
    model.eval()
    assert len(out["part_logits"]) == 4 and all(p.shape == (B, K) for p in out["part_logits"])


def test_body_channel_invariance():
    """Shift, scale and rotation of the input in isotropic coordinates do not change the body channel (nor the local face channel)."""
    x, m, a = fake_input(dtype=torch.float64)
    th, s, sh = 0.4, 1.7, torch.tensor([0.13, -0.07], dtype=torch.float64)
    p = torch.stack([x[..., 0], x[..., 1] * a[:, None, None]], -1)
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=torch.float64)
    q = s * p @ R.T + sh
    y = torch.cat([torch.stack([q[..., 0], q[..., 1] / a[:, None, None]], -1), x[..., 2:]], -1)
    X0, X1 = (normalize(v, m, a, MC["eps"], MC["clip"]) for v in (x, y))
    assert torch.allclose(X0[..., :2], X1[..., :2], atol=1e-4), (X0[..., :2] - X1[..., :2]).abs().max()
    assert torch.allclose(X0[:, :, 48:, 2:4], X1[:, :, 48:, 2:4], atol=1e-4)  # face: nose, irises


@pytest.mark.parametrize("case", ["no_hand", "zero_shoulders", "no_pose_at_all", "empty"])
def test_no_nan(model, case):
    x, m, a = fake_input()
    if case == "no_hand":
        x[:, :, 6:27] = 0
        m[..., 1] = 0
    elif case == "zero_shoulders":
        x[:, :, 1, :2] = x[:, :, 0, :2]
    elif case == "no_pose_at_all":
        x[:, :, :6] = 0
        m[..., 0] = 0
    else:
        x.zero_()
        m.zero_()
    model.train()
    out = model(x, m, a, "slovo")
    loss = out["logits"].sum() + out["emb_logits"].sum() + sum(p.sum() for p in out["part_logits"])
    loss.backward()
    model.eval()
    model.zero_grad()
    assert all(torch.isfinite(v).all() for v in (out["logits"], out["e"], out["emb_logits"]))
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_params(model):
    c = param_counts(model)
    print(f"\nMPE A0 parameters (D={MC['d_model']}, N={MC['n_layers']}, Slovo {K} classes): {c}")
    assert 3e6 <= c["encoder"] + c["inference_heads"] <= 8e6 and c["total"] <= 8e6, c


def test_onnx(model, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    dep = Deploy(model, "slovo").eval()
    x, m, a = fake_input(b=1, seed=1)
    m[:, 5:9, 1] = 0  # missing hand
    path = tmp_path / "mpk.onnx"
    torch.onnx.export(dep, (x, m, a), path, opset_version=17, input_names=["x", "mask", "aspect"],
                      output_names=["logits", "e"], dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x.numpy(), "mask": m.numpy(), "aspect": a.numpy()})
    with torch.no_grad():
        ref = dep(x, m, a)
    for r, o in zip(ref, got):
        assert np.abs(r.numpy() - o).max() <= 1e-4, np.abs(r.numpy() - o).max()


def test_cpu_latency(model):
    dep = Deploy(model, "slovo").eval()
    x, m, a = fake_input(b=1)
    ts = []
    with torch.no_grad():
        for _ in range(10):
            dep(x, m, a)
        for _ in range(100):
            t = time.perf_counter()
            dep(x, m, a)
            ts.append(time.perf_counter() - t)
    med = statistics.median(ts) * 1e3
    print(f"\nCPU latency, batch 1, T={T}, median of 100: {med:.2f} ms (torch threads: {torch.get_num_threads()})")
    assert math.isfinite(med)


def test_graph():
    A, Ahat = adjacency(BASE_EDGES, FAR_EDGES)
    assert A.shape == (27, 27) and len(NODES) == 27 and len(set(NODES)) == 27
    assert np.array_equal(A, A.T) and not A.diagonal().any() and A.sum() == 2 * (9 + 20 + 3)
    assert Ahat.shape == (3, 27, 27) and np.allclose(Ahat[0], Ahat[0].T)
    assert np.array_equal(Ahat.sum(0) > 0, A + np.eye(27) > 0)  # partitions cover A + I without overlap
    assert np.array_equal((Ahat[1] > 0), (Ahat[2] > 0).T)      # "centripetal" and "centrifugal" are transposes
    dist, parent = bfs(BASE_EDGES, 0)
    assert dist[0] == 0 and parent[0] == 0 and all(dist[parent[i]] == dist[i] - 1 for i in range(1, 27))


# ---------- M3/M4 variants (§6): each is one model.* key, the rest as in A0 ----------
VARIANTS = {
    "A-body": {"features": ["body", "mask"]}, "A-hand": {"features": ["local", "mask"]},
    "A-mask": {"features": ["body", "local"]}, "A-z": {"use_z": True}, "A-norm-frame": {"norm": "frame"},
    "A-no-norm": {"norm": "none"}, "A-angles": {"hand_angles": True}, "A-face": {"use_face": False},
    "A-no-graph": {"graph": False}, "A-nodes": {"hand_nodes": "alt"}, "A-far": {"far_edges": False},
    "A-bones": {"streams": ["J"]}, "A-motion": {"streams": ["J", "B", "V"]}, "A-late": {"fusion": "late"},
    "A-no-tokens": {"part_tokens": False}, "A-transf": {"temporal": "transformer"}, "A-no-conv": {"tconv": False},
    "A-pool": {"pool": "mean"}, "A-shared-hands": {"shared_hands": True}, "A-maskBN": {"masked_bn": True},
}
# which parameters (by name prefix) the variant adds/removes/reshapes; None — same parameters as A0
PARAM_DIFF = {
    "A-body": ("gc.", "rest_mlp."), "A-hand": ("gc.", "rest_mlp."), "A-mask": ("gc.", "rest_mlp."),
    "A-z": ("gc.", "rest_mlp."), "A-no-norm": ("gc.", "rest_mlp."), "A-angles": ("gc.", "rest_mlp."),
    "A-no-graph": ("gc.", "rest_mlp."), "A-bones": ("gc.B.",), "A-motion": ("gc.V.",), "A-late": None,
    "A-no-tokens": ("rest_mlp.", "part_emb", "part_heads."), "A-transf": ("conformer.",),
    "A-no-conv": ("tconv.", "tbn."), "A-pool": ("pool_",), "A-shared-hands": ("rest_mlp.1.",),
}


def build(name=None):
    torch.manual_seed(0)
    return build_model({**MC, "arch": "mpk", **(VARIANTS[name] if name else {})}, {"slovo": K})


def inp(name, b=B):
    x, m, a = fake_input(b)
    m[:, 4:9, 1] = 0  # missing hand
    if name == "A-z":
        x = torch.cat([x[..., :2], 0.1 * torch.randn(b, T, 85, 1), x[..., 2:]], -1)
    return x, m, a


@pytest.mark.parametrize("name", list(VARIANTS))
def test_variant_forward(name):
    model = build(name).train()
    x, m, a = inp(name)
    out = model(x, m, a, "slovo")
    loss = out["logits"].sum() + out["emb_logits"].sum() + sum(p.sum() for p in out["part_logits"])
    loss.backward()
    assert out["logits"].shape == (B, K) and torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    assert model(x, m, a, "slovo")["logits"].shape == (B, K)
    c = param_counts(model)
    print(f"\n{name}: {c}")
    sig = lambda mdl: {(n, tuple(p.shape)) for n, p in mdl.named_parameters()}
    diff = {n for n, _ in sig(model) ^ sig(build())}
    if name == "A-late":
        assert isinstance(model, LateMPK) and [s.streams for s in model.subs] == [["J"], ["B"]]
    elif PARAM_DIFF.get(name) is None:
        assert not diff, diff                                       # behavioural lever: same parameters
    else:
        assert diff and all(n.startswith(PARAM_DIFF[name]) for n in diff), sorted(diff)[:5]


def feats(name):
    x, m, a = inp(name)
    x[:, :, 0, :2] += 0.01 * torch.randn(B, T, 2)  # shoulders jitter over frames: window ≠ per-frame normalization
    return build(name).featurize(x, m, a)[0], build().featurize(x if name != "A-z" else torch.cat([x[..., :2], x[..., 3:]], -1), m, a)[0], x


def test_variant_features_differ_only_where_intended():
    """Variant features vs A0 [B,T,85,6] = [x_b, y_b, x_l, y_l, m, c]."""
    eq = lambda u, v: torch.allclose(u, v, atol=1e-6)
    f, f0, _ = feats("A-body");  assert eq(f, f0[..., [0, 1, 4, 5]])
    f, f0, _ = feats("A-hand"); assert eq(f, f0[..., [2, 3, 4, 5]])
    f, f0, _ = feats("A-mask"); assert eq(f, f0[..., :4])
    f, f0, x = feats("A-z");     assert eq(f[..., :6], f0) and f.shape[-1] == 7 and f[..., 6].abs().sum() > 0
    f, f0, _ = feats("A-norm-frame")  # local pose channel is a copy of the body channel (§3.1), other local channels unchanged
    assert eq(f[:, :, 6:, 2:], f0[:, :, 6:, 2:]) and eq(f[..., 4:], f0[..., 4:]) and not eq(f[..., :2], f0[..., :2])
    f, f0, x = feats("A-no-norm"); assert f.shape[-1] == 4 and eq(f[..., :2], x[..., :2]) and eq(f[..., 2:], f0[..., 4:])
    f, f0, _ = feats("A-angles")
    hands = torch.zeros(85, dtype=torch.bool)
    hands[6:48] = True
    assert eq(f[..., :6], f0) and not f[:, :, ~hands, 6].any() and f[:, :, hands, 6].abs().sum() > 0
    assert ((0 <= f[..., 6]) & (f[..., 6] <= 1)).all()
    f, f0, _ = feats("A-face"); assert not f[:, :, 48:].any() and eq(f[:, :, :48], f0[:, :, :48])
    f, f0, _ = feats("A-shared-hands")
    flip = torch.ones(85, 6)
    flip[6:27, 2] = -1
    assert eq(f, f0 * flip)
    sh = build("A-shared-hands")
    assert sh.rest_mlp[0] is sh.rest_mlp[1]
    for name in ("A-maskBN", "A-far", "A-nodes", "A-pool"):
        f, f0, _ = feats(name)
        assert eq(f, f0)                                            # same features: the lever is in the architecture


def test_variant_graph_levers():
    a0, alt, nofar = build(), build("A-nodes"), build("A-far")
    assert not torch.equal(a0.nodes, alt.nodes) and torch.equal(a0.nodes[:7], alt.nodes[:7])
    assert torch.equal(a0.nodes, nofar.nodes) and not torch.equal(a0.gc["J"][0].A, nofar.gc["J"][0].A)
    A, _ = adjacency(BASE_EDGES, [])
    assert A.sum() == 2 * (9 + 20)
    assert build("A-no-tokens").n_tok == 1 and a0.n_tok == 4


def test_face_lever_ignores_face():
    model = build("A-face").eval()
    x, m, a = inp("A-face")
    y = x.clone()
    y[:, :, 48:, :2] += 0.05 * torch.randn(B, T, 37, 2)
    with torch.no_grad():
        assert torch.allclose(model(x, m, a, "slovo")["logits"], model(y, m, a, "slovo")["logits"], atol=1e-5)


def test_masked_bn():
    """A-maskBN: values of invalid nodes do not affect valid outputs in training; at inference — plain BN."""
    A1 = torch.eye(27)[None]
    blk = {mb: GCBlock(4, 8, A1, mb).train() for mb in (False, True)}
    blk[True].load_state_dict(blk[False].state_dict())
    h = torch.randn(3, 4, 5, 27)
    nm = torch.ones(3, 5, 27)
    nm[:, :, 20:] = 0
    h2 = h.clone()
    h2[..., 20:] += 100.0
    for mb, close in ((True, True), (False, False)):
        b = blk[mb]
        o1, o2 = b(h, nm)[..., :20], b(h2, nm)[..., :20]
        assert torch.allclose(o1, o2, atol=1e-5) == close, mb
    assert blk[True].bn.num_batches_tracked.item() == 2
    blk[True].eval()
    assert torch.allclose(blk[True](h, nm), torch.relu(blk[True].bn(torch.einsum("bkctv,kwv->bctw",
                          blk[True].conv(h).view(3, 1, 8, 5, 27), A1)) + blk[True].res(h)), atol=1e-6)


def test_multi_dataset_heads():
    """§3.7: one encoder pass, each batch chunk uses the head of its own dataset."""
    torch.manual_seed(0)
    model = MPK({**MC}, {"slovo": 7, "bukva": 5}).eval()
    x, m, a = fake_input(3)
    outs = model(x, m, a, (("slovo", 2), ("bukva", 1)))
    assert [o["logits"].shape for o in outs] == [(2, 7), (1, 5)]
    with torch.no_grad():
        assert torch.allclose(outs[0]["logits"], model(x[:2], m[:2], a[:2], "slovo")["logits"], atol=1e-5)
        assert torch.allclose(outs[1]["logits"], model(x[2:], m[2:], a[2:], "bukva")["logits"], atol=1e-5)


def test_layer_groups_cover_encoder():
    for name in (None, "A-late", "A-no-conv", "A-pool", "A-no-graph"):
        model = build(name)
        ids = [id(q) for g in model.layer_groups() for it in g
               for q in ([it] if isinstance(it, torch.nn.Parameter) else it.parameters())]
        enc = {id(p) for n, p in model.named_parameters() if not set(n.split(".")) & {"heads", "emb", "protos", "part_heads"}}
        assert len(ids) == len(set(ids)) and set(ids) == enc, name
