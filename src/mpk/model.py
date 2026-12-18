"""MPE — Multilingual Pose Encoder (SPEC_MPK §3) and the M3/M4 variants (§6). All values come from the config (cfg["model"]).

Input: x [B,T,85,3] = (x, y, c) in frame fractions (order data.MPK_POINTS), with use_z — [B,T,85,4] = (x, y, z, c);
mask [B,T,4] (pose, lh, rh, face), aspect [B] = H/W. N2 normalization is inside forward, tensor ops only (ONNX).

Variant levers (each is one model.* key; the A0 value is in configs/a0.yaml):
  features [body, local, mask]  A-body [body, mask] · A-hand [local, mask] · A-mask [body, local]
  use_z false        A-z: + z channel (input 3 → 4 channels)
  norm window        A-norm-frame: frame · A-no-norm: none (raw x, y; the local channel is dropped)
  hand_angles false  A-angles: + bend angle at hand nodes (0 outside hands)
  use_face true      A-face: face points and face token removed from the input (zeroed, mask 0; same graph)
  graph true         A-no-graph: GC blocks removed; part token = MLP over all points of the part (21/21/6/37),
                     bone stream B is not used (M9.0)
  hand_nodes a0      A-nodes: alt = 0, 4, 5, 8, 9, 12, 13, 16, 17, 20
  far_edges true     A-far: false
  streams [J, B]     A-bones [J] · A-motion [J, B, V]
  fusion mid         A-late: late — a full MPE per stream, mean logit
  part_tokens true   A-no-tokens: one token per frame
  temporal conformer A-transf: transformer
  tconv true         A-no-conv: false
  pool attention     A-pool: mean
  shared_hands false A-shared-hands: local x of the left hand → −x and one MLP for the 11 points of both hands
  masked_bn false    A-maskBN: BN of GC blocks in training — statistics over valid nodes only
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import FACE_MP, POINT_PART

NOSE, IRIS_A, IRIS_B = (48 + FACE_MP.index(i) for i in (4, 468, 473))
LH0, RH0 = 6, 27                                          # start of hands in the 85 points
V = 27
HAND_NODE_SETS = {"a0": (0, 1, 4, 5, 8, 9, 12, 16, 17, 20),    # §3.2, per the MPE figure
                  "alt": (0, 4, 5, 8, 9, 12, 13, 16, 17, 20)}  # A-nodes
# alt edges — the same 10 by anatomy: thumb 0–4 (no 1), ring 9–13–16, 13–17 (no 16 as a "bridge" node)
HAND_EDGE_SETS = {"a0": [(0, 1), (1, 4), (0, 5), (5, 8), (5, 9), (9, 12), (9, 16), (9, 17), (0, 17), (17, 20)],
                  "alt": [(0, 4), (0, 5), (5, 8), (5, 9), (9, 12), (9, 13), (13, 16), (13, 17), (0, 17), (17, 20)]}
# part token of a node: 0 left hand, 1 right hand, 2 body, 3 face; mask column of the part: lh 1, rh 2, pose 0, face 3
NODE_PART = [3, 3, 3, 2, 2, 2, 2] + [0] * 10 + [1] * 10
PART_MASK_COL = [1, 2, 0, 3]
PART_POINTS = [list(range(6, 27)), list(range(27, 48)), list(range(0, 6)), list(range(48, 85))]  # in token order
# MediaPipe hand anatomical chain: parent and child of a point; wrist and tips have no angle (A-angles)
HAND_PARENT = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
HAND_CHILD = [0, 2, 3, 4, 4, 6, 7, 8, 8, 10, 11, 12, 12, 14, 15, 16, 16, 18, 19, 20, 20]
HAND_HAS_ANGLE = [k not in (0, 4, 8, 12, 16, 20) for k in range(21)]


def graph(hand: str, far: bool) -> dict:
    """Nodes (indices into the 85 points), base and far edges, off-graph points per part (§3.2, §3.4)."""
    hn = HAND_NODE_SETS[hand]
    h = {k: i for i, k in enumerate(hn)}
    nodes = [NOSE, IRIS_A, IRIS_B, 0, 1, 2, 3] + [LH0 + k for k in hn] + [RH0 + k for k in hn]
    base = ([(0, 1), (0, 2), (0, 3), (0, 4), (3, 4), (3, 5), (4, 6), (5, 7 + h[0]), (6, 17 + h[0])]
            + [(o + h[a], o + h[b]) for o in (7, 17) for a, b in HAND_EDGE_SETS[hand]])
    far_e = [(7, 17), (7 + h[8], 0), (17 + h[8], 0)] if far else []   # wrist–wrist, index fingertip–nose
    rest = [[LH0 + k for k in range(21) if k not in hn], [RH0 + k for k in range(21) if k not in hn],
            [4, 5], [i for i in range(48, 85) if i not in (NOSE, IRIS_A, IRIS_B)]]          # 11, 11, 2, 34
    assert len(nodes) == V and len(set(nodes)) == V and sum(map(len, rest)) == 58
    return {"nodes": nodes, "base": base, "far": far_e, "rest": rest}


_G = graph("a0", True)  # A0, for tests and baselines (mpk.baselines)
HAND_NODES, NODES, BASE_EDGES, FAR_EDGES, REST = HAND_NODE_SETS["a0"], _G["nodes"], _G["base"], _G["far"], _G["rest"]


def bfs(edges: list[tuple[int, int]], root: int) -> tuple[np.ndarray, np.ndarray]:
    """Distance to root (number of edges) and parent in the breadth-first spanning tree."""
    nb = {i: [] for i in range(V)}
    for a, b in edges:
        nb[a].append(b)
        nb[b].append(a)
    dist, parent = np.full(V, -1), np.arange(V)
    dist[root], q = 0, deque([root])
    while q:
        u = q.popleft()
        for w in sorted(nb[u]):
            if dist[w] < 0:
                dist[w], parent[w] = dist[u] + 1, u
                q.append(w)
    assert (dist >= 0).all(), "graph is disconnected"
    return dist, parent


def adjacency(base: list = BASE_EDGES, far: list = FAR_EDGES) -> tuple[np.ndarray, np.ndarray]:
    """(A [27,27] without self-loops, with far edges; Â [3,27,27]) — ST-GCN partitions: root, centripetal, centrifugal (§3.2).
    Center is the nose; distance over the base graph without far edges; equidistant neighbours go to "root" (as in ST-GCN).
    Default arguments give the A0 graph (this is how the baselines use it)."""
    A = np.zeros((V, V))
    for a, b in base + far:
        A[a, b] = A[b, a] = 1
    dist, _ = bfs(base, 0)
    Ak = np.zeros((3, V, V))
    for i in range(V):
        for j in range(V):
            if i == j or A[i, j]:
                k = 0 if dist[j] == dist[i] else 1 if dist[j] < dist[i] else 2
                Ak[k, i, j] = 1
    d = Ak.sum(2) + 1e-3  # Λ_k; 1e-3 as in ST-GCN, avoids division by 0 for empty rows
    return A, Ak / np.sqrt(d)[:, :, None] / np.sqrt(d)[:, None, :]


def _rot(v: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin of the angle of vector v [...,2]; for |v| ≤ eps — identity rotation (no NaN)."""
    n = v.norm(dim=-1)
    ok = n > eps
    n = n.clamp_min(eps)
    return torch.where(ok, v[..., 0] / n, torch.ones_like(n)), torch.where(ok, v[..., 1] / n, torch.zeros_like(n))


def _unrotate(p: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate p [...,P,2] by −θ (line θ → x axis); cos, sin [...] over the leading axes of p."""
    c, s = cos[..., None], sin[..., None]
    return torch.stack([c * p[..., 0] + s * p[..., 1], -s * p[..., 0] + c * p[..., 1]], -1)


def iso(x: torch.Tensor, aspect: torch.Tensor) -> torch.Tensor:
    """(x, y) in frame fractions → isotropic (x, y·H/W) [B,T,85,2] (§2.2)."""
    return torch.stack([x[..., 0], x[..., 1] * aspect[:, None, None]], -1)


def body_frame(p: torch.Tensor, w_pose: torch.Tensor, eps: float, per_frame: bool):
    """Center, rotation and scale of the body channel from the shoulders (§3.1), shapes broadcastable to [B,T,P,·]:
    window — mean over frames weighted by the pose mask [start]; per_frame — per frame (A-norm-frame)."""
    sl, sr = p[:, :, 0], p[:, :, 1]                                             # shoulders 11, 12
    if per_frame:
        ctr, vec, w = (sl + sr) / 2, sl - sr, (sl - sr).norm(dim=-1).clamp_min(eps)   # [B,T,2], [B,T]
        cos, sin = _rot(vec, eps)
        return ctr[:, :, None], cos, sin, w[:, :, None, None]
    den = w_pose.sum(1).clamp_min(eps)
    ctr = (((sl + sr) / 2) * w_pose[..., None]).sum(1) / den[:, None]
    vec = ((sl - sr) * w_pose[..., None]).sum(1) / den[:, None]
    w = (((sl - sr).norm(dim=-1) * w_pose).sum(1) / den).clamp_min(eps)
    cos, sin = _rot(vec, eps)
    return ctr[:, None, None], cos[:, None], sin[:, None], w[:, None, None, None]


def normalize(x: torch.Tensor, mask: torch.Tensor, aspect: torch.Tensor, eps: float, clip: float,
              per_frame: bool = False) -> torch.Tensor:
    """N2 (§3.1): [B,T,85,3] → X̃ [B,T,85,6] = [x_b, y_b, x_l, y_l, m, c]. A missing point (0, 0) → 0 in coordinate channels.
    per_frame (A-norm-frame) is off by default: this is how the baselines call the A0 normalization."""
    B, T = x.shape[:2]
    assert x.shape[2:] == (85, 3) and mask.shape == (B, T, 4) and aspect.shape == (B,), (x.shape, mask.shape)
    p = iso(x, aspect)
    has = ((x[..., 0] != 0) | (x[..., 1] != 0)).to(x.dtype)[..., None]
    m = mask.to(x.dtype)
    ctr, cos, sin, w = body_frame(p, m[..., 0], eps, per_frame)
    body = _unrotate(p - ctr, cos, sin) / w

    def hand(o: int) -> torch.Tensor:
        p0 = p[:, :, o:o + 1]
        s = (p[:, :, o + 9] - p[:, :, o]).norm(dim=-1).clamp_min(eps)
        return (p[:, :, o:o + 21] - p0) / s[..., None, None]

    iv = p[:, :, IRIS_B] - p[:, :, IRIS_A]
    fc, fs = _rot(iv, eps)
    face = _unrotate(p[:, :, 48:] - p[:, :, NOSE:NOSE + 1], fc, fs) / iv.norm(dim=-1).clamp_min(eps)[..., None, None]
    local = torch.cat([body[:, :, :6], hand(LH0), hand(RH0), face], 2)
    coords = (torch.cat([body, local], -1) * has).clamp(-clip, clip)
    mp = m[:, :, torch.as_tensor(POINT_PART, device=x.device)]                  # [B,T,85]
    return torch.cat([coords, mp[..., None], x[..., 2:3]], -1)


def hand_angles(p: torch.Tensor) -> torch.Tensor:
    """A-angles: bend angle at each hand point between the bones to parent and to child, in the image plane, / π ∈ [0, 1];
    0 at the wrist, tips, a missing hand and outside hands. p — isotropic coordinates [B,T,85,2] → [B,T,85]."""
    out = torch.zeros(p.shape[:3], dtype=p.dtype, device=p.device)
    par, chi = torch.tensor(HAND_PARENT, device=p.device), torch.tensor(HAND_CHILD, device=p.device)
    ok = torch.tensor(HAND_HAS_ANGLE, dtype=p.dtype, device=p.device)
    for o in (LH0, RH0):
        q = p[:, :, o:o + 21]
        a, b = q[:, :, par] - q, q[:, :, chi] - q
        cross = (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).abs()
        ang = torch.atan2(cross, (a * b).sum(-1)) / math.pi
        has = ((a != 0).any(-1) & (b != 0).any(-1)).to(p.dtype)   # both bones non-zero: hand present
        out[:, :, o:o + 21] = ang * ok * has
    return out


class GCBlock(nn.Module):
    """H' = ReLU(BN(Σ_k Â_k H W_k) + residual), per frame; BN is a separate layer (N4).
    masked_bn (A-maskBN): in training, BN mean and variance over valid nodes only; at inference — plain BN."""

    def __init__(self, c_in: int, c_out: int, A: torch.Tensor, masked_bn: bool):
        super().__init__()
        self.register_buffer("A", A)
        self.conv = nn.Conv2d(c_in, A.shape[0] * c_out, 1)
        self.bn = nn.BatchNorm2d(c_out)
        self.res = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)
        self.masked_bn = masked_bn

    def _masked_bn(self, y: torch.Tensor, nm: torch.Tensor) -> torch.Tensor:
        bn, y = self.bn, y.float()
        w = nm[:, None].float()                                                 # [B,1,T,V]
        n = w.sum().clamp_min(2.0)
        mean = (y * w).sum((0, 2, 3)) / n
        var = (((y - mean[:, None, None]) ** 2) * w).sum((0, 2, 3)) / n
        with torch.no_grad():
            bn.running_mean.lerp_(mean.detach(), bn.momentum)
            bn.running_var.lerp_(var.detach() * n / (n - 1), bn.momentum)      # unbiased, as in nn.BatchNorm
            bn.num_batches_tracked.add_(1)
        return (y - mean[:, None, None]) * torch.rsqrt(var[:, None, None] + bn.eps) * bn.weight[:, None, None] \
            + bn.bias[:, None, None]

    def forward(self, h: torch.Tensor, nm: torch.Tensor) -> torch.Tensor:  # h [B,C,T,V], nm [B,T,V]
        B, _, T, Vn = h.shape
        y = torch.einsum("bkctv,kwv->bctw", self.conv(h).view(B, self.A.shape[0], -1, T, Vn), self.A)
        y = self._masked_bn(y, nm) if self.masked_bn and self.training else self.bn(y)
        return F.relu(y + self.res(h))


class GCStack(nn.ModuleList):
    def forward(self, h, nm):
        for blk in self:
            h = blk(h, nm)
        return h


class FFN(nn.Module):
    def __init__(self, d: int, mult: int, p: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, mult * d), nn.SiLU(), nn.Dropout(p),
                                 nn.Linear(mult * d, d), nn.Dropout(p))

    def forward(self, x):
        return self.net(x)


class ConformerLayer(nn.Module):
    """conformer: ½FFN → MHSA (frame mask) → convolution module → ½FFN → LayerNorm (§3.5);
    transformer (A-transf): MHSA → FFN → LayerNorm, without the convolution module and half-FFN."""

    def __init__(self, d: int, heads: int, ff_mult: int, conv_k: int, p: float, kind: str):
        super().__init__()
        assert kind in ("conformer", "transformer"), kind
        self.heads, self.p, self.conformer = heads, p, kind == "conformer"
        self.ff2 = FFN(d, ff_mult, p)
        self.ln_att, self.qkv, self.out, self.drop = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Dropout(p)
        self.ln_out = nn.LayerNorm(d)
        if self.conformer:
            self.ff1 = FFN(d, ff_mult, p)
            self.ln_conv, self.pw1 = nn.LayerNorm(d), nn.Linear(d, 2 * d)
            self.dw, self.bn = nn.Conv1d(d, d, conv_k, padding=conv_k // 2, groups=d), nn.BatchNorm1d(d)
            self.pw2 = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:  # x [B,T,D], bias [B,1,1,T]
        B, T, D = x.shape
        half = 0.5 if self.conformer else 1.0
        if self.conformer:
            x = x + 0.5 * self.ff1(x)
        q, k, v = self.qkv(self.ln_att(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        if self.conformer:
            c = F.glu(self.pw1(self.ln_conv(x)), -1).transpose(1, 2)
            x = x + self.drop(self.pw2(F.silu(self.bn(self.dw(c))).transpose(1, 2)))
        x = x + half * self.ff2(x)
        return self.ln_out(x)


def _masked_softmax(score: torch.Tensor, valid: torch.Tensor, dim: int) -> torch.Tensor:
    # -1e4, not -inf: with a fully empty mask the weights are equal, no NaN (also in bf16)
    return torch.softmax(score.masked_fill(valid <= 0, -1e4), dim)


FEATURE_KINDS = {"body": "abs", "local": "loc", "mask": "min"}  # how the channel enters bone/velocity


class MPK(nn.Module):
    def __init__(self, mc: dict, n_classes: dict[str, int]):
        super().__init__()
        D, self.eps, self.clip = mc["d_model"], mc["eps"], mc["clip"]
        self.use_z, self.norm = mc["use_z"], mc["norm"]
        # A-no-norm is one lever: the local channel is also a normalization, so with norm: none it is absent
        self.features = [f for f in mc["features"] if not (self.norm == "none" and f == "local")]
        self.angles, self.use_face, self.streams = mc["hand_angles"], mc["use_face"], list(mc["streams"])
        self.use_graph, self.part_tokens, self.pool = mc["graph"], mc["part_tokens"], mc["pool"]
        assert self.features and set(self.features) <= set(FEATURE_KINDS) and len(set(self.features)) == len(self.features)
        assert self.norm in ("window", "frame", "none") and self.pool in ("attention", "mean"), (self.norm, self.pool)
        assert self.streams and set(self.streams) <= {"J", "B", "V"}, self.streams
        assert not (mc["shared_hands"] and not mc["part_tokens"]), "shared hand MLP requires part tokens"
        kinds = [FEATURE_KINDS[f] for f in self.features for _ in range(2)]
        kinds += ["abs"] * self.use_z + ["loc"] * self.angles
        C = len(kinds)
        self.register_buffer("k_abs", torch.tensor([k == "abs" for k in kinds], dtype=torch.float32))
        self.register_buffer("k_loc", torch.tensor([k == "loc" for k in kinds], dtype=torch.float32))
        self.register_buffer("k_min", torch.tensor([k == "min" for k in kinds]))
        sign = torch.ones(85, 6)
        if mc["shared_hands"]:
            sign[LH0:LH0 + 21, 2] = -1.0  # A-shared-hands: mirror the local x of the left hand
        self.register_buffer("chan_sign", sign)

        G = graph(mc["hand_nodes"], mc["far_edges"])
        _, Ahat = adjacency(G["base"], G["far"])
        Ahat = torch.tensor(Ahat, dtype=torch.float32)
        _, parent = bfs(G["base"], 0)
        self.register_buffer("nodes", torch.tensor(G["nodes"]))
        self.register_buffer("parent", torch.tensor(parent))
        self.register_buffer("same_part", torch.tensor([float(NODE_PART[i] == NODE_PART[parent[i]]) for i in range(V)]))
        if self.use_graph:
            ch = [C, *mc["gc_channels"], D]
            self.gc = nn.ModuleDict({s: GCStack(GCBlock(a, b, Ahat, mc["masked_bn"]) for a, b in zip(ch[:-1], ch[1:]))
                                     for s in self.streams})
        # tokens (§3.4): graph nodes (masked mean) + MLP of the other points of the part + type embedding
        rest = G["rest"] if self.use_graph else PART_POINTS
        if self.part_tokens:
            sel = [[float(NODE_PART[v] == i) for v in range(V)] for i in range(4)]
        else:  # A-no-tokens: one token over all nodes and points
            sel, rest = [[1.0] * V], [sorted(sum(rest, []))]
        self.n_tok = len(sel)
        self.register_buffer("tok_sel", torch.tensor(sel))
        for i, r in enumerate(rest):
            self.register_buffer(f"rest{i}", torch.tensor(r))
        mlps = [nn.Sequential(nn.Linear(C * len(r), D), nn.GELU(), nn.Linear(D, D)) for r in rest]
        if mc["shared_hands"]:
            mlps[1] = mlps[0]  # one MLP for the 11 points of both hands (shared parameters)
        self.rest_mlp = nn.ModuleList(mlps)
        self.register_buffer("part_col", torch.tensor(PART_MASK_COL))
        self.register_buffer("face_keep", torch.tensor([1.0] * 48 + [float(self.use_face)] * 37))
        self.register_buffer("mask_keep", torch.tensor([1.0, 1.0, 1.0, float(self.use_face)]))
        self.part_emb = nn.Parameter(torch.randn(self.n_tok, D) * 0.02)
        self.fuse_k, self.fuse_q = nn.Linear(D, D), nn.Parameter(torch.randn(D) * 0.02)
        self.pos = nn.Parameter(torch.randn(mc["T"], D) * 0.02)
        if mc["tconv"]:
            self.tconv = nn.Conv1d(D, D, mc["tconv_k"], padding=mc["tconv_k"] // 2, groups=D)
            self.tbn = nn.BatchNorm1d(D)
        self.conformer = nn.ModuleList(ConformerLayer(D, mc["heads"], mc["ff_mult"], mc["conv_k"], mc["dropout"],
                                                      mc["temporal"]) for _ in range(mc["n_layers"]))
        if self.pool == "attention":
            self.pool_w, self.pool_v = nn.Linear(D, D), nn.Linear(D, 1)
        self.heads = nn.ModuleDict({k: nn.Linear(D, n) for k, n in n_classes.items()})
        self.emb = nn.Linear(D, mc["emb_dim"])
        self.protos = nn.ParameterDict({k: nn.Parameter(torch.randn(n, mc["emb_dim"])) for k, n in n_classes.items()})
        self.part_heads = nn.ModuleDict({k: nn.ModuleList(nn.Linear(D, n) for _ in range(self.n_tok))
                                         for k, n in n_classes.items()})
        self.emb_scale = mc["emb_scale"]

    def featurize(self, x: torch.Tensor, mask: torch.Tensor, aspect: torch.Tensor):
        """→ point features [B,T,85,C] per model.features (+z, +angles), part mask [B,T,4], point mask [B,T,85]."""
        assert x.shape[-1] == 3 + self.use_z, f"input {x.shape}, use_z={self.use_z}"
        if self.use_z:
            z, x = x[..., 2], torch.cat([x[..., :2], x[..., 3:]], -1)
        x = x * self.face_keep[:, None]
        mask = mask.to(x.dtype) * self.mask_keep
        X = normalize(x, mask, aspect, self.eps, self.clip, self.norm == "frame") * self.chan_sign
        chans = {"body": X[..., 0:2], "local": X[..., 2:4], "mask": X[..., 4:6]}
        if self.norm == "none":
            chans["body"] = x[..., :2]  # raw x, y (a missing point is already 0)
        feats = [chans[f] for f in self.features]
        if self.use_z:
            p = iso(x, aspect)
            w = body_frame(p, mask[..., 0], self.eps, self.norm == "frame")[3]   # z in shoulder widths, like the body channel
            feats.append((z[..., None] / w).clamp(-self.clip, self.clip))
        if self.angles:
            feats.append(hand_angles(iso(x, aspect))[..., None])
        return torch.cat(feats, -1), mask, X[..., 4]

    def _stream(self, J: torch.Tensor, kind: str) -> torch.Tensor:
        """Stream B (bone to parent) or V (velocity): coordinates are differences (local ones only within a part
        for B), mask channels are the minimum over both ends; 0 at the root and in the first frame."""
        if kind == "J":
            return J
        P = J[:, :, self.parent] if kind == "B" else torch.cat([J[:, :1], J[:, :-1]], 1)
        loc = self.k_loc * (self.same_part[:, None] if kind == "B" else 1.0)
        return torch.where(self.k_min, torch.minimum(J, P), (J - P) * (self.k_abs + loc))

    def encode(self, x: torch.Tensor, mask: torch.Tensor, aspect: torch.Tensor):
        """→ z [B,D], part tokens [B,T,n_tok,D], token mask [B,T,n_tok], frame mask [B,T]."""
        B, T = x.shape[:2]
        assert T <= self.pos.shape[0], (T, self.pos.shape)
        X, mask, pm_pts = self.featurize(x, mask, aspect)                      # [B,T,85,C]
        nm = pm_pts[:, :, self.nodes]                                           # node mask [B,T,27]
        J = X[:, :, self.nodes]                                                 # [B,T,27,C]
        toks = []
        if self.use_graph:
            sm = {"J": nm, "B": torch.minimum(nm, nm[:, :, self.parent]), "V": torch.minimum(nm, torch.cat([nm[:, :1], nm[:, :-1]], 1))}
            h = sum(self.gc[s](self._stream(J, s).permute(0, 3, 1, 2), sm[s]) for s in self.streams)
            h = h.permute(0, 2, 3, 1)                                           # [B,T,27,D]
        for i in range(self.n_tok):
            t = self.rest_mlp[i](X[:, :, getattr(self, f"rest{i}")].flatten(2)) + self.part_emb[i]
            if self.use_graph:
                w = nm * self.tok_sel[i]
                t = t + (h * w[..., None]).sum(2) / w.sum(2, keepdim=True).clamp_min(self.eps)
            toks.append(t)
        tok = torch.stack(toks, 2)                                              # [B,T,n_tok,D]
        pm = mask[:, :, self.part_col] if self.part_tokens else mask.amax(2, keepdim=True)
        pm = pm.to(tok.dtype)
        a = _masked_softmax(self.fuse_k(tok) @ self.fuse_q / math.sqrt(tok.shape[-1]), pm, 2)
        s = (a[..., None] * tok).sum(2) + self.pos[:T]                          # [B,T,D]
        fm = pm.amax(2)
        fm = torch.where(fm.sum(1, keepdim=True) > 0, fm, torch.ones_like(fm))  # empty clip → all frames
        if hasattr(self, "tconv"):
            s = s + F.silu(self.tbn(self.tconv(s.transpose(1, 2)))).transpose(1, 2)
        bias = ((fm <= 0).to(s.dtype) * -1e4)[:, None, None, :]
        for layer in self.conformer:
            s = layer(s, bias)
        if self.pool == "attention":
            al = _masked_softmax(self.pool_v(torch.tanh(self.pool_w(s))).squeeze(-1), fm, 1)
        else:  # A-pool: masked mean over frames
            al = fm / fm.sum(1, keepdim=True)
        return (al[..., None] * s).sum(1), tok, pm, fm

    def embed(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb(z), dim=-1)

    def _heads(self, z, tok, pm, dataset: str) -> dict:
        e = self.embed(z)
        out = {"z": z, "logits": self.heads[dataset](z), "e": e,
               "emb_logits": self.emb_scale * e @ F.normalize(self.protos[dataset], dim=-1).t()}
        if self.training:  # part heads only in training (§3.7)
            pooled = (tok * pm[..., None]).sum(1) / pm.sum(1)[..., None].clamp_min(self.eps)  # [B,n_tok,D]
            out["part_logits"] = [h(pooled[:, i]) for i, h in enumerate(self.part_heads[dataset])]
        return out

    def forward(self, x: torch.Tensor, mask: torch.Tensor, aspect: torch.Tensor, dataset) -> dict | list[dict]:
        """dataset: head name → dict; or ((name, n), ...) — a batch of consecutive chunks of different datasets (multilingual
        training §3.7: each example goes only through the head of its dataset) → list of dicts per chunk."""
        z, tok, pm, _ = self.encode(x, mask, aspect)
        if isinstance(dataset, str):
            return self._heads(z, tok, pm, dataset)
        outs, a = [], 0
        for name, n in dataset:
            outs.append(self._heads(z[a:a + n], tok[a:a + n], pm[a:a + n], name))
            a += n
        assert a == len(z), (a, len(z))
        return outs

    def layer_groups(self) -> list[list]:
        """Encoder groups top-down, for layer-wise unfreezing during fine-tuning (§4); heads are not included."""
        top = [self.pool_w, self.pool_v] if self.pool == "attention" else []
        mid = [self.fuse_k, self.fuse_q, self.pos, self.part_emb, self.rest_mlp]
        mid += [self.tconv, self.tbn] if hasattr(self, "tconv") else []
        groups = [top + [self.conformer[-1]], *([m] for m in reversed(self.conformer[:-1])), mid]
        return groups + ([[self.gc]] if self.use_graph else [])


def _avg(outs: list[dict]) -> dict:
    r = {k: torch.stack([o[k] for o in outs]).mean(0) for k in ("z", "logits", "emb_logits")}
    r["e"] = F.normalize(sum(o["e"] for o in outs), dim=-1)
    if "part_logits" in outs[0]:
        r["part_logits"] = [torch.stack(p).mean(0) for p in zip(*(o["part_logits"] for o in outs))]
    return r


class LateMPK(nn.Module):
    """A-late: a full MPE for each stream of model.streams; logits (and embeddings) are averaged."""

    def __init__(self, mc: dict, n_classes: dict[str, int]):
        super().__init__()
        assert len(mc["streams"]) >= 2, mc["streams"]
        self.subs = nn.ModuleList(MPK({**mc, "streams": [s]}, n_classes) for s in mc["streams"])

    def forward(self, x, mask, aspect, dataset):
        outs = [m(x, mask, aspect, dataset) for m in self.subs]
        return _avg(outs) if isinstance(dataset, str) else [_avg(list(o)) for o in zip(*outs)]

    def layer_groups(self) -> list[list]:
        return [sum(g, []) for g in zip(*(m.layer_groups() for m in self.subs))]


def build_model(mc: dict, n_classes: dict[str, int]) -> nn.Module:
    """Model registry: mc["arch"] = "mpk" (fusion mid | late) or a baseline name from mpk.baselines.REGISTRY."""
    if mc["arch"] == "mpk":
        assert mc["fusion"] in ("mid", "late"), mc["fusion"]
        return LateMPK(mc, n_classes) if mc["fusion"] == "late" else MPK(mc, n_classes)
    from . import baselines  # lazy import: module of another owner
    assert mc["arch"] in baselines.REGISTRY, f"unknown model {mc['arch']!r}"
    return baselines.build(mc, n_classes)


class Deploy(nn.Module):
    """Exportable graph: (x, mask, aspect) → (dataset logits, embedding e); works for any registry model."""

    def __init__(self, model: nn.Module, dataset: str):
        super().__init__()
        self.m, self.ds = model, dataset

    def forward(self, x, mask, aspect):
        r = self.m(x, mask, aspect, self.ds)
        return r["logits"], r["e"]


def param_counts(model: nn.Module) -> dict[str, int]:
    """Parameters by role (by module names): part heads and prototypes are training-only; class and embedding heads are
    inference; the rest is the encoder. Shared parameters (A-shared-hands) are counted once."""
    c = {"encoder": 0, "inference_heads": 0, "train_only": 0}
    for name, p in model.named_parameters():
        parts = set(name.split("."))
        c["train_only" if parts & {"part_heads", "protos"} else "inference_heads" if parts & {"heads", "emb"}
          else "encoder"] += p.numel()
    return {"total": sum(c.values()), **c}
