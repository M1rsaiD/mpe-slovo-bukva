""""E1-finish" baselines (SPEC_MPK §0, §6) and the E1 transformer for the M2 bridge, with the same interface as MPK:
forward(x, mask, aspect, dataset) → {"z", "logits", "e", "emb_logits"} (+ "part_logits": [] in training),
encode(...) → (z,), embed(z); they work with mpk.train.infer, model.param_counts and model.Deploy unchanged.
All values come from the config (cfg["model"]); architecture by key mc["arch"] (REGISTRY), input by mc["input"]:
  "mpk" — 85 points, N2 normalization (model.normalize), channels mc["in_channels"] of [x_b, y_b, x_l, y_l, m, c];
  "e1"  — 67 points x, y in E1 normalization [B,T,67,2] + mask [B,T,3] (transformer_cls only; aspect not needed).
Heads (logits, embedding, prototypes) are as in MPK, so the training recipe is shared; no part tokens → part_logits empty.

Sources (own implementations, no third-party code copied):
  bilstm_attn, transformer_cls, mlp_mean — E1.6 (baseline models from the architecture description of earlier work);
  stgcn — Yan, Xiong, Lin. Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI 2018
          (arXiv:1801.07455): 10 GC+TC blocks, data-BN, learnable edge importance, global average;
  slgcn — Jiang et al. Skeleton Aware Multi-modal Sign Language Recognition (SAM-SLR). CVPRW 2021 (arXiv:2103.08833):
          decoupled GC (Cheng et al., Decoupling GCN with DropGraph, ECCV 2020), STC attention (Shi et al.,
          MS-AAGCN, TIP 2020), DropGraph; "joints" stream only (the multi-stream ensemble would be separate runs).
The graph of both GCNs is the 27 MPE nodes with far edges and 3 partitions (model.adjacency, symmetric normalization), so
that only the architecture differs. Differences from the originals: ST-GCN normalizes A_k as D^-1 A, Cheng renormalizes
the learnable A at every step; here A_k = Â_k from model.adjacency, learnable A without renormalization.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from .e1util import SignTransformer

from .model import NODES, V, _masked_softmax, adjacency, normalize


def frame_mask(mask: torch.Tensor) -> torch.Tensor:
    """[B,T,P] → [B,T]: frame with at least one part; empty clip → all frames (as in MPK.encode)."""
    fm = mask.to(torch.float32).amax(2)
    return torch.where(fm.sum(1, keepdim=True) > 0, fm, torch.ones_like(fm))


class _Base(nn.Module):
    """Heads as in MPK (heads, emb, protos — same names, for model.param_counts) + N2 input."""

    def __init__(self, D: int, mc: dict, n_classes: dict[str, int]):
        super().__init__()
        assert mc["input"] in ("mpk", "e1"), mc["input"]
        if mc["input"] == "mpk":
            self.eps, self.clip, self.ch = mc["eps"], mc["clip"], list(mc["in_channels"])
            assert self.ch and set(self.ch) <= set(range(6)), self.ch
        else:
            assert isinstance(self, TransformerCLS), f"E1 input exists only for transformer_cls, not {mc['arch']}"
        self.heads = nn.ModuleDict({k: nn.Linear(D, n) for k, n in n_classes.items()})
        self.emb = nn.Linear(D, mc["emb_dim"])
        self.protos = nn.ParameterDict({k: nn.Parameter(torch.randn(n, mc["emb_dim"])) for k, n in n_classes.items()})
        self.part_heads = nn.ModuleDict()
        self.emb_scale = mc["emb_scale"]

    def mpk_input(self, x, mask, aspect) -> tuple[torch.Tensor, torch.Tensor]:
        """→ features [B,T,85,C], frame mask [B,T]."""
        return normalize(x, mask, aspect, self.eps, self.clip)[..., self.ch], frame_mask(mask)

    def embed(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb(z), dim=-1)

    def forward(self, x, mask, aspect, dataset: str) -> dict:
        z = self.encode(x, mask, aspect)[0]
        e = self.embed(z)
        out = {"z": z, "logits": self.heads[dataset](z), "e": e,
               "emb_logits": self.emb_scale * e @ F.normalize(self.protos[dataset], dim=-1).t()}
        if self.training:
            out["part_logits"] = []  # β·Σ over an empty list = 0
        return out


class BiLSTMAttn(_Base):
    """E1.6: 2-layer BiLSTM (hidden per direction) + additive attention over frames."""

    def __init__(self, mc, n_classes):
        H = mc["hidden"]
        super().__init__(2 * H, mc, n_classes)
        self.lstm = nn.LSTM(85 * len(self.ch), H, mc["n_layers"], batch_first=True, bidirectional=True,
                            dropout=mc["dropout"])
        self.att_w, self.att_v = nn.Linear(2 * H, mc["attn_dim"]), nn.Linear(mc["attn_dim"], 1, bias=False)

    def encode(self, x, mask, aspect):
        X, fm = self.mpk_input(x, mask, aspect)
        h, _ = self.lstm(X.flatten(2))
        a = _masked_softmax(self.att_v(torch.tanh(self.att_w(h))).squeeze(-1), fm, 1)
        return ((a[..., None] * h).sum(1),)


class TransformerCLS(_Base):
    """E1 transformer (e1util.SignTransformer, pre-norm + CLS) on E1 or MPE input.
    E1.6: n_layers 2, heads 4, d_model 256; M2 bridge: E1 hyperparameters (configs/base.yaml of E1), only the input changes."""

    def __init__(self, mc, n_classes):
        super().__init__(mc["d_model"], mc, n_classes)
        self.enc = SignTransformer(1, mc["T"], mc["d_model"], mc["n_layers"], mc["heads"], mc["d_ff"], mc["dropout"])
        self.enc.head = nn.Identity()
        if mc["input"] == "mpk":
            self.enc.inp = nn.Linear(85 * len(self.ch), mc["d_model"])

    def encode(self, x, mask, aspect):
        if not hasattr(self, "ch"):
            return (self.enc(x, mask),)  # E1: x [B,T,67,2], mask [B,T,3]
        X, _ = self.mpk_input(x, mask, aspect)
        B, T = X.shape[:2]
        assert T + 1 == self.enc.pos.shape[1], (T, self.enc.pos.shape)
        h = torch.cat([self.enc.cls.expand(B, -1, -1), self.enc.inp(X.flatten(2))], 1) + self.enc.pos
        return (self.enc.encoder(h)[:, 0],)


class MLPMean(_Base):
    """E1.6, lower bound: mean over frames → FC + ReLU → (second FC is the logit head)."""

    def __init__(self, mc, n_classes):
        super().__init__(mc["hidden"], mc, n_classes)
        self.net = nn.Sequential(nn.Linear(85 * len(self.ch), mc["hidden"]), nn.ReLU(), nn.Dropout(mc["dropout"]))

    def encode(self, x, mask, aspect):
        X, fm = self.mpk_input(x, mask, aspect)
        m = (X.flatten(2) * fm[..., None]).sum(1) / fm.sum(1, keepdim=True).clamp_min(self.eps)
        return (self.net(m),)


def _residual(c_in: int, c_out: int, stride: int, on: bool) -> nn.Module | None:
    if not on:
        return None
    if c_in == c_out and stride == 1:
        return nn.Identity()
    return nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))


class STGCNBlock(nn.Module):
    """Yan 2018: GC Σ_k (Â_k ⊙ M_k) H W_k → BN-ReLU-Conv(kt×1)-BN-Dropout + residual → ReLU."""

    def __init__(self, c_in, c_out, stride, Ahat, mc, residual):
        super().__init__()
        kt = mc["t_kernel"]
        self.register_buffer("A", Ahat)
        self.imp = nn.Parameter(torch.ones_like(Ahat))  # learnable edge importance
        self.conv = nn.Conv2d(c_in, Ahat.shape[0] * c_out, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(c_out), nn.ReLU(), nn.Conv2d(c_out, c_out, (kt, 1), (stride, 1), (kt // 2, 0)),
                                 nn.BatchNorm2d(c_out), nn.Dropout(mc["dropout"]))
        self.res = _residual(c_in, c_out, stride, residual)

    def forward(self, h):  # [B,C,T,V]
        B, _, T, Vn = h.shape
        y = torch.einsum("bkctv,kwv->bctw", self.conv(h).view(B, self.A.shape[0], -1, T, Vn), self.A * self.imp)
        y = self.tcn(y)
        return F.relu(y if self.res is None else y + self.res(h))


class DecoupleGC(nn.Module):
    """Cheng 2020: a separate learnable A_k for each of `groups` channel groups; BN + residual → ReLU."""

    def __init__(self, c_in, c_out, Ahat, groups):
        super().__init__()
        assert c_out % groups == 0, (c_out, groups)
        self.K, self.G = Ahat.shape[0], groups
        self.A = nn.Parameter(Ahat[:, None].repeat(1, groups, 1, 1).clone())  # [K,G,V,V]
        self.lin, self.bn0, self.bn = nn.Conv2d(c_in, self.K * c_out, 1), nn.BatchNorm2d(self.K * c_out), nn.BatchNorm2d(c_out)
        self.down = _residual(c_in, c_out, 1, True)

    def forward(self, h):
        B, _, T, Vn = h.shape
        y = self.bn0(self.lin(h)).view(B, self.K, self.G, -1, T, Vn)
        y = torch.einsum("bkgctv,kgwv->bgctw", y, self.A).reshape(B, -1, T, Vn)
        return F.relu(self.bn(y) + self.down(h))


class STC(nn.Module):
    """Shi 2020: spatial, temporal and channel attention, each y ← y·σ(·) + y."""

    def __init__(self, c, kt, ratio):
        super().__init__()
        ks = V if V % 2 else V - 1
        self.sa, self.ta = nn.Conv1d(c, 1, ks, padding=ks // 2), nn.Conv1d(c, 1, kt, padding=kt // 2)
        self.fc1, self.fc2 = nn.Linear(c, c // ratio), nn.Linear(c // ratio, c)

    def forward(self, y):  # [B,C,T,V]
        y = y * torch.sigmoid(self.sa(y.mean(2)))[:, :, None] + y
        y = y * torch.sigmoid(self.ta(y.mean(3)))[..., None] + y
        return y * torch.sigmoid(self.fc2(F.relu(self.fc1(y.mean((2, 3))))))[..., None, None] + y


def drop_graph(h: torch.Tensor, keep: float, A01: torch.Tensor, block_t: int) -> torch.Tensor:
    """DropGraph (Cheng 2020): drops a node with its neighbours (A01 — adjacency with self-loops) and a frame block of length
    block_t; drop-seed probability ∝ mean |h| of node/frame; scaling as in DropBlock."""
    def scale(x, m):
        return x * m * (m.numel() / m.sum().clamp_min(1))

    a = h.detach().abs()
    s = a.mean((1, 2))                                                        # [B,V]
    s = s / s.sum(1, keepdim=True).clamp_min(1e-6) * s.shape[1]
    seed = torch.bernoulli((s * (1 - keep) / (1 + 1.92)).clamp(max=1))
    h = scale(h, (1 - (seed @ A01 > 1e-3).to(h.dtype))[:, None, None, :])
    t = a.mean((1, 3))                                                        # [B,T]
    t = t / t.sum(1, keepdim=True).clamp_min(1e-6) * t.shape[1]
    seed = torch.bernoulli((t * (1 - keep) / block_t).clamp(max=1))
    blk = F.max_pool1d(seed[:, None], block_t, 1, block_t // 2)[:, 0]
    return scale(h, (1 - blk).to(h.dtype)[:, None, :, None])


class SLGCNBlock(nn.Module):
    """SAM-SLR SL-GCN: decoupled GC → STC → Conv(kt×1)-BN; DropGraph on the TC and residual outputs → ReLU."""

    def __init__(self, c_in, c_out, stride, Ahat, A01, mc, residual):
        super().__init__()
        kt = mc["t_kernel"]
        self.keep, self.block_t = mc["keep_prob"], mc["drop_block_t"]
        assert 0 < self.keep <= 1 and self.block_t % 2 == 1, (self.keep, self.block_t)
        self.register_buffer("A01", A01)
        self.gcn, self.att = DecoupleGC(c_in, c_out, Ahat, mc["groups"]), STC(c_out, kt, mc["stc_ratio"])
        self.tcn = nn.Sequential(nn.Conv2d(c_out, c_out, (kt, 1), (stride, 1), (kt // 2, 0)), nn.BatchNorm2d(c_out))
        self.res = _residual(c_in, c_out, stride, residual)

    def forward(self, h):
        d = (lambda u: drop_graph(u, self.keep, self.A01, self.block_t)) if self.training and self.keep < 1 else (lambda u: u)
        y = d(self.tcn(self.att(self.gcn(h))))
        return F.relu(y if self.res is None else y + d(self.res(h)))


class _GCN(_Base):
    """Shared GCN trunk on the 27 MPE nodes: data-BN → blocks mc["blocks"] = [[channels, stride], ...] → mean over (T, V)."""

    def __init__(self, mc, n_classes):
        super().__init__(mc["blocks"][-1][0], mc, n_classes)
        A01, Ahat = adjacency()
        A01 = torch.tensor(A01, dtype=torch.float32) + torch.eye(V)  # with self-loops, for DropGraph
        Ahat = torch.tensor(Ahat, dtype=torch.float32)
        self.register_buffer("nodes", torch.tensor(NODES))
        C = len(self.ch)
        self.data_bn = nn.BatchNorm1d(C * V)
        ch = [C] + [c for c, _ in mc["blocks"]]
        self.blocks = nn.Sequential(*(self.block(a, b, s, Ahat, A01, mc, i > 0)
                                      for i, (a, (b, s)) in enumerate(zip(ch, mc["blocks"]))))

    def encode(self, x, mask, aspect):
        X, _ = self.mpk_input(x, mask, aspect)
        J = X[:, :, self.nodes]                                                # [B,T,27,C]
        B, T, Vn, C = J.shape
        J = self.data_bn(J.permute(0, 2, 3, 1).reshape(B, Vn * C, T)).view(B, Vn, C, T).permute(0, 2, 3, 1)
        return (self.blocks(J).mean((2, 3)),)


class STGCN(_GCN):
    @staticmethod
    def block(a, b, s, Ahat, A01, mc, res):
        return STGCNBlock(a, b, s, Ahat, mc, res)


class SLGCN(_GCN):
    @staticmethod
    def block(a, b, s, Ahat, A01, mc, res):
        return SLGCNBlock(a, b, s, Ahat, A01, mc, res)


REGISTRY = {"bilstm_attn": BiLSTMAttn, "transformer_cls": TransformerCLS, "mlp_mean": MLPMean,
            "stgcn": STGCN, "slgcn": SLGCN}


def build(mc: dict, n_classes: dict[str, int]) -> nn.Module:
    return REGISTRY[mc["arch"]](mc, n_classes)
