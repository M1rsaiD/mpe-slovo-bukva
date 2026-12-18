"""M12-2 (reports/M12_2_prereg.md): гибрид — оригинальные блоки SL-GCN SAM-SLR по частям тела → токены частей → слияние
→ голова МПК (Conformer A1). Новый модуль: общие файлы не меняются; модель добавляется в mpk.baselines.REGISTRY вызовом
register() (точка входа — scripts/m12_2_train.py), поведение прочих моделей прежнее.

Их код (github.com/jackyjsy/CVPR21Chal-SLR @ de6c53a6, клон ~/uzsign/external/sam-slr, не копируется):
model.decouple_gcn_attn.Model (10 блоков TCN_GCN_unit: развязанная ГС, STC-внимание, DropGraph; data_bn) — без изменений,
кроме fc → Identity; их forward повторён до усреднения по (T, V) (`their_maps`, проверка равенства — tests/test_hybrid.py).
Вход — их 3 канала, ровно как SLGCNOrig (feat: orig): x, y в пикселях 512 × 512 минус среднее носа по окну, score —
присутствие части (итог M12-1: вход B у SL-GCN на Slovo хуже → оба плеча ★ на их 3 каналах).

mc["layout"]:
  parts — 4 части МПК в порядке токенов A1 (левая кисть 10, правая 10, тело 4, лицо 3 = 27 узлов mpk27); у каждой части
          свой их Model на подграфе части (рёбра mpk27 внутри части; дальние рёбра — между частями — выпадают);
          токен части на кадр = Linear(256 → D)(среднее по узлам части) + вложение типа;
  whole — контроль: один их Model на всех 27 узлах (как SLGCNOrig) → токен кадра = среднее по 27 узлам → та же голова.
mc["fusion_op"]: attention — fuse_k/fuse_q A1 (softmax по присутствующим частям); concat — конкатенация токенов →
  Linear(n·D → D), как SignSeek (arXiv 2609.03695), без маски частей.
mc["rest_mlp"]: true — + MLP остальных 58 точек части (как A1: 11/11/2/34 точки, те же 3 канала) к токену (справочно).
Их блоки 5 и 8 — шаг 2 по времени: токены идут на T' = ⌈T/4⌉ (T 32 → 8) отсчётах; маска частей — max по окну.
Голова — как A1 (MPK): позиции, tconv, Conformer, пул вниманием, головы классов/вложения/прототипы, головы частей.
DropGraph — как SLGCNOrig: keep линейно 1 → keep_rate за keep_ramp_steps прямых проходов при обучении (train.compile: false).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from . import baselines
from .data import POINT_PART
from .model import MPK, NODE_PART, NODES, PART_MASK_COL, REST, ConformerLayer, _masked_softmax

PART_NODES = [[v for v in range(len(NODES)) if NODE_PART[v] == i] for i in range(4)]  # лк, пк, тело, лицо (как A1)
NOSE85 = NODES[0]


def _their_path() -> None:
    root = Path(__file__).resolve().parents[2]
    for d in (Path.home() / "uzsign/external/sam-slr/SL-GCN", root / "scripts/m11_samslr"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))


class _CudaToCpu(TorchFunctionMode):
    """Их код создаёт часть тензоров с device='cuda'; без ГП (тесты на ЦП) — на ЦП. С ГП не включается."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if str(kwargs.get("device", "")).startswith("cuda"):
            kwargs = {**kwargs, "device": "cpu"}
        return func(*args, **kwargs)


class PartGraph:
    """Интерфейс их Graph (как scripts/m11_samslr/mpk27.Graph) на подграфе части `part` (номер токена)."""

    def __init__(self, labeling_mode="spatial", part=0):
        _their_path()
        import mpk27
        from graph import tools  # их graph/tools.py
        assert labeling_mode == "spatial"
        idx = {v: i for i, v in enumerate(PART_NODES[part])}
        n = len(idx)
        self.inward = [(idx[a], idx[b]) for a, b in mpk27.inward if a in idx and b in idx]
        self.outward = [(j, i) for i, j in self.inward]
        self.self_link = [(i, i) for i in range(n)]
        assert len(self.inward) >= n - 1, (part, self.inward)  # часть связна (у кисти — цикл ладони, 10 рёбер)
        self.A = tools.get_spatial_graph(n, self.self_link, self.inward, self.outward)
        self.num_node, self.neighbor = n, self.inward + self.outward


def their_model(mc: dict, n_nodes: int, graph: str, graph_args: dict) -> nn.Module:
    _their_path()
    from model.decouple_gcn_attn import Model  # их код
    if torch.cuda.is_available():
        net = Model(num_class=1, num_point=n_nodes, num_person=1, groups=mc["groups"], block_size=mc["block_size"],
                    graph=graph, graph_args=graph_args, in_channels=3)
    else:
        with _CudaToCpu():
            net = Model(num_class=1, num_point=n_nodes, num_person=1, groups=mc["groups"], block_size=mc["block_size"],
                        graph=graph, graph_args=graph_args, in_channels=3)
    net = net.cpu()
    net.fc = nn.Identity()
    return net


def their_maps(net: nn.Module, x: torch.Tensor, keep: float) -> torch.Tensor:
    """Их Model.forward до усреднения: x [N,C,T,V,1] → [N,256,T',V] (data_bn, l1–l6 с keep 1, l7–l10 с keep)."""
    N, C, T, Vn, M = x.size()
    x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * Vn * C, T)
    x = net.data_bn(x).view(N, M, Vn, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, Vn)
    for i, layer in enumerate((net.l1, net.l2, net.l3, net.l4, net.l5, net.l6, net.l7, net.l8, net.l9, net.l10)):
        x = layer(x, 1.0 if i < 6 else keep)
    return x


def their3(x: torch.Tensor, mask: torch.Tensor, aspect: torch.Tensor) -> torch.Tensor:
    """Их 3 канала на всех 85 точках [B,T,85,3] — как SLGCNOrig.encode (feat: orig); на узлах NODES совпадает с ним."""
    xy = x[..., :2]
    ok = (xy != 0).any(-1, keepdim=True).to(xy.dtype)
    wh = torch.stack([torch.clamp(1 / aspect, max=1.0), torch.clamp(aspect, max=1.0)], -1) * 512.0
    p = (256.0 + (xy - 0.5) * wh[:, None, None]) * ok
    p = p - p[:, :, NOSE85:NOSE85 + 1].mean(1, keepdim=True)
    sc = mask[:, :, torch.as_tensor(POINT_PART, device=x.device)].to(xy.dtype)[..., None]
    return torch.cat([p, sc], -1)


class SLGCNHybrid(nn.Module):
    forward, _heads, embed = MPK.forward, MPK._heads, MPK.embed  # те же головы и разбор наборов, что у A1

    def __init__(self, mc: dict, n_classes: dict[str, int]):
        super().__init__()
        D, self.eps = mc["d_model"], mc["eps"]
        self.layout, self.fusion_op, self.use_rest = mc["layout"], mc["fusion_op"], mc["rest_mlp"]
        assert self.layout in ("parts", "whole") and self.fusion_op in ("attention", "concat"), (self.layout, self.fusion_op)
        assert not (self.layout == "whole" and self.use_rest), "rest_mlp — только у частей"
        if self.layout == "parts":
            self.nets = nn.ModuleList(their_model(mc, len(n), "mpk.hybrid.PartGraph", {"labeling_mode": "spatial", "part": i})
                                      for i, n in enumerate(PART_NODES))
            sel = PART_NODES
            self.register_buffer("part_col", torch.tensor(PART_MASK_COL))
        else:
            self.nets = nn.ModuleList([their_model(mc, len(NODES), "mpk27.Graph", {"labeling_mode": "spatial"})])
            sel = [list(range(len(NODES)))]
            self.register_buffer("part_col", torch.tensor([0, 1, 2, 3]))  # один токен: маска — любая часть
        self.n_tok = len(sel)
        self.register_buffer("nodes", torch.tensor(NODES))
        for i, s in enumerate(sel):
            self.register_buffer(f"sel{i}", torch.tensor(s))
        self.proj = nn.ModuleList(nn.Linear(256, D) for _ in sel)
        if self.use_rest:
            for i, r in enumerate(REST):
                self.register_buffer(f"rest{i}", torch.tensor(r))
            self.rest_mlp = nn.ModuleList(nn.Sequential(nn.Linear(3 * len(r), D), nn.GELU(), nn.Linear(D, D)) for r in REST)
        self.part_emb = nn.Parameter(torch.randn(self.n_tok, D) * 0.02)
        if self.fusion_op == "attention":
            self.fuse_k, self.fuse_q = nn.Linear(D, D), nn.Parameter(torch.randn(D) * 0.02)
        else:
            self.fuse_lin = nn.Linear(self.n_tok * D, D)
        self.pos = nn.Parameter(torch.randn(mc["T"], D) * 0.02)
        self.tconv = nn.Conv1d(D, D, mc["tconv_k"], padding=mc["tconv_k"] // 2, groups=D)
        self.tbn = nn.BatchNorm1d(D)
        self.conformer = nn.ModuleList(ConformerLayer(D, mc["heads"], mc["ff_mult"], mc["conv_k"], mc["dropout"], "conformer")
                                       for _ in range(mc["n_layers"]))
        self.pool_w, self.pool_v = nn.Linear(D, D), nn.Linear(D, 1)
        self.heads = nn.ModuleDict({k: nn.Linear(D, n) for k, n in n_classes.items()})
        self.emb = nn.Linear(D, mc["emb_dim"])
        self.protos = nn.ParameterDict({k: nn.Parameter(torch.randn(n, mc["emb_dim"])) for k, n in n_classes.items()})
        self.part_heads = nn.ModuleDict({k: nn.ModuleList(nn.Linear(D, n) for _ in range(self.n_tok))
                                         for k, n in n_classes.items()})
        self.emb_scale = mc["emb_scale"]
        self.keep_rate, self.ramp, self.n_fwd = mc["keep_rate"], mc["keep_ramp_steps"], 0

    def encode(self, x, mask, aspect, t0=None):
        """→ z [B,D], токены [B,T',n_tok,D], маска токенов [B,T',n_tok], маска кадров [B,T'] (как MPK.encode)."""
        assert t0 is None, "окно samslr не поддержано"
        if self.training:
            self.n_fwd += 1
            keep = 1.0 - (1.0 - self.keep_rate) * min(1.0, self.n_fwd / self.ramp)
        else:
            keep = 1.0
        X = their3(x, mask, aspect).float()                                    # [B,T,85,3]
        J = X[:, :, self.nodes]                                                 # [B,T,27,3]
        toks = []
        for i, net in enumerate(self.nets):
            h = their_maps(net, J[:, :, getattr(self, f"sel{i}")].permute(0, 3, 1, 2)[..., None].contiguous(), keep)
            toks.append(self.proj[i](h.mean(3).transpose(1, 2)) + self.part_emb[i])  # [B,T',D]
        Tq = toks[0].shape[1]
        if self.use_rest:
            for i in range(self.n_tok):
                r = self.rest_mlp[i](X[:, :, getattr(self, f"rest{i}")].flatten(2))   # [B,T,D]
                toks[i] = toks[i] + F.adaptive_avg_pool1d(r.transpose(1, 2), Tq).transpose(1, 2)
        tok = torch.stack(toks, 2)                                              # [B,T',n_tok,D]
        pm = mask[:, :, self.part_col].to(tok.dtype)
        pm = pm if self.layout == "parts" else pm.amax(2, keepdim=True)
        pm = F.adaptive_max_pool1d(pm.transpose(1, 2), Tq).transpose(1, 2)     # [B,T',n_tok]
        if self.fusion_op == "attention":
            a = _masked_softmax(self.fuse_k(tok) @ self.fuse_q / math.sqrt(tok.shape[-1]), pm, 2)
            s = (a[..., None] * tok).sum(2)
        else:
            s = self.fuse_lin(tok.flatten(2))
        s = s + self.pos[:Tq]
        fm = pm.amax(2)
        fm = torch.where(fm.sum(1, keepdim=True) > 0, fm, torch.ones_like(fm))  # пустой клип — все кадры
        s = s + F.silu(self.tbn(self.tconv(s.transpose(1, 2)))).transpose(1, 2)
        bias = ((fm <= 0).to(s.dtype) * -1e4)[:, None, None, :]
        for layer in self.conformer:
            s = layer(s, bias)
        al = _masked_softmax(self.pool_v(torch.tanh(self.pool_w(s))).squeeze(-1), fm, 1)
        return (al[..., None] * s).sum(1), tok, pm, fm


def register() -> None:
    """Добавить модель в реестр (точки входа M12-2; при импорте — нет, чтобы не менять реестр в чужих тестах)."""
    baselines.REGISTRY.setdefault("slgcn_hybrid", SLGCNHybrid)
