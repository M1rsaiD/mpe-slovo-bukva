"""Базовые линии «E1-финиш» (SPEC_MPK §0, §6) и трансформер E1 для моста M2 — с тем же интерфейсом, что MPK:
forward(x, mask, aspect, dataset) → {"z", "logits", "e", "emb_logits"} (+ "part_logits": [] при обучении),
encode(...) → (z,), embed(z); подходят к mpk.train.infer, model.param_counts и model.Deploy без изменений.
Все величины — из конфига (cfg["model"]); архитектура — по ключу mc["arch"] (REGISTRY), вход — mc["input"]:
  "mpk" — 85 точек, нормировка Н2 (model.normalize), каналы mc["in_channels"] из [x_т, y_т, x_к, y_к, m, c];
  "e1"  — 67 точек x, y в нормировке E1 [B,T,67,2] + маска [B,T,3] (только transformer_cls; aspect не нужен).
Головы (логиты, вложение, прототипы) — как у MPK, поэтому рецепт обучения общий; токенов частей нет → part_logits пуст.

Источники (собственные реализации, чужой код не копировался):
  bilstm_attn, transformer_cls, mlp_mean — E1.6, раздел «Базовые модели» paper/main.tex (UzSL-Dataset);
  stgcn — Yan, Xiong, Lin. Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI 2018
          (arXiv:1801.07455): 10 блоков ГС+ВС, data-BN, обучаемая важность рёбер, глобальное среднее;
  slgcn — Jiang et al. Skeleton Aware Multi-modal Sign Language Recognition (SAM-SLR). CVPRW 2021 (arXiv:2103.08833):
          развязанная ГС (Cheng et al., Decoupling GCN with DropGraph, ECCV 2020), STC-внимание (Shi et al.,
          MS-AAGCN, TIP 2020), DropGraph; только поток «суставы» (многопотоковый ансамбль — отдельными прогонами).
Граф обеих ГСС — 27 узлов МПК с дальними рёбрами и 3 разбиениями (model.adjacency, симметричная нормировка), чтобы
отличалась только архитектура. Отличия от оригиналов: ST-GCN нормирует A_k как D^-1 A, Cheng — перенормирует
обучаемую A на каждом шаге; здесь A_k = Â_k из model.adjacency, обучаемая A без перенормировки.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from uzsign_e1.model import SignTransformer

from .model import NODES, V, _masked_softmax, adjacency, normalize


def frame_mask(mask: torch.Tensor) -> torch.Tensor:
    """[B,T,P] → [B,T]: кадр с хотя бы одной частью; пустой клип — все кадры (как MPK.encode)."""
    fm = mask.to(torch.float32).amax(2)
    return torch.where(fm.sum(1, keepdim=True) > 0, fm, torch.ones_like(fm))


class _Base(nn.Module):
    """Головы как у MPK (heads, emb, protos — те же имена, для model.param_counts) + вход Н2."""

    def __init__(self, D: int, mc: dict, n_classes: dict[str, int]):
        super().__init__()
        assert mc["input"] in ("mpk", "e1"), mc["input"]
        if mc["input"] == "mpk":
            self.eps, self.clip, self.ch = mc["eps"], mc["clip"], list(mc["in_channels"])
            assert self.ch and set(self.ch) <= set(range(6)), self.ch
        else:
            assert isinstance(self, TransformerCLS), f"вход E1 есть только у transformer_cls, не у {mc['arch']}"
        self.heads = nn.ModuleDict({k: nn.Linear(D, n) for k, n in n_classes.items()})
        self.emb = nn.Linear(D, mc["emb_dim"])
        self.protos = nn.ParameterDict({k: nn.Parameter(torch.randn(n, mc["emb_dim"])) for k, n in n_classes.items()})
        self.part_heads = nn.ModuleDict()
        self.emb_scale = mc["emb_scale"]

    def mpk_input(self, x, mask, aspect) -> tuple[torch.Tensor, torch.Tensor]:
        """→ признаки [B,T,85,C], маска кадров [B,T]."""
        return normalize(x, mask, aspect, self.eps, self.clip)[..., self.ch], frame_mask(mask)

    def embed(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb(z), dim=-1)

    def forward(self, x, mask, aspect, dataset) -> dict | list[dict]:
        """dataset: имя головы → dict; или ((имя, n), ...) — куски разных наборов подряд (как MPK.forward, §3.7; M11P)."""
        z = self.encode(x, mask, aspect)[0]
        if not isinstance(dataset, str):
            outs, a = [], 0
            for name, n in dataset:
                outs.append(self._heads(z[a:a + n], name))
                a += n
            assert a == len(z), (a, len(z))
            return outs
        return self._heads(z, dataset)

    def _heads(self, z, dataset: str) -> dict:
        e = self.embed(z)
        out = {"z": z, "logits": self.heads[dataset](z), "e": e,
               "emb_logits": self.emb_scale * e @ F.normalize(self.protos[dataset], dim=-1).t()}
        if self.training:
            out["part_logits"] = []  # β·Σ по пустому списку = 0
        return out


class BiLSTMAttn(_Base):
    """E1.6: 2-слойный BiLSTM (hidden на направление) + аддитивное внимание по кадрам."""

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
    """Трансформер E1 (uzsign_e1 SignTransformer, pre-norm + CLS) на входе E1 или МПК.
    E1.6: n_layers 2, heads 4, d_model 256; мост M2: гиперпараметры E1 (configs/base.yaml E1), меняется только вход."""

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
    """E1.6, нижняя граница: среднее по кадрам → FC + ReLU → (вторая FC — голова логитов)."""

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
    """Yan 2018: ГС Σ_k (Â_k ⊙ M_k) H W_k → BN-ReLU-Conv(kt×1)-BN-Dropout + остаток → ReLU."""

    def __init__(self, c_in, c_out, stride, Ahat, mc, residual):
        super().__init__()
        kt = mc["t_kernel"]
        self.register_buffer("A", Ahat)
        self.imp = nn.Parameter(torch.ones_like(Ahat))  # обучаемая важность рёбер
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
    """Cheng 2020: своя обучаемая A_k на каждую из `groups` групп каналов; BN + остаток → ReLU."""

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
    """Shi 2020: пространственное, временное и канальное внимание, каждое y ← y·σ(·) + y."""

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
    """DropGraph (Cheng 2020): выброс узла вместе с соседями (A01 — смежность с петлями) и блока кадров длины
    block_t; вероятность затравки ∝ средней |h| узла/кадра; масштаб — как в DropBlock."""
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
    """SAM-SLR SL-GCN: развязанная ГС → STC → Conv(kt×1)-BN; DropGraph на выходе ВС и остатка → ReLU."""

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
    """Общий корпус ГСС на 27 узлах МПК: data-BN → блоки mc["blocks"] = [[каналы, шаг], ...] → среднее по (T, V)."""

    def __init__(self, mc, n_classes):
        super().__init__(mc["blocks"][-1][0], mc, n_classes)
        A01, Ahat = adjacency()
        A01 = torch.tensor(A01, dtype=torch.float32) + torch.eye(V)  # с петлями — для DropGraph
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


class SLGCNOrig(_Base):
    """M11-Г2: оригинальный код SL-GCN SAM-SLR (github.com/jackyjsy/CVPR21Chal-SLR @ de6c53a6, клон
    ~/uzsign/external/sam-slr, не копируется) — их model.decouple_gcn_attn.Model на графе scripts/m11_samslr/mpk27.py,
    в нашем цикле обучения (наш рецепт). Вход приводится к их формату, как scripts/m11_samslr/build_data.py + их
    Feeder(normalization): x, y — пиксели кадра 512×512 (вписан по длинной стороне), score = присутствие части, точки нет —
    (0, 0, 0); затем x, y минус среднее по окну у носа (узел 0, как у них — у всех точек). Их fc заменён на Identity:
    классификатор и вложение — головы _Base (как у всех моделей нашего рецепта). DropGraph: keep_prob линейно от 1 до
    keep_rate за долю keep_ramp бюджета шагов (у них — за 100 из 250 эпох), счётчик — прямые проходы при обучении
    (поэтому train.compile: false)."""

    def __init__(self, mc, n_classes):
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        for d in (Path.home() / "uzsign/external/sam-slr/SL-GCN", root / "scripts/m11_samslr"):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        from model.decouple_gcn_attn import Model  # их код
        from .model import NODE_PART, PART_MASK_COL
        self.feat = mc.get("feat", "orig")  # M12-1: "orig" — их 3 канала (как Г2-2); "mpk6" — наши 6 признаков Н2
        assert self.feat in ("orig", "mpk6"), self.feat
        super().__init__(256, {**mc, "input": "mpk", "in_channels": list(range(6)) if self.feat == "mpk6" else [0],
                               "eps": 1e-3, "clip": 10.0}, n_classes)
        self.net = Model(num_class=1, num_point=27, num_person=1, groups=mc["groups"], block_size=mc["block_size"],
                         graph="mpk27.Graph", graph_args={"labeling_mode": "spatial"},
                         in_channels=6 if self.feat == "mpk6" else 3).cpu()  # у них device='cuda' в коде
        self.net.fc = nn.Identity()
        self.register_buffer("nodes", torch.tensor(NODES))
        self.register_buffer("node_col", torch.tensor([PART_MASK_COL[p] for p in NODE_PART]))
        self.keep_rate, self.ramp, self.n_fwd = mc["keep_rate"], mc["keep_ramp_steps"], 0

    def layer_groups(self) -> list[list]:
        """M11P: группы для послойной разморозки (§4) сверху вниз — пары блоков их Model (5 групп, как у A1)."""
        n = self.net
        return [[n.l10, n.l9], [n.l8, n.l7], [n.l6, n.l5], [n.l4, n.l3], [n.l2, n.l1, n.data_bn]]

    def encode(self, x, mask, aspect):
        if self.training:
            self.n_fwd += 1
            keep = 1.0 - (1.0 - self.keep_rate) * min(1.0, self.n_fwd / self.ramp)
        else:
            keep = 1.0
        if self.feat == "mpk6":  # M12-1 (B): Н2 [x_т, y_т, x_к, y_к, m, c] на 27 узлах, их центрирование не нужно
            X = normalize(x, mask, aspect, self.eps, self.clip)[:, :, self.nodes]
            return (self.net(X.permute(0, 3, 1, 2)[..., None].float(), keep),)
        xy = x[:, :, self.nodes, :2]                                            # [B,T,27,2] доли кадра
        ok = (xy != 0).any(-1, keepdim=True).to(xy.dtype)
        wh = torch.stack([torch.clamp(1 / aspect, max=1.0), torch.clamp(aspect, max=1.0)], -1) * 512.0  # [B,2]
        p = (256.0 + (xy - 0.5) * wh[:, None, None]) * ok
        p = p - p[:, :, :1].mean(1, keepdim=True)                               # их Feeder: normalization (нос, по окну)
        sc = mask[:, :, self.node_col].to(xy.dtype)[..., None]                  # [B,T,27,1]
        return (self.net(torch.cat([p, sc], -1).permute(0, 3, 1, 2)[..., None].float(), keep),)


class STGCNOrig(_Base):
    """M11-Г3-2: оригинальный код ST-GCN (Yan et al., AAAI 2018; github.com/yysijie/st-gcn @ 221c0e15, клон
    ~/uzsign/external/st-gcn, не копируется) — их net.st_gcn.Model (edge_importance_weighting, dropout 0, как в их
    kinetics-skeleton/train.yaml) на графе 'mpk27' (scripts/m11_stgcn/stgcn_mpk.py), их инициализация weights_init
    (processor/recognition.py), в нашем цикле обучения (наш рецепт). Вход — как scripts/m11_stgcn/build_data.py: x, y — доли
    кадра минус 0,5, score = присутствие части, точка не найдена — (0, 0, 0). Их fcn → Identity: классификатор и вложение —
    головы _Base (как у всех моделей нашего рецепта)."""

    def __init__(self, mc, n_classes):
        import sys
        from pathlib import Path
        d = str(Path(__file__).resolve().parents[2] / "scripts/m11_stgcn")
        if d not in sys.path:
            sys.path.insert(0, d)
        import stgcn_mpk  # noqa: F401  (пути, подмены, граф mpk27)
        from net.st_gcn import Model  # их код
        from processor.recognition import weights_init
        from .model import NODE_PART, PART_MASK_COL
        self.feat = mc.get("feat", "orig")  # M12-1: "orig" — их 3 канала (как Г3-2); "mpk6" — наши 6 признаков Н2
        assert self.feat in ("orig", "mpk6"), self.feat
        super().__init__(256, {**mc, "input": "mpk", "in_channels": list(range(6)) if self.feat == "mpk6" else [0],
                               "eps": 1e-3, "clip": 10.0}, n_classes)
        self.net = Model(in_channels=6 if self.feat == "mpk6" else 3, num_class=1, edge_importance_weighting=True,
                         graph_args={"layout": "mpk27", "strategy": "spatial"})
        self.net.apply(weights_init)
        self.net.fcn = nn.Identity()
        self.register_buffer("nodes", torch.tensor(NODES))
        self.register_buffer("node_col", torch.tensor([PART_MASK_COL[p] for p in NODE_PART]))

    def layer_groups(self) -> list[list]:
        """Турнир (перенос, общий рецепт): группы для послойной разморозки (§4) сверху вниз — пары их блоков st_gcn
        вместе с их edge_importance, data_bn — в нижней (5 групп, как у SLGCNOrig и A1)."""
        b, e = self.net.st_gcn_networks, self.net.edge_importance
        g = [[b[i], b[i - 1], e[i], e[i - 1]] for i in (9, 7, 5, 3, 1)]
        return g[:-1] + [g[-1] + [self.net.data_bn]]

    def encode(self, x, mask, aspect):
        if self.feat == "mpk6":  # M12-1 (B): Н2 [x_т, y_т, x_к, y_к, m, c] на 27 узлах
            X = normalize(x, mask, aspect, self.eps, self.clip)[:, :, self.nodes]
            return (self.net(X.permute(0, 3, 1, 2)[..., None].float()),)
        xy = x[:, :, self.nodes, :2]                                            # [B,T,27,2] доли кадра
        sc = mask[:, :, self.node_col].to(xy.dtype)[..., None]                  # [B,T,27,1]
        p = (xy - 0.5) * sc                                                     # их Feeder_kinetics: centralization
        return (self.net(torch.cat([p, sc], -1).permute(0, 3, 1, 2)[..., None].float()),)


REGISTRY = {"bilstm_attn": BiLSTMAttn, "transformer_cls": TransformerCLS, "mlp_mean": MLPMean,
            "stgcn": STGCN, "slgcn": SLGCN, "slgcn_orig": SLGCNOrig,
            "stgcn_orig": STGCNOrig}


def build(mc: dict, n_classes: dict[str, int]) -> nn.Module:
    return REGISTRY[mc["arch"]](mc, n_classes)
