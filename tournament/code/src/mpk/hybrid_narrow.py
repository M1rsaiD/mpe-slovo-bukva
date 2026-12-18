"""M12-2, поправка 0052 (M12_2_prereg.md): «узкий гибрид» — как SLGCNHybrid (части, внимание, без rest_mlp, та же голова),
но стеки частей — их блоки TCN_GCN_unit SAM-SLR без изменений с шириной mc["widths"] = (c1, c2, c3) вместо их
(64, 128, 256): ёмкость ≈ ориг. SL-GCN. Новый модуль (hybrid.py не меняется — его читают идущие прогоны M12-2).
Регистрация — register() в точке входа scripts/m12_2n_train.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import baselines
from .hybrid import PART_NODES, SLGCNHybrid, _CudaToCpu, _their_path


class NarrowStack(nn.Module):
    """Их Model.__init__ (decouple_gcn_attn) без fc: data_bn → l1–l10 их TCN_GCN_unit, ширины (c1, c2, c3), шаг 2 в l5, l8."""

    def __init__(self, n_nodes, graph, graph_args, groups, block_size, widths, in_channels=3):
        super().__init__()
        _their_path()
        from model.decouple_gcn_attn import TCN_GCN_unit, bn_init, import_class  # их код
        A = import_class(graph)(**graph_args).A
        a, b, c = widths
        U = lambda i, o, **k: TCN_GCN_unit(i, o, A, groups, n_nodes, block_size, **k)  # noqa: E731
        self.data_bn = nn.BatchNorm1d(in_channels * n_nodes)
        self.l1, self.l2, self.l3, self.l4 = U(in_channels, a, residual=False), U(a, a), U(a, a), U(a, a)
        self.l5, self.l6, self.l7 = U(a, b, stride=2), U(b, b), U(b, b)
        self.l8, self.l9, self.l10 = U(b, c, stride=2), U(c, c), U(c, c)
        bn_init(self.data_bn, 1)


def narrow_stack(mc: dict, n_nodes: int, graph: str, graph_args: dict) -> nn.Module:
    args = (n_nodes, graph, graph_args, mc["groups"], mc["block_size"], tuple(mc["widths"]))
    if torch.cuda.is_available():
        return NarrowStack(*args).cpu()
    with _CudaToCpu():
        return NarrowStack(*args).cpu()


class SLGCNHybridNarrow(SLGCNHybrid):
    def __init__(self, mc: dict, n_classes: dict[str, int]):
        assert mc["layout"] == "parts" and not mc["rest_mlp"], "узкий — только ★-вариант (части, без rest_mlp)"
        super().__init__(mc, n_classes)
        self.nets = nn.ModuleList(narrow_stack(mc, len(n), "mpk.hybrid.PartGraph", {"labeling_mode": "spatial", "part": i})
                                  for i, n in enumerate(PART_NODES))
        self.proj = nn.ModuleList(nn.Linear(mc["widths"][2], mc["d_model"]) for _ in PART_NODES)


def register() -> None:
    from .hybrid import register as reg_wide
    reg_wide()
    baselines.REGISTRY.setdefault("slgcn_hybrid_narrow", SLGCNHybridNarrow)
