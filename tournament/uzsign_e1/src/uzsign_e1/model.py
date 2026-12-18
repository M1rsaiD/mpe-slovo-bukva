"""Модель по ключевым точкам: трансформер-энкодер с CLS-токеном (SPEC_E1.md, раздел 5)."""
from __future__ import annotations

import torch
from torch import nn

from .data import N_POINTS


class SignTransformer(nn.Module):
    def __init__(self, n_classes: int, T_fix: int, d_model: int, n_layers: int, n_heads: int,
                 d_ff: int, dropout: float) -> None:
        super().__init__()
        self.inp = nn.Linear(N_POINTS * 2 + 3, d_model)  # x, y всех точек + маска (поза, левая, правая)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, T_fix + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        # pre-norm: финальный LayerNorm после последнего слоя
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_classes)  # имя "head" исключается в init_from

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """x [B,T_fix,67,2], m [B,T_fix,3] bool → логиты [B,n_classes]."""
        B, T = x.shape[:2]
        assert x.shape == (B, T, N_POINTS, 2) and m.shape == (B, T, 3), (x.shape, m.shape)
        assert T + 1 == self.pos.shape[1], (T, self.pos.shape)
        h = self.inp(torch.cat([x.flatten(2), m.to(x.dtype)], -1))
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1) + self.pos
        return self.head(self.encoder(h)[:, 0])
