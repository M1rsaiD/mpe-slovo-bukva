"""Utilities of the earlier E1 keypoint baseline, vendored verbatim (same behaviour) so that this repository is
self-contained: config loading, LR schedule, signer bootstrap, file hash, dominant-hand rule, official split rule,
67-point flip permutation and the E1 Transformer baseline (pre-norm encoder with a CLS token)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

# ---------- E1 input: 67 points = pose 0-24, left hand 33-53, right hand 54-74 of the E0 xyz array ----------
N_POINTS = 67
BLOCKS = (slice(0, 25), slice(25, 46), slice(46, 67))  # pose, left hand, right hand within the 67 points
POSE_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24))  # left<->right pose points
FLIP_PERM = np.arange(N_POINTS)  # point permutation under horizontal flip
for _a, _b in POSE_PAIRS:
    FLIP_PERM[[_a, _b]] = _b, _a
FLIP_PERM[BLOCKS[1]], FLIP_PERM[BLOCKS[2]] = np.arange(46, 67), np.arange(25, 46)


def detect_dominant(n_left: int, n_right: int, ratio: float) -> str:
    """Dominant hand from the number of frames with a detected left/right hand: one >= ratio x other, else unclear."""
    assert ratio > 1, ratio
    if n_left + n_right == 0:
        return "unclear"
    return "left" if n_left >= ratio * n_right else "right" if n_right >= ratio * n_left else "unclear"


def _fold(cache, part_of) -> dict[str, list[str]]:
    fold = {"train": [], "val": [], "test": []}
    for c in cache.clips:
        p = part_of(c)
        if p is not None:
            fold[p].append(c["sample_id"])
    return fold


def split_official(cache, frac_val: float, seed: int) -> dict:
    """Official train/test; val = a fraction of the signers of the official train part."""
    assert {c["split"] for c in cache.clips} == {"train", "test"}
    train_s = sorted({c["signer_id"] for c in cache.clips if c["split"] == "train"})
    val_s = set(np.random.default_rng(seed).permutation(train_s)[:round(frac_val * len(train_s))].tolist())
    return {"main": _fold(cache, lambda c: "test" if c["split"] == "test"
                          else "val" if c["signer_id"] in val_s else "train")}


# ---------- training-loop utilities ----------

def lr_factor(step: int, warmup: int, total: int) -> float:
    """LR multiplier for 0-based step: linear warm-up, then cosine to 0 at step total."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def signer_bootstrap(correct: np.ndarray, signers: np.ndarray, n_boot: int, ci: float,
                     rng: np.random.Generator) -> dict:
    """Macro top-1 over signers and a bootstrap CI that resamples signers with replacement."""
    assert correct.shape == signers.shape and correct.dtype == bool, (correct.shape, signers.shape)
    ids = sorted(set(signers.tolist()))
    acc = np.array([correct[signers == s].mean() for s in ids])
    boot = acc[rng.integers(0, len(acc), (n_boot, len(acc)))].mean(1)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, (1 + ci) / 2])
    return {"mean": float(acc.mean()), "ci_low": float(lo), "ci_high": float(hi), "ci": ci,
            "n_bootstrap": n_boot, "n_signers": len(ids), "per_signer": dict(zip(ids, acc.tolist()))}


def sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def merge(base: dict, over: dict) -> dict:
    """over on top of base; a nested key absent from base is an error (typo in an override)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            assert set(v) <= set(base[k]), f"keys {sorted(set(v) - set(base[k]))} are not in base {k}"
            out[k] = merge(base[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    """YAML config; key `base` is a path to the base config relative to this file."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" not in cfg:
        return cfg
    return merge(load_config(path.parent / cfg.pop("base")), cfg)


# ---------- E1 Transformer baseline ----------

class SignTransformer(nn.Module):
    def __init__(self, n_classes: int, T_fix: int, d_model: int, n_layers: int, n_heads: int,
                 d_ff: int, dropout: float) -> None:
        super().__init__()
        self.inp = nn.Linear(N_POINTS * 2 + 3, d_model)  # x, y of all points + mask (pose, left, right)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, T_fix + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_classes)  # the name "head" is excluded in init_from

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """x [B,T_fix,67,2], m [B,T_fix,3] bool -> logits [B,n_classes]."""
        B, T = x.shape[:2]
        assert x.shape == (B, T, N_POINTS, 2) and m.shape == (B, T, 3), (x.shape, m.shape)
        assert T + 1 == self.pos.shape[1], (T, self.pos.shape)
        h = self.inp(torch.cat([x.flatten(2), m.to(x.dtype)], -1))
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1) + self.pos
        return self.head(self.encoder(h)[:, 0])


# ---------- E1 normalization (reference for tests of the E1 input view) ----------
POINT_IDX = np.r_[0:25, 33:75]  # indices of the 67 points in the E0 xyz array [T,553,3]
L_SHOULDER, R_SHOULDER = 11, 12


def normalize_clip(xyz: np.ndarray, present: np.ndarray, width: int, height: int
                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """xyz [T,553,3] (frame fractions, NaN = missing) -> frames [T,67,2] in shoulder widths from the shoulder centre,
    mask [T,3]. Centre and scale are medians over frames with a pose. None if no frame has a pose."""
    assert xyz.ndim == 3 and xyz.shape[1:] == (553, 3) and present.shape == (len(xyz), 4), (xyz.shape, present.shape)
    xy = xyz[:, POINT_IDX, :2].astype(np.float64) * np.array([width, height], np.float64)  # pixels
    mask = present[:, :3].copy()
    pose = xy[mask[:, 0]]
    if len(pose) == 0:
        return None
    center = np.median((pose[:, L_SHOULDER] + pose[:, R_SHOULDER]) / 2, axis=0)
    scale = np.median(np.linalg.norm(pose[:, L_SHOULDER] - pose[:, R_SHOULDER], axis=1))
    assert np.isfinite(center).all() and scale > 0, (center, scale)
    frames = (xy - center) / scale
    for j, s in enumerate(BLOCKS):
        assert np.array_equal(np.isfinite(frames[:, s]).all((1, 2)), mask[:, j]), f"NaN != present, block {j}"
    return np.where(np.isfinite(frames), frames, 0.0).astype(np.float32), mask


def canonicalize(frames: np.ndarray, mask: np.ndarray, dominant: str) -> tuple[np.ndarray, np.ndarray]:
    """Map to a right dominant hand: for "left", x -> -x and swap pose sides, hands and mask columns."""
    assert frames.ndim == 3 and frames.shape[1:] == (N_POINTS, 2) and mask.shape == (len(frames), 3)
    if dominant in ("right", "unclear"):
        return frames, mask
    if dominant != "left":
        raise ValueError(f"dominant={dominant!r}")
    return frames[:, FLIP_PERM] * np.array([-1, 1], frames.dtype), mask[:, [0, 2, 1]]
