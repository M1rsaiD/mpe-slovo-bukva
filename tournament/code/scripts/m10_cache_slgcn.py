"""M10-4 ★ на оригинальном SL-GCN: кэш вывода (логиты, z — вход головы) 33 LOSO-прогонов SL-GCN на корпусе УзЖЯ
(uzsign_ai_v2/runs/M12_slgcn_loso/<фолд>/seed<k>, reports ../uzsign_ai_v2/reports/M12_slgcn_loso_prereg.md).
Тот же код, что для A1 (scripts/m10_cache.one: окна mpk.train.infer, ЦП float32, сверка top-1 теста с metrics.json),
формат читает m10.load(). Выход: uzsign_ai_v2/runs/M10/cache/V2/uzsl_loso_sb_ft_slgcn_orig/<фолд>_seed<k>.npz.

CUDA_VISIBLE_DEVICES= python scripts/m10_cache_slgcn.py [--threads 16]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m10_cache  # noqa: E402  (ставит CUDA_VISIBLE_DEVICES="" до torch)

from torch.overrides import TorchFunctionMode  # noqa: E402

UZ = m10_cache.ROOT.parent / "uzsign_ai_v2"


class CudaToCpu(TorchFunctionMode):
    """Их decouple_gcn_attn создаёт параметры с device='cuda' — без ГП переносим на ЦП (как mpk.hybrid._CudaToCpu)."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if str(kwargs.get("device", "")).startswith("cuda"):
            kwargs = {**kwargs, "device": "cpu"}
        return func(*args, **kwargs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    m10_cache.torch.set_num_threads(a.threads)
    runs = sorted(UZ.glob("runs/M12_slgcn_loso/*/seed[012]"))
    assert len(runs) == 33 and all((r / "best.pt").is_file() for r in runs), len(runs)
    for rd in runs:
        with CudaToCpu():
            p = m10_cache.one(rd.resolve(), UZ / "runs/M10/cache")
        assert "slgcn_orig" in str(p), p  # не в кэш A1
