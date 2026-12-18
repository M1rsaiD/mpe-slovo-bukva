"""M9.4 (SPEC_MPK 12.2, 12.5 item 6): robustness of input H2 — inference only on finished A1 and A2 checkpoints (no training).

PYTHONPATH=src python scripts/m94_robust.py
Grid 3 × 3: hand dropout p ∈ {0; 0.25; 0.5} × noise σ ∈ {0; 0.01; 0.02} of the frame width.
- Dropout: in round(p·T) random frames of the evaluation window the leading hand of the record is removed — the one found in more
  frames of the record [lo, hi) (on a tie — the right one): 21 points → 0 (x, y, c) and hand mask → 0, like a MediaPipe miss.
- Noise: Gaussian on present points (coordinates ≠ 0): x += σ·N(0, 1), y += (σ / aspect)·N(0, 1), aspect = H / W.
- Randomness is per record (sha1 sample_id) and shared by all models and conditions: dropout frames are nested (p = 0.25 ⊂
  0.5), noise is the same N(0, 1) multiplied by σ.
Output: runs/M9/m94/p<p>_s<σ>/<model>/<dataset>/<fold>/seed<k>/predictions.csv (mpk.train format); finished ones are skipped.
Tables — scripts/m9_tables.py.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m8_tables import a1, g  # noqa: E402
from mpk import augment, train  # noqa: E402
from mpk.model import build_model  # noqa: E402

OUT = ROOT / "runs/M9/m94"
PS, SIGMAS = (0.0, 0.25, 0.5), (0.0, 0.01, 0.02)
HANDS = {1: slice(6, 27), 2: slice(27, 48)}  # present column → hand points (left, right)


def models() -> dict:
    return {("A1", ds): a1(ds) for ds in ("slovo", "bukva")} | \
           {("A2", ds): g("M8", f"m85_{ds}_a1_bez_grafa") for ds in ("slovo", "bukva")}


def cond_name(p: float, s: float) -> str:
    return f"p{p:g}_s{s:g}"


def noise_plan(sid: str, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Order of dropout frames [T] and N(0, 1) [T,85,2] of a record — identical for all models and conditions."""
    rng = np.random.default_rng(int(hashlib.sha1(sid.encode()).hexdigest()[:16], 16))
    return rng.permutation(T), rng.standard_normal((T, 85, 2)).astype(np.float32)


def corrupt(x, pres, aspect, order, z, dom, p, s):
    """x [B,T,85,3], pres [B,T,4], aspect [B]; order [B,T], z [B,T,85,2], dom [B] (1 | 2) → distorted copies."""
    x, pres = x.clone(), pres.clone()
    B, T = x.shape[:2]
    k = round(p * T)
    if k:
        drop = torch.zeros(B, T, dtype=torch.bool, device=x.device)
        drop.scatter_(1, order[:, :k], True)
        for h, sl in HANDS.items():
            m = drop & (dom == h)[:, None]
            x[:, :, sl] *= (~m)[..., None, None]
            pres[..., h] *= ~m
    if s:
        has = ((x[..., 0] != 0) | (x[..., 1] != 0)).float()
        x[..., 0] += s * z[..., 0] * has
        x[..., 1] += (s / aspect)[:, None, None] * z[..., 1] * has
    return x, pres


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = skipped = 0
    for (mname, ds), runs in models().items():
        assert runs, (mname, ds)
        for fold in sorted({r["fold"] for r in runs}):
            rs = [r for r in runs if r["fold"] == fold]
            todo = [r for r in rs if not all((OUT / cond_name(p, s) / mname / ds / fold / f"seed{r['seed']}" /
                                              "predictions.csv").is_file() for p in PS for s in SIGMAS)]
            skipped += len(rs) - len(todo)
            if not todo:
                continue
            cfg = {**todo[0]["metrics"]["config"]}
            assert cfg["dominant"]["mode"] == "none" and not cfg["model"].get("use_z", False), cfg["dominant"]
            dc = cfg["data"]
            S = train.prepare_set(ds, dc, cfg, dev, cfg["train"].get("merge_val", False))
            T, te = cfg["model"]["T"], S["tidx"]["test"]
            x0, pres0, asp = augment.batch(S["ds"], te, T, None, None)  # evaluation window, as in train.infer
            c = S["cache"]
            st, lo, hi = c["offsets"][:-1], c["lo"], c["hi"]
            ti = S["idx"]["test"]
            dom = torch.tensor([1 if c["present"][st[i] + lo[i]:st[i] + hi[i], 1].sum() > c["present"][st[i] + lo[i]:st[i] + hi[i], 2].sum()
                                else 2 for i in ti], device=dev)
            sids = [c["clips"][i]["sample_id"] for i in ti]
            plans = [noise_plan(s, T) for s in sids]
            order = torch.as_tensor(np.stack([o for o, _ in plans]), device=dev)
            z = torch.as_tensor(np.stack([n for _, n in plans]), device=dev)
            yt = S["y"][te]
            for r in todo:
                ck = torch.load(r["dir"] / "best.pt", map_location=dev)
                assert ck["labels"][ds] == S["labels"], (r["dir"], "fold labels do not match")
                mc = r["metrics"]["config"]["model"]
                model = build_model(mc, {ds: len(S["labels"])}).to(dev)
                model.load_state_dict(ck["model"])
                model.eval()
                for p in PS:
                    for s in SIGMAS:
                        out = OUT / cond_name(p, s) / mname / ds / fold / f"seed{r['seed']}"
                        if (out / "predictions.csv").is_file():
                            continue
                        lg = []
                        for a in range(0, len(te), 1024):
                            b = slice(a, a + 1024)
                            xx, pp = corrupt(x0[b], pres0[b], asp[b], order[b], z[b], dom[b], p, s)
                            with train._autocast(dev):
                                lg.append(model(xx, pp, asp[b], ds)["logits"].float())
                        top5 = torch.cat(lg).topk(5, 1).indices.tolist()
                        out.mkdir(parents=True, exist_ok=True)
                        tmp = out / "predictions.csv.tmp"
                        with open(tmp, "w", newline="") as f:
                            w = csv.writer(f)
                            w.writerow(["dataset", "sample_id", "signer_id", "gloss", "pred", "correct", "top5"])
                            for i, p5, yy in zip(ti, top5, yt.tolist()):
                                cl = c["clips"][i]
                                w.writerow([ds, cl["sample_id"], cl["signer_id"], cl["gloss"], S["labels"][p5[0]],
                                            int(p5[0] == yy), "|".join(S["labels"][k] for k in p5)])
                        tmp.rename(out / "predictions.csv")
                        (out / "source.json").write_text(json.dumps({"checkpoint": str(r["dir"] / "best.pt"), "p": p,
                                                                     "sigma": s, "hand": "dominant_by_frames"}))
                        done += 1
            print(f"{mname} {ds} {fold}: {len(todo)} points", flush=True)
    print(f"M9.4: wrote {done} predictions; grid points done beforehand {skipped}")


if __name__ == "__main__":
    main()
