"""M11 А: готовые видеомодели авторов Slovo на полном официальном тесте (5 100 записей). Протокол — M11_prereg.md, разд. А.2.

PYTHONPATH=~/uzsign/external/ort_gpu LD_LIBRARY_PATH=<nvidia/cu13/lib>:<nvidia/cudnn/lib> \
  python scripts/m11_slovo_video.py --models mvit32-2 --variants P0 R1 R2 [--workers 12]
Выход: runs/M11/video/<модель>/<вариант>/predictions.csv (+ metrics.json); готовые (metrics.json) пропускаются.
P0 — главный (ворота): letterbox 224, поле 114 (slovo demo.py:191–226), RGB, mean/std (config_example.yaml),
     окно MMAction2 SampleFrames(clip_len=T, frame_interval=I, num_clips=1, test_mode=True), out_of_bound_opt по умолчанию
     'loop' (mmaction/datasets/transforms/loading.py). R1 — то же, 'repeat_last' (выбран по тесту в E1.2 — справочно).
R2 — препроцессинг из статьи (resize по большей стороне до 300, поле до 300×300, центральный кроп 224), окно P0 — справочно.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "uzsign_e1" / "src"))
from uzsign_e1.eval_mvit import CLASSES  # constants.classes авторов (1001, '---' = no_event), проверено assert там же  # noqa: E402

SLOVO = ROOT.parent / "datasets/slovo/slovo"
PRE = ROOT.parent / "UZSignCollector_v2-20261022T123317Z-1-001/UZSignCollector_v2/pretrained"
MODELS = {"mvit32-2": ("mvit32-2.onnx", 32, 2), "mvit48-2": ("mvit48-2.pt", 48, 2), "resnet32-2": ("resnet32-2.pt", 32, 2)}
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
PAD = 114
OUT = ROOT / "runs/M11/video"


def sample_frames(n: int, T: int, I: int, oob: str) -> np.ndarray:
    """MMAction2 SampleFrames, test_mode=True, num_clips=1, без target_fps: смещение max(n − ((T−1)·I+1), 0) // 2."""
    span = (T - 1) * I + 1
    inds = max(n - span, 0) // 2 + np.arange(T) * I
    if oob == "loop":
        return np.mod(inds, n)
    safe = inds < n  # repeat_last: за концом — последний попавший в запись индекс окна
    return np.where(safe, inds, (inds * safe).max())


def letterbox(im: np.ndarray, size: int) -> np.ndarray:
    """slovo demo.py Runner.resize: по длинной стороне, INTER_LINEAR, поле PAD."""
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(im, int(round(dh - 0.1)), int(round(dh + 0.1)), int(round(dw - 0.1)), int(round(dw + 0.1)),
                            cv2.BORDER_CONSTANT, value=(PAD,) * 3)
    assert im.shape == (size, size, 3), im.shape
    return im


def paper_crop(im: np.ndarray) -> np.ndarray:
    """Статья, «Data Pre-processing»: resize по большей стороне до 300, поле до 300×300, (тест) центральный кроп 224."""
    return letterbox(im, 300)[38:262, 38:262]


def load(job: tuple) -> tuple:
    """Видео → {(T, I, вариант): uint8 [T, 224, 224, 3]}, число кадров, время декодирования+предобработки, с."""
    path, keys = job
    t0 = time.perf_counter()
    for _ in range(3):  # 02.11: разовый пустой декод под нагрузкой (файл цел, 40 кадров) — повтор
        cap = cv2.VideoCapture(str(path))
        raw = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if raw:
            break
    assert raw, path
    n, lb, pc, out = len(raw), {}, {}, {}
    for T, I, v in keys:
        inds = sample_frames(n, T, I, "repeat_last" if v == "R1" else "loop")
        if v == "R2":
            out[(T, I, v)] = np.stack([pc.setdefault(i, paper_crop(raw[i])) for i in inds])
        else:
            out[(T, I, v)] = np.stack([lb.setdefault(i, letterbox(raw[i], 224)) for i in inds])
    return path.stem, n, out, time.perf_counter() - t0


def runner(name: str):
    """Модель → функция uint8 [T,224,224,3] → вероятности [1001] (выход моделей авторов — уже softmax, проверено)."""
    f, T, I = MODELS[name]
    if f.endswith(".onnx"):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        s = ort.InferenceSession(str(PRE / f), so, providers=["CUDAExecutionProvider"])
        assert s.get_providers()[0] == "CUDAExecutionProvider"
        inp = s.get_inputs()[0].name
        return lambda x: s.run(None, {inp: x})[0][0]
    import torch
    m = torch.jit.load(str(PRE / f), map_location="cuda").eval()

    def run(x):
        with torch.no_grad():
            return m(torch.from_numpy(x).cuda())[0].float().cpu().numpy()
    return run


def to_input(u8: np.ndarray) -> np.ndarray:
    """[T,H,W,3] uint8 → [1,1,3,T,H,W] float32, (x − mean)/std — как demo.py add_frame + Recognition.run."""
    return ((u8.astype(np.float32) - MEAN) / STD).transpose(3, 0, 1, 2)[None, None].copy()


def bounded(ex, jobs: list, depth: int):
    """ex.map по порядку, но не больше depth задач в работе (иначе готовые клипы копятся в памяти)."""
    from collections import deque
    q, it = deque(), iter(jobs)
    for j in it:
        q.append(ex.submit(load, j))
        if len(q) >= depth:
            break
    while q:
        yield q.popleft().result()
        j = next(it, None)
        if j is not None:
            q.append(ex.submit(load, j))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(MODELS), required=True)
    ap.add_argument("--variants", nargs="+", choices=["P0", "R1", "R2"], default=["P0"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", type=int, help="проверка кода на N записях TRAIN (не тест), вывод в runs/M11/video_smoke")
    a = ap.parse_args()
    global OUT
    if a.smoke:
        OUT = ROOT / "runs/M11/video_smoke"
    todo = [(m, v) for m in a.models for v in a.variants if not (OUT / m / v / "metrics.json").is_file()]
    if not todo:
        print("всё готово")
        return
    with open(SLOVO / "annotations.csv", newline="") as f:
        ann = {r["attachment_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    if a.smoke:
        videos = sorted((SLOVO / "train").glob("*.mp4"))[:a.smoke]
    else:
        videos = sorted((SLOVO / "test").glob("*.mp4"))
        assert len(videos) == 5100 and all(ann[p.stem]["train"] == "False" for p in videos), len(videos)
    label = {c: i for i, c in enumerate(CLASSES)} | {"no_event": CLASSES.index("---")}
    run = {m: runner(m) for m in {m for m, _ in todo}}
    keys = sorted({(MODELS[m][1], MODELS[m][2], v) for m, v in todo})
    rows = {mv: [] for mv in todo}
    dec = []
    t_start = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (sid, n, clips, dt) in enumerate(bounded(ex, [(p, keys) for p in videos], 4 * a.workers)):
            dec.append(dt)
            r = ann[sid]
            y = label[r["text"]]
            for m, v in todo:
                p = run[m](to_input(clips[(MODELS[m][1], MODELS[m][2], v)]))
                top5 = np.argsort(-p)[:5]
                rows[(m, v)].append({"dataset": "slovo", "sample_id": sid, "signer_id": r["user_id"], "gloss": r["text"],
                                     "pred": "no_event" if top5[0] == label["no_event"] else CLASSES[top5[0]],
                                     "correct": int(top5[0] == y), "correct5": int(y in top5), "n_frames": n,
                                     "p_pred": f"{p[top5[0]]:.6f}",
                                     "top5": "|".join("no_event" if i == label["no_event"] else CLASSES[i] for i in top5)})
            if (k + 1) % (500 if not a.smoke else 5) == 0:
                print(f"{k + 1}/{len(videos)} {time.time() - t_start:.0f} с " + " ".join(
                    f"{m}/{v} {np.mean([q['correct'] for q in rows[(m, v)]]):.4f}" for m, v in todo), flush=True)
    for (m, v), rr in rows.items():
        o = OUT / m / v
        o.mkdir(parents=True, exist_ok=True)
        with open(o / "predictions.csv.tmp", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        (o / "predictions.csv.tmp").rename(o / "predictions.csv")
        (o / "metrics.json").write_text(json.dumps({
            "model": MODELS[m][0], "variant": v, "n_clips": len(rr), "top1": float(np.mean([q["correct"] for q in rr])),
            "top5": float(np.mean([q["correct5"] for q in rr])),
            "decode_preprocess_s_mean_per_video_in_worker": float(np.mean(dec)), "workers": a.workers,
            "decoder": f"OpenCV {cv2.__version__} (у авторов в MMAction2 — Decord; отличие записано в M11_prereg.md)"},
            ensure_ascii=False, indent=2))
        print(m, v, json.loads((o / "metrics.json").read_text())["top1"], flush=True)


if __name__ == "__main__":
    main()
