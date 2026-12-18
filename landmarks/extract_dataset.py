"""Extract MediaPipe Holistic landmarks for Slovo or Bukva into the layout read by `python -m mpk.data build`.

    python landmarks/extract_dataset.py --dataset bukva --data-root /path/to/bukva --out data/e0/e0_bukva \
        --model models/holistic_landmarker.task --workers 16

`--data-root` holds the official `annotations.csv` (tab-separated: attachment_id, user_id, text, ..., train) and the
videos `<attachment_id>.<ext>` anywhere below it. Per-frame extraction is the code used for the paper (`e0lm/`, the E0
stage, mediapipe 1.1.1, HolisticLandmarker in VIDEO mode, default thresholds 0.5, no unmirroring: Slovo and Bukva are
not mirrored). Output:
    <out>/landmarks/<signer_id>/<sample_id>.npz   xyz [T,553,3], present [T,4], pose_vis [T,33], meta (JSON)
    <out>/manifest.csv, <out>/index.jsonl, <out>/run_extract.json
Finished clips are skipped, so the run can be resumed. MediaPipe telemetry can slow extraction down; running without
network (e.g. `unshare -rn python ...` on Linux) avoids it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from pathlib import Path

import numpy as np

from e0lm.extract import extract_clip

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/"
             "holistic_landmarker.task")
MODEL_SHA256 = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def read_annotations(path: Path, dataset: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out = []
    for r in rows:
        flag = r["train"].strip().lower()
        assert flag in ("true", "false"), f"unexpected train flag {r['train']!r}"
        out.append({"dataset": dataset, "sample_id": r["attachment_id"].strip(), "signer_id": r["user_id"].strip(),
                    "gloss": r["text"].strip(), "split": "train" if flag == "true" else "test"})
    ids = [r["sample_id"] for r in out]
    assert len(ids) == len(set(ids)), "duplicate attachment_id"
    for s in ids + [r["signer_id"] for r in out]:
        assert s and "/" not in s and "\\" not in s and s not in (".", ".."), f"unsafe id {s!r}"
    return out


def _one(task: dict) -> dict:
    out = Path(task["npz"])
    res = extract_clip(task["video"], task["model"], unmirror=False)
    meta = {"sample_id": task["sample_id"], "signer_id": task["signer_id"], "dataset": task["dataset"],
            "video_relpath": task["video_relpath"], "unmirror": False, "model_sha256": task["model_sha256"],
            "width": int(res.info.width), "height": int(res.info.height), "fps_container": float(res.info.fps_container),
            "n_frames_decoded": int(res.n_decoded), "decode_errors": int(res.decode_errors), "ts_source": res.ts_source,
            "mediapipe_version": metadata.version("mediapipe")}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), xyz=res.xyz.astype(np.float32),
                            present=res.present.astype(bool), pose_vis=res.pose_vis.astype(np.float32))
    os.replace(tmp, out)
    return {"sample_id": task["sample_id"], "n_frames": int(res.n_decoded)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["slovo", "bukva"])
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path, help=f"holistic_landmarker.task ({MODEL_URL})")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None, help="first N clips only (smoke test)")
    a = ap.parse_args(argv)
    with open(a.model, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == MODEL_SHA256, f"model sha256 {sha} != {MODEL_SHA256} (a different 'latest' model was published?)"
    rows = read_annotations(a.data_root / "annotations.csv", a.dataset)[:a.limit]
    videos = {}
    for p in a.data_root.rglob("*"):
        if p.suffix.lower() in VIDEO_EXT and p.is_file():
            assert p.stem not in videos, f"two videos for {p.stem}"
            videos[p.stem] = p
    a.out.mkdir(parents=True, exist_ok=True)
    tasks, index = [], []
    for r in rows:
        v = videos.get(r["sample_id"])
        r["video_relpath"] = str(v.relative_to(a.data_root)) if v else ""
        npz = Path("landmarks") / r["signer_id"] / f"{r['sample_id']}.npz"
        index.append({"sample_id": r["sample_id"], "signer_id": r["signer_id"], "video_relpath": r["video_relpath"],
                      "npz_relpath": str(npz), "status": "ok"})
        if v and not (a.out / npz).is_file():
            tasks.append({**r, "video": str(v), "npz": str(a.out / npz), "model": str(a.model), "model_sha256": sha})
    print(f"{len(rows)} annotated, {sum(bool(r['video_relpath']) for r in rows)} videos found, {len(tasks)} to extract")
    with ProcessPoolExecutor(a.workers) as pool:
        for i, res in enumerate(pool.map(_one, tasks, chunksize=4), 1):
            if i % 200 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)
    with open(a.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["dataset", "sample_id", "signer_id", "gloss", "split", "video_relpath"])
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "index.jsonl", "w", encoding="utf-8") as f:
        for r in index:
            if (a.out / r["npz_relpath"]).is_file():
                f.write(json.dumps(r) + "\n")
    (a.out / "run_extract.json").write_text(json.dumps({"config": {"data_root": str(a.data_root.resolve()),
                                                                   "dataset": a.dataset, "model_sha256": sha}}, indent=1))


if __name__ == "__main__":
    main()
