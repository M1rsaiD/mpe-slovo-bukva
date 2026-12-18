"""Extraction of MediaPipe Holistic Landmarker landmarks from one record (SPEC.md, section 5.2).

Array layout: ``layout.py``. The ``xyz`` coordinates are measured in the frame fed to the model:
with ``unmirror=True`` this is the frame flipped back, i.e. the non-mirrored frame of the signer.
"""
from __future__ import annotations

import dataclasses
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import layout as L
from .video import VideoInfo, _timestamps_usable, iter_frames, monotonic_timestamps, probe, read_timestamps


@dataclass(frozen=True)
class HolisticParams:
    """Holistic Landmarker thresholds; defaults = MediaPipe defaults.

    Warning (checked 22.10.2026, mediapipe 1.1.1): the pose and hand thresholds do not act according to their
    names — e.g. ``min_pose_detection_confidence=1.0`` removes the hands, not the pose,
    ``min_hand_landmarks_confidence=1.0`` removes all parts, ``min_pose_landmarks_confidence=1.0`` has no
    effect. With the defaults (all 0.5) the permutation does not matter; do not change thresholds
    individually without a separate check.
    """

    min_face_detection_confidence: float = 0.5
    min_face_suppression_threshold: float = 0.5
    min_face_landmarks_confidence: float = 0.5
    min_pose_detection_confidence: float = 0.5
    min_pose_suppression_threshold: float = 0.5
    min_pose_landmarks_confidence: float = 0.5
    min_hand_landmarks_confidence: float = 0.5

    def __post_init__(self) -> None:
        # MediaPipe does not range-check every threshold (some values > 1 are silently accepted)
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"HolisticParams.{f.name}: expected a number from 0 to 1, got {v!r}")


@dataclass
class ExtractResult:
    """Landmarks of one record. Shapes: ``xyz [T,553,3]``, ``world [T,75,3]``, ``pose_vis/pose_pres [T,33]``,
    ``present [T,4]`` (bool), ``t_ms [T]`` (float64), ``ts_mp [T]`` (int64). Missing part — NaN."""

    xyz: np.ndarray
    world: np.ndarray
    pose_vis: np.ndarray
    pose_pres: np.ndarray
    present: np.ndarray
    t_ms: np.ndarray
    ts_mp: np.ndarray
    info: VideoInfo
    n_decoded: int
    decode_errors: int
    seconds: float
    ts_source: str = "container"  # container | fps_fallback | fixed_fps:<rate>


def empty_arrays(t: int) -> dict[str, np.ndarray]:
    """Result arrays for ``t`` frames filled with "absence" (NaN, False, zeros for time)."""
    return {
        "xyz": np.full((t, L.N_POINTS, 3), np.nan, dtype=np.float32),
        "world": np.full((t, L.N_WORLD, 3), np.nan, dtype=np.float32),
        "pose_vis": np.full((t, L.N_POSE), np.nan, dtype=np.float32),
        "pose_pres": np.full((t, L.N_POSE), np.nan, dtype=np.float32),
        "present": np.zeros((t, len(L.PRESENT_COLUMNS)), dtype=bool),
        "t_ms": np.zeros(t, dtype=np.float64),
        "ts_mp": np.zeros(t, dtype=np.int64),
    }


def _num(v: Any) -> float:
    return float("nan") if v is None else float(v)


def _fill(dst: np.ndarray, block: slice, points: Sequence[Any]) -> None:
    """Write x, y, z of the points into rows ``dst[block]`` (extra points are dropped, missing ones are NaN)."""
    n = min(len(points), block.stop - block.start)
    if n:
        dst[block.start:block.start + n] = [(_num(p.x), _num(p.y), _num(p.z)) for p in points[:n]]


def _import_mediapipe() -> tuple[Any, Any, Any]:
    # Silence logs before the first mediapipe import (some C++ messages still go to stderr)
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    # mediapipe pulls sounddevice → PortAudio → JACK (pipewire-jack): RLIMIT_RTTIME=0 and SIGKILL of the process.
    # E0 needs no audio; mediapipe handles ImportError itself.
    sys.modules.setdefault("sounddevice", None)
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    return mp, BaseOptions, vision


def extract_clip(
    video_path: str | Path,
    model_path: str | Path,
    unmirror: bool,
    params: HolisticParams = HolisticParams(),
    max_frames: int | None = None,
    ts_fps_override: float | None = None,
) -> ExtractResult:
    """Extract Holistic landmarks from all frames of a record (or the first ``max_frames``).

    Order: container parameters (``VideoOpenError`` if the video does not open) → first pass
    over timestamps → ``monotonic_timestamps`` → a new ``HolisticLandmarker`` in VIDEO mode →
    second pass with detection → explicit close of the landmarker. A record without frames gives T=0
    and arrays of the required shapes (the model is not loaded in that case).

    Frames whose size differs from the first frame are skipped and counted
    in ``decode_errors`` together with frames that could not be decoded.

    ``ts_fps_override`` — MediaPipe timestamp step at a given rate (``i·1000/fps``) instead of the container
    timestamps. In VIDEO mode MediaPipe uses the time between frames, so the landmarks depend on the
    time scale (check 22.10.2026: identical frames at 30 and 10 fps — discrepancy up to 25 px
    at width 1000). The parameter is for sensitivity analysis; the time-scale source is in ``ts_source``.
    """
    t0 = time.perf_counter()
    if max_frames is not None and max_frames < 0:
        raise ValueError(f"max_frames must be ≥ 0, got {max_frames}")
    info = probe(video_path)
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe model file not found: {model_path}")

    # Pass 1: container timestamps of all frames → strictly increasing timestamps for MediaPipe
    t_first = read_timestamps(video_path, max_frames)
    if ts_fps_override is not None:
        if not float(ts_fps_override) > 0:
            raise ValueError(f"ts_fps_override must be > 0, got {ts_fps_override}")
        fps = float(ts_fps_override)
        ts_all = monotonic_timestamps(np.arange(t_first.size) * 1000.0 / fps, fps)
        ts_source = f"fixed_fps:{fps:g}"
    else:
        ts_all = monotonic_timestamps(t_first, info.fps_container)
        fps = info.fps_container if info.fps_container > 0 else 30.0
        ts_source = "container" if t_first.size == 0 or _timestamps_usable(np.asarray(t_first, dtype=np.float64)) else "fps_fallback"
    step = max(1, int(round(1000.0 / fps)))

    rows_xyz: list[np.ndarray] = []
    rows_world: list[np.ndarray] = []
    rows_vis: list[np.ndarray] = []
    rows_pres: list[np.ndarray] = []
    rows_present: list[np.ndarray] = []
    t_list: list[float] = []
    ts_list: list[int] = []
    decode_errors = 0
    frame_shape: tuple[int, ...] | None = None

    if t_first.size > 0:
        mp, BaseOptions, vision = _import_mediapipe()
        opts = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=params.min_face_detection_confidence,
            min_face_suppression_threshold=params.min_face_suppression_threshold,
            min_face_landmarks_confidence=params.min_face_landmarks_confidence,
            min_pose_detection_confidence=params.min_pose_detection_confidence,
            min_pose_suppression_threshold=params.min_pose_suppression_threshold,
            min_pose_landmarks_confidence=params.min_pose_landmarks_confidence,
            min_hand_landmarks_confidence=params.min_hand_landmarks_confidence,
            output_face_blendshapes=False,
            output_segmentation_mask=False,
        )
        stats: dict = {}
        # Pass 2: detection. The landmarker is closed explicitly (with) to avoid exceptions in __del__
        with vision.HolisticLandmarker.create_from_options(opts) as lm:
            frames = iter_frames(video_path, unmirror, stats)
            try:
                for idx, t_ms, rgb in frames:
                    if max_frames is not None and idx >= max_frames:
                        break
                    if frame_shape is None:
                        frame_shape = rgb.shape
                    elif rgb.shape != frame_shape:
                        decode_errors += 1  # one landmarker instance requires a constant frame size
                        continue
                    if idx < ts_all.size:
                        ts = int(ts_all[idx])
                    else:  # the second pass gave more frames than the first (should not happen)
                        ts = (ts_list[-1] + step) if ts_list else 0
                    if ts_list and ts <= ts_list[-1]:
                        ts = ts_list[-1] + 1
                    res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

                    xyz = np.full((L.N_POINTS, 3), np.nan, dtype=np.float32)
                    world = np.full((L.N_WORLD, 3), np.nan, dtype=np.float32)
                    vis = np.full(L.N_POSE, np.nan, dtype=np.float32)
                    pres = np.full(L.N_POSE, np.nan, dtype=np.float32)
                    present = np.zeros(len(L.PRESENT_COLUMNS), dtype=bool)

                    pose = res.pose_landmarks or []
                    lh = res.left_hand_landmarks or []
                    rh = res.right_hand_landmarks or []
                    face = res.face_landmarks or []
                    if pose:
                        present[L.P_POSE] = True
                        _fill(xyz, L.POSE, pose)
                        _fill(world, L.POSE, res.pose_world_landmarks or [])
                        n = min(len(pose), L.N_POSE)
                        vis[:n] = [_num(p.visibility) for p in pose[:n]]
                        pres[:n] = [_num(p.presence) for p in pose[:n]]
                    if lh:
                        present[L.P_LEFT_HAND] = True
                        _fill(xyz, L.LEFT_HAND, lh)
                        _fill(world, L.LEFT_HAND, res.left_hand_world_landmarks or [])
                    if rh:
                        present[L.P_RIGHT_HAND] = True
                        _fill(xyz, L.RIGHT_HAND, rh)
                        _fill(world, L.RIGHT_HAND, res.right_hand_world_landmarks or [])
                    if face:
                        present[L.P_FACE] = True
                        _fill(xyz, L.FACE, face)

                    rows_xyz.append(xyz)
                    rows_world.append(world)
                    rows_vis.append(vis)
                    rows_pres.append(pres)
                    rows_present.append(present)
                    t_list.append(float(t_ms))
                    ts_list.append(ts)
            finally:
                frames.close()  # releases VideoCapture also on early exit
        decode_errors += int(stats.get("decode_errors", 0))

    t = len(rows_xyz)
    if t:
        arrays = {
            "xyz": np.stack(rows_xyz),
            "world": np.stack(rows_world),
            "pose_vis": np.stack(rows_vis),
            "pose_pres": np.stack(rows_pres),
            "present": np.stack(rows_present),
            "t_ms": np.asarray(t_list, dtype=np.float64),
            "ts_mp": np.asarray(ts_list, dtype=np.int64),
        }
    else:
        arrays = empty_arrays(0)

    # The actual size of the decoded frame is more reliable than the header
    if frame_shape is not None and (frame_shape[1], frame_shape[0]) != (info.width, info.height):
        info = dataclasses.replace(info, width=int(frame_shape[1]), height=int(frame_shape[0]))

    return ExtractResult(
        **arrays,
        info=info,
        n_decoded=t,
        decode_errors=decode_errors,
        seconds=time.perf_counter() - t0,
        ts_source=ts_source,
    )
