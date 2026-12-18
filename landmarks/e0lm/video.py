"""Video reading via OpenCV: container parameters, frames, timestamps (SPEC.md, section 5.1).

Checked for the OpenCV 5.0.0 build (FFMPEG backend): ``CAP_PROP_POS_MSEC`` right after ``read()``/``grab()``
returns the presentation time of the CURRENT (just read) frame relative to the stream start
(first frame = 0 ms), including H.264 with B-frames, non-zero ``start_time`` and variable frame rate.
``CAP_PROP_POS_FRAMES`` then already points to the next frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

DEFAULT_FPS = 30.0  # rate for the fallback time scale if the container does not report its own


class VideoOpenError(RuntimeError):
    """The video could not be opened with ``cv2.VideoCapture`` (no file, empty or corrupt file)."""

    def __init__(self, path: str | Path, reason: str = "") -> None:
        self.path = str(path)
        msg = f"Could not open video: {self.path}"
        if reason:
            msg += f" ({reason})"
        super().__init__(msg)


@dataclass(frozen=True)
class VideoInfo:
    """Video parameters from the container header (without decoding all frames)."""

    path: str
    width: int
    height: int
    fps_container: float
    n_frames_header: int
    fourcc: str
    duration_header_s: float | None


def _fourcc_str(code: float) -> str:
    """FOURCC code from ``CAP_PROP_FOURCC`` → 4-character string (non-printable → ``?``)."""
    try:
        n = int(code)
    except (TypeError, ValueError, OverflowError):
        return ""
    if n <= 0:
        return ""
    chars = [(n >> (8 * i)) & 0xFF for i in range(4)]
    return "".join(chr(c) if 32 <= c < 127 else "?" for c in chars)


def _open(path: str | Path) -> cv2.VideoCapture:
    """Open a video for reading; on failure — ``VideoOpenError``."""
    p = Path(path)
    if not p.is_file():
        raise VideoOpenError(p, "file not found")
    if p.stat().st_size == 0:
        raise VideoOpenError(p, "file is empty")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise VideoOpenError(p, "OpenCV did not open the container")
    return cap


def _info_from_capture(path: str | Path, cap: cv2.VideoCapture) -> VideoInfo:
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps < 0:
        fps = 0.0
    n_hdr_f = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_hdr = int(round(n_hdr_f)) if math.isfinite(n_hdr_f) and n_hdr_f > 0 else 0
    # OpenCV has no "duration" property: estimate from the header as frame count / rate
    duration = n_hdr / fps if (n_hdr > 0 and fps > 0) else None
    return VideoInfo(
        path=str(path),
        width=width,
        height=height,
        fps_container=fps,
        n_frames_header=n_hdr,
        fourcc=_fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
        duration_header_s=duration,
    )


def probe(path: str | Path) -> VideoInfo:
    """Read video parameters from the container header without decoding frames.

    Width and height as reported by OpenCV (including the rotation from metadata, which OpenCV
    applies to frames by default). ``n_frames_header`` is the container estimate and may differ
    from the number of actually decodable frames.
    """
    cap = _open(path)
    try:
        return _info_from_capture(path, cap)
    finally:
        cap.release()


def iter_frames(
    path: str | Path,
    unmirror: bool,
    stats: dict | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Decode video frames sequentially.

    Yields tuples ``(frame number, t_ms, frame)``: the number is the frame index in the stream (from zero),
    ``t_ms`` is ``CAP_PROP_POS_MSEC`` right after grabbing the frame, i.e. the time of the CURRENT frame
    (see the module docstring), the frame is RGB ``uint8`` of shape ``[H, W, 3]``, contiguous in memory.
    With ``unmirror=True`` the frame is flipped horizontally (``cv2.flip(frame, 1)``).

    The video is opened immediately on call: if it does not open, ``VideoOpenError`` is raised
    before iteration starts. The optional dict ``stats`` is filled with the counters
    ``n_grabbed`` (frames grabbed) and ``decode_errors`` (frame grabbed but not decoded into
    an image; such frames are skipped and their numbers are absent from the output).
    """
    cap = _open(path)
    if stats is not None:
        stats["n_grabbed"] = 0
        stats["decode_errors"] = 0
    return _frames(cap, unmirror, stats)


def _frames(cap: cv2.VideoCapture, unmirror: bool, stats: dict | None) -> Iterator[tuple[int, float, np.ndarray]]:
    idx = -1
    try:
        while cap.grab():
            idx += 1
            t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if stats is not None:
                stats["n_grabbed"] = idx + 1
            ok, frame = cap.retrieve()
            if not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
                if stats is not None:
                    stats["decode_errors"] += 1
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if unmirror:
                rgb = cv2.flip(rgb, 1)
            yield idx, t_ms, np.ascontiguousarray(rgb)
    finally:
        cap.release()


def read_timestamps(path: str | Path, max_frames: int | None = None) -> np.ndarray:
    """``CAP_PROP_POS_MSEC`` timestamps of all frames without converting them to images (float64).

    Used in ``extract_clip`` for the first pass: the ``monotonic_timestamps`` rule needs
    the whole sequence at once, and keeping all frames in memory is expensive. ``grab()`` decodes the frame
    but does not convert it to BGR, so this pass is noticeably cheaper than the main one.
    """
    cap = _open(path)
    out: list[float] = []
    try:
        while (max_frames is None or len(out) < max_frames) and cap.grab():
            out.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
    finally:
        cap.release()
    return np.asarray(out, dtype=np.float64)


def _timestamps_usable(t: np.ndarray) -> bool:
    """Are the container timestamps usable: finite, non-negative, increasing overall, non-zero after the first."""
    if t.size == 0:
        return True
    if not np.all(np.isfinite(t)) or np.any(t < 0):
        return False
    if t.size == 1:
        return True
    if np.all(t[1:] == 0):
        return False
    return bool(t[-1] > t[0])


def monotonic_timestamps(t_ms: Sequence[float], fps: float) -> np.ndarray:
    """Strictly increasing integer timestamps (ms) for ``HolisticLandmarker.detect_for_video``.

    If the container timestamps are unusable (some are non-finite or negative, the last is not greater
    than the first, all after the first are zeros), a uniform scale ``i * 1000 / fps`` is built
    (30 is used if ``fps <= 0`` or NaN). Then ``ts[i] = max(round(ts[i]), ts[i-1] + 1)``:
    repeats and local rollbacks (e.g. after rounding) are shifted minimally.
    Returns ``int64`` of shape ``[T]``.
    """
    t = np.asarray(t_ms, dtype=np.float64).reshape(-1)
    n = t.size
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if not _timestamps_usable(t):
        f = float(fps) if fps is not None else float("nan")
        if not math.isfinite(f) or f <= 0:
            f = DEFAULT_FPS
        t = np.arange(n, dtype=np.float64) * (1000.0 / f)
    r = np.rint(t).astype(np.int64)
    out = np.empty(n, dtype=np.int64)
    prev = None
    for i in range(n):
        v = int(r[i])
        if prev is not None and v <= prev:
            v = prev + 1
        out[i] = v
        prev = v
    return out
