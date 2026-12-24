"""Lecture / écriture vidéo et conversion H.264 pour la lecture dans un navigateur."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def resize_max_width(frame: np.ndarray, max_width: int | None) -> np.ndarray:
    if not max_width or frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    return cv2.resize(frame, (max_width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def open_writer(path: str | Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Ouvre un VideoWriter MP4 (codec mp4v, disponible partout avec opencv-python)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"Impossible d'écrire la vidéo {path}")
    return writer


def video_info(path: str | Path, fallback_fps: float = 25.0) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Vidéo illisible : {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    info = {
        "fps": float(fps) if 1.0 <= fps <= 240.0 else float(fallback_fps),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duration_s"] = info["frames"] / info["fps"] if info["fps"] else 0.0
    return info


def read_frame(path: str | Path, index: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if index:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Impossible de lire l'image {index} de {path}")
    return frame


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def to_browser_mp4(path: str | Path) -> Path | None:
    """Convertit une vidéo mp4v en H.264 (lisible par Chrome/Firefox/Streamlit).
    Retourne le chemin du fichier converti (mis en cache à côté de l'original) ou None."""
    src = Path(path)
    dst = src.with_name(src.stem + "_h264.mp4")
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    exe = _ffmpeg_exe()
    if not exe:
        return None
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        return dst
    except Exception:
        return None
