"""Renderer-independent MP4 recording for v2 simulation frames."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from .backend import NewtonBackend
from .config import Config


class FFmpegFrameWriter:
    def __init__(self, output_path: str | Path, width: int = 640, height: int = 360, fps: int = 30):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required for video recording; install it with `sudo apt install ffmpeg`")
        self.width = width
        self.height = height
        self.fps = fps
        self._closed = False
        self._process = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s:v",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != (self.height, self.width):
            raise RuntimeError(f"Renderer returned {frame.shape}, expected {(self.height, self.width)}")
        if frame.dtype != np.uint8:
            raise RuntimeError(f"Renderer returned {frame.dtype}, expected uint8 RGB")
        try:
            self._process.stdin.write(frame.tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(f"ffmpeg stopped while writing {self.output_path}") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._process.stdin.close()
        except BrokenPipeError:
            pass
        error = self._process.stderr.read().decode("utf-8", errors="replace")
        code = self._process.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed for {self.output_path}: {error.strip()}")


class PushRecorder:
    def __init__(self, backend: NewtonBackend, cfg: Config, output_path: str | Path):
        self.backend = backend
        self.cfg = cfg
        self.writer = FFmpegFrameWriter(output_path)
        self._next_frame = 0.0
        self._closed = False

    def __call__(self, simulation_time: float) -> None:
        if simulation_time + 1e-9 < self._next_frame:
            return
        frame = self.backend.capture_rgb()
        if frame is not None:
            self.writer.write(frame)
        self._next_frame = simulation_time + 1.0 / self.writer.fps

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.writer.close()


def record_idle(backend: NewtonBackend, cfg: Config, output_path: str | Path, duration: float = 2.0) -> None:
    recorder = PushRecorder(backend, cfg, output_path)
    try:
        for index in range(max(1, int(duration * recorder.writer.fps))):
            recorder(index / recorder.writer.fps)
    finally:
        recorder.close()
