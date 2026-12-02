"""Offscreen MP4 recording for one push, using MuJoCo + system ffmpeg."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import mujoco


class PushVideoRecorder:
    def __init__(self, model: mujoco.MjModel, output_path: str | Path, width: int = 640, height: int = 360, fps: int = 30):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required for video recording; install it with `sudo apt install ffmpeg`")
        self.fps = fps
        self._next_frame = 0.0
        self._closed = False
        self._renderer = mujoco.Renderer(model, height, width)
        self._camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self._camera)
        self._camera.lookat[:] = [0.35, 0.0, 0.05]
        self._camera.distance = 3.25
        self._camera.azimuth = -125.0
        self._camera.elevation = -28.0
        self._process = subprocess.Popen(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s:v", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.output_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def __call__(self, data: mujoco.MjData, simulation_time: float) -> None:
        if simulation_time + 1e-9 < self._next_frame:
            return
        self._renderer.update_scene(data, camera=self._camera)
        frame = self._renderer.render()
        try:
            self._process.stdin.write(frame.tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(f"ffmpeg stopped while writing {self.output_path}") from exc
        self._next_frame = simulation_time + 1.0 / self.fps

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
        self._renderer.close()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed for {self.output_path}: {error.strip()}")


def record_idle_video(model: mujoco.MjModel, output_path: str | Path, duration: float = 2.0) -> None:
    """Record the initial scene when a trial ends before any push completes."""
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    recorder = PushVideoRecorder(model, output_path)
    try:
        for frame_index in range(max(1, int(duration * recorder.fps))):
            recorder(data, frame_index / recorder.fps)
    finally:
        recorder.close()
