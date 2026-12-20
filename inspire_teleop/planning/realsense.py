"""An Intel RealSense depth camera (tested with a D435i): depth in metres per pixel, the
intrinsics to turn pixels into points, and the colour image at its own resolution with the
transform that puts those points into it.

Points are in the depth camera's frame: x to the right of the image, y down, z out along
the optical axis (RealSense's convention).
"""

from __future__ import annotations

import importlib
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SIZE = (848, 480)  # the D435's best depth resolution; its nearest range shrinks with it
# colour is shown, not measured: as sharp as the D435i's colour sensor gives at 30 fps
COLOR_SIZE = (1280, 720)
FPS = 30


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def points(self, depth: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """n x 3 points of the pixels with a depth (and in `mask`), in the camera frame."""
        keep = depth > 0 if mask is None else mask & (depth > 0)
        rows, cols = np.nonzero(keep)
        z = depth[rows, cols]
        x = (cols - self.cx) / self.fx * z  # rs2_deproject_pixel_to_point without distortion
        y = (rows - self.cy) / self.fy * z
        return np.column_stack([x, y, z])

    def as_dict(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in ("width", "height", "fx", "fy", "cx", "cy")}


@dataclass(frozen=True)
class ColorView:
    """Where points in the depth camera's frame land in the colour image."""

    intrinsics: Intrinsics
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))  # depth frame to colour frame
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def pixels(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Columns and rows (int) of the points in front of the colour camera and inside its
        image."""
        i = self.intrinsics
        p = points @ self.rot.T + self.pos
        p = p[p[:, 2] > 0]
        u = np.floor(p[:, 0] / p[:, 2] * i.fx + i.cx).astype(int)
        v = np.floor(p[:, 1] / p[:, 2] * i.fy + i.cy).astype(int)
        ok = (u >= 0) & (u < i.width) & (v >= 0) & (v < i.height)
        return u[ok], v[ok]


@dataclass(frozen=True)
class Frame:
    depth: np.ndarray  # metres, height x width; 0 where the camera measured nothing
    color: np.ndarray  # BGR at the colour sensor's resolution (`DepthCamera.color_view`)
    t: float


def connected() -> list[str]:
    """Names and serial numbers of the RealSense cameras on USB; empty without the library."""
    try:
        rs: Any = importlib.import_module("pyrealsense2")
    except ImportError:
        return []
    return [
        f"{d.get_info(rs.camera_info.name)} ({d.get_info(rs.camera_info.serial_number)})"
        for d in rs.context().devices
    ]


def _intrinsics(stream: Any) -> Intrinsics:
    i = stream.as_video_stream_profile().get_intrinsics()
    return Intrinsics(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy)


class DepthCamera:
    def __init__(
        self, size: tuple[int, int] = SIZE, fps: int = FPS, color_size: tuple[int, int] = COLOR_SIZE
    ) -> None:
        rs: Any = importlib.import_module("pyrealsense2")
        self._rs = rs
        self._pipe = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, size[0], size[1], rs.format.z16, fps)
        config.enable_stream(rs.stream.color, color_size[0], color_size[1], rs.format.bgr8, fps)
        profile = self._pipe.start(config)
        self._scale = profile.get_device().first_depth_sensor().get_depth_scale()
        depth, color = profile.get_stream(rs.stream.depth), profile.get_stream(rs.stream.color)
        self.intrinsics = _intrinsics(depth)
        e = depth.get_extrinsics_to(color)
        self.color_view = ColorView(
            _intrinsics(color),
            np.array(e.rotation, float).reshape(3, 3).T,  # RealSense stores it column-major
            np.array(e.translation, float),
        )
        # the app's display and a calibration read it from different threads
        self._lock = threading.Lock()
        for _ in range(15):  # auto exposure settles
            self._pipe.wait_for_frames()

    def _frame(self, frames: Any) -> Frame:
        depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32)
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        return Frame(depth * self._scale, color, time.monotonic())

    def read(self, timeout_ms: int = 1000) -> Frame:
        with self._lock:
            return self._frame(self._pipe.wait_for_frames(timeout_ms))

    def poll(self) -> Frame | None:
        """The newest frame if one arrived since the last call, without waiting."""
        with self._lock:
            frames = self._pipe.poll_for_frames()
            return self._frame(frames) if frames else None

    def median(self, count: int = 30) -> np.ndarray:
        """The median depth over `count` frames, per pixel over the frames that measured it;
        0 where under half did."""
        stack = np.stack([self.read().depth for _ in range(count)])
        stack[stack == 0] = np.nan
        valid = np.isfinite(stack).sum(axis=0) * 2 >= count
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels
            med = np.nanmedian(stack, axis=0)
        return np.where(valid, med, 0.0).astype(np.float32)

    def close(self) -> None:
        self._pipe.stop()
