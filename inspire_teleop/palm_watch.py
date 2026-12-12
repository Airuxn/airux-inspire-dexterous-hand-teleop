"""Tell from the scene camera when an object lies in the robot hand's palm.

The hand waits open in the ready pose, so the region in front of the palm looks the same
until something comes in. `PalmWatch` compares that region with a picture of the empty hand
(`occupied`: the share of pixels that differ) and with the previous frame (`moving`: the
share that changed). An object counts as in the palm once the region has been occupied and
still for `still_s` seconds: the person handing it over holds it there before letting go,
as the holder does in the twin's handover.

The thresholds are first guesses, to be set from recordings of real handovers.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PalmWatchConfig:
    # x0, y0, x1, y1 as shares of the frame: palm and fingers of the open hand in the
    # demonstration recordings (640 x 480: x 220-440, y 80-330)
    region: tuple[float, float, float, float] = (0.34, 0.17, 0.69, 0.69)
    blur: int = 9  # pixels, odd
    differs: int = 30  # grey levels from the empty hand
    changes: int = 15  # grey levels from the previous frame
    occupied: float = 0.25  # share of the region that differs from the empty hand
    still: float = 0.03  # share of the region that changes between frames
    still_s: float = 0.3


@dataclass(frozen=True)
class PalmState:
    occupied: float
    moving: float
    seen: bool


class PalmWatch:
    def __init__(self, config: PalmWatchConfig | None = None) -> None:
        self.config = config or PalmWatchConfig()
        self._empty: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._still_since: float | None = None
        self.seen_at: float | None = None

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.config.region
        part = frame[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]
        if part.ndim == 3:
            part = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
        k = self.config.blur
        return cv2.GaussianBlur(part, (k, k), 0).astype(np.int16)

    def set_empty(self, frame: np.ndarray) -> None:
        """Take `frame` as the empty hand and wait for the next object."""
        self._empty = self._last = self._crop(frame)
        self._still_since = self.seen_at = None

    def update(self, frame: np.ndarray, t: float) -> PalmState:
        """Feed a frame captured at `t` seconds. Once seen, stays seen until `set_empty`."""
        c, now = self.config, self._crop(frame)
        if self._empty is None or self._last is None:
            self.set_empty(frame)
            return PalmState(0.0, 0.0, False)
        occupied = float((np.abs(now - self._empty) > c.differs).mean())
        moving = float((np.abs(now - self._last) > c.changes).mean())
        self._last = now
        if occupied >= c.occupied and moving <= c.still:
            if self._still_since is None:
                self._still_since = t
            if self.seen_at is None and t - self._still_since >= c.still_s:
                self.seen_at = t
        else:
            self._still_since = None
        return PalmState(occupied, moving, self.seen_at is not None)
