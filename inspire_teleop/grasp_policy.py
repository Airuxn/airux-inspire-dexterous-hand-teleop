"""Grip an object handed into the physical hand, as the twin's handover task does.

The hand waits in the ready pose (fingers and thumb bend open, thumb_rotate at 36, the thumb
under the index finger) until the scene camera reports an object in the palm
(`palm_watch.PalmWatch`). Then thumb and index close, and little, ring and middle once both
read contact. What closes how far comes from a policy trained in the twin on the hand's own
readings (`train_grasp.py --hand-only`, exported with `--export`), or, without one, from the
scripted pinch the twin uses to decide which handovers can be held. The same rules hold in the
twin (`TaskConfig.lock_rotate`, `open_until_seen`, `others_after_pinch`).
"""

from __future__ import annotations

import collections
import csv
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .demos import FrameSource
from .driver import FINGERS, NUM_DOF
from .palm_watch import PalmWatch, PalmWatchConfig

READY = np.array([1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 36.0])
CONTACT_G = 150.0  # TaskConfig.grasp_g
OBS_SIZE = 36  # HandoverTask.OBS_SIZE
HAND_OBS = (*range(18), 34, 35)  # handover.HAND_OBS: what the physical hand has


class NumpyPolicy:
    """A policy exported by train_grasp.py --export: normalise, MLP with ELU, mean action."""

    def __init__(self, path: Path) -> None:
        a = np.load(path)
        self.inputs = a["inputs"].astype(int)
        missing = sorted(set(self.inputs.tolist()) - set(HAND_OBS))
        if missing:
            raise ValueError(
                f"{path.name} needs observations the hand does not have ({missing}); "
                "train with --hand-only"
            )
        self.mean, self.std = a["mean"], np.sqrt(a["var"] + 1e-8)
        self.clip = float(a["clip"])
        self.seconds, self.since_max = float(a["seconds"]), float(a["since_max"])
        count = sum(1 for k in a.files if k.startswith("w"))
        self.layers = [(a[f"w{i}"], a[f"b{i}"]) for i in range(count)]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs[self.inputs] - self.mean) / self.std, -self.clip, self.clip)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


class GraspController:
    """Targets for the hand, one control step at a time (30 Hz in the twin)."""

    def __init__(self, policy: NumpyPolicy | None = None) -> None:
        self.policy = policy
        self.reset()

    def reset(self) -> None:
        self.targets = READY.copy()
        self.seen_at: float | None = None
        self.pinched = False

    def observation(self, angles: np.ndarray, forces: np.ndarray, t: float) -> np.ndarray:
        obs = np.zeros(OBS_SIZE)
        obs[:18] = np.concatenate([angles, forces, self.targets]) / 1000.0
        if self.seen_at is not None and self.policy is not None:
            since = (t - self.seen_at) / self.policy.seconds
            obs[34], obs[35] = 1.0, min(since, self.policy.since_max)
        return obs

    def step(self, angles: np.ndarray, forces: np.ndarray, seen: bool, t: float) -> np.ndarray:
        if seen and self.seen_at is None:
            self.seen_at = t
        if self.seen_at is None:
            self.targets = READY.copy()
            return self.targets
        self.pinched |= bool(forces[3] > CONTACT_G and forces[4] > CONTACT_G)
        if self.policy is not None:
            action = self.policy(self.observation(angles, forces, t))
            targets = (np.clip(action[:NUM_DOF], -1, 1) + 1) * 500.0
        else:
            targets = np.array([0.0] * 5 + [READY[5]])
        targets[5] = READY[5]
        if not self.pinched:
            targets[:3] = READY[:3]
        self.targets = targets
        return targets


SETTLE_S = 1.0  # from open to the ready pose, before the empty hand is pictured
LOG_HEADER = [
    "t", "occupied", "moving", "seen", "pinched",
    *(f"angle_{f}" for f in FINGERS), *(f"force_{f}" for f in FINGERS),
    *(f"target_{f}" for f in FINGERS),
]  # fmt: skip


class GraspRunner(threading.Thread):
    """Runs `GraspController` on the hand, one step per scene camera frame, and writes every
    try to `log_dir/try_NNN/` (scene.avi and frames.csv). Same interface as
    `policy.PolicyRunner`."""

    def __init__(
        self,
        camera: FrameSource,
        state: Callable[[], np.ndarray],
        submit: Callable[[np.ndarray], None],
        policy: NumpyPolicy | None,
        log_dir: Path,
        watch: PalmWatchConfig | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.camera, self.state, self.submit = camera, state, submit
        self.controller = GraspController(policy)
        self.watch = PalmWatch(watch)
        self.log_dir = log_dir
        self.ready = False
        self.error = ""
        self.steps = 0
        self.inference_ms = float("nan")
        self.palm: tuple[float, float, bool] = (0.0, 0.0, False)  # occupied, moving, seen
        self.tail: collections.deque[str] = collections.deque(maxlen=12)
        self._stop_event = threading.Event()
        self._reset = threading.Event()
        self._tries = 0

    def new_trial(self) -> None:
        self._reset.set()

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5.0)

    def run(self) -> None:
        try:
            self._loop()
        except Exception as exc:  # reported to the UI, not raised on a daemon thread
            self.error = str(exc) or type(exc).__name__

    def _settle(self) -> tuple[int, TryLog]:
        """Ready pose, wait, picture the empty hand; open the try's log."""
        self.controller.reset()
        self.submit(READY.copy())
        end, seq, frame = time.monotonic() + SETTLE_S, 0, None
        while time.monotonic() < end and not self._stop_event.is_set():
            try:
                frame, _, seq = self.camera.read(seq, timeout=0.5)
            except TimeoutError:
                continue
        if frame is None:
            raise RuntimeError("no scene camera frames")
        self.watch.set_empty(frame)
        self._tries += 1
        return seq, TryLog(self.log_dir / f"try_{self._tries:03d}", frame)

    def _loop(self) -> None:
        seq, log = self._settle()
        self.ready = True
        self.tail.append(f"waiting for an object in the palm ({self.log_dir})")
        try:
            while not self._stop_event.is_set():
                if self._reset.is_set():
                    self._reset.clear()
                    log.close()
                    seq, log = self._settle()
                try:
                    frame, t, seq = self.camera.read(seq, timeout=0.5)
                except TimeoutError:
                    continue
                state = self.state()
                if np.isnan(state).any():
                    continue
                angles, forces = state[:NUM_DOF], state[NUM_DOF:]
                start = time.perf_counter()
                palm = self.watch.update(frame, t)
                targets = self.controller.step(angles, forces, palm.seen, t)
                self.inference_ms = (time.perf_counter() - start) * 1000.0
                if self._stop_event.is_set():
                    return
                self.submit(targets)
                self.steps += 1
                self.palm = (palm.occupied, palm.moving, palm.seen)
                values = (f"{v:.0f}" for v in (*angles, *forces, *targets))
                log.write(
                    frame,
                    [f"{t:.4f}", f"{palm.occupied:.3f}", f"{palm.moving:.3f}", int(palm.seen),
                     int(self.controller.pinched), *values],
                )  # fmt: skip
        finally:
            log.close()


class TryLog:
    """scene.avi and frames.csv of one try."""

    def __init__(self, folder: Path, frame: np.ndarray) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.file = (folder / "frames.csv").open("w", buffering=1, newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(LOG_HEADER)
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter.fourcc(*"MJPG")
        self.video = cv2.VideoWriter(str(folder / "scene.avi"), fourcc, 30, (w, h))

    def write(self, frame: np.ndarray, row: list) -> None:
        self.video.write(frame)
        self.writer.writerow(row)

    def close(self) -> None:
        self.file.close()
        self.video.release()
