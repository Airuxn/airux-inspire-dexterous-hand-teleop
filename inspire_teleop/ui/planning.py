"""Model-based grasp planning on the real hand: a depth camera measures what is handed over,
the twin plans a grip on that shape and the hand runs it (steps 11–13)."""

from __future__ import annotations

import importlib
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QPushButton, QVBoxLayout

from ..paths import config_app_dir
from ..session import Snapshot, TeleopSession
from .panel import Log, Panel
from .style import MUTED, dot, hint, run_style, wrapped
from .widgets import TwinView, VideoView, _pixmap

AGAIN = "Take it away; it watches again once the space in front of the hand is empty."
HOLD_S = 3.0  # seconds the hand keeps a grasp, then it opens and watches again
OPEN_ENOUGH = 900  # every actuator at least this open: the reference image applies
SHOW_POINTS = 400  # live points drawn in the twin view
ORANGE_RGBA = np.array([1.0, 0.55, 0.1, 1.0], np.float32)
ORANGE_BGR = (0, 140, 255)
# the first grip (most often held on other handovers first) that holds the measurement in
# the twin, 12 at a time, one per worker; at most 36 before giving up
APP_SEARCH_WAVE, APP_SEARCH_WAVES = 12, 3
# the calibration poses move slowly and softly, as the hand test does
CALIBRATION_SPEED = 300
CALIBRATION_FORCE = 300


def planning_dir():
    return config_app_dir() / "grasp_planning"


class ObjectTwinView(TwinView):
    """The twin hand at the real hand's angles, with the object the camera sees in front of
    it: its live points as dots and the measured shape as a surface."""

    def __init__(self) -> None:
        super().__init__()
        self.setToolTip("Twin with what the depth camera sees. Drag to rotate, scroll to zoom.")
        self.points = np.zeros((0, 3))
        self.triangles = np.zeros((0, 3, 3))
        self._version = 0

    def set_object(self, points: np.ndarray, triangles: np.ndarray | None = None) -> None:
        if len(points) > SHOW_POINTS:
            points = points[np.linspace(0, len(points) - 1, SHOW_POINTS).astype(int)]
        self.points = points
        if triangles is not None:
            self.triangles = triangles
        self._version += 1

    def clear_shape(self) -> None:
        self.triangles = np.zeros((0, 3, 3))
        self._version += 1

    def _decorate(self, scene: Any) -> None:
        mujoco: Any = importlib.import_module("mujoco")

        eye = np.eye(3).ravel()
        dot_size = np.array([0.0015, 0.0, 0.0])
        for p in self.points:
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, dot_size, p, eye, ORANGE_RGBA)
            scene.ngeom += 1
        shape_rgba = ORANGE_RGBA * np.array([1, 1, 1, 0.7], np.float32)
        for a, b, c in self.triangles:
            if scene.ngeom >= scene.maxgeom:
                return
            e1, e2 = b - a, c - a
            n = np.cross(e1, e2)
            n /= max(float(np.linalg.norm(n)), 1e-12)
            g = scene.geoms[scene.ngeom]
            mat = np.column_stack([e1, e2, n]).ravel()
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_TRIANGLE, np.ones(3), a, mat, shape_rgba)
            scene.ngeom += 1

    def show_angles(self, angles: np.ndarray) -> None:
        key = (tuple(np.round(angles)), self.width(), self.height(), self._version)
        if self.renderer is None or key == self._shown:
            return
        self._shown = key
        rgb = self.renderer.render(angles, self._decorate)
        self.setPixmap(_pixmap(np.ascontiguousarray(rgb), self.size()))


def _triangles(parts: tuple, centre: np.ndarray) -> np.ndarray:
    from ..planning.scene import hull

    tris = []
    for part in parts:
        verts, faces = hull(np.asarray(part, float) + centre)
        tris.append(verts[faces])
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


class Job:
    """A function on a worker thread; `result` / `error` once `done`."""

    def __init__(self, fn: Callable[[], Any]) -> None:
        self.done = False
        self.result: Any = None
        self.error: Exception | None = None

        def run() -> None:
            try:
                self.result = fn()
            except Exception as exc:  # shown in the log, not raised on the thread
                self.error = exc
            finally:
                self.done = True

        threading.Thread(target=run, daemon=True).start()


class GraspPlanning:
    """The depth camera, its calibration and the watch → measure → plan → grip loop, shared
    by the three panels and driven by a 30 Hz timer while the camera runs."""

    def __init__(self, session: TeleopSession, log: Log) -> None:
        self.session, self.log = session, log
        self.camera: Any = None
        self.rig: Any = None
        self.frame: Any = None
        self.points = np.zeros((0, 3))
        self.watching = False
        self.auto_grip = True
        self.status = "Start the depth camera."
        self.calibrating: Job | None = None
        self.planning: Job | None = None
        self.holding = False
        self._held_since = 0.0  # monotonic time the grasp finished; 0 until then
        self._traced = 0.0  # frame time of the last `watch_trace.log` line
        self._armed = True  # the zone was empty since the last grip
        self._paused = False  # a calibration reads the camera itself
        self._steady: Any = None
        self._pending: Any = None  # a planned grip waiting for "Grip now"
        self._planned_points = np.zeros((0, 3))  # what the last plan measured
        self._hold_overlay = 0.0  # the calibration overlay stays up until then
        self._messages: queue.Queue[str] = queue.Queue()
        self._last_snap = Snapshot()
        self.twin: ObjectTwinView | None = None
        self.video: VideoView | None = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)
        self._load_rig()

    # camera -----------------------------------------------------------

    def _load_rig(self) -> None:
        try:
            from ..planning.live import Rig

            self.rig = Rig.load(planning_dir())
        except ImportError:  # no MuJoCo
            self.rig = None

    def _prepare(self) -> None:
        """In the background: the rig's lookup of the hand's surface (0.6 s) and the
        planner's worker processes, so neither holds up the first frame or plan."""
        rig = self.rig
        if rig is None:
            return

        def work() -> None:
            from ..planning.live import _finger_sweeps
            from ..planning.planner import warm

            rig.prepare()
            _finger_sweeps()
            warm()

        threading.Thread(target=work, daemon=True).start()

    def start_camera(self) -> None:
        try:
            from ..planning.realsense import DepthCamera

            self.camera = DepthCamera()
        except ImportError:
            self.log(
                "The depth camera needs pyrealsense2: install the app with the 'camera' extra."
            )
            return
        except RuntimeError as exc:  # no device, USB 2 or busy
            self.log(f"Could not start the depth camera: {exc}")
            return
        i = self.camera.intrinsics
        self.log(f"Depth camera on: {i.width} x {i.height}, focal length {i.fx:.0f} px.")
        if self.rig is not None and (self.rig.intrinsics.width, self.rig.intrinsics.height) != (
            i.width,
            i.height,
        ):
            self.log("The saved calibration is for another resolution: calibrate again.")
            self.rig = None
        self._prepare()
        self.status = "Calibrate (step 12)." if self.rig is None else "Ready: start watching."
        self.timer.start(33)

    def stop_camera(self) -> None:
        self.watching = False
        self.timer.stop()
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        self.frame = None
        if self.video is not None:
            self.video.show_frame(None)

    # calibration ------------------------------------------------------

    def calibrate(self) -> None:
        if self.camera is None or self.calibrating is not None:
            return
        snap = self.session.snapshot()
        connected = snap.connected
        if connected:
            self.session.open_hand()
        else:
            self.log("No hand connected: calibrating as if it is fully open.")
        self.watching = False
        self._paused = True
        self.status = (
            "Calibrating: the hand moves through 4 poses, then the fit runs (about a minute). "
            "Nothing in or in front of it."
        )
        self.log(self.status)
        camera, session = self.camera, self.session

        def work() -> Any:
            from ..planning.handeye import POSES, calibrate_poses
            from ..planning.live import Rig

            images, reference, color = [], None, None
            if connected:
                captured: list = []

                def routine(hand: Any) -> None:
                    hand.set_speeds(CALIBRATION_SPEED)
                    hand.set_forces(CALIBRATION_FORCE)
                    for pose in POSES:
                        hand.set_angles(list(pose))
                        time.sleep(2.5)
                        angles = np.array(hand.get_angles(), float)
                        captured.append((camera.median(30 if not captured else 15), angles))
                    hand.set_angles([1000] * 6)
                    time.sleep(2.0)
                    hand.set_speeds(session.speed)
                    hand.set_forces(session.force)

                done = threading.Event()
                errors: list = []

                def finished(exc: Exception | None) -> None:
                    errors.append(exc)
                    done.set()

                time.sleep(1.5)  # the hand opens
                session.run_routine("calibration", routine, finished)
                if session.busy != "calibration" and not done.is_set():
                    raise RuntimeError("the hand is busy with another routine or a policy")
                done.wait()
                if errors[0] is not None:
                    raise errors[0]
                reference = captured[0][0]
                images = [(camera.intrinsics.points(d), a) for d, a in captured]
            else:
                reference = camera.median(30)
                images = [(camera.intrinsics.points(reference), np.full(6, 1000.0))]
            color = camera.read().color
            pose = calibrate_poses(images)
            rig = Rig(camera.intrinsics, pose, reference)
            rig.save(planning_dir())
            return rig, _overlay(color, camera.color_view, rig, images[0][1])

        self.calibrating = Job(work)

    def retake_reference(self) -> None:
        if self.camera is None or self.rig is None or self.calibrating is not None:
            return
        if self.session.snapshot().connected:
            self.session.open_hand()
        self._paused = True
        self.status = "Taking the reference: open hand, nothing in front of it."
        camera, rig = self.camera, self.rig

        def work() -> Any:
            time.sleep(1.5)
            rig.reference = camera.median(30)
            rig.save(planning_dir())
            return rig, None

        self.calibrating = Job(work)

    def _calibration_done(self, job: Job) -> None:
        self.calibrating = None
        self._paused = False
        if job.error is not None:
            self.log(f"Calibration failed: {job.error}")
            self.status = "Calibration failed: see the log."
            return
        self.rig, overlay = job.result
        self._prepare()
        pose = self.rig.pose
        if overlay is not None:
            p = np.round(pose.pos * 1000).astype(int)
            self.log(
                f"Calibrated: camera at {p[0]}, {p[1]}, {p[2]} mm from the hand (x out of the "
                f"palm, y to the thumb, z up); the twin fits the camera's points to "
                f"{pose.rms_m * 1000:.1f} mm, {pose.inliers:.0%} within 5 mm. Green dots: "
                "the twin as the camera should see it."
            )
            from ..planning.handeye import GOOD_RMS_M

            if pose.rms_m > GOOD_RMS_M:
                self.log(
                    "The fit is loose: check the hand is open and fully in view, then "
                    "calibrate again."
                )
            if self.video is not None:
                self.video.show_frame(overlay)
                self._hold_overlay = time.monotonic() + 4.0
        else:
            self.log("Reference image of the hand alone taken.")
        self.status = "Ready: start watching."

    # watching ---------------------------------------------------------

    def set_watching(self, on: bool) -> None:
        if on and (self.camera is None or self.rig is None or self.calibrating is not None):
            return
        from ..planning.live import Steady

        self.watching = on
        if on:
            (planning_dir() / "watch_trace.log").unlink(missing_ok=True)
        self._steady = Steady()
        self._armed = True
        if self.twin is not None:
            self.twin.clear_shape()
        self.status = "Watching: hand an object to the open hand." if on else "Stopped watching."
        self.log(self.status)

    def release(self) -> None:
        self._held_since = 0.0
        self.session.open_hand()
        self.holding = False
        self._armed = False
        if self.twin is not None:
            self.twin.clear_shape()
        self.status = AGAIN
        self.log("Hand opened. " + AGAIN)

    def _hand_open(self, snap: Snapshot) -> bool:
        if not snap.connected:
            return True
        actual = np.nan_to_num(snap.actual, nan=1000.0)
        return bool((actual >= OPEN_ENOUGH).all()) and not snap.busy

    def _plan(self, points: np.ndarray) -> None:
        from ..planning.live import (
            MIN_POINTS,
            PINCH_MIN_POINTS,
            PINCH_RADIUS_M,
            PINCH_SPOT,
            THIN_M,
            at_pinch_spot,
            thickness_at_spot,
        )
        from ..planning.perception import MASS_SCALE
        from ..planning.planner import Search, Uncertainty, plan

        rig = self.rig
        self.status = "Object steady: measuring and planning; keep holding it."
        self.log(self.status)
        nearest = np.linalg.norm(points - PINCH_SPOT, axis=1).min() if len(points) else np.inf
        self.log(
            f"Pinch spot: {at_pinch_spot(points)} points within {PINCH_RADIUS_M * 1000:.0f} mm "
            f"(pinched from {PINCH_MIN_POINTS}), nearest {nearest * 1000:.0f} mm away, "
            f"{thickness_at_spot(points) * 1000:.0f} mm thick around it "
            f"(pinched up to {THIN_M * 1000:.0f} mm)."
        )
        self._planned_points = points
        try:
            np.save(planning_dir() / "last_object.npy", points)
        except OSError:
            pass

        def work() -> Any:
            start = time.monotonic()
            shape = rig.measure(points, np.random.default_rng(0))
            if shape is None:
                raise RuntimeError(f"under {MIN_POINTS} points left after cleaning")
            measured = time.monotonic()
            p = plan(
                shape,
                uncertainty=Uncertainty(mass_scale=MASS_SCALE, trials=1),
                search=Search(APP_SEARCH_WAVE, APP_SEARCH_WAVES),
            )
            seconds = (measured - start, time.monotonic() - measured)
            return shape, p, _triangles(shape.parts, np.asarray(shape.pos)), seconds

        self.planning = Job(work)

    def _plan_done(self, job: Job) -> None:
        self.planning = None
        self._armed = False  # one plan per handover: the object leaves before the next
        self.status = AGAIN
        if job.error is not None:
            self.log(f"Planning failed: {job.error}")
            self._retry()
            return
        shape, p, triangles, (t_measure, t_plan) = job.result
        if self.twin is not None:
            self.twin.set_object(self.points, triangles)
        span = [round(1000 * (shape.half_extent(a) + shape.half_extent(-a))) for a in np.eye(3)]
        parts = len(shape.parts)
        self.log(
            f"Measured: {parts} convex part{'s' if parts > 1 else ''}, {span[0]} deep x "
            f"{span[1]} across x {span[2]} up mm, about {shape.mass * 1000:.0f} g (assumed); "
            f"measuring {t_measure * 1000:.0f} ms, planning {t_plan * 1000:.0f} ms."
        )
        if not p.fits:
            self.log("It does not fit in front of the open hand: not gripping.")
            self._retry()
            return
        attempt = p.attempt
        if attempt is None:
            self.log("No grip held it in the twin: not gripping.")
            self._retry()
            return
        from ..planning.live import with_fingers_in_reach

        sure = "held in the twin" if p.best is not None else "best try"
        grip = with_fingers_in_reach(attempt.grip, self._planned_points)
        self.log(f"Grip, {sure}: {attempt.grip.name}.")
        if grip != attempt.grip:
            self.log(f"Fingers where the camera sees the object: {grip.name}.")
        if self.auto_grip:
            self.grip(grip)
        else:
            self._pending = grip
            self.status = "Planned: press Grip now."

    def _retry(self) -> None:
        """Nothing was gripped: plan again once the object has been in view for a new
        `STEADY_S`, without waiting for the space to empty."""
        from ..planning.live import STEADY_S, Steady

        self._armed = True
        self._steady = Steady()
        self.status = f"Not gripped: trying again after {STEADY_S:g} s in view."
        self.log(self.status)

    def grip(self, grip: Any = None) -> None:
        from ..planning.live import grip_on_hand

        grip = grip or self._pending
        if grip is None:
            return
        self._pending = None
        if not self.session.snapshot().connected:
            self.log("No hand connected (step 1): the grip is not sent.")
            return
        put = self._messages.put

        def routine(hand: Any) -> None:
            forces = grip_on_hand(hand, grip, report=put)
            put("Holding. Forces (g, little to thumb): " + ", ".join(map(str, forces[:5])))
            put(f"Holding {HOLD_S:g} s, then the hand opens.")

        def finished(exc: Exception | None) -> None:
            if exc:
                self.holding = False
                self._held_since = 0.0
                put(f"Grip failed: {exc}")
                return
            self._held_since = time.monotonic()

        self.holding = True
        self._held_since = 0.0
        self._armed = False
        self.status = "Gripping."
        self.session.run_routine("grip", routine, finished)

    # timer ------------------------------------------------------------

    def tick(self) -> None:
        while not self._messages.empty():
            self.log(self._messages.get())
        if self.calibrating is not None and self.calibrating.done:
            self._calibration_done(self.calibrating)
        if self.planning is not None and self.planning.done:
            self._plan_done(self.planning)
        if (
            self.holding
            and self._held_since
            and not self.session.snapshot().busy
            and time.monotonic() - self._held_since >= HOLD_S
        ):
            self.log(f"Held {HOLD_S:g} s.")
            self.release()
        if self.camera is None:
            return
        frame = self.camera.poll()
        if frame is None:
            return
        self.frame = frame
        if self._paused:  # calibrating: the image stays live, nothing is detected
            if self.video is not None and time.monotonic() >= self._hold_overlay:
                self.video.show_frame(frame.color)
            return
        snap = self.session.snapshot()
        # the reference image only applies to the open hand
        rig = self.rig
        looking = rig is not None and self._hand_open(snap) and not self.holding
        points = rig.object_points(frame.depth) if rig is not None and looking else np.zeros((0, 3))
        self.points = points
        self._show(frame, points)
        if self.watching and frame.t - self._traced >= 1.0:
            self._traced = frame.t
            self._trace(snap, points, frame.t)
        if not looking or not self.watching or self.planning is not None:
            return
        from ..planning import live

        spot = live.at_pinch_spot(points) if len(points) else 0
        if not self._armed:
            if len(points) < live.MIN_POINTS and spot < live.PINCH_MIN_POINTS:
                self._armed = True
                self._pending = None
                if self.twin is not None:
                    self.twin.clear_shape()
                self.status = "Watching: hand an object to the open hand."
            return
        at_spot = spot >= live.PINCH_MIN_POINTS
        thick = live.thickness_at_spot(points) if at_spot else 0.0
        # only a thin thing at the pinch spot is pinched from fewer points; the rest is planned
        pinch = at_spot and thick <= live.THIN_M
        need = live.PINCH_MIN_POINTS if pinch else live.MIN_POINTS
        steady = self._steady is not None and self._steady.update(points, frame.t, need)
        if len(points) and self._steady is not None:
            still = self._steady.still_for(frame.t)
            self.status = (
                f"Watching: {len(points)} points in front of the hand (needs {need}), "
                f"in view for {still:.1f} of {live.STEADY_S:g} s."
            )
        elif not len(points):
            self.status = "Watching: hand an object to the open hand."
        # a few stray points beside the fingers are no object: the last one's shape goes
        if len(points) < live.MIN_POINTS and not pinch:
            if self.twin is not None and len(self.twin.triangles):
                self.twin.clear_shape()
        if steady:
            if pinch:
                self._pinch(spot, thick)
            else:
                if at_spot:
                    self.log(
                        f"At the pinch spot but {thick * 1000:.0f} mm thick there (pinched up "
                        f"to {live.THIN_M * 1000:.0f} mm): planning a grip instead."
                    )
                self._plan(points)

    def _trace(self, snap: Snapshot, points: np.ndarray, t: float) -> None:
        """Once a second while watching, one line of what the loop decides on to
        `watch_trace.log` (started afresh by *Start watching*), and the points to
        `watch_points.npy`."""
        from ..planning import live

        spot = live.at_pinch_spot(points) if len(points) else 0
        thick = live.thickness_at_spot(points) if spot >= live.PINCH_MIN_POINTS else 0.0
        centre = np.median(points, axis=0) * 1000 if len(points) else np.full(3, np.nan)
        still = self._steady.still_for(t) if self._steady is not None else 0.0
        actual = np.nan_to_num(snap.actual, nan=-1).astype(int).tolist()
        line = (
            f"{time.strftime('%H:%M:%S')} points={len(points)} spot={spot} "
            f"thick={thick * 1000:.0f}mm centre={np.round(centre).tolist()} still={still:.2f}s "
            f"armed={self._armed} planning={self.planning is not None} holding={self.holding} "
            f"connected={snap.connected} busy={snap.busy} actual={actual} "
            f"status={self.status!r}\n"
        )
        try:
            with open(planning_dir() / "watch_trace.log", "a") as f:
                f.write(line)
            np.save(planning_dir() / "watch_points.npy", points)
        except OSError:
            pass

    def _pinch(self, spot: int, thick: float) -> None:
        from ..planning.live import PINCH_RADIUS_M, TipPinch

        self._armed = False
        self.log(
            f"Object at the pinch spot ({spot} points within {PINCH_RADIUS_M * 1000:.0f} mm of "
            f"where the thumb and index tips meet, {thick * 1000:.0f} mm thick): pinching, "
            "no planning."
        )
        if self.auto_grip:
            self.grip(TipPinch())
        else:
            self._pending = TipPinch()
            self.status = "Planned: press Grip now."

    def _show(self, frame: Any, points: np.ndarray) -> None:
        if self.twin is not None and (len(points) or len(self.twin.points)):
            self.twin.set_object(points)
        if self.video is None or time.monotonic() < self._hold_overlay:
            return
        img = frame.color.copy()
        if len(points) and self.rig is not None:
            pose = self.rig.pose
            u, v = self.camera.color_view.pixels((points - pose.pos) @ pose.rot)
            h, w = img.shape[:2]
            # a depth pixel covers about two colour pixels at 1280 x 720
            for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                img[np.minimum(v + dv, h - 1), np.minimum(u + du, w - 1)] = ORANGE_BGR
        self.video.show_frame(img)

    def close(self) -> None:
        self.stop_camera()


def _overlay(color: np.ndarray, view: Any, rig: Any, angles: np.ndarray) -> np.ndarray:
    """The colour image with the calibrated twin hand's surface drawn on it in green; `view`
    is the camera's `ColorView`."""
    from ..planning.handeye import hand_surface

    pose = rig.pose
    u, v = view.pixels((hand_surface(angles, 16_000) - pose.pos) @ pose.rot)
    img = color.copy()
    img[v, u] = (0, 255, 0)
    return img


class DepthCameraPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log, gp: GraspPlanning) -> None:
        super().__init__("11  Depth camera", session, log)
        self.gp = gp
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "An Intel RealSense (D435i, D405 …) on USB 3, looking at the palm from about "
                "25–40 cm. Orange: what it sees in front of the open hand."
            )
        )
        self.toggle = QPushButton("Start depth camera")
        self.toggle.clicked.connect(self._toggle)
        v.addWidget(self.toggle)
        gp.video = VideoView("Depth camera off", (360, 220))
        v.addWidget(gp.video)

    def _toggle(self) -> None:
        if self.gp.camera is None:
            self.gp.start_camera()
        else:
            self.gp.stop_camera()
            self.log("Depth camera off.")

    def refresh(self, snap: Snapshot) -> None:
        on = self.gp.camera is not None
        self.toggle.setText("Stop depth camera" if on else "Start depth camera")


class CalibratePanel(Panel):
    def __init__(self, session: TeleopSession, log: Log, gp: GraspPlanning) -> None:
        super().__init__("12  Calibrate the camera to the hand", session, log)
        self.gp = gp
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "Connect the hand first (step 1). It moves slowly through 4 poses and the twin "
                "at its angles is fitted to the camera's images of it; no marker. Nothing in "
                "or in front of the hand. Its open image becomes the reference of the hand "
                "alone. Again after moving the camera."
            )
        )
        row = QHBoxLayout()
        self.calibrate_btn = QPushButton("Calibrate")
        self.calibrate_btn.clicked.connect(gp.calibrate)
        self.reference_btn = QPushButton("Retake reference only")
        self.reference_btn.setToolTip("Light or background changed, camera not moved.")
        self.reference_btn.clicked.connect(gp.retake_reference)
        row.addWidget(self.calibrate_btn)
        row.addWidget(self.reference_btn)
        v.addLayout(row)
        self.summary = wrapped()
        self.summary.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.summary)

    def refresh(self, snap: Snapshot) -> None:
        idle = self.gp.camera is not None and self.gp.calibrating is None
        self.calibrate_btn.setEnabled(idle and not snap.busy)
        self.reference_btn.setEnabled(idle and self.gp.rig is not None and not snap.busy)
        if self.gp.calibrating is not None:
            self.summary.setText("calibrating …")
        elif self.gp.rig is None:
            self.summary.setText("not calibrated")
        else:
            from ..planning.live import calibration_summary

            self.summary.setText(calibration_summary(planning_dir()))


class GripPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log, gp: GraspPlanning) -> None:
        super().__init__("13  Grip what you hand over", session, log)
        self.gp = gp
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "Hold the object still in front of the open palm for a second, your fingers "
                "away from the camera's side (they would count as the object). The camera "
                "measures it, the twin tries 90 grips on that shape and the hand runs the "
                "best. It holds for 3 seconds, then opens and looks for the next object. "
                "Open hand releases it sooner."
            )
        )
        gp.twin = ObjectTwinView()
        gp.twin.setMinimumSize(300, 300)
        v.addWidget(gp.twin)
        self.status = wrapped()
        v.addWidget(self.status)
        self.auto = QCheckBox("Grip automatically once planned")
        self.auto.setChecked(True)
        self.auto.toggled.connect(lambda on: setattr(gp, "auto_grip", on))
        v.addWidget(self.auto)
        row = QHBoxLayout()
        self.watch_btn = QPushButton("Start watching")
        self.watch_btn.setMinimumHeight(40)
        self.watch_btn.clicked.connect(lambda: gp.set_watching(not gp.watching))
        self.grip_btn = QPushButton("Grip now")
        self.grip_btn.clicked.connect(lambda: gp.grip())
        self.open_btn = QPushButton("Open hand")
        self.open_btn.clicked.connect(gp.release)
        row.addWidget(self.watch_btn, stretch=2)
        row.addWidget(self.grip_btn)
        row.addWidget(self.open_btn)
        v.addLayout(row)

    def refresh(self, snap: Snapshot) -> None:
        gp = self.gp
        ready = gp.camera is not None and gp.rig is not None and gp.calibrating is None
        self.watch_btn.setEnabled(ready or gp.watching)
        self.watch_btn.setText("Stop watching" if gp.watching else "Start watching")
        self.watch_btn.setStyleSheet(run_style(gp.watching, ready))
        self.grip_btn.setEnabled(gp._pending is not None and snap.connected)
        self.open_btn.setEnabled(snap.connected and not snap.busy)
        colour = "#50dc64" if gp.watching else MUTED
        self.status.setText(f"{dot(colour)} {gp.status}")
        if gp.twin is not None:
            gp.twin.show_angles(snap.actual)
