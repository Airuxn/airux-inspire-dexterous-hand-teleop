"""The model-based grasp planning window (steps 11–13), headless, with a depth camera that
renders the twin hand (and an object) instead of a RealSense."""

import os
import sys
import time
import types

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("mujoco")

import inspire_teleop.app as app_module  # noqa: E402
import inspire_teleop.ui.cameras as cameras_ui  # noqa: E402
import inspire_teleop.ui.hand as hand_ui  # noqa: E402
from inspire_teleop.cameras import CameraInfo  # noqa: E402
from inspire_teleop.planning import handeye, live, planner, realsense  # noqa: E402
from inspire_teleop.planning.planner import Grip, Outcome, Plan, Scored  # noqa: E402
from inspire_teleop.ui import planning as planning_ui  # noqa: E402

INTR = realsense.Intrinsics(160, 120, 100.0, 100.0, 80.0, 60.0)
POSE = handeye.CameraPose(handeye.FACING_PALM, np.array([0.26, 0.02, 0.17]), 0.0015, 0.9)
OPEN6 = np.full(6, 1000.0)
BALL_CENTRE = np.array([0.05, 0.0, 0.17])


def render(points: np.ndarray) -> np.ndarray:
    cam = (points - POSE.pos) @ POSE.rot
    cam = cam[cam[:, 2] > 0]
    u = np.round(cam[:, 0] / cam[:, 2] * INTR.fx + INTR.cx).astype(int)
    v = np.round(cam[:, 1] / cam[:, 2] * INTR.fy + INTR.cy).astype(int)
    ok = (u >= 0) & (u < INTR.width) & (v >= 0) & (v < INTR.height)
    depth = np.full((INTR.height, INTR.width), np.inf)
    np.minimum.at(depth, (v[ok], u[ok]), cam[ok, 2])
    return np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)


@pytest.fixture(scope="module")
def hand_points():
    return handeye.hand_surface(OPEN6, 60_000)


def ball() -> np.ndarray:
    p = np.random.default_rng(0).normal(size=(20_000, 3))
    return 0.025 * p / np.linalg.norm(p, axis=1, keepdims=True) + BALL_CENTRE


class FakeDepthCamera:
    def __init__(self, hand: np.ndarray) -> None:
        self.intrinsics = INTR
        # colour at twice the depth's resolution, as the D435i at 1280 x 720 against 848 x 480
        self.color_view = realsense.ColorView(realsense.Intrinsics(320, 240, 200, 200, 160, 120))
        self.hand = hand
        self.objects = np.zeros((0, 3))
        self.closed = False

    def read(self, timeout_ms: int = 1000) -> realsense.Frame:
        depth = render(np.vstack([self.hand, self.objects]))
        return realsense.Frame(depth, np.zeros((240, 320, 3), np.uint8), time.monotonic())

    def poll(self) -> realsense.Frame:
        return self.read()

    def median(self, count: int = 30) -> np.ndarray:
        return self.read().depth

    def close(self) -> None:
        self.closed = True


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(cameras_ui, "list_cameras", lambda: [CameraInfo(0, "Webcam", "w")])
    monkeypatch.setattr(hand_ui, "list_serial_ports", lambda: [])
    w = app_module.MainWindow(tmp_path / "calib.json", camera_index=0)
    w.cameras.toggle_camera()  # no hand tracking needed here
    w.show()
    yield w
    w.close()


@pytest.fixture
def camera(monkeypatch, hand_points):
    cam = FakeDepthCamera(hand_points)
    monkeypatch.setattr(realsense, "DepthCamera", lambda: cam)
    monkeypatch.setattr(
        handeye, "calibrate_poses", lambda images: handeye.CameraPose(POSE.rot, POSE.pos, 0.0015)
    )
    return cam


def pump(qapp, condition, timeout: float = 20.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def log(w) -> str:
    return w.log_view.toPlainText()


def fake_plan(monkeypatch, *, fits=True, held=(True, True, True, True), best=True):
    grip = Grip(120.0, (True, False, True))
    scored = Scored(grip, [Outcome(True, h, 1.0, (), (), 500.0) for h in held])

    def plan(shape, **kwargs):
        if not fits:
            return Plan(shape, None, fits=False)
        if not held:
            return Plan(shape, None, [])
        return Plan(shape, scored if best else None, [scored])

    monkeypatch.setattr(planner, "plan", plan)
    return grip


def connect_mock_hand(qapp, w) -> None:
    w.connection.mock_check.setChecked(True)
    w.connection.connect_btn.click()
    assert pump(qapp, lambda: w.session.snapshot().connected)


def calibrated(qapp, w) -> None:
    gp = w.planning
    gp.start_camera()
    assert gp.camera is not None
    assert pump(qapp, lambda: w.hand_eye.calibrate_btn.isEnabled())
    w.hand_eye.calibrate_btn.click()
    assert pump(qapp, lambda: gp.calibrating is None and gp.rig is not None, timeout=40)


def test_without_a_camera_or_its_library_the_window_says_so(qapp, win, monkeypatch):
    def missing():
        raise ImportError("pyrealsense2")

    monkeypatch.setattr(realsense, "DepthCamera", missing)
    win.depth_camera.toggle.click()
    assert "needs pyrealsense2" in log(win)

    def unplugged():
        raise RuntimeError("No device connected")

    monkeypatch.setattr(realsense, "DepthCamera", unplugged)
    win.depth_camera.toggle.click()
    assert "Could not start the depth camera: No device connected" in log(win)
    assert win.planning.camera is None


def test_calibrate_watch_plan_grip_and_release_on_the_simulated_hand(
    qapp, win, camera, monkeypatch
):
    gp = win.planning
    grip = fake_plan(monkeypatch)
    win.depth_camera.toggle.click()
    assert "Depth camera on: 160 x 120" in log(win)
    assert pump(qapp, lambda: gp.frame is not None)
    assert "Calibrate (step 12)" in gp.status and not win.grip.watch_btn.isEnabled()
    win.hand_eye.calibrate_btn.click()
    assert pump(qapp, lambda: gp.calibrating is None)
    assert "No hand connected: calibrating as if it is fully open." in log(win)
    assert "Calibrated: camera at 260, 20, 170 mm" in log(win)
    assert pump(qapp, lambda: "camera at 260, 20, 170 mm" in win.hand_eye.summary.text())

    connect_mock_hand(qapp, win)
    win.grip.watch_btn.click()
    assert gp.watching and "Watching" in gp.status
    assert pump(qapp, lambda: len(gp.points) == 0)
    shown: list = []
    show = gp.video.show_frame
    monkeypatch.setattr(gp.video, "show_frame", lambda img: (shown.append(img), show(img)))
    gp._hold_overlay = 0.0  # the calibration overlay would stay up 4 s
    camera.objects = ball()

    def orange() -> int:
        img = shown[-1] if shown else None
        return 0 if img is None else int((img == planning_ui.ORANGE_BGR).all(axis=2).sum())

    # the ball, 50 mm across at 21 cm (about 48 px at a 200 px focal length), painted orange
    assert pump(qapp, lambda: orange() > 500) and shown[-1].shape == (240, 320, 3)
    assert pump(qapp, lambda: "Grip, held in the twin: " + grip.name in log(win), timeout=30)
    assert "Measured: 1 convex part" in log(win)
    assert len(gp.twin.triangles) > 0, "the measured shape is drawn in the twin"
    assert pump(qapp, lambda: "Holding. Forces" in log(win), timeout=10)
    assert "thumb turns to 120" in log(win)
    assert gp.holding and len(gp.points) == 0, "no detection while the hand holds"
    assert pump(qapp, lambda: win.grip.open_btn.isEnabled())
    win.grip.open_btn.click()
    assert "Hand opened" in log(win) and not gp.holding and len(gp.twin.triangles) == 0
    # the object is still there once the hand is open: no new grip until the space is empty
    assert pump(qapp, lambda: len(gp.points) >= live.MIN_POINTS)
    for _ in range(int(live.STEADY_S * 60)):
        qapp.processEvents()
        time.sleep(0.02)
    assert gp.planning is None and not gp._armed and not gp.holding
    camera.objects = np.zeros((0, 3))
    assert pump(qapp, lambda: gp._armed)
    assert not gp.holding and log(win).count("Holding. Forces") == 1, "gripped once"
    win.grip.watch_btn.click()
    assert not gp.watching
    win.hand_eye.reference_btn.click()
    assert pump(qapp, lambda: "Reference image of the hand alone taken." in log(win))
    win.depth_camera.toggle.click()
    assert camera.closed and gp.camera is None and "Depth camera off." in log(win)


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        (dict(fits=False), "does not fit in front of the open hand"),
        (dict(held=()), "No grip held it in the twin"),
    ],
)
def test_no_grip_is_sent_when_nothing_held_in_the_twin(
    qapp, win, camera, monkeypatch, kwargs, said
):
    fake_plan(monkeypatch, **kwargs)
    calibrated(qapp, win)
    win.planning.set_watching(True)
    camera.objects = ball()
    assert pump(qapp, lambda: said in log(win), timeout=30)
    assert not win.planning.holding
    if kwargs.get("fits", True):
        assert len(win.planning.twin.triangles) > 0, "the measured shape is drawn"
    assert "Not gripped: trying again after 0.5 s in view." in log(win)
    assert pump(qapp, lambda: log(win).count(said) >= 2, timeout=30), "planned again"
    # the object leaves, a few stray points stay: the shape goes all the same
    camera.objects = 0.004 * (ball() - BALL_CENTRE) / 0.025 + BALL_CENTRE
    gp = win.planning
    assert pump(qapp, lambda: gp.planning is None and 0 < len(gp.points) < live.MIN_POINTS)
    assert pump(qapp, lambda: len(gp.twin.triangles) == 0), "gone with only stray points"
    camera.objects = np.zeros((0, 3))
    assert pump(qapp, lambda: gp.status == "Watching: hand an object to the open hand.")


def test_a_best_try_waits_for_grip_now_without_auto_grip(qapp, win, camera, monkeypatch):
    grip = fake_plan(monkeypatch, held=(True, False, False, False), best=False)
    calibrated(qapp, win)
    win.grip.auto.setChecked(False)
    win.planning.set_watching(True)
    camera.objects = ball()
    assert pump(qapp, lambda: "Grip, best try: " in log(win), timeout=30)
    assert "Planned: press Grip now." in win.planning.status
    # the ball is in front of every finger: little, ring and middle all close
    assert win.planning._pending == Grip(grip.rotate, (True, True, True))
    assert "Fingers where the camera sees the object: thumb+index+middle+ring+little" in log(win)
    assert not win.grip.grip_btn.isEnabled(), "no hand connected"
    win.planning.grip()
    assert "No hand connected (step 1): the grip is not sent." in log(win)


def test_a_sheet_at_the_pinch_spot_is_pinched_without_planning(qapp, win, camera, monkeypatch):
    def no_plan(shape, **kwargs):
        raise AssertionError("planned")

    monkeypatch.setattr(planner, "plan", no_plan)
    calibrated(qapp, win)
    connect_mock_hand(qapp, win)
    win.planning.set_watching(True)
    side = np.linspace(-0.008, 0.008, 40)
    y, z = np.meshgrid(side, side)
    camera.objects = live.PINCH_SPOT + np.column_stack([np.zeros(y.size), y.ravel(), z.ravel()])
    assert pump(qapp, lambda: "Holding. Forces" in log(win), timeout=20)
    assert "Object at the pinch spot (" in log(win) and "pinching, no planning" in log(win)
    assert "index closes to 460 onto the thumb" in log(win)
    assert "Measured:" not in log(win)


def test_a_grasp_opens_after_three_seconds_and_watches_again(qapp, win, camera, monkeypatch):
    assert planning_ui.HOLD_S == 3.0
    monkeypatch.setattr(planning_ui, "HOLD_S", 0.4)
    fake_plan(monkeypatch)
    calibrated(qapp, win)
    connect_mock_hand(qapp, win)
    win.planning.set_watching(True)
    camera.objects = ball()
    assert pump(qapp, lambda: "Holding. Forces" in log(win), timeout=30)
    assert win.planning.holding
    assert pump(qapp, lambda: "Hand opened" in log(win), timeout=5)
    assert "Held 0.4 s." in log(win)
    assert not win.planning.holding
    # still the same object in front of the open hand: no second grip until it is gone
    assert pump(qapp, lambda: len(win.planning.points) >= live.MIN_POINTS)
    for _ in range(int(live.STEADY_S * 60)):
        qapp.processEvents()
        time.sleep(0.02)
    assert win.planning.planning is None and not win.planning._armed
    assert log(win).count("Holding. Forces") == 1
    camera.objects = np.zeros((0, 3))
    assert pump(qapp, lambda: win.planning._armed)
    camera.objects = ball()
    assert pump(qapp, lambda: log(win).count("Holding. Forces") == 2, timeout=30)


def test_a_grip_that_fails_on_the_hand_is_logged_and_not_held(
    qapp, win, camera, monkeypatch, tmp_path
):
    fake_plan(monkeypatch)
    calibrated(qapp, win)
    connect_mock_hand(qapp, win)

    def broken(hand, grip, report=print, **kwargs):
        raise RuntimeError("no reply from the hand")

    monkeypatch.setattr(live, "grip_on_hand", broken)
    # the measured points cannot be saved: planning goes on without them
    monkeypatch.setattr(planning_ui, "planning_dir", lambda: tmp_path / "missing")
    win.planning.set_watching(True)
    camera.objects = ball()
    assert pump(qapp, lambda: "Grip failed: no reply from the hand" in log(win), timeout=30)
    assert not win.planning.holding and not win.planning._held_since
    assert not (tmp_path / "missing").exists()


def test_without_auto_grip_the_pinch_waits_for_grip_now(qapp, win, camera):
    calibrated(qapp, win)
    win.grip.auto.setChecked(False)
    win.planning.set_watching(True)
    side = np.linspace(-0.008, 0.008, 40)
    y, z = np.meshgrid(side, side)
    camera.objects = live.PINCH_SPOT + np.column_stack([np.zeros(y.size), y.ravel(), z.ravel()])
    assert pump(qapp, lambda: "pinching, no planning" in log(win), timeout=20)
    assert "Planned: press Grip now." in win.planning.status
    assert win.planning._pending == live.TipPinch()


def test_a_small_thick_thing_at_the_pinch_spot_waits_for_enough_points(
    qapp, win, camera, monkeypatch
):
    calibrated(qapp, win)
    monkeypatch.setattr(live, "thickness_at_spot", lambda points: 0.02)
    win.planning.set_watching(True)
    side = np.linspace(-0.008, 0.008, 40)
    y, z = np.meshgrid(side, side)
    camera.objects = live.PINCH_SPOT + np.column_stack([np.zeros(y.size), y.ravel(), z.ravel()])
    gp = win.planning
    assert pump(qapp, lambda: 0 < len(gp.points) < live.MIN_POINTS)
    assert pump(qapp, lambda: f"(needs {live.MIN_POINTS})" in gp.status, timeout=5)
    assert "pinching" not in log(win) and gp.planning is None
    trace = planning_ui.planning_dir() / "watch_trace.log"
    assert pump(qapp, trace.exists, timeout=3) and "armed=True" in trace.read_text()


def test_without_a_camera_the_steps_do_nothing(qapp, win):
    gp = win.planning
    assert gp.camera is None
    gp.calibrate()
    gp.retake_reference()
    gp.set_watching(True)
    gp.tick()
    gp.grip()
    assert gp.calibrating is None and not gp.watching and gp.frame is None


def test_a_ball_through_the_pinch_spot_is_planned_not_pinched(qapp, win, camera, monkeypatch):
    grip = fake_plan(monkeypatch)
    calibrated(qapp, win)
    win.planning.set_watching(True)
    # its front surface through the spot, as the camera sees it
    camera.objects = ball() - BALL_CENTRE + live.PINCH_SPOT - [0.025, 0, 0]
    assert pump(qapp, lambda: "Grip, held in the twin: " + grip.name in log(win), timeout=30)
    assert "At the pinch spot but " in log(win) and "pinching" not in log(win)


def test_a_failed_plan_or_calibration_is_logged(qapp, win, camera, monkeypatch):
    def broken(shape, **kwargs):
        raise RuntimeError("twin exploded")

    monkeypatch.setattr(planner, "plan", broken)
    calibrated(qapp, win)
    win.planning.set_watching(True)
    camera.objects = ball()
    assert pump(qapp, lambda: "Planning failed: twin exploded" in log(win), timeout=30)

    def no_fit(images):
        raise ValueError("no hand in view")

    monkeypatch.setattr(handeye, "calibrate_poses", no_fit)
    win.hand_eye.calibrate_btn.click()
    assert pump(qapp, lambda: "Calibration failed: no hand in view" in log(win))


def test_a_loose_fit_and_another_resolution_ask_for_a_new_calibration(
    qapp, win, camera, monkeypatch
):
    monkeypatch.setattr(
        handeye, "calibrate_poses", lambda images: handeye.CameraPose(POSE.rot, POSE.pos, 0.01)
    )
    calibrated(qapp, win)
    assert "The fit is loose" in log(win)
    win.planning.stop_camera()
    camera.intrinsics = realsense.Intrinsics(320, 240, 200.0, 200.0, 160.0, 120.0)
    win.planning.start_camera()
    assert "for another resolution: calibrate again" in log(win) and win.planning.rig is None
    win.planning.stop_camera()


def test_calibration_moves_the_connected_hand_through_its_poses(qapp, win, camera):
    connect_mock_hand(qapp, win)
    calibrated(qapp, win)
    assert "Calibrated" in log(win)
    assert pump(qapp, lambda: not win.session.snapshot().busy)


def test_the_twin_view_draws_points_and_the_measured_shape(qapp):
    view = planning_ui.ObjectTwinView()
    if view.renderer is None:
        pytest.skip("no offscreen rendering")
    tri = np.array([[[0.05, 0.0, 0.15], [0.05, 0.03, 0.15], [0.05, 0.0, 0.19]]])
    view.set_object(ball(), tri)
    assert len(view.points) == planning_ui.SHOW_POINTS
    view.resize(200, 200)
    view.show_angles(OPEN6)
    assert view.pixmap() is not None and not view.pixmap().isNull()
    view.clear_shape()
    assert len(view.triangles) == 0
    view.close_renderer()


class FakeRS(types.ModuleType):
    """Just enough of pyrealsense2 for `realsense`: a pipeline of synthetic frames."""

    def __init__(self, depth: np.ndarray) -> None:
        super().__init__("pyrealsense2")
        self._depth = depth
        ns = types.SimpleNamespace
        self.stream = ns(depth="depth", color="color")
        self.format = ns(z16="z16", bgr8="bgr8")
        self.camera_info = ns(name="name", serial_number="serial")
        rs = self

        class Device:
            def get_info(self, what):
                return {"name": "Intel RealSense D435I", "serial": "123"}[what]

            def first_depth_sensor(self):
                return ns(get_depth_scale=lambda: 0.001)

        class Frames:
            def get_depth_frame(self):
                return ns(get_data=lambda: (rs._depth * 1000).astype(np.uint16))

            def get_color_frame(self):
                return ns(get_data=lambda: np.zeros((*rs._depth.shape, 3), np.uint8))

        class Pipeline:
            def start(self, config):
                intr = ns(width=160, height=120, fx=100.0, fy=100.0, ppx=80.0, ppy=60.0)
                video = ns(get_intrinsics=lambda: intr)
                # the colour sensor 15 mm to the side, turned by 90° about the optical axis
                to_color = ns(rotation=[0, 1, 0, -1, 0, 0, 0, 0, 1], translation=[0.015, 0, 0])
                stream = ns(
                    as_video_stream_profile=lambda: video, get_extrinsics_to=lambda other: to_color
                )
                return ns(get_device=Device, get_stream=lambda which: stream)

            def wait_for_frames(self, timeout_ms=1000):
                return Frames()

            def poll_for_frames(self):
                return Frames() if rs.frames_ready else None

            def stop(self):
                rs.stopped = True

        self.frames_ready = True
        self.stopped = False
        self.pipeline = Pipeline
        self.config = lambda: ns(enable_stream=lambda *a: None)
        self.context = lambda: ns(devices=[Device()])


def test_the_realsense_reader_gives_metres_and_medians(monkeypatch):
    depth = np.full((120, 160), 0.25, np.float32)
    depth[:, :10] = 0.0
    fake = FakeRS(depth)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    assert realsense.connected() == ["Intel RealSense D435I (123)"]
    cam = realsense.DepthCamera()
    assert cam.intrinsics == INTR
    view = cam.color_view
    # column-major: the first three numbers are where the depth frame's x points
    assert np.allclose(view.rot @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert np.allclose(view.pos, [0.015, 0.0, 0.0])
    u, v = view.pixels(np.array([[0.0, 0.0, 0.25], [0.0, 0.0, -0.1], [5.0, 0.0, 0.25]]))
    assert u.tolist() == [86] and v.tolist() == [60]  # behind and outside the image: dropped
    assert np.allclose(cam.read().depth[:, 20], 0.25)
    med = cam.median(3)
    assert med[0, 0] == 0.0 and np.isclose(med[0, 50], 0.25)
    assert cam.poll() is not None
    fake.frames_ready = False
    assert cam.poll() is None
    cam.close()
    assert fake.stopped
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    assert realsense.connected() == []
