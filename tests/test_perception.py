import os

import numpy as np
import pytest

pytest.importorskip("mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")

from inspire_teleop.planning import perception  # noqa: E402
from inspire_teleop.planning.objects import ObjectSpec  # noqa: E402

AXES = np.vstack([np.eye(3), -np.eye(3)])
CUBE = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


@pytest.fixture(scope="module", autouse=True)
def rendering():
    try:
        perception.capture(ObjectSpec("sphere", (0.02,), (0.05, 0.0, 0.17)))
    except Exception as exc:  # no OpenGL context on this machine
        pytest.skip(f"offscreen rendering unavailable: {exc}")


def reach(obj: ObjectSpec) -> np.ndarray:
    return np.array([obj.half_extent(a) + np.asarray(obj.pos) @ a for a in AXES])


def test_the_cameras_measure_a_box_to_a_few_millimetres_as_one_part():
    box = ObjectSpec("box", (0.015, 0.03, 0.02), (0.045, 0.005, 0.175), mass=0.03)
    seen = perception.measure(box, np.random.default_rng(1))
    assert seen is not None and seen.kind == "mesh" and len(seen.parts) == 1
    assert np.abs(reach(seen) - reach(box)).max() < 0.004
    assert perception.MASS_RANGE[0] <= seen.mass <= perception.MASS_RANGE[1]


def test_an_l_is_measured_as_two_convex_parts():
    bar = CUBE * (0.01, 0.035, 0.008)
    leg = CUBE * (0.01, 0.01, 0.016) + (0.0, -0.025, 0.024)
    shape = ObjectSpec.mesh([bar, leg], (0.040, 0.0, 0.165))
    seen = perception.measure(shape, np.random.default_rng(1))
    assert seen is not None and len(seen.parts) == 2


def test_nothing_in_view_measures_nothing():
    gone = ObjectSpec("sphere", (0.01,), (2.0, 2.0, 2.0))
    assert perception.measure(gone) is None


def test_a_stray_point_is_dropped_and_a_convex_hull_has_little_concavity():
    rng = np.random.default_rng(0)
    surface = rng.normal(size=(800, 3))
    surface = 0.02 * surface / np.linalg.norm(surface, axis=1, keepdims=True)
    stray = np.array([[0.1, 0.1, 0.1]])
    kept = perception.without_strays(perception.thinned(np.vstack([surface, stray])))
    assert np.linalg.norm(kept, axis=1).max() < 0.03
    assert perception.concavity(kept, ()) == 0.0  # no camera sees a face: nothing to judge
    assert len(perception.split(kept, (), rng)) == 1


def test_a_view_sees_only_faces_in_front_of_it_in_the_image_and_before_the_hand():
    far = np.full((perception.RESOLUTION[1], perception.RESOLUTION[0]), 9.0)
    view = perception.View(np.zeros(3), np.eye(3), 200.0, far)
    ahead, facing = np.array([0.0, 0.0, -0.5]), np.array([0.0, 0.0, 1.0])
    assert view.sees(ahead, facing)
    assert not view.sees(ahead, -facing)
    assert not view.sees(np.array([0.0, 0.0, 0.5]), -facing)  # behind the camera
    assert not view.sees(np.array([5.0, 0.0, -0.5]), np.array([-1.0, 0.0, 0.1]))  # off the image
    near = perception.View(np.zeros(3), np.eye(3), 200.0, np.full_like(far, 0.3))
    assert not near.sees(ahead, facing)  # the hand is in front of it


def test_a_split_stops_before_a_part_too_small_for_a_hull(monkeypatch):
    points = np.random.default_rng(0).normal(size=(50, 3))
    monkeypatch.setattr(perception, "concavity", lambda *_: 1.0)
    monkeypatch.setattr(perception, "_kmeans", lambda p, k, rng: [p[:-3], p[-3:]])
    assert len(perception.split(points, (), np.random.default_rng(0))) == 1


def test_one_camera_where_the_real_one_is_measures_from_its_side():
    from inspire_teleop.planning import scene
    from inspire_teleop.planning.handeye import FACING_PALM, CameraPose
    from inspire_teleop.planning.realsense import Intrinsics

    cameras, fovy, resolution = scene.DEPTH_CAMERAS, scene.DEPTH_FOVY, perception.RESOLUTION
    pose = CameraPose(FACING_PALM, np.array([0.28, 0.05, 0.11]))
    try:
        perception.use_real_camera(pose, Intrinsics(848, 480, 430.0, 430.0, 424.0, 242.0))
        assert perception.RESOLUTION == (424, 240)
        assert [c[0] for c in scene.DEPTH_CAMERAS] == ["depth_real"]
        assert scene.DEPTH_FOVY == pytest.approx(58.3, abs=0.1)
        box = ObjectSpec("box", (0.015, 0.03, 0.02), (0.045, 0.005, 0.175), mass=0.03)
        seen = perception.measure(box, np.random.default_rng(1))
        assert seen is not None
        assert np.abs(reach(seen) - reach(box))[[0, 1, 2, 4, 5]].max() < 0.004, "but the back"
    finally:
        scene.set_depth_cameras(cameras, fovy)
        perception.RESOLUTION = resolution
