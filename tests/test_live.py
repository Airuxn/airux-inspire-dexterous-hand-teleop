import numpy as np
import pytest

pytest.importorskip("mujoco")

from inspire_teleop.planning import handeye, live  # noqa: E402
from inspire_teleop.planning.planner import CLOSED, OPEN, Grip, Timing  # noqa: E402
from inspire_teleop.planning.realsense import Intrinsics  # noqa: E402

OPEN6 = np.full(6, 1000.0)
INTR = Intrinsics(160, 120, 100.0, 100.0, 80.0, 60.0)
# the camera 25 cm in front of the palm, a little up, looking at it
POSE = handeye.CameraPose(handeye.FACING_PALM, np.array([0.26, 0.02, 0.17]))


def render(points_hand: np.ndarray) -> np.ndarray:
    """A depth image (nearest point per pixel) of hand-frame points seen from `POSE`."""
    cam = (points_hand - POSE.pos) @ POSE.rot
    cam = cam[cam[:, 2] > 0]
    u = np.round(cam[:, 0] / cam[:, 2] * INTR.fx + INTR.cx).astype(int)
    v = np.round(cam[:, 1] / cam[:, 2] * INTR.fy + INTR.cy).astype(int)
    ok = (u >= 0) & (u < INTR.width) & (v >= 0) & (v < INTR.height)
    depth = np.full((INTR.height, INTR.width), np.inf)
    np.minimum.at(depth, (v[ok], u[ok]), cam[ok, 2])
    return np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)


def test_pixels_become_points_on_their_rays():
    depth = np.zeros((INTR.height, INTR.width), np.float32)
    depth[60, 80], depth[10, 130] = 0.5, 0.25
    pts = INTR.points(depth)
    assert len(pts) == 2
    assert np.allclose(pts[np.argmax(pts[:, 2])], [0.0, 0.0, 0.5])
    assert np.allclose(pts[np.argmin(pts[:, 2])], [0.125, -0.125, 0.25])


def test_icp_recovers_a_known_camera_pose():
    model, normals = handeye.hand_surface_normals(OPEN6, 4000)
    seen = (model[::3] - POSE.pos) @ POSE.rot  # camera frame
    start = handeye.FACING_PALM @ handeye._turn(1, 8) @ handeye._turn(0, -6)
    fit = handeye.icp(seen, model, start, POSE.pos + 0.01, steps=60, normals=normals)
    assert fit.rms_m < 0.0005
    assert np.allclose(fit.pos, POSE.pos, atol=0.001)
    rough = handeye.icp(seen, model, POSE.rot, POSE.pos + 0.002, steps=30)
    assert rough.rms_m < 0.002, "point to point, from near the answer"
    assert np.array_equal(handeye._rotation(np.zeros(3)), np.eye(3)), "no turn"


def test_calibration_from_images_finds_the_camera():
    bent = np.array([500.0, 500, 500, 500, 1000, 1000])
    images = []
    for angles in (OPEN6, bent):
        surface = handeye.hand_surface(angles, 60_000, seed=1)
        images.append((INTR.points(render(surface)), angles))
    fit = handeye.calibrate_poses(images)
    assert np.allclose(fit.pos, POSE.pos, atol=0.004)
    assert fit.rms_m < 0.002


def test_a_saved_pose_loads_back(tmp_path):
    POSE.save(tmp_path / "pose.json", INTR)
    pose, intr = handeye.CameraPose.load(tmp_path / "pose.json")
    assert np.allclose(pose.rot, POSE.rot) and np.allclose(pose.pos, POSE.pos)
    assert intr == INTR


def test_an_object_in_front_of_the_palm_is_found_and_the_hand_is_not(tmp_path):
    hand = handeye.hand_surface(OPEN6, 60_000)
    reference = render(hand)
    rig = live.Rig(INTR, POSE, reference)
    assert len(rig.object_points(reference)) == 0
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(20_000, 3))
    ball = 0.025 * ball / np.linalg.norm(ball, axis=1, keepdims=True) + (0.05, 0.0, 0.17)
    points = rig.object_points(render(np.vstack([hand, ball])))
    assert len(points) >= live.MIN_POINTS
    assert np.abs(np.linalg.norm(points - (0.05, 0.0, 0.17), axis=1) - 0.025).max() < 0.004
    shape = rig.measure(points, rng)
    assert shape is not None and shape.kind == "mesh"
    assert abs(shape.pos[0] - 0.05) < 0.02  # the hidden back is filled by the hull
    assert rig.measure(points[: live.MIN_POINTS - 1]) is None, "too few points: nothing there"
    rig.save(tmp_path)
    again = live.Rig.load(tmp_path)
    assert again is not None and np.array_equal(again.reference, reference)
    assert live.Rig.load(tmp_path / "none") is None
    assert "camera at 260, 20, 170 mm" in live.calibration_summary(tmp_path)
    assert live.calibration_summary(tmp_path / "none") == "not calibrated"


def test_the_hand_lookup_matches_the_nearest_twin_point_away_from_its_edge():
    rig = live.Rig(INTR, POSE, np.zeros((INTR.height, INTR.width), np.float32))
    rig.prepare()
    rng = np.random.default_rng(2)
    points = rng.uniform(live.ZONE_LO, live.ZONE_HI, size=(20_000, 3))
    _, dist = handeye._nearest(points, rig._hand)
    idx = np.floor((points - live.ZONE_LO) / live.VOXEL_M).astype(int)
    near = rig._near_hand[idx[:, 0], idx[:, 1], idx[:, 2]]
    # a voxel's centre is at most half its diagonal from the point
    edge = np.sqrt(3) / 2 * live.VOXEL_M
    assert near[dist < live.ON_HAND_M - edge].all()
    assert not near[dist > live.ON_HAND_M + edge].any()
    assert (dist < live.ON_HAND_M).sum() > 100, "the zone reaches the hand"


def test_an_object_counts_as_handed_over_once_it_stays_in_view():
    steady = live.Steady()
    seen = np.zeros((live.MIN_POINTS, 3))
    assert not steady.update(seen, 0.0)
    # the detected part of a held object shifts from frame to frame: that is no reason to wait
    assert not steady.update(seen + 0.05, live.STEADY_S / 2)
    assert steady.update(seen - 0.03, live.STEADY_S + 0.01)
    assert steady.still_for(live.STEADY_S + 0.01) == pytest.approx(live.STEADY_S + 0.01)
    assert not steady.update(seen[:10], 2 * live.STEADY_S), "gone"
    assert steady.still_for(2 * live.STEADY_S) == 0.0, "the clock starts again"
    assert not steady.update(seen, 2.5 * live.STEADY_S)


class FakeHand:
    def __init__(self) -> None:
        self.sent: list[list[float]] = []
        self.limits: tuple = ()

    def set_speeds(self, speeds) -> None:
        self.limits += (("speed", speeds),)

    def set_forces(self, forces) -> None:
        self.limits += (("force", forces),)

    def set_angles(self, angles) -> None:
        self.sent.append(list(angles))

    def get_forces(self) -> list[int]:
        # thumb and index touch once they were sent closed twice
        closing = sum(a[3] == CLOSED for a in self.sent)
        return [0, 0, 0, 300, 300, 0] if closing >= 2 else [0] * 6


def test_the_hand_runs_the_twins_sequence_pinch_first():
    hand, said = FakeHand(), []
    grip = Grip(120.0, (True, False, True), pinch_first=True)
    forces = live.grip_on_hand(hand, grip, Timing(), report=said.append, sleep=lambda s: None)
    assert hand.limits == (("speed", 1000), ("force", live.FORCE_SET))
    assert hand.sent[0] == [OPEN] * 5 + [120.0], "the thumb turns first, the fingers open"
    assert hand.sent[1] == [OPEN, OPEN, OPEN, CLOSED, CLOSED, 120.0], "pinch before the extras"
    assert hand.sent[-1] == [CLOSED, OPEN, CLOSED, CLOSED, CLOSED, 120.0]
    assert forces[3] == 300 and said[0] == "thumb turns to 120"


def test_the_tip_pinch_places_the_thumb_then_closes_the_index():
    hand, said = FakeHand(), []
    live.grip_on_hand(hand, live.TipPinch(), Timing(), report=said.append, sleep=lambda s: None)
    assert hand.sent == [[OPEN] * 4 + [540, 104], [OPEN] * 3 + [460, 540, 104]]
    assert said == ["thumb to bend 540, turn 104", "index closes to 460 onto the thumb"]


def test_the_pinch_spot_is_where_the_twins_tips_meet():
    mujoco = pytest.importorskip("mujoco")
    from inspire_teleop.twin.mujoco_twin import load_model, set_pose

    model = load_model()
    data = mujoco.MjData(model)
    p = live.TipPinch()
    set_pose(model, data, np.array([OPEN] * 3 + [p.index, p.thumb_bend, p.thumb_rotate]))
    thumb, index = data.body("thumb_pad").xpos, data.body("index_pad").xpos
    assert np.linalg.norm(thumb - index) < 0.005
    assert np.linalg.norm((thumb + index) / 2 - live.PINCH_SPOT) < 0.002
    spot = live.PINCH_SPOT + np.array([[0, 0, 0], [0, 0.009, 0], [0, 0, 0.02]])
    assert live.at_pinch_spot(spot) == 2


def test_a_sheet_at_the_pinch_spot_is_thin_and_a_can_through_it_is_not():
    rng = np.random.default_rng(0)
    flat = rng.uniform(-0.04, 0.04, (3000, 2))
    noise = rng.normal(0, 0.002, 3000)
    sheet = live.PINCH_SPOT + np.column_stack([flat, noise])
    assert live.thickness_at_spot(sheet) < live.THIN_M
    # the front half of an upright can, radius 33 mm, its surface through the spot
    a, h = rng.uniform(-np.pi / 2, np.pi / 2, 3000), rng.uniform(-0.06, 0.06, 3000)
    can = np.column_stack([0.033 * np.cos(a), 0.033 * np.sin(a), h]) - [0.033, 0, 0]
    can = can + live.PINCH_SPOT + np.column_stack([noise, np.zeros((3000, 2))])
    assert live.at_pinch_spot(can) >= live.PINCH_MIN_POINTS
    assert live.thickness_at_spot(can) > live.THIN_M
    assert live.thickness_at_spot(np.zeros((0, 3))) == 0.0, "nothing near the spot"


def test_only_the_fingers_with_the_object_in_their_way_close():
    rng = np.random.default_rng(0)

    def front(r: float, c: tuple[float, float, float]) -> np.ndarray:
        p = rng.normal(size=(20_000, 3))
        p = r * p / np.linalg.norm(p, axis=1, keepdims=True) + c
        return p[p[:, 0] >= c[0]]  # the half the camera sees

    from inspire_teleop.planning.objects import PALM_X

    # little, ring, middle
    bottle = front(0.035, (PALM_X + 0.04, -0.005, 0.19))
    assert live.fingers_in_reach(bottle) == (True, True, True)
    by_middle = front(0.02, (PALM_X + 0.025, 0.02, 0.18))
    assert live.fingers_in_reach(by_middle) == (False, True, True)
    above = front(0.02, (PALM_X + 0.03, 0.0, 0.29))
    assert live.fingers_in_reach(above) == (False, False, False)
    assert live.fingers_in_reach(np.zeros((0, 3))) == (False, False, False)
    grip = live.with_fingers_in_reach(Grip(300.0, (True, True, True), pinch_first=True), by_middle)
    assert grip == Grip(300.0, (False, True, True), pinch_first=True)
    none = live.with_fingers_in_reach(Grip(300.0, (True, True, True), pinch_first=True), above)
    assert none == Grip(300.0), "only thumb and index: nothing waits for their pinch"
    assert live.with_fingers_in_reach(Grip(120.0), bottle).extras == (True, True, True)
