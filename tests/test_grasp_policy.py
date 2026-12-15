import csv
import time

import numpy as np
import pytest

from inspire_teleop import grasp_policy as gp


def write_policy(path, inputs=gp.HAND_OBS, action=(0.0,) * 6):
    """A policy whose net answers `action` whatever it sees (zero weights)."""
    n = len(inputs)
    np.savez(
        path,
        inputs=np.array(inputs),
        mean=np.zeros(n),
        var=np.ones(n),
        clip=np.array(5.0),
        seconds=np.array(3.0),
        since_max=np.array(0.87),
        w0=np.zeros((8, n)),
        b0=np.zeros(8),
        w1=np.zeros((6, 8)),
        b1=np.array(action),
    )
    return path


def test_constants_match_the_twin():
    handover = pytest.importorskip("inspire_teleop.twin.handover")
    config = handover.TaskConfig()
    assert gp.HAND_OBS == handover.HAND_OBS
    assert gp.OBS_SIZE == handover.HandoverTask.OBS_SIZE
    assert tuple(gp.READY) == config.ready and gp.CONTACT_G == config.grasp_g


def test_a_policy_that_needs_what_the_hand_lacks_is_refused(tmp_path):
    with pytest.raises(ValueError, match="hand-only"):
        gp.NumpyPolicy(write_policy(tmp_path / "p.npz", inputs=tuple(range(34))))


def test_numpy_policy_matches_a_hand_computed_mlp(tmp_path):
    rng = np.random.default_rng(0)
    n = len(gp.HAND_OBS)
    w0, b0, w1, b1 = (
        rng.normal(size=(4, n)),
        rng.normal(size=4),
        rng.normal(size=(6, 4)),
        rng.normal(size=6),
    )
    path = tmp_path / "p.npz"
    np.savez(path, inputs=np.array(gp.HAND_OBS), mean=np.full(n, 0.5), var=np.full(n, 4.0),
             clip=np.array(5.0), seconds=np.array(3.0), since_max=np.array(0.87),
             w0=w0, b0=b0, w1=w1, b1=b1)  # fmt: skip
    obs = rng.normal(size=gp.OBS_SIZE)
    x = (obs[list(gp.HAND_OBS)] - 0.5) / 2.0
    h = w0 @ x + b0
    expected = w1 @ np.where(h > 0, h, np.exp(h) - 1) + b1
    assert gp.NumpyPolicy(path)(obs) == pytest.approx(expected, rel=1e-5)


def test_the_hand_waits_open_then_pinches_before_the_other_fingers(tmp_path):
    # a policy asking to close everything, with the thumb turned out
    ctl = gp.GraspController(
        gp.NumpyPolicy(write_policy(tmp_path / "p.npz", action=(-1.0,) * 5 + (1.0,)))
    )
    angles, no_force = np.full(6, 1000.0), np.zeros(6)
    assert ctl.step(angles, no_force, seen=False, t=0.0) == pytest.approx(gp.READY)
    targets = ctl.step(angles, no_force, seen=True, t=0.5)
    assert targets[:3] == pytest.approx(gp.READY[:3])  # others wait for the pinch
    assert targets[3:5] == pytest.approx([0.0, 0.0]) and targets[5] == 36.0
    pinch = np.array([0, 0, 0, 300, 400, 0.0])
    assert ctl.step(angles, pinch, seen=True, t=0.6) == pytest.approx([0, 0, 0, 0, 0, 36])
    obs = ctl.observation(angles, pinch, t=10.0)
    assert obs[34] == 1.0 and obs[35] == pytest.approx(0.87)  # held at what training saw
    ctl.reset()
    assert ctl.step(angles, no_force, seen=False, t=11.0) == pytest.approx(gp.READY)


class FakeCamera:
    """Empty palm for `empty` frames, then a block lying still in it."""

    def __init__(self, empty: int) -> None:
        self.seq, self.empty = 0, empty

    def read(self, last_seq=0, timeout=1.0):
        time.sleep(1 / 120)
        self.seq += 1
        frame = np.full((480, 640, 3), 60, np.uint8)
        if self.seq > self.empty:
            frame[150:300, 250:420] = 220
        return frame, self.seq / 30, self.seq


def test_the_runner_waits_for_the_palm_then_pinches_and_films_each_try(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "SETTLE_S", 0.05)
    sent = []
    runner = gp.GraspRunner(
        FakeCamera(empty=40),
        lambda: np.concatenate([np.full(6, 1000.0), np.zeros(6)]),
        sent.append,
        None,
        tmp_path,
    )
    runner.start()
    deadline = time.monotonic() + 10
    while not runner.palm[2] and time.monotonic() < deadline and not runner.error:
        time.sleep(0.02)
    time.sleep(0.1)
    runner.new_trial()
    time.sleep(0.3)
    runner.stop()
    assert runner.error == "" and runner.palm[0] < 0.25  # the next try pictured a full palm
    assert any(np.allclose(t, [1000, 1000, 1000, 0, 0, 36]) for t in sent)
    with (tmp_path / "try_001" / "frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    seen = [int(r["seen"]) for r in rows]
    assert seen[0] == 0 and seen[-1] == 1
    assert (tmp_path / "try_001" / "scene.avi").stat().st_size > 0
    assert (tmp_path / "try_002" / "frames.csv").exists()


class NoFrames:
    def read(self, last_seq=0, timeout=1.0):
        time.sleep(0.01)
        raise TimeoutError


def test_the_runner_reports_a_camera_without_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "SETTLE_S", 0.05)
    runner = gp.GraspRunner(NoFrames(), lambda: np.zeros(12), lambda t: None, None, tmp_path)
    runner.start()
    runner.join(timeout=5)
    assert runner.error == "no scene camera frames" and not runner.ready


def test_the_runner_skips_frames_without_hand_readings(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "SETTLE_S", 0.05)
    sent = []
    runner = gp.GraspRunner(
        FakeCamera(empty=1000), lambda: np.full(12, np.nan), sent.append, None, tmp_path
    )
    runner.start()
    deadline = time.monotonic() + 5
    while not runner.ready and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.1)
    runner.stop()
    assert runner.ready and runner.steps == 0 and len(sent) == 1  # only the ready pose


def test_the_scripted_pinch_holds_the_can_in_the_twin():
    pytest.importorskip("mujoco")
    handover = pytest.importorskip("inspire_teleop.twin.handover")
    task = handover.HandoverTask()
    held = 0
    seeds = range(2_000_000, 2_000_010)
    for seed in seeds:
        task.reset(seed=seed)
        ctl, done, info = gp.GraspController(), False, {}
        while not done:
            s = task.sim
            targets = ctl.step(s.angles, s.forces, seen=s.time >= task.seen, t=s.time)
            _, _, terminated, truncated, info = task.step(targets / 500.0 - 1.0)
            done = terminated or truncated
        held += info["success"]
    feasible = sum(handover.feasible(handover.HandoverTask(), s) for s in seeds)
    assert held >= feasible - 1
