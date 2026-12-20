"""The real depth camera in front of the real hand: the object's points in the hand frame and
the shape the planner plans on.

`Rig` holds the camera's pose relative to the hand (`handeye.calibrate`) and a reference
depth image of the open hand with nothing in front of it. A pixel is the object's where it is
nearer than the reference by `NEARER_M` and its point lies in front of the palm (`ZONE`),
not on the twin hand's own surface.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from ..pinch import PinchConfig
from .handeye import CameraPose, _nearest, hand_surface
from .objects import PALM_X, ObjectSpec
from .perception import View, from_points
from .planner import CONTACT_G, EXTRA_NAMES, OPEN, Grip, Timing
from .realsense import Intrinsics

NEARER_M = 0.008  # the D435i's depth noise at 25 cm is a few millimetres
ON_HAND_M = 0.006  # points this near the open hand's surface are the hand's
# where an object to grip can be, in the hand frame (metres): in front of the palm, beside
# the thumb, from the base of the fingers to above their tips
ZONE = ((PALM_X, 0.16), (-0.07, 0.14), (0.07, 0.30))
ZONE_LO, ZONE_HI = np.array([z[0] for z in ZONE]), np.array([z[1] for z in ZONE])
VOXEL_M = 0.001  # the hand's surface is looked up at this resolution
MIN_POINTS = 150  # fewer: nothing there
STEADY_S = 0.5  # the object counts as handed over once it stays in view this long


@dataclass
class Rig:
    intrinsics: Intrinsics
    pose: CameraPose
    reference: np.ndarray  # depth of the open hand alone, metres; 0 where none
    _hand: np.ndarray = field(default_factory=lambda: hand_surface(np.full(6, 1000.0), 12_000))

    def view(self) -> View:
        """The camera as `perception` sees one: its axes right, up, back in the hand frame."""
        i = self.intrinsics
        rot = self.pose.rot @ np.diag([1.0, -1.0, -1.0])
        ref = np.where(self.reference > 0, self.reference, np.inf)
        return View(self.pose.pos, rot, (i.fx + i.fy) / 2, ref, (i.width, i.height), (i.cx, i.cy))

    def object_points(self, depth: np.ndarray) -> np.ndarray:
        """Hand-frame points of what is in front of the open hand that the reference lacks."""
        nearer = (depth > 0) & ((self.reference == 0) | (depth < self.reference - NEARER_M))
        points = self.pose.to_hand(self.intrinsics.points(depth, nearer))
        points = points[((points >= ZONE_LO) & (points <= ZONE_HI)).all(axis=1)]
        idx = np.floor((points - ZONE_LO) / VOXEL_M).astype(int)
        return points[~self._near_hand[idx[:, 0], idx[:, 1], idx[:, 2]]]

    def prepare(self) -> None:
        """Build the lookup `object_points` needs now rather than on its first frame."""
        _ = self._near_hand

    @cached_property
    def _near_hand(self) -> np.ndarray:
        """Voxels of `ZONE` (`VOXEL_M` on a side) whose centre is within `ON_HAND_M` of the
        open hand's surface. On the D435i's frames (1800 points in the zone) `object_points`
        took 6 ms with it, 117 ms searching the nearest twin point for each."""
        shape = np.floor((ZONE_HI - ZONE_LO) / VOXEL_M).astype(int) + 1
        near = np.zeros(shape, bool)
        reach = int(np.ceil(ON_HAND_M / VOXEL_M)) + 1
        steps = np.arange(-reach, reach + 1)
        offsets = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1).reshape(-1, 3)
        # a cell further than this from the point's own cell is further than ON_HAND_M
        offsets = offsets[np.linalg.norm(offsets, axis=1) <= ON_HAND_M / VOXEL_M + np.sqrt(3)]
        hand = self._hand[
            ((self._hand >= ZONE_LO - ON_HAND_M) & (self._hand <= ZONE_HI + ON_HAND_M)).all(axis=1)
        ]
        base = np.floor((hand - ZONE_LO) / VOXEL_M).astype(int)
        for off in offsets:
            cells = base + off
            centres = ZONE_LO + (cells + 0.5) * VOXEL_M
            close = np.linalg.norm(centres - hand, axis=1) <= ON_HAND_M
            cells = cells[close & ((cells >= 0) & (cells < shape)).all(axis=1)]
            near[cells[:, 0], cells[:, 1], cells[:, 2]] = True
        return near

    def measure(
        self, points: np.ndarray, rng: np.random.Generator | None = None
    ) -> ObjectSpec | None:
        if len(points) < MIN_POINTS:
            return None
        return from_points(points, (self.view(),), rng)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.pose.save(folder / "camera_to_hand.json", self.intrinsics)
        np.save(folder / "hand_reference.npy", self.reference)

    @staticmethod
    def load(folder: Path) -> Rig | None:
        pose_file, ref_file = folder / "camera_to_hand.json", folder / "hand_reference.npy"
        if not (pose_file.exists() and ref_file.exists()):
            return None
        pose, intrinsics = CameraPose.load(pose_file)
        return Rig(intrinsics, pose, np.load(ref_file))


class Steady:
    """Whether the camera has seen the object, at least `min_points` of it, in every frame
    for `STEADY_S`. Where its points lie is not checked: on a held bottle the D435i saw 4000
    to 12 700 points a frame and their median moved 19 mm a second (median of 105 s), so a
    6 mm stillness test almost never passed."""

    def __init__(self) -> None:
        self._since: float | None = None

    def update(self, points: np.ndarray, t: float, min_points: int = MIN_POINTS) -> bool:
        if len(points) < min_points:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return t - self._since >= STEADY_S

    def still_for(self, t: float) -> float:
        """Seconds the object has been in view; 0 when too few points."""
        return 0.0 if self._since is None else t - self._since


TIMING = Timing()
FORCE_SET = 500  # the force limit the twin's stall torque was fitted at (twin.handover)
# where the twin's thumb and index pads meet (3 mm apart) at the pinch assist's pose, hand
# frame: an object here is pinched between the tips, without planning. On a sheet there the
# twin's tips press 170-1030 g, but under its pushes the sheet turns about them past the
# planner's 10 degrees, so the planner never picks it
PINCH_SPOT = np.array([0.062, 0.028, 0.191])
PINCH_RADIUS_M = 0.010
PINCH_MIN_POINTS = 20
# only something thin there is pinched: within `THIN_RADIUS_M` of the spot its points lie
# within `THIN_M` of a plane. Rendered from the 17:02 calibration with 2 mm depth noise, sheets
# measured 2.5-6.4 mm, cans and bottles 25-45 mm in radius through the spot 11-20 mm
THIN_RADIUS_M = 0.05
THIN_M = 0.008


@dataclass(frozen=True)
class TipPinch:
    """Thumb and index tip to tip, the pose and order of teleoperation's pinch assist: the
    thumb goes to its place with the index open, then the index closes onto it."""

    thumb_bend: float = PinchConfig.thumb_bend
    thumb_rotate: float = PinchConfig.thumb_rotate
    index: float = PinchConfig.index_final
    name: str = "thumb and index tip to tip (pinch)"


def at_pinch_spot(points: np.ndarray) -> int:
    """How many of the object's points lie within `PINCH_RADIUS_M` of `PINCH_SPOT`."""
    return int((np.linalg.norm(points - PINCH_SPOT, axis=1) <= PINCH_RADIUS_M).sum())


def thickness_at_spot(points: np.ndarray) -> float:
    """How thick the object is around `PINCH_SPOT`, metres: the 5th to 95th percentile of its
    points within `THIN_RADIUS_M` along the direction they spread least in."""
    near = points[np.linalg.norm(points - PINCH_SPOT, axis=1) <= THIN_RADIUS_M]
    if len(near) < 4:
        return 0.0
    least = np.linalg.eigh(np.cov(near.T))[1][:, 0]
    lo, hi = np.percentile(near @ least, (5, 95))
    return float(hi - lo)


REACH_M = 0.015  # an object point this near where a finger passes while closing is in its way
REACH_MIN_POINTS = 30  # fewer in its way: the finger stays open


@lru_cache(maxsize=1)
def _finger_sweeps() -> tuple[np.ndarray, ...]:
    """Surface points of little, ring and middle (`EXTRA_NAMES`) at closures from open to
    closed, the rest of the hand open: where each passes while it closes."""
    count, closures = 6000, np.linspace(OPEN, 0.0, 6)
    still = hand_surface(np.full(6, OPEN), count)
    sweeps = []
    for actuator in range(len(EXTRA_NAMES)):
        seen = []
        for c in closures[1:]:
            angles = np.full(6, OPEN)
            angles[actuator] = c
            moved = hand_surface(angles, count)
            # the same seed samples the same surface spots: those that moved are this finger's
            seen.append(moved[np.linalg.norm(moved - still, axis=1) > 1e-6])
        sweeps.append(np.concatenate(seen))
    return tuple(sweeps)


def fingers_in_reach(points: np.ndarray) -> tuple[bool, bool, bool]:
    """For little, ring and middle, whether the camera sees at least `REACH_MIN_POINTS` of
    the object within `REACH_M` of where that finger passes while closing."""
    if len(points) == 0:
        return (False, False, False)
    reach = []
    for sweep in _finger_sweeps():
        _, dist = _nearest(points, sweep)
        reach.append(bool((dist <= REACH_M).sum() >= REACH_MIN_POINTS))
    return (reach[0], reach[1], reach[2])


def with_fingers_in_reach(grip: Grip, points: np.ndarray) -> Grip:
    """`grip` closing little, ring and middle where the object is in their way
    (`fingers_in_reach`) and leaving the others open."""
    extras = fingers_in_reach(points)
    return replace(grip, extras=extras, pinch_first=grip.pinch_first and any(extras))


class Hand(Protocol):
    def set_angles(self, angles: Collection[float]) -> None: ...
    def set_speeds(self, speeds: int | Collection[float]) -> None: ...
    def set_forces(self, forces: int | Collection[float]) -> None: ...
    def get_forces(self) -> list[int]: ...


def grip_on_hand(
    hand: Hand,
    grip: Grip | TipPinch,
    timing: Timing = TIMING,
    report: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> list[int]:
    """The twin's sequence on the hand: from open, the thumb turns, then the fingers close
    (the extras after thumb and index read contact when `pinch_first`). Returns the forces
    (grams) after closing; the hand keeps holding."""
    hand.set_speeds(timing.speed)
    hand.set_forces(FORCE_SET)
    if isinstance(grip, TipPinch):
        report(f"thumb to bend {grip.thumb_bend:.0f}, turn {grip.thumb_rotate:.0f}")
        hand.set_angles([OPEN] * 4 + [grip.thumb_bend, grip.thumb_rotate])
        sleep(timing.turn)
        report(f"index closes to {grip.index:.0f} onto the thumb")
        hand.set_angles([OPEN] * 3 + [grip.index, grip.thumb_bend, grip.thumb_rotate])
        sleep(timing.close)
        return hand.get_forces()
    report(f"thumb turns to {grip.rotate:.0f}")
    hand.set_angles([OPEN] * 5 + [grip.rotate])
    sleep(timing.turn)
    report(f"fingers close: {grip.name}")
    pinched, dt = False, 1.0 / 30.0
    forces = hand.get_forces()
    for _ in range(round(timing.close / dt)):
        hand.set_angles(grip.targets(pinched))
        sleep(dt)
        forces = hand.get_forces()
        pinched |= forces[3] > CONTACT_G and forces[4] > CONTACT_G
    return forces


def calibration_summary(folder: Path) -> str:
    """One line on the saved calibration, or why there is none."""
    path = folder / "camera_to_hand.json"
    if not path.exists():
        return "not calibrated"
    data = json.loads(path.read_text())
    pos = np.round(np.array(data["pos"]) * 1000).astype(int)
    return (
        f"camera at {pos[0]}, {pos[1]}, {pos[2]} mm from the hand, fit {data['rms_mm']:.1f} mm "
        f"({data['time']})"
    )
