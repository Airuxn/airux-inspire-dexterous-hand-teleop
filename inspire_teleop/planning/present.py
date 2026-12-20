"""Handing an object to the fixed hand in a way it can physically grip.

On a robot the arm brings the hand around the object; this hand is mounted in place, so the
object comes to it instead, and only in poses the hand could reach with an arm: it comes in
without touching the fully open hand, and once it is there, the thumb turning in and thumb
and index closing both meet it. `sample_handover` draws random objects and poses until one
passes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .objects import Kind, ObjectSpec, sample_object
from .planner import CLOSED, CONTACT_G, OPEN, OPEN_HAND, ROTATIONS, Timing, _scene, open_clear

CLOSE_S = 0.8  # thumb and index close this long after the turn, the holder still holding
APPROACH_M = 0.10  # the object comes in a straight line from this far away
APPROACH_STEP = 0.002
# directions it comes from, tried in this order: straight at the palm, then from in front and
# below, above, the little finger's side, the thumb's side, and last straight up from below
APPROACHES = tuple(
    np.array(d) / np.linalg.norm(d)
    for d in ((1, 0, 0), (1, 0, -1), (1, 0, 1), (1, -1, 0), (1, 1, 0), (0, 0, -1))
)


def approach(obj: ObjectSpec) -> np.ndarray | None:
    """The offset the object starts from so that, carried in a straight line to `obj.pos`, it
    never touches the open hand; None when no direction is free."""
    steps = np.arange(APPROACH_M, -1e-9, -APPROACH_STEP)
    for d in APPROACHES:
        if all(open_clear(obj.moved(s * d)) for s in steps):
            return APPROACH_M * d
    return None


def pinch_reaches(obj: ObjectSpec, rotate: float) -> bool:
    """Whether, with `obj` held in front of the open hand, the thumb turning to `rotate` and
    then thumb and index closing leave both reading contact."""
    scene = _scene(obj)
    scene.reset(obj.pos, obj.quat, start=OPEN_HAND)
    scene.command([*(OPEN,) * 5, rotate])
    scene.step(Timing().turn)
    scene.command([OPEN, OPEN, OPEN, CLOSED, CLOSED, rotate])
    scene.step(CLOSE_S)
    forces = scene.forces
    return bool(forces[3] > CONTACT_G and forces[4] > CONTACT_G)


def grippable_rotations(obj: ObjectSpec) -> list[float]:
    """Thumb rotations whose pinch reaches `obj`; none when it cannot be brought in."""
    if approach(obj) is None:
        return []
    return [r for r in ROTATIONS if pinch_reaches(obj, r)]


@dataclass(frozen=True)
class Handover:
    obj: ObjectSpec
    rotations: tuple[float, ...]  # thumb rotations for which the pinch reaches it
    draws: int  # random poses tried before this one passed


def sample_handover(rng: np.random.Generator, kind: Kind | None = None) -> Handover:
    draws = 0
    while True:
        draws += 1
        obj = sample_object(rng, kind)
        rotations = grippable_rotations(obj)
        if rotations:
            return Handover(obj, tuple(rotations), draws)


__all__ = ["Handover", "approach", "grippable_rotations", "pinch_reaches", "sample_handover"]
