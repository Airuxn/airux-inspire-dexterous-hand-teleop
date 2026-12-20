"""Objects the planner reasons about: a shape with a size and a pose next to the hand.

Positions are in the twin's frame (metres): the palm faces +x with its surface at about
`PALM_X`, the fingers point up (+z) and the thumb is on the +y side. A shape is a cylinder,
sphere or box, or a mesh of convex parts, which is what `perception.measure` builds from a
depth camera's points for any rigid object.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

Kind = Literal["cylinder", "sphere", "box", "mesh"]
KINDS: tuple[Kind, ...] = ("cylinder", "sphere", "box")
Vertex = tuple[float, float, float]
Part = tuple[Vertex, ...]

# measured with mj_ray on the open twin: the palm's surface lies at x = 8-12 mm for
# y = -40..0 mm and z = 150-170 mm; above z = 185 mm a ray towards the palm meets no hand
PALM_X = 0.011
# where a presented object's centre is drawn: from against the palm out to where thumb and
# index pads meet when they close (x 56-61 mm, y 24-35 mm, z 189 mm for thumb_rotate 0-400)
REACH_X = 0.075  # furthest centre from the palm's plane, metres
REACH_Y = (-0.030, 0.045)
REACH_Z = (0.150, 0.195)
DENSITY = (100.0, 1200.0)  # kg/m^3

# a cylinder's axis lies along y (across the palm) before `quat` turns it, like the can
_CYLINDER_IN_BODY = np.array([0.7071068, 0.7071068, 0.0, 0.0])


@dataclass(frozen=True)
class ObjectSpec:
    """A shape in front of the hand.

    `size` follows MuJoCo: cylinder (radius, half length), sphere (radius,), box (half
    extents x, y, z); for a mesh, the half extents of its vertices along the body's axes.
    A mesh's `parts` are vertex sets in the body frame, each standing for its convex hull.
    `quat` (w, x, y, z) turns the body; mass in kg, friction against the finger rubber.
    """

    kind: Kind
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    mass: float = 0.03
    friction: float = 0.8
    parts: tuple[Part, ...] = ()

    def __post_init__(self) -> None:
        wanted = {"cylinder": 2, "sphere": 1, "box": 3, "mesh": 3}[self.kind]
        if len(self.size) != wanted or min(self.size) <= 0:
            raise ValueError(f"a {self.kind} needs {wanted} positive sizes, got {self.size}")
        if (self.kind == "mesh") != bool(self.parts):
            raise ValueError("a mesh needs parts, other shapes none")
        if any(len(p) < 4 for p in self.parts):
            raise ValueError("a mesh part needs at least 4 vertices")

    @classmethod
    def mesh(
        cls,
        parts: list[np.ndarray],
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        mass: float = 0.03,
        friction: float = 0.8,
    ) -> ObjectSpec:
        """A mesh from vertex arrays (n x 3, body frame)."""
        size = tuple(float(v) for v in np.abs(np.vstack(parts)).max(axis=0))
        frozen = tuple(tuple(tuple(float(c) for c in v) for v in p) for p in parts)
        return cls("mesh", size, pos, quat, mass, friction, frozen)  # type: ignore[arg-type]

    @property
    def vertices(self) -> np.ndarray:
        return np.vstack([np.asarray(p, float) for p in self.parts])

    def resized(self, delta: np.ndarray) -> ObjectSpec:
        """Each size changed by `delta` (metres, at least 4 mm left); a mesh scales along its
        axes to match."""
        size = np.maximum(0.004, np.asarray(self.size) + delta)
        if self.kind != "mesh":
            return replace(self, size=tuple(float(s) for s in size))
        scale = size / np.asarray(self.size)
        return ObjectSpec.mesh(
            [np.asarray(p) * scale for p in self.parts],
            self.pos,
            self.quat,
            self.mass,
            self.friction,
        )

    @property
    def geom_size(self) -> list[float]:
        return [*self.size, *(0.0,) * (3 - len(self.size))]

    @property
    def geom_quat(self) -> list[float]:
        """The geom's orientation inside the body."""
        if self.kind == "cylinder":
            return _CYLINDER_IN_BODY.tolist()
        return [1.0, 0.0, 0.0, 0.0]

    def half_extent(self, direction: np.ndarray) -> float:
        """How far the surface reaches from the centre along `direction` (support function)."""
        u = np.asarray(direction, float)
        u = u / np.linalg.norm(u)
        local = rotation(self.quat).T @ u  # into the body frame
        if self.kind == "sphere":
            return self.size[0]
        if self.kind == "mesh":
            return float((self.vertices @ local).max())
        if self.kind == "box":
            return float(np.abs(local) @ np.asarray(self.size))
        axis = rotation(tuple(self.geom_quat))[:, 2]  # cylinder axis in the body frame
        along = abs(float(local @ axis))
        across = float(np.sqrt(max(0.0, 1.0 - along**2)))
        return self.size[1] * along + self.size[0] * across

    def moved(self, offset: np.ndarray) -> ObjectSpec:
        return replace(self, pos=tuple(np.asarray(self.pos) + offset))  # type: ignore[arg-type]


def rotation(quat: tuple[float, ...]) -> np.ndarray:
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


Quat = tuple[float, float, float, float]


def axis_angle(axis: tuple[float, float, float], degrees: float) -> Quat:
    half = np.radians(degrees) / 2
    x, y, z = (float(v) for v in np.sin(half) * np.asarray(axis, float) / np.linalg.norm(axis))
    return (float(np.cos(half)), x, y, z)


_CORNERS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def _blob(rng: np.random.Generator) -> list[np.ndarray]:
    """A lumpy convex shape: points on an ellipsoid (half axes 10-35 mm), squashed towards a
    box or a diamond and dented, then their hull."""
    radii = rng.uniform(0.010, 0.035, 3)
    d = rng.normal(size=(60, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    power = rng.uniform(0.5, 3.0)  # below 2 rounder towards a diamond, above towards a box
    d = np.sign(d) * np.abs(d) ** (2 / power)
    d /= np.linalg.norm(d, axis=1, ord=power, keepdims=True)
    return [d * radii * rng.uniform(0.85, 1.0, (60, 1))]


def _two_blocks(rng: np.random.Generator) -> list[np.ndarray]:
    """An L or a T: a bar (along y) and a block standing on it at one end or the middle."""
    bar = np.array(
        [rng.uniform(0.007, 0.015), rng.uniform(0.025, 0.045), rng.uniform(0.006, 0.012)]
    )
    leg = np.array([bar[0], rng.uniform(0.006, 0.012), rng.uniform(0.012, 0.025)])
    at = rng.choice([-1.0, 0.0, 1.0]) * (bar[1] - leg[1])
    lower = _CORNERS * bar
    upper = _CORNERS * leg + np.array([0.0, at, bar[2] + leg[2]])
    shift = np.array([0.0, 0.0, (bar[2] + 2 * leg[2]) / 2 - bar[2]])  # centre the whole
    return [lower - shift, upper - shift]


def sample_object(rng: np.random.Generator, kind: Kind | None = None) -> ObjectSpec:
    """A random shape in front of the palm, not touching it; whether the hand could grip it
    there is up to `present.sample_handover`. A mesh is a lumpy convex blob or an L or T of
    two blocks."""
    kind = kind or KINDS[int(rng.integers(len(KINDS)))]
    if kind == "mesh":
        from .scene import mesh_volume

        parts = _blob(rng) if rng.random() < 0.5 else _two_blocks(rng)
        quat = _mul(
            axis_angle((0, 0, 1), rng.uniform(-30, 30)), axis_angle((1, 0, 0), rng.uniform(-20, 20))
        )
        mass = float(np.clip(mesh_volume(parts) * rng.uniform(*DENSITY), 0.005, 0.100))
        probe = ObjectSpec.mesh(parts, (0.0, 0.0, 0.0), quat, mass, float(rng.uniform(0.5, 1.0)))
        return _placed(rng, probe)
    if kind == "cylinder":
        size: tuple[float, ...] = (rng.uniform(0.010, 0.040), rng.uniform(0.030, 0.070))
        quat = _mul(
            axis_angle((1, 0, 0), rng.uniform(-20, 20)), axis_angle((0, 0, 1), rng.uniform(-20, 20))
        )
    elif kind == "sphere":
        size, quat = (rng.uniform(0.012, 0.040),), (1.0, 0.0, 0.0, 0.0)
    else:
        size = tuple(rng.uniform(0.008, 0.035, 3))
        quat = axis_angle((0, 0, 1), rng.uniform(-30, 30))
    if kind == "cylinder":
        volume = np.pi * size[0] ** 2 * 2 * size[-1]
    elif kind == "sphere":
        volume = 4 / 3 * np.pi * size[0] ** 3
    else:
        volume = 8 * float(np.prod(size))
    # foam to solid plastic or a full drink; large ones are hollow, capped at 100 g
    mass = float(np.clip(volume * rng.uniform(*DENSITY), 0.005, 0.100))
    probe = ObjectSpec(kind, size, (0.0, 0.0, 0.0), quat, mass, float(rng.uniform(0.5, 1.0)))
    return _placed(rng, probe)


def _placed(rng: np.random.Generator, probe: ObjectSpec) -> ObjectSpec:
    nearest = PALM_X + probe.half_extent(np.array([1.0, 0.0, 0.0]))
    x = rng.uniform(nearest, max(nearest, REACH_X))
    pos = (float(x), float(rng.uniform(*REACH_Y)), float(rng.uniform(*REACH_Z)))
    return replace(probe, pos=pos)


def _mul(a: Quat, b: Quat) -> Quat:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )
