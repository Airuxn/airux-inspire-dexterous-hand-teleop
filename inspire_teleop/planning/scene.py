"""The fitted twin with any `ObjectSpec` in front of the palm.

`Handover` (twin/handover.py) brings the holder, the actuators' stall at a force limit and the
force sensors; it addresses its object as body and geom "can", so the shape built here takes
that name whatever it is (a mesh's further parts are "can1", "can2", ...). Its cylinder-only
helpers (`pad_distances`, `thumb_under`) do not apply to other shapes and are not used.
"""

from __future__ import annotations

import copy
import importlib
from typing import Any

import numpy as np

from ..twin.handover import Handover, can_inertia
from ..twin.mujoco_twin import MODEL_FILE
from .objects import ObjectSpec

_GEOM_TYPES = {"cylinder": "mjGEOM_CYLINDER", "sphere": "mjGEOM_SPHERE", "box": "mjGEOM_BOX"}

# two depth cameras in front of the palm, above it and to either side, both aimed at where
# thumb and index meet (`perception.measure` renders them)
GRASP_ZONE = (0.045, 0.005, 0.175)
DEPTH_CAMERAS = (
    ("depth_thumb_side", (0.24, 0.16, 0.27), GRASP_ZONE),
    ("depth_little_side", (0.24, -0.16, 0.27), GRASP_ZONE),
)
DEPTH_FOVY = 42.0  # degrees, vertical


def set_depth_cameras(cameras: tuple, fovy: float) -> None:
    """Render with these cameras ((name, position, target), ...) from now on, e.g. the real
    camera at its calibrated pose; models compiled before keep theirs, so the planner's cache
    is cleared."""
    global DEPTH_CAMERAS, DEPTH_FOVY
    DEPTH_CAMERAS, DEPTH_FOVY = tuple(cameras), float(fovy)
    from .planner import _compiled

    _compiled.cache_clear()


def _look_at(pos: np.ndarray, target: np.ndarray) -> list[float]:
    """MuJoCo `xyaxes` for a camera at `pos` looking at `target` with world +z up."""
    back = (pos - target) / np.linalg.norm(pos - target)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return [*right.tolist(), *up.tolist()]


def build_model(obj: ObjectSpec) -> Any:
    mujoco: Any = importlib.import_module("mujoco")
    spec = mujoco.MjSpec.from_file(str(MODEL_FILE))
    # the solver settings of handover.build_model: a light object slid out of a closed hand
    # with MuJoCo's defaults
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 5
    body = spec.worldbody.add_body(name="can", pos=list(obj.pos))
    body.add_freejoint()
    common: dict[str, Any] = dict(
        # MuJoCo takes the larger friction of two touching geoms unless one has priority;
        # the finger rubber has 1.0, which would override any lower `obj.friction`
        priority=1,
        friction=[obj.friction, 0.005, 0.0001],
        rgba=[0.9, 0.45, 0.1, 1],
        solref=[0.005, 1],
        solimp=[0.95, 0.99, 0.001, 0.5, 2],
    )
    if obj.kind == "mesh":
        for i, part in enumerate(obj.parts):
            name = "can" if i == 0 else f"can{i}"
            spec.add_mesh(name=f"part{i}", uservert=np.asarray(part, float).ravel().tolist())
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"part{i}", **common)
    else:
        body.add_geom(
            name="can",
            type=getattr(mujoco.mjtGeom, _GEOM_TYPES[obj.kind]),
            size=obj.geom_size,
            quat=obj.geom_quat,
            mass=obj.mass,
            **common,
        )
    spec.worldbody.add_camera(name="side", pos=[0.04, -0.45, 0.16], xyaxes=[1, 0, 0, 0, 0, 1])
    spec.worldbody.add_camera(name="palm", pos=[0.45, 0, 0.16], xyaxes=[0, 1, 0, 0, 0, 1])
    for name, pos, target in DEPTH_CAMERAS:
        spec.worldbody.add_camera(
            name=name,
            pos=list(pos),
            xyaxes=_look_at(np.array(pos), np.array(target)),
            fovy=DEPTH_FOVY,
        )
    model = spec.compile()
    if obj.kind == "mesh":
        # the parts get their mass from MuJoCo's default density; scale the body to `obj.mass`
        b = model.body("can").id
        scale = obj.mass / float(model.body_mass[b])
        model.body_mass[b] *= scale
        model.body_inertia[b] *= scale
        model.body_subtreemass[b] *= scale
    return model


def mesh_volume(parts: list[np.ndarray]) -> float:
    """The summed volume of the parts' convex hulls, m^3 (overlaps count twice)."""
    mujoco: Any = importlib.import_module("mujoco")
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="b")
    body.add_freejoint()
    for i, part in enumerate(parts):
        spec.add_mesh(name=f"m{i}", uservert=np.asarray(part, float).ravel().tolist())
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", density=1.0)
    model = spec.compile()
    return float(model.body_mass[1])


def hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The convex hull of `points` as MuJoCo builds it for a mesh: vertices (in the frame of
    `points`) and triangles (indices)."""
    mujoco: Any = importlib.import_module("mujoco")
    spec = mujoco.MjSpec()
    spec.add_mesh(name="m", uservert=np.asarray(points, float).ravel().tolist())
    spec.worldbody.add_body(name="b").add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m")
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # MuJoCo moves a mesh to its centroid and principal axes; the geom's pose undoes that
    a, n = model.mesh_vertadr[0], model.mesh_vertnum[0]
    local = model.mesh_vert[a : a + n]
    verts = local @ data.geom_xmat[0].reshape(3, 3).T + data.geom_xpos[0]
    a, n = model.mesh_faceadr[0], model.mesh_facenum[0]
    return verts, model.mesh_face[a : a + n].copy()


class Scene(Handover):
    """The twin holding `obj` in place (the holder) until `release`."""

    def __init__(self, obj: ObjectSpec, **kwargs: Any) -> None:
        super().__init__(model=build_model(obj), **kwargs)
        self.obj = obj
        self.object_geoms = np.flatnonzero(self.model.geom_bodyid == self._can_body)

    _STATE = ("motor", "stalled", "_hold", "load", "released_at", "time", "_steps")

    def snapshot(self) -> tuple[Any, dict[str, Any]]:
        """The simulation's state, for `restore`; the holder's path is the reset's and stays."""
        data = self._mujoco.MjData(self.model)
        self._mujoco.mj_copyData(data, self.model, self.data)
        return data, copy.deepcopy({k: getattr(self, k) for k in self._STATE})

    def restore(self, state: tuple[Any, dict[str, Any]]) -> None:
        data, attrs = state
        self._mujoco.mj_copyData(self.data, self.model, data)
        for k, v in copy.deepcopy(attrs).items():
            setattr(self, k, v)

    def set_friction(self, friction: float) -> None:
        self.model.geom_friction[self.object_geoms, 0] = friction

    def set_mass(self, mass: float) -> None:
        """The object's mass, its inertia scaled along (same shape, uniform density)."""
        m, b = self.model, self._can_body
        scale = mass / float(m.body_mass[b])
        m.body_mass[b] *= scale
        m.body_inertia[b] *= scale
        m.body_subtreemass[b] *= scale
        self._can_mass = float(m.body_subtreemass[b])
        self._can_inertia = can_inertia(m)

    def _object_contacts(self):
        geoms = set(self.object_geoms.tolist())
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 in geoms or c.geom2 in geoms:
                yield i, c, (c.geom2 if c.geom1 in geoms else c.geom1)

    def touching(self) -> bool:
        """Whether any part of the hand touches the object."""
        return next(self._object_contacts(), None) is not None

    def contact_load(self) -> np.ndarray:
        """`Handover.contact_load` over all of the object's geoms."""
        mujoco, m, d = self._mujoco, self.model, self.data
        tau = np.zeros(m.nv)
        for i, c, hand in self._object_contacts():
            mujoco.mj_contactForce(m, d, i, self._f6)
            force = c.frame.reshape(3, 3).T @ self._f6[:3]  # on geom2, world frame
            if hand == c.geom1:
                force = -force
            mujoco.mj_jac(m, d, self._jac, None, c.pos, m.geom_bodyid[hand])
            tau += self._jac.T @ force
        return -(self._weights @ tau)
