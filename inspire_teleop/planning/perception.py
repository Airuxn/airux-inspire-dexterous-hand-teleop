"""From depth images to an `ObjectSpec` the planner can use, for any rigid shape.

`capture` renders the twin's depth cameras (`scene.DEPTH_CAMERAS`, or one set with
`use_real_camera`) with the object in front
of the open hand and once more without it; the pixels that changed are the object's, as a
real camera's image compared with the twin's render of the hand would give them. They become
points in the hand's frame. The cameras look from above on either side, so between them they
see the object's outline all round; the convex hull of the points closes the side facing the
palm, which neither sees (on 24 random handovers each side of the measured shape came out
1.1 mm off on average, 9.2 mm at most; mirroring the points through their silhouette instead
overshot by 24 mm towards the palm).
`measure` splits the points into convex parts and returns a mesh. Mass is not visible; it
follows from the volume at an assumed density.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import scene as scene_module
from .objects import ObjectSpec
from .planner import OPEN_HAND, _scene
from .scene import Scene, hull, mesh_volume

RESOLUTION = (320, 240)  # width, height
CHANGED_M = 0.002  # a pixel is the object's where it is this much nearer than the hand's
VOXEL_M = 0.003  # points are thinned to one per voxel this size
ASSUMED_DENSITY = 500.0  # kg/m^3, between foam and water
MASS_RANGE = (0.005, 0.100)
# the planner's copies of a measured object weigh this much times the assumed mass
MASS_SCALE = (0.5, 2.0)
MAX_PARTS = 3
PART_COST = 0.08  # a third convex part must save this share of the single hull's volume
# see `concavity`: on random handovers convex shapes (58) came out at 2.2-7.5 mm, Ls and Ts
# of two blocks (10) at 9.8-22.5 mm
CONCAVE_M = 0.0085
MIN_FACE_M2 = 4e-6  # hull faces smaller than 2 x 2 mm do not count


def _renderer(scene: Scene) -> Any:
    mujoco: Any = importlib.import_module("mujoco")
    r = getattr(scene, "_depth_renderer", None)
    if r is None:
        r = mujoco.Renderer(scene.model, RESOLUTION[1], RESOLUTION[0])
        r.enable_depth_rendering()
        scene._depth_renderer = r  # type: ignore[attr-defined]
    return r


def _depth(scene: Scene, camera: str) -> np.ndarray:
    r = _renderer(scene)
    r.update_scene(scene.data, camera=camera)
    return np.asarray(r.render(), float)


def _rays(scene: Scene, camera: str) -> tuple[np.ndarray, np.ndarray, float]:
    """The camera's position, per pixel the world direction with unit optical depth, and the
    focal length in pixels."""
    c = scene.model.camera(camera).id
    w, h = RESOLUTION
    f = 0.5 * h / np.tan(np.radians(scene.model.cam_fovy[c]) / 2)
    u = (np.arange(w) + 0.5 - w / 2) / f
    v = -(np.arange(h) + 0.5 - h / 2) / f
    local = np.stack(np.broadcast_arrays(u[None, :], v[:, None], -np.ones((h, w))), axis=-1)
    rot = scene.data.cam_xmat[c].reshape(3, 3)
    return scene.data.cam_xpos[c].copy(), local @ rot.T, float(f)


@dataclass(frozen=True)
class View:
    """One depth camera's pose and its image of the hand alone."""

    origin: np.ndarray
    rot: np.ndarray  # camera axes in the world (columns: right, up, back)
    focal: float  # pixels
    hand_depth: np.ndarray  # metres along the optical axis, per pixel; inf where none
    size: tuple[int, int] = RESOLUTION  # width, height
    centre: tuple[float, float] | None = None  # pixel of the optical axis; None: the middle

    def sees(self, point: np.ndarray, normal: np.ndarray) -> bool:
        """Whether a surface at `point` facing `normal` is in the image, faces the camera and
        is not behind the hand."""
        to_camera = self.origin - point
        if float(normal @ to_camera) <= 0:
            return False
        local = self.rot.T @ -to_camera
        depth = -local[2]
        if depth <= 0:
            return False
        w, h = self.size
        cx, cy = self.centre or (w / 2, h / 2)
        col = int(np.floor(local[0] / depth * self.focal + cx))
        row = int(np.floor(-local[1] / depth * self.focal + cy))
        if not (0 <= col < w and 0 <= row < h):
            return False
        return bool(self.hand_depth[row, col] > depth + CHANGED_M)


@dataclass(frozen=True)
class Capture:
    points: np.ndarray  # n x 3, hand frame, metres
    views: tuple[View, ...]


def use_real_camera(pose: Any, intrinsics: Any, scale: float = 0.5) -> None:
    """Simulate one camera where the real one is (`handeye.CameraPose`, `realsense.Intrinsics`):
    its pose, its vertical field of view, its image shape at `scale` of its resolution."""
    global RESOLUTION
    forward = pose.rot[:, 2]  # the camera's optical axis in the hand frame
    target = tuple(pose.pos + 0.25 * forward)
    fovy = float(np.degrees(2 * np.arctan(intrinsics.height / 2 / intrinsics.fy)))
    scene_module.set_depth_cameras((("depth_real", tuple(pose.pos), target),), fovy)
    RESOLUTION = (round(intrinsics.width * scale), round(intrinsics.height * scale))


def capture(
    obj: ObjectSpec, rng: np.random.Generator | None = None, noise_m: float = 0.001
) -> Capture:
    """The object's points as the depth cameras see it in front of the open hand, each depth
    off by `noise_m` (standard deviation), and the cameras' views."""
    mujoco: Any = importlib.import_module("mujoco")
    rng = rng or np.random.default_rng(0)
    scene = _scene(obj)
    scene.reset(obj.pos, obj.quat, start=OPEN_HAND)
    q = scene._can_q
    clouds, views = [], []
    for name, _pos, _target in scene_module.DEPTH_CAMERAS:
        with_object = _depth(scene, name)
        scene.data.qpos[q : q + 3] = (5.0, 5.0, 5.0)  # out of view
        mujoco.mj_forward(scene.model, scene.data)
        hand_only = _depth(scene, name)
        scene.data.qpos[q : q + 3] = obj.pos
        mujoco.mj_forward(scene.model, scene.data)
        mask = with_object < hand_only - CHANGED_M
        origin, rays, focal = _rays(scene, name)
        depth = with_object[mask] + rng.normal(0.0, noise_m, int(mask.sum()))
        clouds.append(origin + rays[mask] * depth[:, None])
        rot = scene.data.cam_xmat[scene.model.camera(name).id].reshape(3, 3).copy()
        views.append(View(origin, rot, focal, hand_only, RESOLUTION))
    return Capture(np.vstack(clouds), tuple(views))


def concavity(points: np.ndarray, views: tuple[View, ...]) -> float:
    """How far, in metres, the single convex hull of `points` strays from them where a camera
    would have seen it: the largest distance from a hull face that some camera sees to the
    nearest point. Near the noise for a convex object; across an L's inner corner the hull
    spans empty space in plain view."""
    verts, faces = hull(points)
    tri = verts[faces]
    centres = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normals, axis=1) / 2
    normals /= np.maximum(2 * area, 1e-12)[:, None]
    normals *= np.sign(((centres - points.mean(axis=0)) * normals).sum(axis=1))[:, None]
    worst = 0.0
    for c, n, a in zip(centres, normals, area, strict=True):
        if a < MIN_FACE_M2 or not any(v.sees(c, n) for v in views):
            continue
        worst = max(worst, float(np.sqrt(((points - c) ** 2).sum(axis=1).min())))
    return worst


def thinned(points: np.ndarray, voxel: float = VOXEL_M) -> np.ndarray:
    """One point (the mean) per occupied voxel."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    sums = np.zeros((inverse.max() + 1, 3))
    np.add.at(sums, inverse, points)
    return sums / np.bincount(inverse)[:, None]


def without_strays(points: np.ndarray, radius: float = 2 * VOXEL_M, least: int = 3) -> np.ndarray:
    """The points with at least `least` others within `radius`: a pixel on the silhouette's
    edge, half object and half background, lands off the surface (85 mm off a 77 mm ball, one
    of 14 056) and would stretch the hull."""
    keep = np.zeros(len(points), dtype=bool)
    for i in range(0, len(points), 512):
        d2 = ((points[i : i + 512, None] - points[None]) ** 2).sum(axis=-1)
        keep[i : i + 512] = (d2 < radius**2).sum(axis=1) > least
    return points[keep]


def split(
    points: np.ndarray, views: tuple[View, ...], rng: np.random.Generator
) -> list[np.ndarray]:
    """Convex parts covering the points: one hull unless its `concavity` is over
    `CONCAVE_M`; then k-means for 2 to `MAX_PARTS` parts, keeping the fewest whose hulls'
    volume a further part would not cut by `PART_COST` of one hull's."""
    best = [points]
    if concavity(points, views) <= CONCAVE_M:
        return best
    whole = mesh_volume(best)
    volume = whole
    for k in range(2, MAX_PARTS + 1):
        parts = _kmeans(points, k, rng)
        if any(len(p) < 4 for p in parts):
            break
        v = mesh_volume(parts)
        if k > 2 and volume - v < PART_COST * whole:
            break
        best, volume = parts, v
    return best


def _kmeans(points: np.ndarray, k: int, rng: np.random.Generator, rounds: int = 20) -> list:
    centres = points[rng.choice(len(points), k, replace=False)]

    def nearest() -> np.ndarray:
        return np.argmin(((points[:, None] - centres[None]) ** 2).sum(-1), axis=1)

    for _ in range(rounds):
        label = nearest()
        centres = np.array(
            [points[label == j].mean(0) if (label == j).any() else centres[j] for j in range(k)]
        )
    label = nearest()
    return [points[label == j] for j in range(k)]


def measure(
    obj: ObjectSpec,
    rng: np.random.Generator | None = None,
    noise_m: float = 0.001,
    friction: float = 0.75,
) -> ObjectSpec | None:
    """The mesh the cameras see of `obj`, centred on its points; None when they see nothing.
    The camera cannot tell friction; `friction` stands in for it."""
    rng = rng or np.random.default_rng(0)
    seen = capture(obj, rng, noise_m)
    return from_points(seen.points, seen.views, rng, friction)


def from_points(
    points: np.ndarray,
    views: tuple[View, ...],
    rng: np.random.Generator | None = None,
    friction: float = 0.75,
) -> ObjectSpec | None:
    """The mesh of an object's points (hand frame) seen by `views`; None for under 20."""
    rng = rng or np.random.default_rng(0)
    if len(points) < 20:
        return None
    points = without_strays(thinned(points))
    if len(points) < 20:
        return None
    centre = points.mean(axis=0)
    parts = [p - centre for p in split(points, views, rng)]
    mass = float(np.clip(mesh_volume(parts) * ASSUMED_DENSITY, *MASS_RANGE))
    return ObjectSpec.mesh(parts, tuple(float(c) for c in centre), mass=mass, friction=friction)  # type: ignore[arg-type]
