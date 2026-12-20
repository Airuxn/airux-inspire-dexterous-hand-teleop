"""Where the depth camera is relative to the hand, from one depth image of the hand itself.

The twin's hand, posed at the real hand's angles, is fitted to the camera's points of it
(iterative closest point, trimmed so the table and the mount's other parts do not pull it):
no marker. The result maps camera points into the hand's frame, the twin's world frame
(palm facing +x, fingers up along +z, thumb on the +y side).
"""

from __future__ import annotations

import importlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .realsense import Intrinsics

SAMPLES = 30_000  # points on the twin hand's surface
VOXEL_M = 0.004  # the camera's points are thinned to one per voxel this size
HAND_DEPTH_M = 0.20  # points this far behind the nearest are background
# each step fits the pairs closer than this many times the median distance (at least
# `KEEP_M`): on the first real calibration a quarter of the camera's points were the table
# and the mount below the hand, 38 mm (median) from the twin, and a fixed share kept enough of
# them to settle on two poses 45 mm apart
KEEP_MEDIANS = 2.5
KEEP_M = 0.004
# camera axes (x right, y down, z forward) in the hand frame when it looks straight at the
# palm, fingers up in the image and the thumb on its right
FACING_PALM = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
GOOD_RMS_M = 0.004


@dataclass(frozen=True)
class CameraPose:
    """`hand = rot @ camera + pos` for a point; `pos` is the camera's position in the hand frame."""

    rot: np.ndarray
    pos: np.ndarray
    rms_m: float = 0.0  # distance from the fitted points to the twin's surface
    inliers: float = 0.0  # share of the camera's points within 5 mm of it

    def to_hand(self, points: np.ndarray) -> np.ndarray:
        return points @ self.rot.T + self.pos

    def save(self, path: Path, intrinsics: Intrinsics) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "rot": self.rot.tolist(),
            "pos": self.pos.tolist(),
            "rms_mm": 1000 * self.rms_m,
            "inliers": self.inliers,
            "intrinsics": intrinsics.as_dict(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        path.write_text(json.dumps(data, indent=1))

    @staticmethod
    def load(path: Path) -> tuple[CameraPose, Intrinsics]:
        data = json.loads(path.read_text())
        pose = CameraPose(
            np.array(data["rot"]), np.array(data["pos"]), data["rms_mm"] / 1000, data["inliers"]
        )
        i = data["intrinsics"]
        return pose, Intrinsics(
            int(i["width"]), int(i["height"]), *(float(i[k]) for k in ("fx", "fy", "cx", "cy"))
        )


def hand_surface(angles: np.ndarray, count: int = SAMPLES, seed: int = 0) -> np.ndarray:
    """Points spread evenly over the twin hand's surface at `angles` (hand units)."""
    return hand_surface_normals(angles, count, seed)[0]


def hand_surface_normals(
    angles: np.ndarray, count: int = SAMPLES, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """`hand_surface` and the surface's unit normal at each point."""
    mujoco: Any = importlib.import_module("mujoco")
    from ..twin.mujoco_twin import load_model, set_pose

    model = load_model()
    data = mujoco.MjData(model)
    set_pose(model, data, angles)
    tris = []
    for g in range(model.ngeom):
        mesh = model.geom_dataid[g]
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
            continue
        v0, nv = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        f0, nf = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        verts = model.mesh_vert[v0 : v0 + nv] @ data.geom_xmat[g].reshape(3, 3).T
        tris.append((verts + data.geom_xpos[g])[model.mesh_face[f0 : f0 + nf]])
    tri = np.concatenate(tris)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    a, b = rng.random((2, count, 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = tri[pick]
    points = t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])
    return points, cross[pick] / area[pick, None]


def hand_points(points: np.ndarray) -> np.ndarray:
    """The camera's points of the hand: the nearest `HAND_DEPTH_M`, thinned."""
    near = points[points[:, 2] < np.percentile(points[:, 2], 1) + HAND_DEPTH_M]
    keys = np.floor(near / VOXEL_M).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return near[first]


def _nearest(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per `src` point the index of and the distance to the nearest `dst` point."""
    idx = np.empty(len(src), dtype=np.int64)
    dist = np.empty(len(src))
    d2_dst = (dst**2).sum(axis=1)
    for i in range(0, len(src), 256):
        s = src[i : i + 256]
        d2 = (s**2).sum(axis=1)[:, None] - 2 * s @ dst.T + d2_dst[None]
        j = np.argmin(d2, axis=1)
        idx[i : i + 256] = j
        dist[i : i + 256] = np.sqrt(np.maximum(d2[np.arange(len(s)), j], 0))
    return idx, dist


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and translation that best map `a` onto `b`."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, cb - rot @ ca


def _close(dist: np.ndarray) -> np.ndarray:
    return dist <= max(KEEP_M, KEEP_MEDIANS * float(np.median(dist)))


def _rotation(w: np.ndarray) -> np.ndarray:
    """The rotation by the vector `w` (axis times angle in radians)."""
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / angle
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def icp(
    cam: np.ndarray,
    model: np.ndarray,
    rot: np.ndarray,
    pos: np.ndarray,
    steps: int = 40,
    normals: np.ndarray | None = None,
) -> CameraPose:
    """Fit `cam` (camera frame) onto `model` (hand frame) from `rot`, `pos`: point to plane
    with the model's `normals` (converging in a few dozen steps), else point to point."""
    if normals is None:
        for _ in range(steps):
            idx, dist = _nearest(cam @ rot.T + pos, model)
            keep = _close(dist)
            rot, pos = _kabsch(cam[keep], model[idx[keep]])
        return _scored([cam], [model], rot, pos)
    return icp_poses([cam], [model], [normals], rot, pos, steps)


def icp_poses(
    cams: list[np.ndarray],
    models: list[np.ndarray],
    normals: list[np.ndarray],
    rot: np.ndarray,
    pos: np.ndarray,
    steps: int = 40,
) -> CameraPose:
    """Point-to-plane fit of one camera pose to several images of the hand, each with the
    twin at that image's angles: bent fingers and a turned thumb give the depth a shape the
    flat open hand lacks."""
    for _ in range(steps):
        rows, rhs = [], []
        for cam, model, n_all in zip(cams, models, normals, strict=True):
            moved = cam @ rot.T + pos
            idx, dist = _nearest(moved, model)
            keep = _close(dist)
            p, q, n = moved[keep], model[idx[keep]], n_all[idx[keep]]
            rows.append(np.column_stack([np.cross(p, n), n]))
            rhs.append(-((p - q) * n).sum(axis=1))
        x, *_ = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)
        turn = _rotation(x[:3])
        rot, pos = turn @ rot, turn @ pos + x[3:]
        if np.linalg.norm(x) < 1e-6:
            break
    return _scored(cams, models, rot, pos)


def _scored(
    cams: list[np.ndarray], models: list[np.ndarray], rot: np.ndarray, pos: np.ndarray
) -> CameraPose:
    dist = np.concatenate(
        [_nearest(c @ rot.T + pos, m)[1] for c, m in zip(cams, models, strict=True)]
    )
    keep = _close(dist)
    rms = float(np.sqrt((dist[keep] ** 2).mean()))
    return CameraPose(rot, pos, rms, float((dist < 0.005).mean()))


def _turn(axis: int, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = [k for k in range(3) if k != axis]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


# the hand's poses for a calibration (hand units, little to thumb rotation): open first (the
# reference image), then fingers bent towards the camera and the thumb turned in
POSES = (
    (1000, 1000, 1000, 1000, 1000, 1000),
    (500, 500, 500, 500, 1000, 1000),
    (1000, 1000, 1000, 1000, 600, 100),
    (300, 600, 900, 1000, 1000, 500),
)


def calibrate(points: np.ndarray, angles: np.ndarray) -> CameraPose:
    """The camera pose that fits the twin hand at `angles` best to the camera's `points`
    (camera frame), from guesses around one looking at the palm from in front."""
    return calibrate_poses([(points, angles)])


def calibrate_poses(images: list[tuple[np.ndarray, np.ndarray]]) -> CameraPose:
    """`calibrate` over several (points, angles) images from the same camera pose: the first
    finds the rough pose, all of them refine it."""
    rng = np.random.default_rng(0)
    cams = [hand_points(points) for points, _ in images]
    surfaces = [hand_surface_normals(angles) for _, angles in images]
    models, normals = [m for m, _ in surfaces], [n for _, n in surfaces]
    # the guesses on a few points of the first image; the fine fit on all
    cam = cams[0]
    few_cam = cam[rng.choice(len(cam), min(len(cam), 600), replace=False)]
    few_model, few_normals = models[0][:5000], normals[0][:5000]
    guesses = [
        FACING_PALM @ _turn(1, yaw) @ _turn(0, pitch)
        for yaw in (-40, -20, 0, 20, 40)
        for pitch in (-30, 0, 30)
    ]
    best: CameraPose | None = None
    for rot in guesses:
        # start with the points' centre on the palm's, a little in front of it
        pos = models[0].mean(axis=0) + np.array([0.01, 0.0, 0.0]) - rot @ cam.mean(axis=0)
        fit = icp(few_cam, few_model, rot, pos, steps=15, normals=few_normals)
        if best is None or fit.rms_m < best.rms_m:
            best = fit
    assert best is not None
    return icp_poses(cams, models, normals, best.rot, best.pos, steps=60)
