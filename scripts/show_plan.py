"""Plan a grasp for one object and watch it in the twin: a video, or the MuJoCo viewer.

The video puts the planned grip next to the RL task's fixed can grip on the same object,
with the phase, the grip and the force readings written on each frame.

    uv run --extra sim python scripts/show_plan.py --kind sphere --size 40
    uv run --extra sim python scripts/show_plan.py --kind cylinder --size 53 134 --at -10 170
    uv run --extra sim python scripts/show_plan.py --random 7 --viewer
    uv run --extra sim python scripts/show_plan.py --random 3 --kind mesh --camera --viewer
    uv run --extra sim python scripts/show_plan.py --random 1 --count 20 --camera --viewer

`--count` plays that many random objects in one viewer window, cycling through cylinder,
sphere, box and mesh unless `--kind` is given; closing the window stops.

`--kind mesh` with `--random` draws a lumpy convex shape or an L or T of two blocks. With
`--camera` the planner gets only what the twin's depth cameras see (`perception.measure`);
the grip then plays on the real object.

Sizes in mm: cylinder diameter and length (lying across the palm), sphere diameter, box
sides x y z. `--at Y Z` is the centre across and up the palm, `--gap` how far in front of it.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from inspire_teleop.planning.objects import PALM_X, ObjectSpec
from inspire_teleop.planning.planner import Grip, Outcome, Timing, Uncertainty, plan, run_grip
from inspire_teleop.planning.present import approach, sample_handover
from inspire_teleop.planning.scene import Scene

FIXED = Grip(36.0, (True, True, True), pinch_first=True)
SIZE = (640, 480)  # the model's offscreen framebuffer is 480 high
SHOW = Timing(arrive=1.0)  # the planner's timing after a 1 s handover
HOLD_S = 1.5  # the viewer stays on the result this long


def object_from(args: argparse.Namespace) -> ObjectSpec:
    if args.random is not None:
        return sample_handover(np.random.default_rng(args.random), args.kind).obj
    mm = [v / 1000.0 for v in args.size]
    kind = args.kind or "sphere"
    if kind == "cylinder":
        size: tuple[float, ...] = (mm[0] / 2, mm[1] / 2)
    elif kind == "sphere":
        size = (mm[0] / 2,)
    else:
        size = tuple(v / 2 for v in mm)
    probe = ObjectSpec(kind, size, (0.0, 0.0, 0.0))  # type: ignore[arg-type]
    x = PALM_X + probe.half_extent(np.array([1.0, 0.0, 0.0])) + args.gap / 1000.0
    y, z = (v / 1000.0 for v in args.at)
    return ObjectSpec(kind, size, (x, y, z), mass=args.mass / 1000.0)  # type: ignore[arg-type]


def describe(obj: ObjectSpec) -> str:
    mm = [round(2000 * s) for s in obj.size]
    if obj.kind == "cylinder":
        return f"cylinder, {mm[0]} mm across, {mm[1]} mm long"
    if obj.kind == "sphere":
        return f"sphere, {mm[0]} mm across"
    if obj.kind == "mesh":
        parts = f"{len(obj.parts)} convex part{'s' if len(obj.parts) > 1 else ''}"
        return f"shape of {parts}, within {' x '.join(map(str, mm))} mm"
    return f"box, {' x '.join(map(str, mm))} mm"


def spans(obj: ObjectSpec) -> str:
    """Its extent along the hand's axes, comparable between any two shapes."""
    axes = np.eye(3)
    mm = [round(1000 * (obj.half_extent(a) + obj.half_extent(-a))) for a in axes]
    return f"spans {mm[0]} deep, {mm[1]} across, {mm[2]} up (mm)"


def verdict(out: Outcome) -> str:
    if not out.fits:
        return "does not fit"
    if out.held:
        return f"held (moved {out.drop_mm:.1f} mm, turned {out.turn_deg:.0f} deg)"
    return "dropped"


class Film:
    """Frames of one run from a camera looking at the palm."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.frames: list[np.ndarray] = []
        self._renderer: Any = None

    def __call__(self, scene: Scene, phase: str) -> None:
        import cv2
        import mujoco

        if self._renderer is None:
            self._renderer = mujoco.Renderer(scene.model, SIZE[1], SIZE[0])
            self._camera = mujoco.MjvCamera()
            self._camera.lookat[:] = [0.035, 0.0, 0.175]
            self._camera.distance, self._camera.azimuth, self._camera.elevation = 0.30, 145, -20
        self._renderer.update_scene(scene.data, self._camera)
        img = np.ascontiguousarray(self._renderer.render()[:, :, ::-1])
        forces = " ".join(f"{f:4.0f}" for f in scene.forces[:5])
        lines = [self.title, f"{scene.time:4.2f} s  {phase}", f"force g (L R M I T): {forces}"]
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i, text in enumerate(lines):
            cv2.putText(img, text, (12, 28 + 26 * i), font, 0.6, (0, 0, 0), 3)
            cv2.putText(img, text, (12, 28 + 26 * i), font, 0.6, (255, 255, 255), 1)
        self.frames.append(img)

    def verdict(self, out: Outcome) -> None:
        import cv2

        text = verdict(out)
        colour = (60, 200, 60) if out.held else (60, 60, 230)
        for img in self.frames[-20:]:
            cv2.putText(img, text, (12, SIZE[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)


def save(films: list[Film], path: Path) -> None:
    import cv2

    n = max(len(f.frames) for f in films)
    pad = [f.frames + [f.frames[-1]] * (n - len(f.frames)) for f in films]
    path.parent.mkdir(parents=True, exist_ok=True)
    width = SIZE[0] * len(films)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, SIZE[1]))
    for frames in zip(*pad, strict=True):
        out.write(np.hstack(frames))
    out.release()
    picks = [round(i * (n - 1) / 4) for i in range(5)]
    rows = [np.hstack([p[i] for p in pad]) for i in picks]
    sheet = np.vstack([cv2.resize(r, (r.shape[1] // 2, r.shape[0] // 2)) for r in rows])
    cv2.imwrite(str(path.with_suffix(".png")), sheet)


def handed_over(obj: ObjectSpec, grip: Grip, **kwargs: Any) -> Outcome:
    """`run_grip` with the object carried in to the waiting hand first."""
    offset = approach(obj)
    if offset is None:
        print("no straight path to the open hand is clear; it comes straight at the palm")
        offset = np.array([0.10, 0.0, 0.0])
    return run_grip(obj, grip, SHOW, approach=tuple(offset), **kwargs)


class Viewer:
    """One MuJoCo viewer window for a run after another; each object is its own model, which
    the window loads in place."""

    def __init__(self) -> None:
        self.handle: Any = None

    @property
    def open(self) -> bool:
        return self.handle is None or self.handle.is_running()

    def watch(self, obj: ObjectSpec, grip: Grip) -> None:
        import mujoco.viewer

        shown = ""

        def frame(scene: Scene, phase: str) -> None:
            nonlocal shown
            if self.handle is None:
                self.handle = mujoco.viewer.launch_passive(scene.model, scene.data)
            elif self.handle.m is not scene.model or self.handle.d is not scene.data:
                self.handle._sim().load(scene.model, scene.data, "")
            if not self.handle.is_running():
                return
            if phase != shown:
                print(f"  {scene.time:4.2f} s  {phase}")
                shown = phase
            self.handle.sync()
            time.sleep(1 / 30)

        out = handed_over(obj, grip, on_frame=frame)
        print(f"  {verdict(out)}")
        if self.open:
            time.sleep(HOLD_S)

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", choices=("cylinder", "sphere", "box", "mesh"))
    parser.add_argument("--size", type=float, nargs="+", default=[40.0])
    parser.add_argument("--at", type=float, nargs=2, default=(0.0, 170.0), metavar=("Y", "Z"))
    parser.add_argument("--gap", type=float, default=5.0)
    parser.add_argument("--mass", type=float, default=30.0, help="grams")
    parser.add_argument("--random", type=int, metavar="SEED", help="a random object instead")
    parser.add_argument(
        "--count", type=int, default=1, help="with --random --viewer: this many, one window"
    )
    parser.add_argument("--viewer", action="store_true", help="play in the MuJoCo viewer")
    parser.add_argument("--camera", action="store_true", help="plan on what the cameras see")
    parser.add_argument(
        "--real-camera",
        type=Path,
        metavar="CALIBRATION",
        help="with --camera: one camera where the real one is (camera_to_hand.json)",
    )
    parser.add_argument("--out", type=Path, default=Path("results/plan.mp4"))
    args = parser.parse_args()
    if args.real_camera:
        from inspire_teleop.planning.handeye import CameraPose
        from inspire_teleop.planning.perception import use_real_camera

        use_real_camera(*CameraPose.load(args.real_camera))
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")
        return show(object_from(args), args, None)
    viewer = Viewer()
    kinds = [args.kind] if args.kind else ["cylinder", "sphere", "box", "mesh"]
    try:
        for i in range(args.count if args.random is not None else 1):
            if not viewer.open:
                break
            if args.random is not None:
                args = argparse.Namespace(**{**vars(args), "kind": kinds[i % len(kinds)]})
                seed = args.random + i // len(kinds)
                obj = sample_handover(np.random.default_rng(seed), args.kind).obj
                print(f"\n[{i + 1}/{args.count}] {args.kind}, seed {seed}")
            else:
                obj = object_from(args)
            show(obj, args, viewer)
    finally:
        viewer.close()
    return 0


def show(obj: ObjectSpec, args: argparse.Namespace, viewer: Viewer | None) -> int:
    print(f"object: {describe(obj)} at y {obj.pos[1] * 1000:.0f}, z {obj.pos[2] * 1000:.0f} mm")
    print(f"  {spans(obj)}")
    if args.camera:
        from inspire_teleop.planning.perception import MASS_SCALE, measure

        estimate = measure(obj)
        if estimate is None:
            print("the cameras do not see it")
            return 1
        print(f"the cameras see: {describe(estimate)}, about {estimate.mass * 1000:.0f} g")
        print(f"  {spans(estimate)}")
        uncertainty = Uncertainty(mass_scale=MASS_SCALE)
    else:
        estimate, uncertainty = obj, Uncertainty()
    t = time.perf_counter()
    p = plan(estimate, uncertainty=uncertainty)
    print(f"planned in {time.perf_counter() - t:.1f} s")
    if not p.fits:
        print("it does not fit in front of the open hand")
        return 1
    # the grip plays on the real object; without the cameras that is the planned one
    shown = obj if args.camera else p.obj
    for s in sorted(p.scored, key=lambda s: s.rank())[:5]:
        held = f"{s.success:4.0%} held, moved {s.drop_mm:4.1f} mm, {s.grip_g:5.0f} g"
        print(f"  {held}  {s.grip.name}")
    if p.best is not None:
        grip, label = p.best.grip, "planned"
        print(f"chosen: {grip.name}")
    else:
        tried = p.attempt
        grip, label = (tried.grip, "refused, best try") if tried else (FIXED, "refused")
        print(f"no grip held it often enough: refused; showing {grip.name}")
    if viewer is not None:
        viewer.watch(shown, grip)
        return 0
    films = []
    for title, g in ((f"{label}: {grip.name}", grip), ("fixed can grip", FIXED)):
        film = Film(title)
        film.verdict(handed_over(shown, g, on_frame=film))
        films.append(film)
    save(films, args.out)
    print(f"video: {args.out}; stills: {args.out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
