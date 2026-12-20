"""Benchmark the grasp planner against one fixed grip on random objects in the twin.

Per object: the planner sees a measurement, plans, and its grip runs on the true object with
physics the planner did not see (friction, force limit). The measurement is either the true
shape with its pose and size off by noise, or, with `--camera`, the mesh the twin's depth
cameras see (`perception.measure`: shape, pose, and a mass assumed from the volume). The
fixed grip, the scripted can grip of the RL task (all fingers, thumb turned to 36, pinch
first), runs on the same true object and physics. Every run starts from the open hand.
Objects are handed over only in poses the hand can grip (`present.sample_handover`).
`--real-camera` replaces the two cameras by one at the pose a calibration on the real hand
found (`handeye`), with that camera's field of view.
`--oracle` also runs every candidate on the true object: how many any grip can hold.
"best try" counts the objects held when a refused one gets the grip that held it most often
anyway (`Plan.attempt`), as the hand would with the object already in it.

    uv run --extra sim python scripts/evaluate_planner.py --objects 60 --out results/eval.json
    uv run --extra sim python scripts/evaluate_planner.py --camera --kinds mesh box --objects 40
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from inspire_teleop.planning.objects import KINDS, ObjectSpec
from inspire_teleop.planning.planner import (
    Grip,
    Search,
    Uncertainty,
    candidates,
    plan,
    pool,
    run_grip,
)
from inspire_teleop.planning.present import sample_handover

FIXED = Grip(36.0, (True, True, True), pinch_first=True)
POSITION_NOISE = 0.003  # m, per axis
SIZE_NOISE = 0.002  # m, per dimension


def measured(obj: ObjectSpec, rng: np.random.Generator) -> ObjectSpec:
    resized = obj.resized(rng.normal(0, SIZE_NOISE, len(obj.size)))
    return replace(resized, pos=obj.moved(rng.normal(0, POSITION_NOISE, 3)).pos)


def _holds(args: tuple[ObjectSpec, Grip, float]) -> bool:
    obj, grip, stall = args
    return run_grip(obj, grip, stall_scale=stall).held


def any_grip_holds(obj: ObjectSpec, stall: float) -> bool:
    jobs = [(obj, g, stall) for g in candidates()]
    return any(pool(os.cpu_count() or 1).map(_holds, jobs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objects", type=int, default=60)
    parser.add_argument("--kinds", nargs="+", default=list(KINDS))
    parser.add_argument("--camera", action="store_true", help="plan on what the cameras see")
    parser.add_argument(
        "--real-camera",
        type=Path,
        metavar="CALIBRATION",
        help="with --camera: one camera where the real one is (camera_to_hand.json)",
    )
    parser.add_argument("--oracle", action="store_true", help="also try every grip on the truth")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--shortlist", type=int, default=Uncertainty.shortlist, help="grips tried on the copies"
    )
    parser.add_argument(
        "--trials", type=int, default=Uncertainty.trials, help="the measurement and its copies"
    )
    parser.add_argument(
        "--wave", type=int, default=Search.wave, help="early stop: grips per turn; 0: full search"
    )
    parser.add_argument("--max-waves", type=int, help="early stop: at most this many turns")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    search = {"shortlist": args.shortlist, "trials": args.trials}
    how = Search(args.wave or None, args.max_waves)
    if args.camera:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from inspire_teleop.planning.perception import MASS_SCALE, measure, use_real_camera

        if args.real_camera:
            from inspire_teleop.planning.handeye import CameraPose

            use_real_camera(*CameraPose.load(args.real_camera))

        uncertainty = Uncertainty(mass_scale=MASS_SCALE, **search)
    else:
        uncertainty = Uncertainty(**search)

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.perf_counter()
    while len(rows) < args.objects:
        kind = args.kinds[len(rows) % len(args.kinds)]
        truth = sample_handover(rng, kind).obj
        stall = float(rng.uniform(0.7, 1.3))
        fixed = run_grip(truth, FIXED, stall_scale=stall)
        estimate = measure(truth, rng) if args.camera else measured(truth, rng)
        t = time.perf_counter()
        p = (
            plan(estimate, uncertainty=uncertainty, seed=len(rows), search=how)
            if estimate
            else None
        )
        seconds = time.perf_counter() - t
        best = p.best if p else None
        planned = run_grip(truth, best.grip, stall_scale=stall) if best else None
        attempt = p.attempt if p else None
        if planned is None and attempt is not None:
            tried = run_grip(truth, attempt.grip, stall_scale=stall)
        else:
            tried = planned
        rows.append(
            {
                "object": asdict(truth),
                "estimate": asdict(estimate) if estimate else None,
                "stall_scale": stall,
                "fixed_held": fixed.held,
                "graspable": best is not None,
                "grip": best.grip.name if best else None,
                "plan_success": best.success if best else 0.0,
                "planned_held": bool(planned and planned.held),
                "attempt": attempt.grip.name if attempt else None,
                "attempt_success": attempt.success if attempt else 0.0,
                "attempt_held": bool(tried and tried.held),
                "plan_seconds": seconds,
                "any_grip_holds": any_grip_holds(truth, stall) if args.oracle else None,
            }
        )
        r = rows[-1]
        print(
            f"{len(rows):3d} {kind:8s} {np.round(np.array(truth.size) * 2000).astype(int)} mm "
            f"fixed {'held' if r['fixed_held'] else 'lost'}, planned "
            f"{('held' if r['planned_held'] else 'lost') if r['graspable'] else 'refused'}"
            f" ({r['grip']}, {seconds:.1f} s)",
            flush=True,
        )

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[r["object"]["kind"]].append(r)
    oracle = f" {'any grip':>9s}" if args.oracle else ""
    print(
        f"\n{'shape':8s} {'n':>3s} {'fixed':>6s} {'planned':>8s} {'refused':>8s} "
        f"{'best try':>9s}{oracle}"
    )
    for kind, rs in [*sorted(by_kind.items()), ("all", rows)]:
        line = (
            f"{kind:8s} {len(rs):3d} {sum(r['fixed_held'] for r in rs):6d} "
            f"{sum(r['planned_held'] for r in rs):8d} {sum(not r['graspable'] for r in rs):8d} "
            f"{sum(r['attempt_held'] for r in rs):9d}"
        )
        if args.oracle:
            line += f" {sum(bool(r['any_grip_holds']) for r in rs):9d}"
        print(line)
    accepted = [r for r in rows if r["graspable"]]
    print(f"accepted {len(accepted)}, of which held {sum(r['planned_held'] for r in accepted)}")
    seconds = [r["plan_seconds"] for r in rows]
    print(f"planning: median {np.median(seconds):.1f} s; total {time.perf_counter() - t0:.0f} s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
