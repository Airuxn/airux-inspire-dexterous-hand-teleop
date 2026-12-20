"""Rank the candidate grips by how often they hold handed-over objects, for the planner's
early stop (`planner.ORDER_FILE`): it tries grips in this order and sends the first that
holds the measurement and its copies.

Objects come from a seed the benchmark (`evaluate_planner.py`, seed 0) does not use, so the
order is not fitted to the objects it is judged on.

    uv run --extra sim python scripts/rank_grips.py --objects 60 --seed 1
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from inspire_teleop.planning.planner import (
    ORDER_FILE,
    ROTATIONS,
    WORKERS,
    Timing,
    candidates,
    run_grips,
)
from inspire_teleop.planning.present import sample_handover

KINDS = ("mesh", "cylinder", "sphere", "box")


def job(args: tuple) -> list[bool]:
    obj, stall, rotate = args
    grips = [g for g in candidates() if g.rotate == rotate]
    return [o.held for o in run_grips(obj, grips, Timing(), stall)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objects", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    jobs = []
    for i in range(args.objects):
        obj = sample_handover(rng, KINDS[i % len(KINDS)]).obj
        stall = float(rng.uniform(0.7, 1.3))
        jobs += [(obj, stall, r) for r in ROTATIONS]
    start = time.perf_counter()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("forkserver")) as ex:
        results = list(ex.map(job, jobs))
    grips = candidates()
    held = dict.fromkeys((g.name for g in grips), 0)
    for (_, _, rotate), res in zip(jobs, results, strict=True):
        for g, h in zip([g for g in grips if g.rotate == rotate], res, strict=True):
            held[g.name] += h
    order = sorted(held, key=lambda name: -held[name])
    ORDER_FILE.write_text(
        json.dumps(
            {
                "objects": args.objects,
                "seed": args.seed,
                "held": {name: held[name] for name in order},
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{len(jobs)} runs in {time.perf_counter() - start:.0f} s; top 5:")
    for name in order[:5]:
        print(f"  {held[name]:3d}  {name}")
    print("saved", ORDER_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
