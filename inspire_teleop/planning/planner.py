"""Plan a grasp by trying candidate grips on the measured object in the twin.

The RH56's thumb turns in only as far as opposite the index finger, so every grip holds the
object between thumb and index; little, ring and middle only add grip. A grip says where the
thumb turns to, which of those three close as well, and whether they wait until thumb and
index touch. Each candidate runs the sequence the physical hand would (`run_grip`): the
object is held in front of the fully open hand, the thumb turns in, the fingers close until
their force limit stops them, the holder lets go, and the object is pushed from six
directions. It counts as held when thumb and index still read contact and it has moved less
than `DROP_LIMIT` and turned less than `TURN_LIMIT`.

Planning tries every candidate on the measurement, then the promising ones again on perturbed
copies (position, size, friction, force limit), so the chosen grip also holds when the
measurement is a few millimetres off. No grip is learned per object.
"""

from __future__ import annotations

import itertools
import json
import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..driver import NUM_DOF
from ..twin.handover import STALL_NM
from .objects import ObjectSpec
from .scene import Scene

OPEN = 1000.0
CLOSED = 0.0
OPEN_HAND = (OPEN,) * NUM_DOF
# thumb_rotate targets in hand units, all turned in opposite the index finger: 36 is the
# teleoperation pinch; the RL task counts the thumb as turned in below 400
ROTATIONS = (0.0, 36.0, 120.0, 200.0, 300.0, 400.0)
EXTRA_NAMES = ("little", "ring", "middle")


@dataclass(frozen=True)
class Grip:
    """Thumb and index pinch; `extras` (little, ring, middle) close as well."""

    rotate: float
    extras: tuple[bool, bool, bool] = (False, False, False)
    pinch_first: bool = False  # the extras wait until thumb and index read contact

    @property
    def name(self) -> str:
        extra = [n for n, f in zip(EXTRA_NAMES, self.extras, strict=True) if f]
        fingers = "+".join(["thumb", "index", *reversed(extra)])
        order = ", pinch first" if self.pinch_first else ""
        return f"{fingers}, thumb at {self.rotate:.0f}{order}"

    def targets(self, pinched: bool) -> list[float]:
        extras = [CLOSED if f else OPEN for f in self.extras]
        if self.pinch_first and not pinched:
            extras = [OPEN] * 3
        return [*extras, CLOSED, CLOSED, self.rotate]


def candidates(rotations: Sequence[float] = ROTATIONS) -> list[Grip]:
    """Every set of extra fingers at every thumb rotation; with extras, also pinch first."""
    out = []
    for rotate in rotations:
        for little, ring, middle in itertools.product((False, True), repeat=3):
            extras = (little, ring, middle)
            out.append(Grip(rotate, extras))
            if any(extras):
                out.append(Grip(rotate, extras, pinch_first=True))
    return out


@dataclass(frozen=True)
class Timing:
    arrive: float = 0.0  # the holder brings the object in, arriving now; 0: it starts in place
    # the thumb turns from open once the object is there; at the app's speed it took 0.62 s
    # in the twin from 1000 to 0, 0.38 s to 400
    turn: float = 0.7
    close: float = 0.8  # the fingers close this long before the holder lets go
    settle: float = 0.4  # before the pushes start
    push: float = 0.15  # each push, then as long again without
    speed: int = 1000  # the app's teleoperation speed

    @property
    def release(self) -> float:
        return self.arrive + self.turn + self.close


# the push: the object's weight plus this, along ±x, ±y, ±z in turn
PUSH_N = 0.2
PUSHES = tuple(np.vstack([np.eye(3), -np.eye(3)]))
PUSH_LABELS = ("+x (away from the palm)", "+y (to the thumb)", "+z (up)", "-x", "-y", "-z")
CONTACT_G = 150.0  # a finger reads contact above this (grasp.py's threshold in the app)
DROP_LIMIT = 0.010  # metres the object may have moved since the holder let go
# degrees it may have turned since; a box wedged at an angle moved 4 mm but turned 17°
TURN_LIMIT = 10.0


@dataclass(frozen=True)
class Outcome:
    fits: bool  # the open hand did not touch the object when it was presented
    held: bool
    drop_mm: float
    angles: tuple[float, ...]
    forces_g: tuple[float, ...]
    grip_g: float  # summed force of the bending actuators before the pushes
    turn_deg: float = 0.0


def _quat(scene: Scene) -> np.ndarray:
    return scene.data.qpos[scene._can_q + 3 : scene._can_q + 7].copy()


def _axis(scene: Scene) -> np.ndarray:
    return scene.data.geom_xmat[scene._can_geom].reshape(3, 3)[:, 2].copy()


def _turn_deg(kind: str, before: tuple[np.ndarray, np.ndarray], scene: Scene) -> float:
    """How far the object turned, as far as it shows: a sphere's spin and a cylinder's roll
    about its own axis change nothing about the hold."""
    if kind == "sphere":
        return 0.0
    if kind == "cylinder":
        cos = abs(float(before[1] @ _axis(scene)))
    else:
        cos = abs(float(before[0] @ _quat(scene)))
        return float(np.degrees(2 * np.arccos(min(1.0, cos))))
    return float(np.degrees(np.arccos(min(1.0, cos))))


def run_grip(
    obj: ObjectSpec,
    grip: Grip,
    timing: Timing = Timing(),
    stall_scale: float = 1.0,
    on_frame: Callable[[Scene, str], None] | None = None,
    approach: Sequence[float] = (0.10, 0.0, 0.0),
) -> Outcome:
    """`on_frame(scene, phase)` is called after every control step, for watching a run. With
    `timing.arrive` the holder carries the object in from `obj.pos + approach`."""
    return run_grips(obj, [grip], timing, stall_scale, on_frame, approach)[0]


CONTROL_DT = 1.0 / 30.0  # the app commands the hand 30 times a second


def _drive(
    scene: Scene,
    grip: Grip,
    timing: Timing,
    until: float,
    run: dict,
    on_frame: Callable[[Scene, str], None] | None,
) -> None:
    """Command the hand as the app would until `until` seconds; `run` keeps whether thumb
    and index pinched and the object's orientation when the holder let go."""
    turned_in = (*(OPEN,) * 5, grip.rotate)
    while scene.time < until - 1e-9:
        if scene.time < timing.arrive - 1e-9:
            targets, phase = OPEN_HAND, "handing over"
        elif scene.time < timing.arrive + timing.turn - 1e-9:
            targets, phase = turned_in, "thumb turns"
        else:
            targets, phase = grip.targets(run["pinched"]), "fingers close"
        scene.command(targets, timing.speed)
        scene.step(CONTROL_DT)
        forces = scene.forces
        run["pinched"] |= bool(forces[3] > CONTACT_G and forces[4] > CONTACT_G)
        if scene.released_at is None and scene.time >= timing.release:
            scene.release()
            run["released"] = (_quat(scene), _axis(scene))
        if on_frame:
            on_frame(scene, phase if scene.released_at is None else "holder let go")


def run_grips(
    obj: ObjectSpec,
    grips: Sequence[Grip],
    timing: Timing = Timing(),
    stall_scale: float = 1.0,
    on_frame: Callable[[Scene, str], None] | None = None,
    approach: Sequence[float] = (0.10, 0.0, 0.0),
) -> list[Outcome]:
    """`run_grip` for each of `grips`, all turning the thumb to the same rotation: the
    handover and the turn, the same for all of them, are simulated once."""
    assert len({g.rotate for g in grips}) == 1, "grips sharing one run turn the thumb alike"
    scene = _scene(obj)
    scene.stall_nm[:] = STALL_NM * stall_scale
    # the hand waits fully open: it knows the object only once it is there, then the thumb
    # turns and the fingers close
    scene.reset(obj.pos, obj.quat, start=OPEN_HAND)
    if scene.touching():
        if on_frame:
            on_frame(scene, "the open hand touches it: it does not fit")
        miss = Outcome(False, False, 0.0, tuple(scene.angles), (0.0,) * NUM_DOF, 0.0)
        return [miss] * len(grips)
    if timing.arrive > 0:
        # it stops a fifth of the time before the thumb turns, so the holder's spring settles
        move = 0.8 * timing.arrive
        scene.reset(obj.pos, obj.quat, approach, arrive=move, approach_s=move, start=OPEN_HAND)
    run = {"pinched": False, "released": (_quat(scene), _axis(scene))}
    _drive(scene, grips[0], timing, timing.arrive + timing.turn, run, on_frame)
    turned = scene.snapshot(), dict(run)
    out = []
    for i, grip in enumerate(grips):
        if i:
            scene.restore(turned[0])
            run = dict(turned[1])
        _drive(scene, grip, timing, timing.release + timing.settle, run, on_frame)
        out.append(_pushed(scene, obj, timing, run["released"], on_frame))
    return out


def _pushed(
    scene: Scene,
    obj: ObjectSpec,
    timing: Timing,
    released: tuple[np.ndarray, np.ndarray],
    on_frame: Callable[[Scene, str], None] | None,
) -> Outcome:
    """The pushes after the holder let go, and whether the object stayed held."""
    frame = round(CONTROL_DT / scene.dt)
    angles, forces = tuple(float(a) for a in scene.angles), scene.forces
    body = scene._can_body
    weight = obj.mass * 9.81

    def advance(seconds: float, phase: str) -> None:
        left = round(seconds / scene.dt)
        while left > 0:
            n = min(frame, left)
            scene.step(n * scene.dt)
            left -= n
            if on_frame:
                on_frame(scene, phase)

    def turned() -> float:
        return _turn_deg(obj.kind, released, scene)

    for direction, label in zip(PUSHES, PUSH_LABELS, strict=True):
        if scene.drop >= DROP_LIMIT or turned() >= TURN_LIMIT:
            break
        scene.data.xfrc_applied[body, :3] = (weight + PUSH_N) * direction
        advance(timing.push, f"push {label}")
        scene.data.xfrc_applied[body, :3] = 0.0
        advance(timing.push, "after the push")
    turn = turned()
    pinch = bool(scene.forces[3] > CONTACT_G and scene.forces[4] > CONTACT_G)
    return Outcome(
        True,
        bool(pinch and scene.drop < DROP_LIMIT and turn < TURN_LIMIT),
        scene.drop * 1000.0,
        angles,
        tuple(float(f) for f in forces),
        float(np.clip(forces[:5], 0, None).sum()),
        turn,
    )


def _scene(obj: ObjectSpec) -> Scene:
    """The compiled model for `obj`'s shape (one per shape) with its mass and friction;
    pose and force limit are set per run."""
    shape = replace(obj, pos=(0.3, 0.0, 0.15), quat=(1.0, 0.0, 0.0, 0.0), mass=0.03, friction=0.8)
    scene = _compiled(shape)
    scene.set_mass(obj.mass)
    scene.set_friction(obj.friction)
    return scene


@lru_cache(maxsize=8)
def _compiled(shape: ObjectSpec) -> Scene:
    return Scene(shape)


@dataclass(frozen=True)
class Uncertainty:
    """How far the measurement may be off, and the physics the twin does not know exactly."""

    position_m: float = 0.003  # standard deviation per axis
    size_m: float = 0.002  # standard deviation per dimension
    friction: tuple[float, float] = (0.5, 1.0)  # object against the finger rubber, not measured
    stall_scale: tuple[float, float] = (0.7, 1.3)
    # times the measured mass; a camera does not see mass (`perception.MASS_SCALE`)
    mass_scale: tuple[float, float] = (1.0, 1.0)
    # the measurement itself and trials - 1 perturbed copies; from one camera 3 copies held
    # 27 of 60 benchmark objects (best try), 5 held 25 and took a second longer
    trials: int = 4
    shortlist: int = 12  # candidates that held on the measurement and go on to the copies


@dataclass
class Scored:
    grip: Grip
    outcomes: list[Outcome]

    @property
    def tried(self) -> list[Outcome]:
        """Trials where the object fitted the open hand; a perturbed copy that would have
        touched it says nothing about the grip."""
        return [o for o in self.outcomes if o.fits]

    @property
    def success(self) -> float:
        tried = self.tried
        return float(np.mean([o.held for o in tried])) if tried else 0.0

    @property
    def grip_g(self) -> float:
        held = [o.grip_g for o in self.tried if o.held]
        return float(np.mean(held)) if held else float("inf")

    @property
    def drop_mm(self) -> float:
        """How far the object moved in the trials it was held: the smaller, the firmer."""
        held = [o.drop_mm for o in self.tried if o.held]
        return float(np.mean(held)) if held else float("inf")

    def rank(self) -> tuple[float, float, float]:
        return (-self.success, self.drop_mm, self.grip_g)


@dataclass
class Plan:
    obj: ObjectSpec  # as planned: the measurement, moved out of the open hand if it was in it
    best: Scored | None
    scored: list[Scored] = field(default_factory=list)
    fits: bool = True  # an object that does not touch the open hand was found near the measurement

    @property
    def graspable(self) -> bool:
        return self.best is not None

    @property
    def attempt(self) -> Scored | None:
        """The grip to send when the object is in the hand anyway: the chosen one or, when
        none held often enough, the one that held most often; none when no grip held even
        the measurement."""
        return self.best or min(self.scored, key=Scored.rank, default=None)


def _copies(obj: ObjectSpec, u: Uncertainty, seed: int) -> list[tuple[ObjectSpec, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(u.trials - 1):
        moved = obj.moved(rng.normal(0.0, u.position_m, 3))
        resized = moved.resized(rng.normal(0.0, u.size_m, len(obj.size)))
        copy = replace(resized, friction=float(rng.uniform(*u.friction)))
        if u.mass_scale[0] != u.mass_scale[1]:
            copy = replace(copy, mass=copy.mass * float(rng.uniform(*u.mass_scale)))
        out.append((copy, float(rng.uniform(*u.stall_scale))))
    return out


# a measurement inside the open hand is off: the presented object does not touch it. It
# moves to the nearest point of this grid (any direction, at most `CLEAR_MAX`) that the open
# hand leaves clear.
CLEAR_STEP = 0.002
CLEAR_MAX = 0.010
_STEPS = np.arange(-CLEAR_MAX, CLEAR_MAX + 1e-9, CLEAR_STEP)
_OFFSETS = sorted(
    (
        np.array(o)
        for o in itertools.product(_STEPS, repeat=3)
        if np.linalg.norm(o) <= CLEAR_MAX + 1e-9
    ),
    key=lambda o: float(np.linalg.norm(o)),
)


def open_clear(obj: ObjectSpec) -> bool:
    """Whether the fully open hand does not touch `obj`."""
    scene = _scene(obj)
    scene.reset(obj.pos, obj.quat, start=OPEN_HAND)
    return not scene.touching()


# an object held against the fingers measures into them; straight out of the palm it may move
# this far (a big one handed over measured 15 mm into the open fingers)
CLEAR_OUT_MAX = 0.030
_OUT = [
    np.array([x, 0.0, 0.0])
    for x in np.arange(CLEAR_MAX + CLEAR_STEP, CLEAR_OUT_MAX + 1e-9, CLEAR_STEP)
]


def clear_of_hand(obj: ObjectSpec) -> ObjectSpec | None:
    """`obj` moved the least it takes for the open hand to be clear of it: in any direction up
    to `CLEAR_MAX`, then out of the palm up to `CLEAR_OUT_MAX`; None when neither clears it
    (it does not fit in front of the hand)."""
    for offset in (*_OFFSETS, *_OUT):
        moved = obj.moved(offset)
        if open_clear(moved):
            return moved
    return None


def _runs(args: tuple[list[Grip], ObjectSpec, float, Timing]) -> list[Outcome]:
    grips, obj, stall_scale, timing = args
    return run_grips(obj, grips, timing, stall_scale)


# on a 14-core i9-13900H (20 threads) 90 runs took 1.65 s with 12 workers, 2.3 s with 20
WORKERS = min(os.cpu_count() or 1, 12)


@lru_cache(maxsize=1)
def pool(workers: int) -> ProcessPoolExecutor:
    """Worker processes kept for the session, so each keeps its compiled scenes. They start
    from a fresh server process, not a fork: a worker forked after the depth cameras had
    rendered (an OpenGL context in the parent) died while planning."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("forkserver"))


def _ready(_: int) -> bool:
    return True


def warm(workers: int = WORKERS) -> None:
    """Start the workers (each imports MuJoCo and the twin) before the first plan needs them."""
    if workers > 1:
        list(pool(workers).map(_ready, range(workers)))


def _map(jobs: list, workers: int) -> list[list[Outcome]]:
    if workers > 1 and len(jobs) > 1:
        return list(pool(workers).map(_runs, jobs))
    return [_runs(j) for j in jobs]


def _try(
    grips: Sequence[Grip],
    trials: Sequence[tuple[ObjectSpec, float]],
    timing: Timing,
    workers: int,
) -> list[Scored]:
    """Every grip on every trial (object, force limit scale). A job runs grips that turn the
    thumb alike on one trial, sharing the turn, and is at most a worker's share of the runs."""
    share = max(1, -(-len(grips) * len(trials) // workers))
    jobs, owners = [], []
    for t, (obj, stall_scale) in enumerate(trials):
        for rotate in dict.fromkeys(g.rotate for g in grips):
            idx = [i for i, g in enumerate(grips) if g.rotate == rotate]
            for k in range(0, len(idx), share):
                chunk = idx[k : k + share]
                jobs.append(([grips[i] for i in chunk], obj, stall_scale, timing))
                owners.append((t, chunk))
    outcomes: list[list[Outcome | None]] = [[None] * len(trials) for _ in grips]
    for (t, chunk), result in zip(owners, _map(jobs, workers), strict=True):
        for i, o in zip(chunk, result, strict=True):
            outcomes[i][t] = o
    return [
        Scored(g, [o for o in runs if o is not None])
        for g, runs in zip(grips, outcomes, strict=True)
    ]


ORDER_FILE = Path(__file__).with_name("grip_order.json")  # scripts/rank_grips.py


@lru_cache(maxsize=1)
def _order() -> dict[str, int]:
    if not ORDER_FILE.exists():
        return {}
    names = json.loads(ORDER_FILE.read_text())["held"]
    return {name: i for i, name in enumerate(names)}


def ordered(grips: Sequence[Grip]) -> list[Grip]:
    """`grips`, those that held handed-over objects most often first (`ORDER_FILE`)."""
    rank = _order()
    return sorted(grips, key=lambda g: rank.get(g.name, len(rank)))


@dataclass(frozen=True)
class Search:
    """How `plan` searches. With `wave`, grips go in `ordered` turns of `wave`, each on the
    measurement and all its copies at once, and the first that held the measurement and
    reaches `min_success` is sent without trying the rest; after `max_waves` turns the grip
    that held most often is the best try. Without, every grip runs on the measurement and
    the `Uncertainty.shortlist` that held go on to the copies."""

    wave: int | None = None
    max_waves: int | None = None


def plan(
    obj: ObjectSpec,
    grips: Sequence[Grip] | None = None,
    uncertainty: Uncertainty = Uncertainty(),
    timing: Timing = Timing(),
    min_success: float = 0.75,
    workers: int | None = None,
    seed: int = 0,
    search: Search = Search(),
) -> Plan:
    """A grip that held the object over the measurement and its perturbed copies at least
    `min_success` of the time (`Search`); with the full search the one that held most often,
    the one it moved least in breaking ties, then the lowest grip force. None when no grip
    reaches `min_success`."""
    grips = list(grips) if grips is not None else candidates()
    workers = workers if workers is not None else WORKERS
    cleared = clear_of_hand(obj)
    if cleared is None:
        return Plan(obj, None, fits=False)
    # a camera does not measure friction: the first round assumes the middle of the range and
    # the copies, spread over all of it, decide how often the grip holds
    obj = replace(cleared, friction=float(np.mean(uncertainty.friction)))
    if search.wave is not None:
        return _plan_early(obj, grips, uncertainty, timing, min_success, workers, seed, search)
    first = _try(grips, [(obj, 1.0)], timing, workers)
    held = sorted((s for s in first if s.success == 1.0), key=Scored.rank)
    shortlist = held[: uncertainty.shortlist]
    copies = _copies(obj, uncertainty, seed)
    second = _try([s.grip for s in shortlist], copies, timing, workers)
    scored = [
        Scored(a.grip, a.outcomes + b.outcomes) for a, b in zip(shortlist, second, strict=True)
    ]
    ok = [s for s in scored if s.success >= min_success]
    best = min(ok, key=Scored.rank) if ok else None
    return Plan(obj, best, scored)


def _plan_early(
    obj: ObjectSpec,
    grips: list[Grip],
    uncertainty: Uncertainty,
    timing: Timing,
    min_success: float,
    workers: int,
    seed: int,
    search: Search,
) -> Plan:
    trials = [(obj, 1.0), *_copies(obj, uncertainty, seed)]
    wave = max(1, search.wave or 1)
    order = ordered(grips)
    scored: list[Scored] = []  # the grips tried that held the measurement
    for n, start in enumerate(range(0, len(order), wave)):
        if search.max_waves is not None and n >= search.max_waves:
            break
        for s in _try(order[start : start + wave], trials, timing, workers):
            first = s.outcomes[0]
            if not (first.fits and first.held):
                continue
            scored.append(s)
            if s.success >= min_success:
                return Plan(obj, s, scored)
    return Plan(obj, None, scored)
