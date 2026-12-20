from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from inspire_teleop.planning.objects import (  # noqa: E402
    PALM_X,
    REACH_X,
    ObjectSpec,
    axis_angle,
    sample_object,
)
from inspire_teleop.planning.planner import (  # noqa: E402
    CLOSED,
    OPEN,
    Grip,
    Timing,
    Uncertainty,
    candidates,
    clear_of_hand,
    open_clear,
    plan,
    run_grip,
)
from inspire_teleop.planning.present import (  # noqa: E402
    approach,
    grippable_rotations,
    pinch_reaches,
    sample_handover,
)

CAN = ObjectSpec("cylinder", (0.02665, 0.067), (PALM_X + 0.02665 + 0.005, -0.01, 0.17), mass=0.01)
CAN_GRIP = Grip(36.0, (True, True, True), pinch_first=True)  # the RL task's scripted grip
# from the open hand the thumb turning to 36 knocks the can away; turned to 400 it holds
OPEN_CAN_GRIP = Grip(400.0, (True, False, False))
PINCH = Grip(36.0)


def test_a_handed_over_can_comes_in_and_is_held():
    offset = approach(CAN)
    assert offset is not None
    phases: list[str] = []
    first: list[np.ndarray] = []

    def frame(scene, phase: str) -> None:
        if not first:
            first.append(scene.can_pos.copy())
        if not phases or phases[-1] != phase:
            phases.append(phase)

    out = run_grip(CAN, OPEN_CAN_GRIP, Timing(arrive=1.0), on_frame=frame, approach=tuple(offset))
    assert out.held
    assert np.linalg.norm(first[0] - np.add(CAN.pos, offset)) < 0.01  # it starts out there
    assert phases[:4] == ["handing over", "thumb turns", "fingers close", "holder let go"]
    assert "push -z" in phases


def test_every_grip_starts_from_the_open_hand():
    phases: list[str] = []
    angles: list[np.ndarray] = []

    def frame(scene, phase: str) -> None:
        phases.append(phase)
        angles.append(np.array(scene.angles))

    run_grip(CAN, CAN_GRIP, on_frame=frame)
    assert phases[0] == "thumb turns"
    assert angles[0][5] > 900, "the thumb starts open, not turned in"


def test_an_object_the_open_hand_touches_does_not_fit_and_still_shows_a_frame():
    inside = ObjectSpec("sphere", (0.02,), (PALM_X + 0.02 - 0.004, 0.0, 0.16))  # 4 mm in
    phases: list[str] = []
    assert not run_grip(inside, PINCH, on_frame=lambda _s, p: phases.append(p)).fits
    assert phases == ["the open hand touches it: it does not fit"]


def test_object_sizes_are_checked():
    with pytest.raises(ValueError, match="a sphere needs 1"):
        ObjectSpec("sphere", (0.02, 0.01), (0, 0, 0))
    with pytest.raises(ValueError, match="positive"):
        ObjectSpec("box", (0.02, 0.0, 0.01), (0, 0, 0))


def test_half_extent_along_the_palm_normal():
    x = np.array([1.0, 0.0, 0.0])
    assert ObjectSpec("sphere", (0.02,), (0, 0, 0)).half_extent(x) == pytest.approx(0.02)
    assert ObjectSpec("box", (0.01, 0.02, 0.03), (0, 0, 0)).half_extent(x) == pytest.approx(0.01)
    turned = ObjectSpec("box", (0.01, 0.02, 0.03), (0, 0, 0), axis_angle((0, 0, 1), 90))
    assert turned.half_extent(x) == pytest.approx(0.02)
    # the cylinder's axis lies across the palm (y), so towards the palm it reaches its radius
    assert CAN.half_extent(x) == pytest.approx(0.02665)
    assert CAN.half_extent(np.array([0.0, 1.0, 0.0])) == pytest.approx(0.067)


def test_sampled_objects_sit_in_front_of_the_palm():
    rng = np.random.default_rng(1)
    for _ in range(30):
        obj = sample_object(rng)
        reach = obj.half_extent(np.array([1.0, 0.0, 0.0]))
        assert obj.pos[0] - reach >= PALM_X - 1e-9
        assert obj.pos[0] <= max(REACH_X, PALM_X + reach) + 1e-9


def test_handovers_come_in_clear_of_the_open_hand_and_sit_in_the_pinch():
    rng = np.random.default_rng(2)
    for kind in ("cylinder", "sphere", "box"):
        h = sample_handover(rng, kind)
        assert h.obj.kind == kind and h.rotations and h.draws >= 1
        assert approach(h.obj) is not None and open_clear(h.obj)
        assert all(pinch_reaches(h.obj, r) for r in h.rotations)
    far = ObjectSpec("sphere", (0.02,), (0.20, 0.0, 0.17))
    assert not pinch_reaches(far, 36.0)
    inside = ObjectSpec("sphere", (0.02,), (PALM_X + 0.02 - 0.004, 0.0, 0.16))
    assert grippable_rotations(inside) == []


def test_every_grip_pinches_between_thumb_and_index():
    grips = candidates()
    assert len(grips) == len(set(grips)) == 90  # 6 rotations x (8 sets of extras + 7 orders)
    assert all(g.rotate <= 400 for g in grips), "the thumb turns in opposite the index"
    for g in grips:
        targets = g.targets(pinched=True)
        assert targets[3] == targets[4] == CLOSED  # index and thumb always close
    assert PINCH.name == "thumb+index, thumb at 36"
    assert CAN_GRIP.name == "thumb+index+middle+ring+little, thumb at 36, pinch first"


def test_pinch_first_waits_for_thumb_and_index():
    assert CAN_GRIP.targets(pinched=False) == [OPEN, OPEN, OPEN, CLOSED, CLOSED, 36.0]
    assert CAN_GRIP.targets(pinched=True) == [CLOSED] * 5 + [36.0]
    together = Grip(36.0, (False, True, False))
    assert together.targets(pinched=False) == [OPEN, CLOSED, OPEN, CLOSED, CLOSED, 36.0]


def test_a_can_grip_holds_the_can_whatever_its_friction():
    for friction in (0.5, 1.0):
        out = run_grip(replace(CAN, friction=friction), OPEN_CAN_GRIP)
        assert out.fits and out.held and out.drop_mm < 5 and out.turn_deg < 5
        assert out.forces_g[3] > 150 and out.forces_g[4] > 150  # index and thumb read it


def test_the_object_friction_counts_against_the_finger_rubber():
    """The rubber's friction (1.0) would override a lower object friction without priority."""
    from inspire_teleop.planning.planner import _scene

    scene = _scene(CAN)
    can = scene._can_geom
    assert scene.model.geom_priority[can] > scene.model.geom_priority[scene._pads].max()


def test_an_object_out_of_reach_falls():
    far = ObjectSpec("sphere", (0.02,), (0.20, 0.0, 0.17))
    out = run_grip(far, PINCH)
    assert out.fits and not out.held and out.grip_g == 0


def test_an_object_in_the_open_hand_is_moved_out():
    inside = ObjectSpec("sphere", (0.02,), (PALM_X + 0.02 - 0.004, 0.0, 0.16))  # 4 mm in
    assert not open_clear(inside)
    cleared = clear_of_hand(inside)
    assert cleared is not None and open_clear(cleared)
    assert np.linalg.norm(np.subtract(cleared.pos, inside.pos)) <= 0.010 + 1e-9
    huge = ObjectSpec("box", (0.06, 0.06, 0.06), (PALM_X + 0.04, 0.0, 0.17))
    assert clear_of_hand(huge) is None
    pressed = ObjectSpec("sphere", (0.02,), (PALM_X + 0.02 - 0.015, 0.0, 0.16))  # 15 mm in
    out = clear_of_hand(pressed)
    assert out is not None and open_clear(out), "moved out of the palm"
    shift = np.subtract(out.pos, pressed.pos)
    assert 0.010 < shift[0] <= 0.030 and np.allclose(shift[1:], 0)


def test_plan_picks_a_grip_that_holds_and_refuses_what_does_not_fit():
    fast = Uncertainty(trials=3, shortlist=2)
    p = plan(CAN, grips=[CAN_GRIP, OPEN_CAN_GRIP], uncertainty=fast, workers=1)
    assert p.graspable and p.best is not None
    assert p.best.grip == OPEN_CAN_GRIP and p.best.success >= 0.75
    huge = ObjectSpec("box", (0.06, 0.06, 0.06), (PALM_X + 0.04, 0.0, 0.17))
    refused = plan(huge, grips=[CAN_GRIP], uncertainty=fast, workers=1)
    assert not refused.graspable and not refused.fits
    far = ObjectSpec("sphere", (0.02,), (0.20, 0.0, 0.17))
    assert not plan(far, grips=[CAN_GRIP], uncertainty=fast, workers=1).graspable


def test_planning_in_worker_processes_gives_the_same_scores():
    fast = Uncertainty(trials=3, shortlist=2)
    grips = [CAN_GRIP, OPEN_CAN_GRIP]
    alone = plan(CAN, grips=grips, uncertainty=fast, workers=1)
    pooled = plan(CAN, grips=grips, uncertainty=fast, workers=2)
    assert [(s.grip, s.success) for s in pooled.scored] == [
        (s.grip, s.success) for s in alone.scored
    ]


CUBE = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def test_a_mesh_is_checked_and_reaches_as_far_as_its_vertices():
    with pytest.raises(ValueError, match="needs parts"):
        ObjectSpec("mesh", (0.01, 0.01, 0.01), (0, 0, 0))
    with pytest.raises(ValueError, match="at least 4"):
        ObjectSpec.mesh([CUBE[:3] * 0.01], (0, 0, 0))
    half = np.array([0.012, 0.03, 0.02])
    m = ObjectSpec.mesh([CUBE * half], (0.0, 0.0, 0.0))
    box = ObjectSpec("box", tuple(half), (0.0, 0.0, 0.0))
    assert m.size == pytest.approx(tuple(half))
    for d in np.eye(3):
        assert m.half_extent(d) == pytest.approx(box.half_extent(d))
    grown = m.resized(np.array([0.002, 0.0, -0.002]))
    assert grown.size == pytest.approx((0.014, 0.03, 0.018))
    assert box.resized(np.array([0.002, 0.0, -0.002])).size == pytest.approx(grown.size)


def test_a_mesh_cube_grips_like_the_box_it_stands_for():
    from inspire_teleop.planning.scene import mesh_volume

    half = np.array([0.012, 0.03, 0.02])
    pos = (0.045, 0.01, 0.175)
    m = ObjectSpec.mesh([CUBE * half], pos, mass=0.03)
    box = ObjectSpec("box", tuple(half), pos, mass=0.03)
    assert mesh_volume([CUBE * half]) == pytest.approx(8 * np.prod(half), rel=1e-4)
    for g in (PINCH, OPEN_CAN_GRIP):
        assert run_grip(m, g).held == run_grip(box, g).held


def test_every_part_of_a_mesh_counts_for_contact_and_mass():
    from inspire_teleop.planning.planner import _scene

    bar = CUBE * (0.01, 0.035, 0.008)
    leg = CUBE * (0.01, 0.01, 0.016) + (0.0, -0.025, 0.024)
    shape = ObjectSpec.mesh([bar, leg], (0.3, 0.0, 0.15), mass=0.04)
    scene = _scene(shape)
    assert len(scene.object_geoms) == 2
    assert scene.model.body_mass[scene._can_body] == pytest.approx(0.04)
    lighter = _scene(replace(shape, mass=0.01))
    assert lighter is scene and scene._can_mass == pytest.approx(0.01)


def test_random_shapes_include_lumps_and_two_block_ls_and_ts():
    rng = np.random.default_rng(5)
    shapes = [sample_object(rng, "mesh") for _ in range(12)]
    assert {len(s.parts) for s in shapes} == {1, 2}
    for s in shapes:
        assert 0.005 <= s.mass <= 0.100
        assert s.pos[0] - s.half_extent(np.array([1.0, 0.0, 0.0])) >= PALM_X - 1e-9


def test_worker_processes_outlive_one_plan():
    from inspire_teleop.planning.planner import pool, warm

    assert pool(2) is pool(2)
    warm(2)
    warm(1)
    from inspire_teleop.planning.planner import _ready

    assert _ready(0), "what each worker runs to start"


def test_the_first_grip_that_holds_is_sent_without_trying_the_rest(tmp_path, monkeypatch):
    import json

    from inspire_teleop.planning import planner

    order = tmp_path / "grip_order.json"
    order.write_text(json.dumps({"held": [CAN_GRIP.name, OPEN_CAN_GRIP.name]}))
    monkeypatch.setattr(planner, "ORDER_FILE", order)
    planner._order.cache_clear()
    try:
        assert planner.ordered([PINCH, OPEN_CAN_GRIP, CAN_GRIP]) == [
            CAN_GRIP,
            OPEN_CAN_GRIP,
            PINCH,
        ], "the order file's first, unknown grips last"
        tried: list[list[Grip]] = []

        def fake_try(grips, trials, timing, workers):
            # the scripted grip drops it; the other holds the measurement and 1 of 2 copies
            tried.append(list(grips))
            held = {CAN_GRIP: [False, False, False], OPEN_CAN_GRIP: [True, True, False]}
            return [
                planner.Scored(g, [planner.Outcome(True, h, 1.0, (), (), 500.0) for h in held[g]])
                for g in grips
            ]

        monkeypatch.setattr(planner, "_try", fake_try)
        three = Uncertainty(trials=3)
        grips = [OPEN_CAN_GRIP, CAN_GRIP]
        p = plan(CAN, grips=grips, uncertainty=three, search=planner.Search(1))
        assert tried == [[CAN_GRIP], [OPEN_CAN_GRIP]], "one wave at a time, in the order"
        assert p.best is None and [s.grip for s in p.scored] == [OPEN_CAN_GRIP]
        assert p.attempt is not None and p.attempt.grip == OPEN_CAN_GRIP
        once = planner.Search(1)
        lenient = plan(CAN, grips=grips, uncertainty=three, min_success=0.5, search=once)
        assert lenient.best is not None and lenient.best.grip == OPEN_CAN_GRIP
        tried.clear()
        cut = plan(CAN, grips=grips, uncertainty=three, search=planner.Search(1, 1))
        assert tried == [[CAN_GRIP]] and cut.scored == [], "it gave up after one wave"
        monkeypatch.setattr(planner, "ORDER_FILE", tmp_path / "missing.json")
        planner._order.cache_clear()
        assert planner.ordered(grips) == grips
    finally:
        planner._order.cache_clear()


def test_grips_sharing_the_thumb_turn_run_as_they_would_alone():
    from inspire_teleop.planning.planner import run_grips

    grips = [g for g in candidates() if g.rotate == 400.0][:4]
    for stall in (0.7, 1.3):
        assert run_grips(CAN, grips, stall_scale=stall) == [
            run_grip(CAN, g, stall_scale=stall) for g in grips
        ]
    touching = replace(CAN, pos=(PALM_X, 0.0, 0.17))
    assert [o.fits for o in run_grips(touching, grips)] == [False] * 4
    with pytest.raises(AssertionError, match="turn the thumb alike"):
        run_grips(CAN, [PINCH, OPEN_CAN_GRIP])


def test_every_grip_is_tried_on_every_trial_in_jobs_of_a_workers_share():
    from inspire_teleop.planning import planner

    grips = [CAN_GRIP, OPEN_CAN_GRIP, PINCH, Grip(400.0)]
    trials = [(CAN, 1.0), (CAN.moved(np.array([0.002, 0.0, 0.0])), 0.8)]
    scored = planner._try(grips, trials, Timing(), workers=1)
    assert [s.grip for s in scored] == grips
    for s in scored:
        assert s.outcomes == [run_grip(o, s.grip, stall_scale=k) for o, k in trials]


def test_copies_vary_the_mass_only_when_it_is_unknown():
    from inspire_teleop.planning.planner import _copies

    known = {c.mass for c, _ in _copies(CAN, Uncertainty(trials=6), 0)}
    unknown = {c.mass for c, _ in _copies(CAN, Uncertainty(trials=6, mass_scale=(0.5, 2.0)), 0)}
    assert known == {CAN.mass}
    assert len(unknown) == 5 and all(0.5 * CAN.mass <= m <= 2 * CAN.mass for m in unknown)


def test_a_refused_plan_still_names_the_grip_that_held_most_often():
    from inspire_teleop.planning.planner import Outcome, Plan, Scored

    def scored(grip: Grip, held: list[bool]) -> Scored:
        return Scored(grip, [Outcome(True, h, 1.0, (), (), 500.0) for h in held])

    often, seldom = scored(CAN_GRIP, [True, True, False]), scored(PINCH, [True, False, False])
    assert Plan(CAN, None, [seldom, often]).attempt is often
    assert Plan(CAN, seldom, [seldom, often]).attempt is seldom
    assert Plan(CAN, None, []).attempt is None
