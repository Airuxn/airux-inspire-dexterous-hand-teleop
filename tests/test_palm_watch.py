import numpy as np

from inspire_teleop.palm_watch import PalmWatch, PalmWatchConfig


def frames():
    empty = np.full((480, 640, 3), 80, np.uint8)
    held = empty.copy()
    held[150:300, 250:420] = 220  # an object over the palm
    return empty, held


def test_an_object_counts_once_it_has_been_still_in_the_palm():
    empty, held = frames()
    watch = PalmWatch(PalmWatchConfig(still_s=0.3))
    watch.set_empty(empty)
    assert not watch.update(empty, 0.0).seen
    state = watch.update(held, 0.1)  # arriving: everything changed since the last frame
    assert state.occupied > 0.25 and state.moving > 0.03 and not state.seen
    assert not watch.update(held, 0.2).seen  # the first still frame
    assert not watch.update(held, 0.4).seen  # still for 0.2 s
    assert watch.update(held, 0.5).seen and watch.seen_at == 0.5
    assert watch.update(empty, 0.6).seen  # stays seen until the next empty hand
    watch.set_empty(empty)
    assert not watch.update(held, 0.7).seen


def test_a_moving_object_and_an_empty_hand_do_not_count():
    empty, held = frames()
    moved = np.roll(held, 60, axis=1)
    watch = PalmWatch()
    watch.set_empty(empty)
    for i in range(30):
        assert not watch.update(held if i % 2 else moved, i / 30).seen
    watch.set_empty(empty)
    for i in range(30):
        assert not watch.update(empty, i / 30).seen


def test_the_first_frame_is_the_empty_hand_when_none_was_pictured():
    empty, held = frames()
    watch = PalmWatch()
    first = watch.update(held, 0.0)
    assert first.occupied == 0.0 and not first.seen
    assert watch.update(held, 0.1).occupied == 0.0
