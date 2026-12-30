import numpy as np

from steady_ids import SteadyIds

A, B, C = np.eye(4)[:3]


def box(gid, photo=None, cam=0, track=1, seat=None):
    return {"cam_id": cam, "track_id": track, "global_id": gid, "seat": seat, "photo": photo}


def test_a_short_wrong_id_is_not_shown():
    ids = SteadyIds()
    for i in range(20):
        ids.update([box(1, A if i % 5 == 0 else None)])
    assert [ids.update([box(2)])[0] for _ in range(5)] == [1] * 5


def test_two_ids_of_one_person_are_merged():
    ids = SteadyIds()
    for _ in range(200):
        ids.update([box(1, A)])
    for _ in range(200):
        shown = ids.update([box(2, A, track=2)])
    assert shown == [1]


def test_people_seen_together_are_never_merged():
    ids = SteadyIds()
    for _ in range(200):
        shown = ids.update([box(1, A), box(2, A, track=2)])
    assert shown == [1, 2]


def test_different_looks_are_not_merged():
    ids = SteadyIds()
    for _ in range(100):
        ids.update([box(1, A)])
    for _ in range(100):
        shown = ids.update([box(2, B, track=2)])
    assert shown == [2]


def test_new_id_on_somebody_already_followed_becomes_their_old_id():
    ids = SteadyIds()
    for _ in range(100):
        ids.update([box(1, A)])
    for _ in range(20):
        shown = ids.update([box(2, A)])
    assert shown == [1] and ids.root(2) == 1


def test_seat_gives_its_person_to_a_box_without_an_id():
    ids = SteadyIds()
    for _ in range(80):
        ids.update([box(3, A, seat=5)])
    assert ids.update([box(3, A, seat=5), box(-1, cam=1, track=9, seat=5)]) == [3, 3]


def test_an_id_is_shown_once_per_camera():
    ids = SteadyIds()
    for _ in range(80):
        ids.update([box(3, A, seat=5)])
    shown = ids.update([box(3, A, seat=5), box(-1, track=9, seat=5)])
    assert sorted(shown) == [-1, 3]


def test_lock_lets_go_after_two_photos_of_somebody_else():
    ids = SteadyIds()
    for _ in range(100):
        ids.update([box(1, A), box(2, B, cam=1, track=7)])
    ids.update([box(2, B)])
    assert ids.update([box(2, B)]) == [2]
