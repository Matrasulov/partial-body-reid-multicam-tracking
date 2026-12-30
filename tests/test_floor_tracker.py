import numpy as np
import pytest

from floor_tracker import (GHOST_TTL_SEC, MAX_TENTATIVE_AGE,
                           MAX_TIME_SINCE_UPDATE, N_HITS_TO_CONFIRM, FeatureBank,
                           FloorTrack)

DT = 0.2


def confirmed_track():
    """A person walking at 50 units/s along x; returns (track, time)."""
    track = FloorTrack(1, (0.0, 100.0), now=0.0)
    for i in range(1, N_HITS_TO_CONFIRM):
        track.predict(DT)
        track.update((i * 10.0, 100.0), now=i * DT)
    assert track.ready_to_confirm
    track.confirm(1, now=i * DT)
    return track, i * DT


def test_follows_a_walking_person():
    track, _ = confirmed_track()
    assert track.position == pytest.approx((70, 100), abs=5)
    assert track.velocity == pytest.approx((50, 0), abs=10)


def test_one_detection_never_becomes_a_person():
    track = FloorTrack(1, (0.0, 0.0), now=0.0)
    for i in range(MAX_TENTATIVE_AGE + 1):
        track.predict(DT)
        track.mark_missed(i * DT)
    assert track.is_deleted


def test_lost_person_keeps_their_id():
    track, now = confirmed_track()
    for _ in range(MAX_TIME_SINCE_UPDATE + 1):
        now += DT
        track.predict(DT)
        track.mark_missed(now)
    assert track.is_ghost
    now += GHOST_TTL_SEC + 1
    track.mark_missed(now)
    assert track.is_dormant
    track.update((300.0, 300.0), now=now)
    assert track.is_confirmed
    assert track.public_global_id == 1
    assert track.position == (300, 300)


def test_feature_bank_keeps_the_best():
    bank = FeatureBank(capacity=2)
    for score in (0.2, 0.9, 0.1, 0.5):
        bank.add(np.array([score]), score)
    bank.add(np.array([1.0]), 0.0)
    assert bank.scores() == [0.9, 0.5]
