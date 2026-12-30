import json

import numpy as np
import pytest

from seats import assign_seats, load_zones, seat_positions, zone_at

SQUARE = [[.1, .1], [.5, .1], [.5, .5], [.1, .5]]


@pytest.fixture
def zones(tmp_path):
    path = tmp_path / "seats.json"
    path.write_text(json.dumps({"cameras": {"0": {"seats": [{"id": 4, "points": SQUARE}]},
                                            "1": {"seats": []}}}))
    return load_zones(path, (1000, 1000))


def steps(move=0, count=20):
    return {k: [{"track_id": 1, "bbox": (200 + move * k, 200, 300 + move * k, 400)}]
            for k in range(count)}


def test_zone_is_checked_inside_the_box(zones):
    assert zone_at(zones[0], (200, 200, 300, 400)) == 4
    assert zone_at(zones[0], (700, 200, 800, 400)) is None
    assert zone_at(zones[1], (200, 200, 300, 400)) is None


def test_sitting_still_for_three_seconds_takes_the_seat(zones):
    cameras = {0: steps()}
    assign_seats(cameras, zones)
    assert [cameras[0][k][0]["seat"] for k in (0, 13, 14, 19)] == [None, None, 4, 4]


def test_walking_through_does_not(zones):
    cameras = {0: steps(move=9)}
    assign_seats(cameras, zones)
    assert all(rows[0]["seat"] is None for rows in cameras[0].values())


def test_seat_position_is_shifted_to_the_floor_area(zones):
    cal = {0: {"ground": np.eye(3)}, 1: {"ground": np.eye(3)}}
    assert seat_positions(zones, cal, np.array([50, 100]))[4] == pytest.approx((250, 400))
