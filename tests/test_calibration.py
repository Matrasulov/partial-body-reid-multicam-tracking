import numpy as np
import pytest

from calibration import (floor_distance, load_calibration, project_floor_to_image,
                         project_foot)

TEXT = """# Camera 0
# ground plane homography
2 0 10
0 3 20
0 0 1
# head plane homography
1 0 0
0 1 0
0 0 1

# Camera 1
# ground plane homography
1 0 0
0 1 0
0 0.01 1
# head plane height
185
"""


@pytest.fixture
def cal(tmp_path):
    path = tmp_path / "calibration.txt"
    path.write_text(TEXT)
    return load_calibration(str(path))


def test_reads_every_camera(cal):
    assert sorted(cal) == [0, 1]
    assert cal[0]["ground"][1].tolist() == [0, 3, 20]
    assert cal[0]["head"] is not None
    assert cal[1]["head"] is None


def test_foot_is_bottom_center_of_the_box(cal):
    assert project_foot(cal, 0, (10, 0, 30, 50)) == pytest.approx((50, 170))


def test_perspective_division(cal):
    assert project_foot(cal, 1, (40, 0, 60, 100)) == pytest.approx((25, 50))


def test_floor_to_image_reverses_the_projection(cal):
    x, y = project_foot(cal, 1, (40, 0, 60, 100))
    back = project_floor_to_image(np.linalg.inv(cal[1]["ground"]), x, y)
    assert back == pytest.approx((50, 100))


def test_unknown_camera_never_matches(cal):
    point = project_foot(cal, 9, (0, 0, 1, 1))
    assert np.isnan(point).all()
    assert floor_distance(point, (0, 0)) == float("inf")
