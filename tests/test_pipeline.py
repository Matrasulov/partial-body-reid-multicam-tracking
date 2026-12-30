"""The whole program on a small made-up video, without the real models."""
import json

import cv2
import numpy as np
import pytest

from pipeline import Scene, hold_features, read_tracks, track, write_tracks
from render import render

SIZE = (320, 240)


@pytest.fixture
def scene(tmp_path):
    for cam in (1, 2):
        writer = cv2.VideoWriter(str(tmp_path / f"cam{cam}.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), 10, SIZE)
        for i in range(201):
            writer.write(np.full((SIZE[1], SIZE[0], 3), i, np.uint8))
        writer.release()
    (tmp_path / "cal.txt").write_text("".join(
        f"# Camera {c}\n# ground plane homography\n1 0 0\n0 1 0\n0 0 1\n\n" for c in (0, 1)))
    (tmp_path / "scene.json").write_text(json.dumps({
        "name": "test", "videos": ["cam1.mp4", "cam2.mp4"], "calibration": "cal.txt",
        "image_size": SIZE, "floor_origin": [0, 0], "floor_area": SIZE}))
    return Scene.load(tmp_path / "scene.json")


def detections(scene):
    look = np.eye(4)
    cameras = {}
    for cam in (0, 1):
        cameras[cam] = {}
        for step in range(len(scene.steps())):
            dx = int(20 * np.sin(step * .2))
            cameras[cam][step] = [
                {"bbox": (x + dx, 100, x + dx + 40, 200), "track_id": person, "confidence": .9,
                 "blur": 200., "feature": look[person], "fresh": step % 5 == 0}
                for person, x in enumerate((40, 220))]
    return cameras


def test_steps_and_frames(scene):
    assert scene.steps()[:3].tolist() == [0, .2, .4] and len(scene.steps()) == 101
    frames = list(scene.frames(0))
    assert [s for steps, _ in frames for s in steps] == list(range(101))
    assert frames[50][1].mean() == pytest.approx(100, abs=4)         # step 50 is frame 100


def test_two_people_from_detections_to_video(scene, tmp_path):
    tracks = track(scene, detections(scene))
    last = [t["global_id"] for t in tracks if t["time"] == 20]
    assert last[0] == last[2] > 0 and last[1] == last[3] > 0 and last[0] != last[1]
    write_tracks(tmp_path / "tracks.csv", tracks)
    again = read_tracks(tmp_path / "tracks.csv")
    assert [t["global_id"] for t in again] == [t["global_id"] for t in tracks]
    render(scene, again, tmp_path / "out.mp4")
    video = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 101
    assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(5)


def test_feature_is_kept_between_photos():
    rows = {k: [{"track_id": 1, "fresh": k in (0, 3), "feature": k}] for k in range(5)}
    hold_features(rows)
    assert [rows[k][0]["feature"] for k in range(5)] == [0, 0, 0, 3, 3]


def test_camera_without_calibration_is_reported(scene):
    with pytest.raises(SystemExit, match="no ground homography"):
        track(scene, {**detections(scene), 2: {}})
