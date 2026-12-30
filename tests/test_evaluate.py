import json

import pytest

from evaluate import load_labels, score


def tracks(ids):
    """One person in one camera; `ids` are the global IDs over time."""
    return [{"time": float(t), "cam_id": 0, "x1": 10, "y1": 10, "x2": 60, "y2": 90,
             "global_id": g} for t, g in enumerate(ids)]


def truth(count, name="7"):
    return {(float(t), 0): [([10, 10, 60, 90], name)] for t in range(count)}


def test_perfect_run():
    result = score(tracks([3] * 10), truth(10))
    assert result["IDF1"] == 100 and result["ID switches"] == 0
    assert result["people count exactly right %"] == 100


def test_id_switch():
    result = score(tracks([3] * 6 + [4] * 4), truth(10))
    assert result["IDF1"] == 60 and result["ID switches"] == 1
    assert result["IDs per person"] == 2
    assert result["ID on the right person %"] == 100      # both IDs belong to this person


def test_missing_id_lowers_coverage():
    result = score(tracks([3] * 5 + [-1] * 5), truth(10))
    assert result["boxes with an ID %"] == 50
    assert result["IDF1"] == pytest.approx(66.7)


def test_one_id_on_two_people():
    labels = {**truth(6), **{(float(t), 0): [([10, 10, 60, 90], "8")] for t in range(6, 10)}}
    assert score(tracks([3] * 10), labels)["ID on the right person %"] == 60


def test_unverified_and_repeated_names_are_ignored(tmp_path):
    box = {"session_sec": 1., "cam_id": 0, "cls": "person", "x1": .1, "y1": .1, "x2": .2,
           "y2": .2, "gid": "7", "verified": True}
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"boxes": [
        box, {**box, "session_sec": 2.}, {**box, "session_sec": 2.},
        {**box, "session_sec": 3., "verified": False}, {**box, "cls": "book"}]}))
    names = {t: [n for _, n in v] for (t, _), v in load_labels(path, (100, 100)).items()}
    assert names == {1.: ["7"], 2.: [None, None], 3.: [None]}


def test_no_match_is_explained():
    with pytest.raises(SystemExit, match="image size"):
        score(tracks([-1]), truth(1))
