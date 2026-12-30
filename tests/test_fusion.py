"""Cross-camera tracking on made-up people, with simple vectors standing in for CLIP-ReID."""
import numpy as np
import pytest

import multiview_fusion as mf

DT = 0.2
RED, BLUE, GREEN = np.eye(8)[:3]


@pytest.fixture
def fusion():
    return mf.MultiviewFusion()


def seen(cam, person, xy, look):
    noise = np.random.default_rng(cam * 10 + person).normal(0, .05, 8)
    left = 100 * person
    return {"cam_id": cam, "track_id": person, "bbox": (left, 0, left + 50, 120),
            "blur": 200., "feature": (look + noise) / np.linalg.norm(look + noise), "floor": xy}


def walk(fusion, steps, people=(0, 1), start=0, edit=lambda dets: dets):
    """Two people walk back and forth, seen by two cameras a little apart."""
    out = []
    for i in range(start, start + steps):
        dx = 30 * np.sin(i * DT)
        where = {0: ((60 + dx, 60), RED), 1: ((300 - dx, 300), BLUE)}
        dets = [seen(cam, p, (where[p][0][0] + 2 * cam, where[p][0][1]), where[p][1])
                for cam in (0, 1) for p in people]
        out.append(fusion.process_frame(edit(dets), now=i * DT))
    return out


def test_same_person_gets_one_id_in_both_cameras(fusion):
    ids = walk(fusion, 100)[-1]
    assert ids[0, 0] == ids[1, 0] > 0
    assert ids[0, 1] == ids[1, 1] > 0
    assert ids[0, 0] != ids[0, 1]
    assert fusion.public_id_count == 2


@pytest.mark.parametrize("gap", [30, 120])      # recently lost, long gone
def test_returning_person_gets_their_old_id(fusion, gap):
    before = walk(fusion, 100)[-1]
    walk(fusion, gap, people=(0,), start=100)
    assert len(fusion.confirmed_tracks) == 1
    assert walk(fusion, 30, start=100 + gap)[-1] == before
    assert fusion.public_id_count == 2


@pytest.mark.parametrize("area, expected", [(None, 3), ((358, 360), 2)])
def test_no_new_id_outside_the_room(area, expected):
    fusion = mf.MultiviewFusion(area)
    walk(fusion, 100)
    walk(fusion, 30, start=100,
         edit=lambda dets: [*dets, seen(0, 2, (180, -60), GREEN)])
    assert fusion.public_id_count == expected


@pytest.mark.parametrize("blur, expected", [(200., 3), (1., 2)])
def test_new_id_needs_a_usable_photo(fusion, blur, expected):
    walk(fusion, 100)
    walk(fusion, 30, start=100,
         edit=lambda dets: [*dets, {**seen(0, 2, (180, 180), GREEN), "blur": blur}])
    assert fusion.public_id_count == expected


def test_people_close_together_are_grouped_by_look(fusion):
    """Both stand almost on the same spot; only their looks tell them apart."""
    walk(fusion, 100)
    radius = fusion._cluster_radius or 40
    dets = [seen(0, 0, (150, 150), RED), seen(0, 1, (150 + .1 * radius, 150), BLUE),
            seen(1, 0, (150 + .1 * radius, 150), RED), seen(1, 1, (150, 150), BLUE)]
    for d in dets:
        d["track_look"] = d["feature"]
    groups = fusion._group_by_floor_and_look(dets, radius)
    assert sorted(sorted((d["cam_id"], d["track_id"]) for d in g.detections) for g in groups) \
        == [[(0, 0), (1, 0)], [(0, 1), (1, 1)]]


def test_camera_track_that_jumps_to_someone_else_starts_a_new_look(fusion):
    looks = [RED + .01 * i * GREEN for i in range(5)] + [BLUE + .01 * i * GREEN for i in range(2)]
    for look in looks:
        det = {"cam_id": 0, "track_id": 1, "feature": look / np.linalg.norm(look)}
        fusion._update_track_banks([det])
    assert fusion.stats_track_splits == 1
    assert det["track_look"] @ BLUE > .99


def test_results_are_repeatable():
    runs = []
    for _ in range(2):
        fusion = mf.MultiviewFusion()
        runs.append((walk(fusion, 80), [t.position for t in fusion.confirmed_tracks]))
    assert runs[0] == runs[1]


def test_crop_quality():
    box = (0, 0, 50, 120)
    ok, score = mf.evaluate_crop_quality(200., box, [box])
    blurry_ok, blurry_score = mf.evaluate_crop_quality(5., box, [box])
    assert ok and not blurry_ok and blurry_score < score
    assert not mf.evaluate_crop_quality(200., box, [box, (5, 0, 55, 120)])[0]
    assert mf.evaluate_crop_quality(200., (0, 0, 120, 100), [])[0]          # seated: wide box
    assert not mf.evaluate_crop_quality(200., (0, 0, 300, 100), [])[0]


def test_one_camera_never_shows_an_id_twice(fusion):
    walk(fusion, 100)

    def same_look(dets):
        return [{**d, "feature": dets[0]["feature"]} for d in dets]
    for labels in walk(fusion, 5, start=100, edit=same_look):
        for cam in (0, 1):
            shown = [g for (c, _), g in labels.items() if c == cam and g > 0]
            assert len(shown) == len(set(shown))


def test_id_of_an_unchecked_box_is_not_given_to_another(fusion):
    fusion._looks = {1: (RED, 50), 2: (BLUE, 50)}
    boxes = [{"track_id": 1, "feature": BLUE, "crop_is_good": True},      # looks like 2
             {"track_id": 2, "feature": None, "crop_is_good": False}]
    labels = {(0, 1): 1, (0, 2): 2}
    assert fusion._check_labels(labels, {0: boxes}) == {(0, 1): -1, (0, 2): 2}
    boxes[1].update(feature=RED, crop_is_good=True)
    assert fusion._check_labels(labels, {0: boxes}) == {(0, 1): 2, (0, 2): 1}


def test_cluster_radius_stays_small_in_a_crowd():
    fusion = mf.MultiviewFusion((400, 300))
    spots = np.random.default_rng(0)
    for i in range(60):                    # boxes jump all over the room
        fusion.process_frame([seen(c, 0, tuple(spots.uniform(0, 300, 2)), RED)
                              for c in (0, 1)], i * DT)
        assert (fusion._cluster_radius or fusion._max_cluster_radius) <= 60
