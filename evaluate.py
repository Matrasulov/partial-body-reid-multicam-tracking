"""
Score tracks against hand labels.

  python evaluate.py outputs/cafe/tracks.csv data/labels.json --image-size 2880 1620

Labels: {"boxes": [{"session_sec", "cam_id", "cls": "person", "x1", "y1", "x2", "y2"
(0 to 1), "gid", "verified"}]}. Boxes without a verified name are ignored.

Label names and tracker IDs are never compared directly. Each tracker ID belongs to the
person it was shown on most, and is wrong when it is shown on somebody else.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from multiview_fusion import bbox_iou
from pipeline import read_tracks

MIN_IOU = .5


def load_labels(path, image_size, people=None):
    """{(time, camera): [(box, person or None)]}"""
    w, h = image_size
    labels = defaultdict(list)
    for b in json.loads(open(path).read())["boxes"]:
        if b["cls"] != "person":
            continue
        name = str(b["gid"]) if b.get("verified") and b["gid"] else None
        if people is not None and name not in people:
            name = None
        labels[round(b["session_sec"], 1), b["cam_id"]].append(
            ([b["x1"] * w, b["y1"] * h, b["x2"] * w, b["y2"] * h], name))
    for key, boxes in labels.items():      # the same name twice in one frame is a mistake
        names = [n for _, n in boxes]
        labels[key] = [(b, n if names.count(n) == 1 else None) for b, n in boxes]
    return labels


def score(tracks, labels):
    boxes, times = defaultdict(list), sorted({t["time"] for t in tracks})
    for t in tracks:
        boxes[t["time"], t["cam_id"]].append(((t["x1"], t["y1"], t["x2"], t["y2"]), t["global_id"]))
    cameras = sorted({c for _, c in labels})
    together, last = defaultdict(int), {}
    labeled = predicted = found = shown = switches = 0
    real, ids, views = defaultdict(set), defaultdict(set), defaultdict(list)
    for time in times:
        for cam in cameras:
            truth = labels.get((round(time, 1), cam))
            if not truth:
                continue
            seen = boxes[time, cam]
            iou = np.array([[bbox_iou(a, b) for b, _ in seen]
                            for a, _ in truth]).reshape(len(truth), len(seen))
            match = {i: j for i, j in zip(*linear_sum_assignment(-iou)) if iou[i, j] >= MIN_IOU}
            unnamed = {j for i, j in match.items() if truth[i][1] is None}
            for i, (_, person) in enumerate(truth):
                if person is None:
                    continue
                labeled += 1
                real[time].add(person)
                if i not in match:
                    continue
                found += 1
                gid = seen[match[i]][1]
                if gid > 0:
                    shown += 1
                    together[person, gid] += 1
                    views[time, person].append(gid)
                    switches += last.get((cam, person), gid) != gid
                    last[cam, person] = gid
            for j, (_, gid) in enumerate(seen):
                if gid > 0 and j not in unnamed:
                    predicted += 1
                    ids[time].add(gid)
    if not shown:
        raise SystemExit("No labeled person has an ID. Do the times, cameras and image size match?")
    people = sorted({p for p, _ in together})
    gids = sorted({g for _, g in together})
    table = np.array([[together[p, g] for g in gids] for p in people])
    right = table.max(axis=0).sum()
    rows, cols = linear_sum_assignment(-table)
    several = [len(set(v)) == 1 for v in views.values() if len(v) > 1]
    off = np.array([len(ids[t]) - len(real[t]) for t in real])

    def percent(a, b):
        return round(100 * float(a) / max(b, 1), 1)
    return {
        "IDF1": percent(2 * table[rows, cols].sum(), labeled + predicted),
        "ID on the right person %": percent(right, shown),
        "boxes with an ID %": percent(shown, labeled),
        "boxes with the right ID %": percent(right, labeled),
        "same ID across cameras %": percent(sum(several), len(several)),
        "ID switches": int(switches),
        "IDs per person": round(len(gids) / len(people), 2),
        "people count exactly right %": percent((off == 0).sum(), len(off)),
        "people count within 1 %": percent((abs(off) <= 1).sum(), len(off)),
        "labeled people found %": percent(found, labeled),
        "labeled boxes": labeled,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracks")
    parser.add_argument("labels")
    parser.add_argument("--image-size", type=int, nargs=2, default=(1920, 1080),
                        metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--people", nargs="*", help="only score these label names")
    args = parser.parse_args()
    result = score(read_tracks(args.tracks), load_labels(args.labels, args.image_size, args.people))
    for name, value in result.items():
        print(f"{name:30} {value}")


if __name__ == "__main__":
    main()
