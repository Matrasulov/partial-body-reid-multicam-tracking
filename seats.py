"""
Seats: somebody who stays still inside one seat zone gets that seat's fixed floor
position. The bottom of their box is a desk or monitor, not their feet, so the usual
floor position would be wrong.
"""
import json
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

from calibration import project_foot

BODY_POINT = .6           # height inside the box that must lie in the zone
WINDOW = 15               # steps of 0.2 s
SAME_SEAT = .8            # share of the window spent in one seat
MAX_MOVE = .35            # allowed movement, relative to the box height
MAX_GAP = 5               # steps a camera track may be missing


def load_zones(path, image_size):
    """{camera: {seat: polygon in pixels}} from polygons normalized to 0..1."""
    cameras = json.loads(open(path).read())["cameras"]
    return {int(c): {z["id"]: (np.array(z["points"]) * image_size).astype(np.float32)
                     for z in cam["seats"]} for c, cam in cameras.items()}


def seat_positions(zones, cal, origin):
    """Floor position of each seat: the middle value of the cameras' own estimates."""
    spots = {}
    for seat in {s for cam in zones.values() for s in cam}:
        views = [project_foot(cal, c, (*cam[seat].min(0), *cam[seat].max(0)))
                 for c, cam in sorted(zones.items()) if seat in cam]
        spots[seat] = np.median(views, axis=0) - origin
    return spots


def zone_at(zones, bbox):
    x1, y1, x2, y2 = bbox
    point = (float((x1 + x2) / 2), float(y1 + BODY_POINT * (y2 - y1)))
    depth = {s: cv2.pointPolygonTest(z.reshape(-1, 1, 2), point, True)
             for s, z in zones.items()}
    if not depth:
        return None
    best = max(depth, key=depth.get)
    return best if depth[best] >= 0 else None


def assign_seats(cameras, zones):
    """Set row["seat"] for every box of {camera: {step: [row]}}. Uses only the past."""
    for cam, steps in cameras.items():
        history = defaultdict(lambda: deque(maxlen=WINDOW))
        for step in sorted(steps):
            for row in steps[step]:
                x1, y1, x2, y2 = row["bbox"]
                past = history[row["track_id"]]
                if past and step - past[-1][0] > MAX_GAP:
                    past.clear()
                past.append((step, zone_at(zones.get(cam, {}), row["bbox"]),
                             (x1 + x2) / 2, y1, y2 - y1))
                row.setdefault("seat", None)
                if len(past) < WINDOW:
                    continue
                seat, count = Counter(p[1] for p in past).most_common(1)[0]
                x, y, h = np.array([p[2:] for p in past]).T
                still = max(np.ptp(x), np.ptp(y)) < MAX_MOVE * np.median(h)
                if seat is not None and count >= SAME_SEAT * WINDOW and still:
                    row["seat"] = seat
