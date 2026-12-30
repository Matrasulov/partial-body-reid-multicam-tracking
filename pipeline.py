"""Settings, video reading, detection and tracking: everything between the videos and the IDs."""
import csv
import json
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from calibration import load_calibration, project_foot
from multiview_fusion import MultiviewFusion
from seats import assign_seats, load_zones, seat_positions
from steady_ids import SteadyIds

ROOT = Path(__file__).resolve().parent
STEP = .2                       # seconds between processed frames
PHOTO_EVERY = 5                 # steps between two CLIP-ReID photos of a camera track
MAX_TIME_ERROR = .5             # seconds between a step and the nearest video frame
BATCH = 32
MIN_BOX_SIDE = 10
FIELDS = ["time", "cam_id", "track_id", "x1", "y1", "x2", "y2", "confidence",
          "floor_x", "floor_y", "seat", "global_id"]


@dataclass
class Scene:
    """One recording: see configs/example.json."""
    name: str
    videos: list
    calibration: Path
    image_size: tuple
    floor_origin: np.ndarray
    floor_area: tuple
    timestamps: list = None
    seats: Path = None
    start: float = 0.
    end: float = None

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = json.loads(path.read_text())

        def find(p):
            return p if p is None else (path.parent / p).resolve()
        data["videos"] = [find(p) for p in data["videos"]]
        data["timestamps"] = [find(p) for p in data.get("timestamps") or []] or None
        data["calibration"], data["seats"] = find(data["calibration"]), find(data.get("seats"))
        data["floor_origin"] = np.array(data["floor_origin"], dtype=float)
        data["floor_area"] = tuple(data["floor_area"])
        return cls(**data)

    def frame_times(self, cam):
        """Capture time of every frame, from the CSV file or the video's frame rate."""
        if self.timestamps:
            with open(self.timestamps[cam], newline="") as f:
                return np.array([float(r["session_sec"]) for r in csv.DictReader(f)])
        cap = cv2.VideoCapture(str(self.videos[cam]))
        count, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if count < 1 or fps <= 0:
            raise SystemExit(f"Cannot read {self.videos[cam]}")
        return np.arange(int(count)) / fps

    def steps(self):
        end = self.end
        if end is None:
            end = min(self.frame_times(c)[-1] for c in range(len(self.videos)))
        return np.round(np.arange(self.start, end + .01, STEP), 1)

    def frames(self, cam):
        """Yields (steps, image) for every frame that is needed, in order."""
        times, wanted = self.frame_times(cam), defaultdict(list)
        steps = self.steps()
        for step, t in enumerate(steps):
            frame = int(np.abs(times - t).argmin())
            if abs(times[frame] - t) < MAX_TIME_ERROR:
                wanted[frame].append(step)
        cap = cv2.VideoCapture(str(self.videos[cam]))
        frame = -1
        while wanted and frame < max(wanted) and cap.grab():
            frame += 1
            if frame in wanted:
                ok, image = cap.retrieve()
                if ok:
                    yield wanted[frame], image
        cap.release()


# ── One camera: YOLO11m-pose, BoT-SORT, CLIP-ReID ────────────────────────────
def detect(scene, cam, detector, reid_weights, device, confidence=.35, image_size=960):
    """{step: [row]}; a row has bbox, track_id, confidence, blur, feature and fresh."""
    from ultralytics import YOLO

    from clip_reid import extract, load_clip_reid, preprocess, upper_body

    yolo, reid = YOLO(detector), load_clip_reid(reid_weights, device)
    mean = np.load(ROOT / "assets/clip_feature_mean.npy")
    out, last, waiting = {}, {}, []
    started = time.time()

    def flush():
        for row, feature in zip([r for r, _ in waiting],
                                extract(reid, [p for _, p in waiting], device)):
            feature = feature - mean
            row["feature"] = feature / np.linalg.norm(feature)
        waiting.clear()

    for steps, image in scene.frames(cam):
        found = yolo.track(image, classes=[0], conf=confidence, iou=.5, imgsz=image_size,
                           persist=True, tracker=str(ROOT / "botsort.yaml"), device=device,
                           verbose=False)[0]
        rows, photos = [], []
        if found.boxes is not None and found.boxes.id is not None:
            keypoints = found.keypoints.data.cpu().numpy()
            for box, points in zip(found.boxes, keypoints):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                crop = image[y1:y2, x1:x2]
                if min(crop.shape[:2]) < MIN_BOX_SIDE:
                    continue
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                rows.append({"bbox": (x1, y1, x2, y2), "track_id": int(box.id[0]),
                             "confidence": float(box.conf[0]),
                             "blur": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                             "feature": None, "fresh": False})
                photos.append(upper_body(crop, points, y1))
        for step in steps:                 # one frame can serve two steps
            out[step] = [dict(row) for row in rows]
            for row, photo in zip(out[step], photos):
                if step - last.get(row["track_id"], -99) >= PHOTO_EVERY:
                    last[row["track_id"]] = step
                    row["fresh"] = True
                    waiting.append((row, preprocess(photo)))
                    if len(waiting) == BATCH:
                        flush()
        if len(out) // 500 > (len(out) - len(steps)) // 500:
            print(f"camera {cam + 1}: {len(out)} steps, {time.time() - started:.0f} s", flush=True)
    if waiting:
        flush()
    hold_features(out)
    return out


def hold_features(steps):
    """Between two photos, a camera track keeps its last feature."""
    held = {}
    for step in sorted(steps):
        for row in steps[step]:
            if row["fresh"]:
                held[row["track_id"]] = row["feature"]
            row["feature"] = held[row["track_id"]]


def save_detections(path, steps):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(steps, f)


def load_detections(path):
    """Only open files that this program saved: pickle files can run code."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ── All cameras: global IDs ──────────────────────────────────────────────────
def track(scene, cameras, steady=True):
    """cameras: {camera: {step: [row]}}. Returns one dict per box, see FIELDS."""
    cal = load_calibration(str(scene.calibration))
    if missing := [c for c in cameras if cal.get(c, {}).get("ground") is None]:
        raise SystemExit(f"{scene.calibration} has no ground homography for cameras {missing}")
    spots = {}
    if scene.seats:
        zones = load_zones(scene.seats, scene.image_size)
        spots = seat_positions(zones, cal, scene.floor_origin)
        assign_seats(cameras, zones)
    fusion, steadier, out = MultiviewFusion(scene.floor_area), SteadyIds(), []
    # Move the homographies so that the floor area starts at (0, 0).
    x, y = scene.floor_origin
    move = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]])
    for c in cal:
        cal[c]["ground"] = move @ cal[c]["ground"]

    for step, now in enumerate(scene.steps()):
        rows = [(c, r) for c in sorted(cameras) for r in cameras[c].get(step, [])]
        dets = [{"cam_id": c, "track_id": r["track_id"], "bbox": r["bbox"], "blur": r["blur"],
                 "feature": r["feature"], "seat": r.get("seat"),
                 "floor": (tuple(spots[r["seat"]]) if r.get("seat") is not None
                           else project_foot(cal, c, r["bbox"]))} for c, r in rows]
        ids = fusion.process_frame(dets, now=float(now))
        boxes = [{"cam_id": d["cam_id"], "track_id": d["track_id"], "seat": d["seat"],
                  "global_id": ids.get((d["cam_id"], d["track_id"]), -1),
                  "photo": r["feature"] if r["fresh"] else None}
                 for d, (_, r) in zip(dets, rows)]
        shown = steadier.update(boxes) if steady else [b["global_id"] for b in boxes]
        for d, (_, r), gid in zip(dets, rows, shown):
            out.append(dict(zip(FIELDS, (
                float(now), d["cam_id"], d["track_id"], *d["bbox"], round(r["confidence"], 3),
                round(float(d["floor"][0]), 1), round(float(d["floor"][1]), 1),
                "" if d["seat"] is None else d["seat"], gid))))
    return out


def write_tracks(path, tracks):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(tracks)


def read_tracks(path):
    integers = ("cam_id", "track_id", "x1", "y1", "x2", "y2", "global_id")
    with open(path, newline="") as f:
        return [{**r, **{k: int(r[k]) for k in integers},
                 **{k: float(r[k]) for k in ("time", "confidence", "floor_x", "floor_y")}}
                for r in csv.DictReader(f)]
