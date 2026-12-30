"""Draw the camera views, the global IDs and a floor map into one video."""
import cv2
import numpy as np

from pipeline import STEP

PANEL = (960, 540)
FONT = cv2.FONT_HERSHEY_DUPLEX
BACKGROUND, NO_ID_COLOR = (30, 30, 30), (170, 170, 170)
COLORS = [(235, 160, 50), (60, 170, 60), (200, 90, 200), (30, 150, 240), (190, 170, 40),
          (150, 90, 60), (120, 120, 240), (90, 140, 140), (210, 110, 130), (70, 110, 170)]


def color(gid):
    return COLORS[(gid - 1) % len(COLORS)] if gid > 0 else NO_ID_COLOR


def draw_boxes(image, boxes, scale):
    for b in sorted(boxes, key=lambda b: b["y2"]):
        x1, y1, x2, y2 = (int(b[k] * s) for k, s in zip(("x1", "y1", "x2", "y2"), scale * 2))
        gid = b["global_id"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color(gid), 3 if gid > 0 else 1)
        if gid > 0:
            text = f"ID {gid}"
            width = cv2.getTextSize(text, FONT, .9, 2)[0][0] + 12
            x, y = min(max(x1, 0), PANEL[0] - width), max(y1 - 32, 0)
            cv2.rectangle(image, (x, y), (x + width, y + 32), color(gid), -1)
            cv2.putText(image, text, (x + 6, y + 25), FONT, .9, (255, 255, 255), 2, cv2.LINE_AA)


def draw_map(boxes, area):
    w, h = PANEL
    image = np.full((h, w, 3), BACKGROUND, np.uint8)
    scale = min((w - 80) / area[0], (h - 120) / area[1])
    left, top = int((w - area[0] * scale) / 2), 80
    cv2.rectangle(image, (left, top), (int(left + area[0] * scale), int(top + area[1] * scale)),
                  (62, 62, 66), -1)
    spots = {}
    for b in boxes:
        if b["global_id"] > 0 and np.isfinite((b["floor_x"], b["floor_y"])).all():
            spots.setdefault(b["global_id"], []).append((b["floor_x"], b["floor_y"]))
    for gid, points in sorted(spots.items()):
        x, y = np.mean(points, axis=0)
        if 0 <= x <= area[0] and 0 <= y <= area[1]:
            at = (int(left + x * scale), int(top + y * scale))
            cv2.circle(image, at, 18, color(gid), -1, cv2.LINE_AA)
            cv2.putText(image, str(gid), (at[0] - 7 * len(str(gid)), at[1] + 8), FONT, .7,
                        (255, 255, 255), 2, cv2.LINE_AA)
    return image, len(spots)


def render(scene, tracks, path, speed=1.):
    """Every camera is read once, in step with the others. `speed` 4 plays 4x faster."""
    per_step, times = {}, scene.steps()
    index = {round(float(t), 1): i for i, t in enumerate(times)}
    for t in tracks:
        per_step.setdefault(index[round(t["time"], 1)], []).append(t)
    cameras = [scene.frames(c) for c in range(len(scene.videos))]
    ahead = [next(c, None) for c in cameras]
    last = [np.zeros((PANEL[1], PANEL[0], 3), np.uint8) for _ in cameras]
    columns = 2 if len(cameras) < 7 else 3
    rows = -(-(len(cameras) + 1) // columns)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), speed / STEP,
                             (PANEL[0] * columns, PANEL[1] * rows))
    if not writer.isOpened():
        raise SystemExit(f"Cannot write {path}")
    for step, now in enumerate(times):
        boxes, panels = per_step.get(step, []), []
        for c, frames in enumerate(cameras):
            while ahead[c] is not None and ahead[c][0][-1] < step:
                ahead[c] = next(frames, None)
            if ahead[c] is not None and step in ahead[c][0]:
                last[c] = cv2.resize(ahead[c][1], PANEL, interpolation=cv2.INTER_AREA)
            image = last[c].copy()
            scale = (PANEL[0] / scene.image_size[0], PANEL[1] / scene.image_size[1])
            draw_boxes(image, [b for b in boxes if b["cam_id"] == c], scale)
            cv2.putText(image, f"Camera {c + 1}", (PANEL[0] - 130, PANEL[1] - 14), FONT, .65,
                        (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(image)
        floor, count = draw_map(boxes, scene.floor_area)
        text = f"{int(now) // 60}:{int(now) % 60:02d}   {count} people"
        cv2.putText(floor, text, (40, 50), FONT, .95, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(floor)
        while len(panels) < rows * columns:
            panels.append(np.full_like(floor, BACKGROUND))
        writer.write(np.vstack([np.hstack(panels[r * columns:(r + 1) * columns])
                                for r in range(rows)]))
    writer.release()
