"""
calibration.py
EPFL-format multi-camera calibration loader and foot-point projection.

The calibration file format (from EPFL CVLab) gives a 3x3 ground-plane
homography per camera, and optionally a head-plane homography. The ground
homography maps from image pixel (u, v) to floor coordinate (X, Y) in some
shared world unit.

We use the foot pixel (bottom-center of the person's bounding box) as the
ground-plane reference point — this approximation is standard and works
well as long as people are upright and not severely cropped at the bottom.

Usage:
    cal = load_calibration("calibration.txt")
    floor_xy = project_foot(cal, cam_id=0, bbox=(x1, y1, x2, y2))
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# Size of the tracked floor area in calibration units, from EPFL's ground truth.
FLOOR_AREA = (358.0, 360.0)


# ── Loader ───────────────────────────────────────────────────────────────────
def load_calibration(path: str) -> dict:
    """
    Parse EPFL-format calibration into:
        {
            cam_id: {
                "ground": np.ndarray (3x3),
                "head":   np.ndarray (3x3) or None,
            },
            ...
        }
    """
    text = Path(path).read_text()
    lines = [ln.strip() for ln in text.splitlines()]

    cameras: dict = {}
    current_cam = None
    current_section = None
    current_rows = []

    def commit_matrix():
        nonlocal current_rows
        if current_cam is None or current_section is None:
            current_rows = []
            return
        if len(current_rows) != 3:
            current_rows = []
            return
        H = np.array(current_rows, dtype=np.float64)
        cameras.setdefault(current_cam, {"ground": None, "head": None})
        cameras[current_cam][current_section] = H
        current_rows = []

    for line in lines:
        if not line:
            continue

        # Camera header: "# Camera N"
        m = re.match(r"#\s*Camera\s+(\d+)", line, re.IGNORECASE)
        if m:
            commit_matrix()
            current_cam = int(m.group(1))
            current_section = None
            continue

        # Section header
        if "ground plane homography" in line.lower():
            commit_matrix()
            current_section = "ground"
            continue
        if "head plane homography" in line.lower():
            commit_matrix()
            current_section = "head"
            continue
        if "head plane height" in line.lower():
            # Cameras 2 and 3 have just a height value, no matrix
            commit_matrix()
            current_section = None
            continue

        # Skip other comment lines
        if line.startswith("#"):
            continue

        # Numeric row
        parts = re.split(r"\s+", line)
        try:
            row = [float(p) for p in parts if p]
            if len(row) == 3:
                current_rows.append(row)
                if len(current_rows) == 3:
                    commit_matrix()
        except ValueError:
            continue

    commit_matrix()
    return cameras


# ── Projection ───────────────────────────────────────────────────────────────
def project_point(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    """Apply 3x3 homography to image point (u, v), return (X, Y) in floor coords."""
    pt = np.array([u, v, 1.0], dtype=np.float64)
    out = H @ pt
    if abs(out[2]) < 1e-12:
        return (float("nan"), float("nan"))
    return (float(out[0] / out[2]), float(out[1] / out[2]))


def project_foot(cal: dict, cam_id: int, bbox: tuple) -> tuple[float, float]:
    """
    Project the foot point of a bounding box to floor coordinates.
    bbox = (x1, y1, x2, y2) in pixel coordinates.
    """
    if cam_id not in cal:
        return (float("nan"), float("nan"))
    H = cal[cam_id].get("ground")
    if H is None:
        return (float("nan"), float("nan"))

    x1, y1, x2, y2 = bbox
    foot_u = (x1 + x2) / 2.0
    foot_v = float(y2)              # bottom of bbox = feet
    return project_point(H, foot_u, foot_v)


def project_floor_to_image(H_inv: np.ndarray,
                            X: float, Y: float) -> tuple[float, float]:
    """Inverse projection: floor coord -> image pixel (for visualization)."""
    pt = np.array([X, Y, 1.0], dtype=np.float64)
    out = H_inv @ pt
    if abs(out[2]) < 1e-12:
        return (float("nan"), float("nan"))
    return (float(out[0] / out[2]), float(out[1] / out[2]))


def floor_distance(p1: tuple, p2: tuple) -> float:
    """Euclidean distance between two floor points. Returns inf if invalid."""
    if (p1 is None or p2 is None or
        any(np.isnan(p1)) or any(np.isnan(p2))):
        return float("inf")
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return float(np.sqrt(dx * dx + dy * dy))


if __name__ == "__main__":
    # Quick sanity check
    cal = load_calibration("calibration.txt")
    print(f"Loaded calibration for {len(cal)} cameras")
    for cam_id, mats in sorted(cal.items()):
        has_ground = mats["ground"] is not None
        has_head = mats["head"] is not None
        print(f"  Camera {cam_id}: ground={has_ground}, head={has_head}")
        if has_ground:
            # Project image center of typical 360x288 frame as a sanity check
            xy = project_point(mats["ground"], 180, 200)
            print(f"    image (180, 200) -> floor {xy}")