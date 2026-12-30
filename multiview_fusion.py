"""
Joins the per-camera tracks into people with one global ID.

  - Boxes from different cameras are grouped by floor position AND appearance.
  - Every camera track keeps its own last photos; matching uses their average.
  - People who leave are kept as ghosts (position still useful), then as dormant
    (appearance only), so they get their old ID back.
  - Before a new global ID is made, the person is compared with everybody known.

Every detection is a dict with cam_id, track_id, bbox, floor, feature (length 1)
and blur (Laplacian variance of the crop).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from floor_tracker import REFERENCE_STEP_SEC, FeatureList, FloorTrack, reference_steps
from calibration import floor_distance


# ── PARAMETERS ───────────────────────────────────────────────────────────────
CLUSTER_RADIUS_RATIO        = 0.20
MAX_CLUSTER_RADIUS          = 0.20   # of the shorter side of the floor area
GATE_MAHA_DIST              = 9.0

# CLIP-ReID similarity (after subtracting the average photo) of the same person and of
# two different people, measured on one recording. The cutoffs and appearance weights
# below follow from them: measure both again when the ReID model changes.
SAME_PERSON_SIM             = 0.322
DIFFERENT_PERSON_SIM        = -0.041
SIMILARITY_CUTOFF           = (SAME_PERSON_SIM + DIFFERENT_PERSON_SIM) / 2
# The weights were first chosen with OSNet (0.495 / 0.407) and are converted here.
_DISTANCE_SCALE             = (1 - 0.407) / (1 - DIFFERENT_PERSON_SIM)
_GAP_SCALE                  = (SAME_PERSON_SIM - DIFFERENT_PERSON_SIM) / (0.495 - 0.407)
APPEARANCE_WEIGHT           = 30.0 * _DISTANCE_SCALE

GHOST_GATE_MAHA_DIST        = 12.0
GHOST_APPEARANCE_THRESHOLD  = SIMILARITY_CUTOFF

NEW_TRACK_MIN_DETECTIONS    = 1

# Pre-promotion check (against ghosts + active confirmed)
PROMOTION_CHECK_APPEARANCE_THRESHOLD = SIMILARITY_CUTOFF
PROMOTION_CHECK_FLOOR_RADIUS_MULT    = 3.0
ACTIVE_MERGE_MIN_TIME_DIFF_SEC       = 0.5

# A hit supports a NEW public ID only if it lies on the floor area and at least
# one of its per-camera tracks did not belong to a known person within this time.
NEW_PERSON_MIN_HITS                  = 8       # reference steps of 0.2 s
KNOWN_PERSON_MEMORY_SEC              = 10.0

# Grouping the cameras' boxes: start, per radius of floor distance, per unit of
# similarity. Above 0 = same person. Fitted on one labelled recording.
GROUP_WEIGHTS                        = (-0.5957161770478033, -1.436256382217443, 7.312483953158092)
TRACK_BANK_PHOTOS                    = 10
TRACK_SPLIT_SIM                      = 0.2955938931554556   # two photos in a row less alike: the track jumped to someone else

# Dormant matching (appearance only — position is stale)
DORMANT_APPEARANCE_THRESHOLD         = SIMILARITY_CUTOFF

# Labels of single camera boxes. When people are close, a box can still get a
# neighbor's ID. Its look then shows the mistake.
LABEL_MARGIN         = 0.10 * _GAP_SCALE    # how much better another person's look must fit
LABEL_HIDE_MARGIN    = 0.05 * _GAP_SCALE    # extra margin to show no ID instead of a wrong one
LABEL_MIN_LOOKS      = 25      # good crops needed before a person's look is trusted
LABEL_LOOK_MEMORY    = 200     # crops averaged into a person's usual look

DIAG_LOG_PROMOTION_DECISIONS = False
DIAG_LOG_TOP_K_CANDIDATES    = 4

# Crop quality: which photos may be remembered, and which are best
QUALITY_MIN_HEIGHT          = 50
QUALITY_MIN_WIDTH           = 20
QUALITY_MIN_AREA            = 1500
QUALITY_MIN_ASPECT          = 0.5     # seated people make wide boxes
QUALITY_MAX_ASPECT          = 5.0
QUALITY_MIN_BLUR_SCORE      = 25.0
QUALITY_MAX_OVERLAP_IOU     = 0.30


# ── Helpers ──────────────────────────────────────────────────────────────────
def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a_area = (ax2 - ax1) * (ay2 - ay1)
    b_area = (bx2 - bx1) * (by2 - by1)
    union = a_area + b_area - inter
    if union <= 0:
        return 0.0
    return inter / union


def evaluate_crop_quality(blur, bbox, all_bboxes_same_cam) -> tuple[bool, float]:
    """(is the crop good enough to remember, quality from 0 to 1)."""
    x1, y1, x2, y2 = bbox
    h, w = y2 - y1, x2 - x1
    area = h * w
    overlap = max([bbox_iou(bbox, o) for o in all_bboxes_same_cam if o != bbox] or [0.0])
    good = (h >= QUALITY_MIN_HEIGHT and w >= QUALITY_MIN_WIDTH and area >= QUALITY_MIN_AREA
            and QUALITY_MIN_ASPECT <= h / max(w, 1) <= QUALITY_MAX_ASPECT
            and blur >= QUALITY_MIN_BLUR_SCORE and overlap <= QUALITY_MAX_OVERLAP_IOU)
    score = (.4 * min(1, area / (QUALITY_MIN_AREA * 4))
             + .4 * min(1, blur / (QUALITY_MIN_BLUR_SCORE * 4))
             + .2 * max(0, 1 - overlap / .6))
    return good, score if good else score * .1


def bank_similarity(feats, bank):
    """How alike some photos (or one) and a bank are. All features have length 1."""
    def stack(x):
        if not isinstance(x, FeatureList):
            return np.atleast_2d(np.asarray(x))
        if x.stacked is None:
            x.stacked = np.asarray(x)
        return x.stacked
    sims = stack(feats) @ stack(bank).T
    return float(sims.max())


# ── Cluster ──────────────────────────────────────────────────────────────────
class FloorCluster:
    def __init__(self):
        self.points = []
        self.detections = []
        self.feature: Optional[np.ndarray] = None
        self.has_good_crop = False
        self.best_quality_score: float = 0.0   # max score across cluster's dets

    @property
    def centroid(self):
        if not self.points:
            return (float("nan"), float("nan"))
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (float(sum(xs) / len(xs)), float(sum(ys) / len(ys)))      # much faster than np.mean for 1-3 points


# ── Fusion ───────────────────────────────────────────────────────────────────
class MultiviewFusion:
    def __init__(self, floor_area: Optional[tuple[float, float]] = None):
        self.floor_area = floor_area      # (width, height) from (0, 0), or no limit
        self._last_known: dict = {}       # (cam_id, track_id) -> time it had an ID
        self._track_banks: dict = {}      # (cam_id, track_id) -> its own last photos
        self.stats_track_splits = 0
        self._looks: dict = {}            # global ID -> (average feature, crops in it)

        self.tracks: list[FloorTrack] = []
        self._next_internal_id = 1
        self._next_public_global_id = 1

        self._velocity_limit: Optional[float] = None
        self._cluster_radius: Optional[float] = None
        # Box jumps in a crowd look like fast movement. Without this limit, the
        # radius could grow until different people are grouped together.
        self._max_cluster_radius = (MAX_CLUSTER_RADIUS * min(floor_area)
                                    if floor_area is not None else float("inf"))
        self._observed_velocities = []
        self._frames_observed = 0
        self._calibration_frames = 50     # reference steps of 0.2 s
        self._prev_clusters = []
        self._prev_clusters_time: Optional[float] = None

        self.last_dt = 1.0 / 25.0
        self.last_update_time: Optional[float] = None

        # Stats
        self.stats_clusters_created    = 0
        self.stats_tentative_created   = 0
        self.stats_confirmed_promoted  = 0
        self.stats_ghosts_revived      = 0      # Stage B revivals
        self.stats_dormants_revived    = 0      # via pre-promotion match
        self.stats_premerge_to_active  = 0
        self.stats_promo_failed_match  = 0      # promoted as new despite checks
        self.stats_confirmed_to_ghost  = 0
        self.stats_ghost_to_dormant    = 0

    # ── Calibration ───────────────────────────────────────────────────────
    def _record_velocities(self, prev_clusters, curr_clusters, dt):
        if not prev_clusters or not curr_clusters or dt <= 0 or dt > 0.5:
            return
        for c in curr_clusters:
            best = None
            for p in prev_clusters:
                d = floor_distance(c.centroid, p.centroid)
                if d != float("inf"):
                    if best is None or d < best:
                        best = d
            if best is not None and best > 0:
                self._observed_velocities.append(best / dt)

    def _maybe_finalize_calibration(self):
        if self._velocity_limit is not None:
            return
        if self._frames_observed < self._calibration_frames:
            return
        if len(self._observed_velocities) < 30:
            return
        v95 = float(np.percentile(self._observed_velocities, 95))
        v_max = float(np.max(self._observed_velocities))
        self._velocity_limit = min(max(v95 * 4.0, v_max * 2.0),
                                   self._max_cluster_radius / CLUSTER_RADIUS_RATIO)
        self._cluster_radius = self._velocity_limit * CLUSTER_RADIUS_RATIO
        print("\n[Fusion] Calibration complete:")
        print(f"  velocity_limit:  {self._velocity_limit:.1f} units/sec")
        print(f"  cluster_radius:  {self._cluster_radius:.1f} units\n")

    # ── Clustering ────────────────────────────────────────────────────────
    def _cluster_detections(self, all_detections):
        radius = (self._cluster_radius if self._cluster_radius is not None
                  else self._max_cluster_radius)
        self._update_track_banks(all_detections)
        clusters = self._group_by_floor_and_look(all_detections, radius)

        for c in clusters:
            # Aggregate from good-crop features only
            good_dets = [d for d in c.detections
                         if d.get("feature") is not None
                         and d.get("crop_is_good", False)]
            if good_dets:
                feats = [d["feature"] for d in good_dets]
                mean = np.mean(feats, axis=0)
                norm = np.linalg.norm(mean)
                c.feature = mean / norm if norm > 0 else mean
                c.has_good_crop = True
                c.best_quality_score = max(d["quality_score"] for d in good_dets)
            else:
                # Fallback: use any feature for matching, but mark not-good
                any_dets = [d for d in c.detections
                            if d.get("feature") is not None]
                if any_dets:
                    feats = [d["feature"] for d in any_dets]
                    mean = np.mean(feats, axis=0)
                    norm = np.linalg.norm(mean)
                    c.feature = mean / norm if norm > 0 else mean
                    c.best_quality_score = max(d["quality_score"] for d in any_dets)
            looks = [d["track_look"] for d in c.detections if d.get("track_look") is not None]
            if looks:
                mean = np.mean(looks, axis=0)
                c.feature = mean / np.linalg.norm(mean)
        return clusters

    def _update_track_banks(self, dets):
        """Each camera track keeps its own last photos. They start over when the look changes."""
        for d in dets:
            f = d.get("feature")
            if f is None:
                continue
            e = self._track_banks.setdefault((d["cam_id"], d["track_id"]), {"bank": [], "odd": [], "last": None})
            if e["last"] is None or not np.array_equal(e["last"], f):      # only new photos
                e["last"] = f
                look = np.mean(e["bank"], axis=0) if e["bank"] else None
                if len(e["bank"]) >= 3 \
                        and look @ f / np.linalg.norm(look) < TRACK_SPLIT_SIM:
                    e["odd"].append(f)
                    if len(e["odd"]) >= 2:
                        if e["odd"][-1] @ e["odd"][-2] >= TRACK_SPLIT_SIM:
                            e["bank"] = e["odd"][-2:]
                            self.stats_track_splits += 1
                        e["odd"] = e["odd"][-1:] if e["bank"] is not e["odd"] else []
                else:
                    e["odd"] = []
                    e["bank"] = (e["bank"] + [f])[-TRACK_BANK_PHOTOS:]
            look = np.mean(e["bank"], axis=0)
            d["track_look"] = look / np.linalg.norm(look)

    def _group_by_floor_and_look(self, dets, radius):
        """Join the most certain pair of groups first, never two boxes of one camera."""
        dets = [d for d in dets if d.get("floor") is not None and not np.any(np.isnan(d["floor"]))]
        if not dets:
            return []
        start, per_radius, per_look = GROUP_WEIGHTS
        xy = np.array([d["floor"] for d in dets], dtype=float)
        score = start + per_radius * np.minimum(np.linalg.norm(xy[:, None] - xy[None], axis=2) / radius, 3)
        looks = [d.get("track_look") for d in dets]
        for i, a in enumerate(looks):
            for j, b in enumerate(looks):
                score[i, j] += per_look * (float(a @ b) if a is not None and b is not None else 0.2)
        # Sums of the scores between groups, so a group's average needs no recount.
        total = [[float(x) for x in row] for row in score]
        groups = [[i] for i in range(len(dets))]
        cams = [{d["cam_id"]} for d in dets]
        while True:
            best, bi, bj = 1e-9, None, None
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    v = total[i][j]
                    if v > 0 and cams[i].isdisjoint(cams[j]):
                        v /= len(groups[i]) * len(groups[j])
                        if v > best:
                            best, bi, bj = v, i, j
            if bi is None:
                break
            for x in range(len(groups)):
                total[bi][x] += total[bj][x]
                total[x][bi] = total[bi][x]
            total.pop(bj)
            for row in total:
                row.pop(bj)
            groups[bi] += groups.pop(bj)
            cams[bi] |= cams.pop(bj)
        clusters = []
        for g in groups:
            c = FloorCluster()
            c.detections = [dets[i] for i in g]
            c.points = [d["floor"] for d in c.detections]
            clusters.append(c)
            self.stats_clusters_created += 1
        return clusters

    # ── Stage A: cluster -> active tracks ────────────────────────────────
    def _associate_active(self, clusters, active_tracks):
        if not active_tracks or not clusters:
            return [], list(range(len(clusters))), list(range(len(active_tracks)))

        n_c = len(clusters)
        n_t = len(active_tracks)
        cost = np.full((n_c, n_t + n_c), 1e6, dtype=np.float64)
        for i in range(n_c):
            cost[i, n_t + i] = GATE_MAHA_DIST

        for i, cluster in enumerate(clusters):
            for j, track in enumerate(active_tracks):
                gd = track.gating_distance(cluster.centroid)
                if gd > GATE_MAHA_DIST:
                    continue
                app_pen = 0.0
                bank_feats = track.feature_bank.features()
                if cluster.feature is not None and bank_feats:
                    best = 1.0 - bank_similarity(cluster.feature, bank_feats)
                    app_pen = APPEARANCE_WEIGHT * best
                cost[i, j] = gd + app_pen

        row, col = linear_sum_assignment(cost)
        matches, unmatched_c, unmatched_t = [], list(range(n_c)), list(range(n_t))
        for r, c in zip(row, col):
            if c < n_t and cost[r, c] < GATE_MAHA_DIST:
                matches.append((r, c))
                unmatched_c.remove(r)
                unmatched_t.remove(c)
        return matches, unmatched_c, unmatched_t

    # ── Stage B: cluster -> ghosts ────────────────────────────────────────
    def _associate_ghosts(self, clusters, cluster_indices, ghost_tracks):
        if not ghost_tracks or not cluster_indices:
            return [], cluster_indices

        n_c = len(cluster_indices)
        n_g = len(ghost_tracks)
        cost = np.full((n_c, n_g + n_c), 1e6, dtype=np.float64)
        BASELINE_NO_MATCH = GHOST_GATE_MAHA_DIST * 2

        for i in range(n_c):
            cost[i, n_g + i] = BASELINE_NO_MATCH

        for i, ci in enumerate(cluster_indices):
            cluster = clusters[ci]
            for j, ghost in enumerate(ghost_tracks):
                gd = ghost.euclidean_distance(cluster.centroid)
                bank_feats = ghost.feature_bank.features()
                if cluster.feature is None or not bank_feats:
                    continue
                # Max similarity over the whole bank
                app_sim = bank_similarity(cluster.feature, bank_feats)
                if app_sim < GHOST_APPEARANCE_THRESHOLD:
                    continue
                cost[i, j] = (gd / max(self._velocity_limit or 100.0, 1.0)) * 5.0 \
                              + (1.0 - app_sim) * 10.0

        row, col = linear_sum_assignment(cost)
        revivals, still_unmatched = [], list(cluster_indices)
        for r, c in zip(row, col):
            if c < n_g and cost[r, c] < BASELINE_NO_MATCH:
                ci = cluster_indices[r]
                revivals.append((ci, ghost_tracks[c]))
                if ci in still_unmatched:
                    still_unmatched.remove(ci)
        return revivals, still_unmatched

    # ── Pre-promotion: unified match against ghosts/dormants/active ──────
    def _diagnose_and_match(self, candidate: FloorTrack, now: float):
        """
        Pre-promotion identity check. Considers three pools:
          - GHOSTS: appearance + geometric proximity (loose)
          - DORMANTS: appearance only (position stale)
          - ACTIVE confirmed (not updated in last 0.5s): app + geometric
        Returns (kind, target_track) or None.
        """
        if candidate.feature_bank.is_empty() or self._velocity_limit is None:
            if DIAG_LOG_PROMOTION_DECISIONS:
                print(f"[Promote] internal={candidate.internal_id} "
                      f"NO FEATURES — promoting as new")
            return None

        cand_feats = candidate.feature_bank.features()
        candidate_pos = candidate.position
        floor_radius = self._velocity_limit * PROMOTION_CHECK_FLOOR_RADIUS_MULT

        # Build candidate list with diagnostics
        candidates = []   # (kind, track, app_sim, floor_dist, why_rejected)

        for track in self.tracks:
            if track is candidate or not track.ever_confirmed:
                continue

            bank_feats = track.feature_bank.features()
            if not bank_feats:
                candidates.append(("?", track, 0.0, float("inf"), "target_no_features"))
                continue

            # Tracklet-level matching: best of cand_feats × track_feats
            best_sim = bank_similarity(cand_feats, bank_feats)

            d = track.euclidean_distance(candidate_pos)

            why = None
            if track.is_ghost:
                kind = "ghost"
                if best_sim < PROMOTION_CHECK_APPEARANCE_THRESHOLD:
                    why = f"app({best_sim:.3f}<{PROMOTION_CHECK_APPEARANCE_THRESHOLD})"
                elif d > floor_radius:
                    why = f"floor({d:.0f}>{floor_radius:.0f})"
            elif track.is_dormant:
                kind = "dormant"
                # No floor check — dormants have stale positions
                if best_sim < DORMANT_APPEARANCE_THRESHOLD:
                    why = f"app({best_sim:.3f}<{DORMANT_APPEARANCE_THRESHOLD})"
            elif track.is_confirmed:
                kind = "active"
                time_since = now - track.last_seen
                if time_since < ACTIVE_MERGE_MIN_TIME_DIFF_SEC \
                        and self._held_by_wrong_person(track, cand_feats) \
                        and best_sim >= PROMOTION_CHECK_APPEARANCE_THRESHOLD and d <= floor_radius:
                    kind = "taken back"
                elif time_since < ACTIVE_MERGE_MIN_TIME_DIFF_SEC:
                    why = f"too_recent({time_since:.2f}s)"
                elif best_sim < PROMOTION_CHECK_APPEARANCE_THRESHOLD:
                    why = f"app({best_sim:.3f}<{PROMOTION_CHECK_APPEARANCE_THRESHOLD})"
                elif d > floor_radius:
                    why = f"floor({d:.0f}>{floor_radius:.0f})"
            else:
                continue   # skip tentative/probationary

            candidates.append((kind, track, best_sim, d, why))

        valid = [(k, t, s, d) for (k, t, s, d, why) in candidates if why is None]

        if DIAG_LOG_PROMOTION_DECISIONS:
            sorted_all = sorted(candidates, key=lambda x: -x[2])[:DIAG_LOG_TOP_K_CANDIDATES]
            print(f"[Promote] internal={candidate.internal_id} "
                  f"pos=({candidate_pos[0]:.0f},{candidate_pos[1]:.0f}) "
                  f"checking {len(candidates)} candidates")
            for k, t, sim, d, why in sorted_all:
                pid = t.public_global_id
                status = "MATCH" if why is None else f"REJECT({why})"
                print(f"  [{k}] pub={pid} app={sim:.3f} floor={d:.0f} -> {status}")
            if not candidates:
                print("  (no ghost/dormant/active confirmed tracks to check)")

        if not valid:
            self.stats_promo_failed_match += 1
            return None

        # Best by appearance similarity
        best = max(valid, key=lambda x: x[2])
        kind, target, sim, d = best
        if DIAG_LOG_PROMOTION_DECISIONS:
            print(f"[Promote] internal={candidate.internal_id} "
                  f"BEST: [{kind}] pub={target.public_global_id} "
                  f"app={sim:.3f} -> MERGING")
        return (kind, target)

    def _held_by_wrong_person(self, track, cand_feats):
        look, n = self._looks.get(track.public_global_id, (None, 0))
        held = getattr(track, "held_feature", None)
        if held is None or n < LABEL_MIN_LOOKS:
            return False
        look = look / np.linalg.norm(look)
        cand = np.mean(cand_feats, axis=0)
        return look @ cand / np.linalg.norm(cand) - look @ held >= LABEL_MARGIN

    def _merge_into_target(self, candidate, target, kind):
        """Transfer candidate's bank into target, mark candidate deleted."""
        # Move features (preserving scores via raw bank entries)
        for score, feat in candidate.feature_bank._entries:
            target.feature_bank.add(feat, score)

        if kind in ("ghost", "dormant", "taken back"):
            target.x[0] = candidate.x[0]
            target.x[1] = candidate.x[1]
            target.x[2] = candidate.x[2]
            target.x[3] = candidate.x[3]
            target.P = np.diag([10.0, 10.0, 1000.0, 1000.0]).astype(np.float64)
            target.state = FloorTrack.CONFIRMED
            target.became_ghost_at = None
            target.became_dormant_at = None
            target.last_seen = candidate.last_seen
            target.time_since_update = 0
            target.history.append((float(target.x[0]), float(target.x[1])))
            if kind == "ghost":
                self.stats_ghosts_revived += 1
            else:
                self.stats_dormants_revived += 1
            print(f"[Fusion] {kind.upper()} REVIVED: "
                  f"public_id={target.public_global_id} "
                  f"(absorbed candidate internal={candidate.internal_id})")
        else:   # active
            self.stats_premerge_to_active += 1
            print(f"[Fusion] DUPLICATE MERGED into active "
                  f"public_id={target.public_global_id}")

        candidate.state = FloorTrack.DELETED

    def _supports_new_person(self, cluster, now) -> bool:
        """
        False when a detection is probably a known person in the wrong place.

        When someone's feet are hidden, the box ends too high and the floor
        position jumps, often outside the room, while the camera's own tracker
        still follows them.
        """
        x, y = cluster.centroid
        if self.floor_area is not None and not (
                0 <= x <= self.floor_area[0] and 0 <= y <= self.floor_area[1]):
            return False
        return any((d["cam_id"], d["track_id"]) not in self._last_known
                   for d in cluster.detections)

    # ── Main entry ────────────────────────────────────────────────────────
    def process_frame(self, all_detections, now: float) -> dict:
        """Process one time step. `now` is the VIDEO timestamp in seconds."""
        if self.last_update_time is None:
            dt = self.last_dt
            steps = 1.0
        else:
            dt = max(0.001, min(0.5, now - self.last_update_time))
            steps = reference_steps(dt)
        self.last_update_time = now
        self._last_known = {box: t for box, t in self._last_known.items()
                            if now - t <= KNOWN_PERSON_MEMORY_SEC}

        # Crop quality + score per detection
        by_cam = {}
        for det in all_detections:
            by_cam.setdefault(det["cam_id"], []).append(det)
        for det in all_detections:
            cam_bboxes = [d["bbox"] for d in by_cam.get(det["cam_id"], [])]
            det["crop_is_good"], det["quality_score"] = evaluate_crop_quality(
                det["blur"], det["bbox"], cam_bboxes)

        # Predict
        for t in self.tracks:
            t.predict(dt)

        # Cluster
        clusters = self._cluster_detections(all_detections)

        # Calibration
        # Movement is measured over a fixed time: over a shorter one, small jumps of
        # a box look like very fast movement, and the cluster radius gets too large.
        since = (REFERENCE_STEP_SEC if self._prev_clusters_time is None
                 else now - self._prev_clusters_time)
        if since > REFERENCE_STEP_SEC - 1e-6:
            self._record_velocities(self._prev_clusters, clusters, since)
            self._prev_clusters = clusters
            self._prev_clusters_time = now
        self._frames_observed += steps
        self._maybe_finalize_calibration()

        # Stage A: clusters -> active tracks
        active_tracks = [t for t in self.tracks if t.is_active]
        matches_a, unmatched_c_a, unmatched_t_a = \
            self._associate_active(clusters, active_tracks)
        cluster_to_active_track = {ci: active_tracks[ti] for ci, ti in matches_a}

        # Stage B: clusters -> ghosts
        ghost_tracks = [t for t in self.tracks if t.is_ghost]
        revivals, still_unmatched = self._associate_ghosts(
            clusters, unmatched_c_a, ghost_tracks
        )
        cluster_to_revived_ghost = dict(revivals)

        # Update matched active tracks
        for ci, track_obj in cluster_to_active_track.items():
            cluster = clusters[ci]
            cam_id = cluster.detections[0]["cam_id"] if cluster.detections else None
            track_obj.update(
                cluster.centroid,
                now,
                feature=cluster.feature if cluster.has_good_crop else None,
                feature_score=cluster.best_quality_score if cluster.has_good_crop else 0.0,
                cam_id=cam_id,
            )
            track_obj.new_person_hits += steps * self._supports_new_person(cluster, now)
            track_obj.held_feature = cluster.feature

        # Update revived ghosts
        for ci, ghost in cluster_to_revived_ghost.items():
            cluster = clusters[ci]
            cam_id = cluster.detections[0]["cam_id"] if cluster.detections else None
            ghost.update(
                cluster.centroid,
                now,
                feature=cluster.feature if cluster.has_good_crop else None,
                feature_score=cluster.best_quality_score if cluster.has_good_crop else 0.0,
                cam_id=cam_id,
            )
            ghost.held_feature = cluster.feature
            self.stats_ghosts_revived += 1
            print(f"[Fusion] Stage B revival: "
                  f"public={ghost.public_global_id} (internal={ghost.internal_id})")

        # Mark unmatched as missed
        for ti in unmatched_t_a:
            track = active_tracks[ti]
            old_state = track.state
            track.mark_missed(now)
            if old_state == FloorTrack.CONFIRMED and track.is_ghost:
                self.stats_confirmed_to_ghost += 1
                print(f"[Fusion] CONFIRMED -> GHOST: "
                      f"public_id={track.public_global_id}")
        revived_set = set(cluster_to_revived_ghost.values())
        for ghost in ghost_tracks:
            if ghost not in revived_set:
                old_state = ghost.state
                ghost.mark_missed(now)
                if old_state == FloorTrack.GHOST and ghost.is_dormant:
                    self.stats_ghost_to_dormant += 1
                    print(f"[Fusion] GHOST -> DORMANT: "
                          f"public_id={ghost.public_global_id}")

        # Also tick dormants (they need mark_missed each frame for TTL)
        for track in self.tracks:
            if track.is_dormant:
                track.mark_missed(now)

        # Spawn tentative tracks
        cluster_to_new_track = {}
        for ci in still_unmatched:
            cluster = clusters[ci]
            if len(cluster.detections) < NEW_TRACK_MIN_DETECTIONS:
                continue
            cam_id = cluster.detections[0]["cam_id"] if cluster.detections else None
            iid = self._next_internal_id
            self._next_internal_id += 1
            track = FloorTrack(
                internal_id=iid,
                init_floor=cluster.centroid,
                now=now,
                init_feature=cluster.feature if cluster.has_good_crop else None,
                init_feature_score=cluster.best_quality_score if cluster.has_good_crop else 0.0,
            )
            if cam_id is not None:
                track.cameras_seen.add(cam_id)
            track.new_person_hits += self._supports_new_person(cluster, now)
            self.tracks.append(track)
            cluster_to_new_track[ci] = track
            self.stats_tentative_created += 1

        # Pre-promotion check
        for track in list(self.tracks):
            if not track.ready_to_confirm:
                continue
            if track.is_deleted:
                continue
            match = self._diagnose_and_match(track, now)
            if match is not None:
                kind, target = match
                self._merge_into_target(track, target, kind)

        # Promote
        for track in self.tracks:
            if track.is_deleted or not track.ready_to_confirm:
                continue
            if track.new_person_hits < NEW_PERSON_MIN_HITS:
                continue
            if track.feature_bank.is_empty():      # nobody to compare with later
                continue
            pgid = self._next_public_global_id
            self._next_public_global_id += 1
            track.confirm(pgid, now)
            self.stats_confirmed_promoted += 1
            print(f"[Fusion] CONFIRMED: internal={track.internal_id} "
                  f"-> public_global_id={pgid}")

        # Prune
        self.tracks = [t for t in self.tracks if not t.is_deleted]

        # Build output
        result = {}
        for ci, track_obj in cluster_to_active_track.items():
            cluster = clusters[ci]
            gid = track_obj.public_global_id if track_obj.is_confirmed else -1
            for det in cluster.detections:
                result[(det["cam_id"], det["track_id"])] = gid

        for ci, ghost in cluster_to_revived_ghost.items():
            cluster = clusters[ci]
            gid = ghost.public_global_id if ghost.is_confirmed else -1
            for det in cluster.detections:
                result[(det["cam_id"], det["track_id"])] = gid

        for ci, track in cluster_to_new_track.items():
            cluster = clusters[ci]
            if track.is_deleted:
                gid = -1
            else:
                gid = track.public_global_id if track.is_confirmed else -1
            for det in cluster.detections:
                if (det["cam_id"], det["track_id"]) not in result:
                    result[(det["cam_id"], det["track_id"])] = gid

        self._last_known.update((box, now) for box, gid in result.items() if gid > 0)
        self.last_dt = dt
        return self._check_labels(result, by_cam, steps)

    def _check_labels(self, labels, by_cam, steps=1.0):
        """
        Correct boxes that clearly look like someone else, or hide their ID (-1).
        This only changes the returned labels, never the tracks.
        """
        checked = dict(labels)
        known = [g for g, (_, n) in self._looks.items() if n >= LABEL_MIN_LOOKS]
        for cam, dets in by_cam.items():
            dets = [d for d in dets if labels.get((cam, d["track_id"]), -1) in known
                    and d.get("feature") is not None]
            if not dets:
                continue
            # Columns: every known person, then "no ID" once for each box.
            looks = np.array([self._looks[g][0] / np.linalg.norm(self._looks[g][0])
                              for g in known])
            likeness = np.array([looks @ d["feature"] for d in dets])
            best = likeness.max(axis=1)
            score = np.hstack([likeness, np.repeat(
                (best - LABEL_HIDE_MARGIN)[:, None], len(dets), axis=1)])
            for i, d in enumerate(dets):
                score[i, known.index(labels[cam, d["track_id"]])] += LABEL_MARGIN
            # One person appears once per camera: an ID on a box that could not be
            # checked is taken, and all other boxes are decided together.
            compared = {labels[cam, d["track_id"]] for d in dets}
            for d in by_cam[cam]:
                gid = labels.get((cam, d["track_id"]), -1)
                if gid in known and gid not in compared:
                    score[:, known.index(gid)] = -10.0
            for i, j in zip(*linear_sum_assignment(-score)):
                checked[cam, dets[i]["track_id"]] = known[j] if j < len(known) else -1

        for cam, dets in by_cam.items():
            for d in dets:
                box = (cam, d["track_id"])
                gid = checked.get(box, -1)
                if gid > 0 and gid == labels[box] and d["crop_is_good"] \
                        and d.get("feature") is not None:
                    look, n = self._looks.get(gid, (0.0, 0))
                    n = min(n + steps, LABEL_LOOK_MEMORY)
                    self._looks[gid] = (look + (d["feature"] - look) * steps / n, n)
        return checked

    @property
    def confirmed_tracks(self):
        return [t for t in self.tracks if t.is_confirmed]

    @property
    def public_id_count(self):
        return self._next_public_global_id - 1
