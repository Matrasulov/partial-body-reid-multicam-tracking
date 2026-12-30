"""
floor_tracker.py
Floor-plane Kalman tracker with extended lifecycle.

States:
  TENTATIVE     - just spawned, awaiting confirmation. NOT public.
  PROBATIONARY  - has enough hits to be a candidate. NOT public.
  CONFIRMED     - public, counted. public_global_id assigned ONCE.
  GHOST         - confirmed track went missing recently (position usable).
                  Lives 0..GHOST_TTL_SEC. Matched by Stage B (geometric).
  DORMANT       - confirmed track went missing a long time ago (position stale).
                  Lives GHOST_TTL_SEC..DORMANT_TTL_SEC. Matched only at
                  pre-promotion time, by appearance.
  DELETED       - removed.

Feature bank:
  Instead of a FIFO deque(maxlen=K), we keep a list of (feature, score)
  tuples sorted by score descending. When the bank fills up, we evict
  the LOWEST-scoring feature, not the oldest. This guarantees the bank
  always holds the K best features ever seen, immune to one-off bad
  occluded crops poisoning the gallery.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# Lifecycle thresholds, in steps of REFERENCE_STEP_SEC of video time. A shorter time
# between frames counts as part of a step, so they do not depend on the frame rate.
REFERENCE_STEP_SEC     = 0.2
N_HITS_TO_PROBATIONARY = 3
N_HITS_TO_CONFIRM      = 8
MAX_TENTATIVE_AGE      = 12
MAX_TIME_SINCE_UPDATE  = 20

# State lifetimes
GHOST_TTL_SEC   = 10.0    # ghost lives for 10s with usable position
DORMANT_TTL_SEC = 180.0   # dormant lives for 3 minutes purely by appearance


class FeatureList(list):
    """A bank's features, with the same features stacked once for fast comparing."""
    stacked = None


class FeatureBank:
    """
    Quality-scored feature bank. Keeps the K highest-scoring features ever
    added, evicting the lowest-scoring one when full.

    Scoring is provided externally (by fusion) — typically combining crop
    area, blur sharpness, and absence of occlusion. Higher = cleaner crop.
    """

    def __init__(self, capacity: int = 10):
        self.capacity = capacity
        # Each entry: (score, feature_vector). Stored sorted by score desc.
        self._entries: list[tuple[float, np.ndarray]] = []
        self._features: Optional[FeatureList] = None      # kept until the bank changes

    def add(self, feature: np.ndarray, score: float):
        """Add a (feature, score) pair, evicting the lowest score if full."""
        if feature is None or score <= 0:
            return
        self._features = None
        if len(self._entries) < self.capacity:
            self._entries.append((score, feature))
            self._entries.sort(key=lambda x: x[0], reverse=True)
            return

        # Bank is full — only add if this score beats the worst entry
        worst_score = self._entries[-1][0]
        if score > worst_score:
            self._entries[-1] = (score, feature)
            self._entries.sort(key=lambda x: x[0], reverse=True)

    def features(self) -> list[np.ndarray]:
        if self._features is None:
            self._features = FeatureList(f for _, f in self._entries)
        return self._features

    def scores(self) -> list[float]:
        return [s for s, _ in self._entries]

    def __len__(self) -> int:
        return len(self._entries)

    def is_empty(self) -> bool:
        return len(self._entries) == 0

    def best_feature(self) -> Optional[np.ndarray]:
        """Return the highest-scoring feature, or None if empty."""
        if self.is_empty():
            return None
        return self._entries[0][1]

    def mean_feature(self) -> Optional[np.ndarray]:
        """L2-normalized mean of all stored features."""
        if self.is_empty():
            return None
        feats = [f for _, f in self._entries]
        m = np.mean(feats, axis=0)
        n = np.linalg.norm(m)
        return m / n if n > 0 else m


def reference_steps(dt: float) -> float:
    """How many reference steps `dt` seconds are."""
    return round(dt / REFERENCE_STEP_SEC, 6)


class FloorTrack:
    TENTATIVE     = "tentative"
    PROBATIONARY  = "probationary"
    CONFIRMED     = "confirmed"
    GHOST         = "ghost"
    DORMANT       = "dormant"
    DELETED       = "deleted"

    def __init__(self, internal_id: int,
                 init_floor: tuple,
                 now: float,
                 init_feature: Optional[np.ndarray] = None,
                 init_feature_score: float = 1.0,
                 bank_capacity: int = 20,
                 process_noise_pos: float = 5.0,
                 process_noise_vel: float = 50.0,
                 measurement_noise: float = 10.0):
        self.internal_id = internal_id
        self.public_global_id: Optional[int] = None
        self.ever_confirmed: bool = False

        self.x = np.array([init_floor[0], init_floor[1], 0.0, 0.0],
                          dtype=np.float64)
        self.P = np.diag([10.0, 10.0, 1000.0, 1000.0]).astype(np.float64)
        self._q_pos = process_noise_pos
        self._q_vel = process_noise_vel
        self._r = measurement_noise

        self._gate_P = None
        self._gate_inv = None
        self._step = 1.0                  # length of the current step
        self.age = 1
        self.hits = 1
        self.new_person_hits = 0          # hits that support giving a NEW public ID
        self.time_since_update = 0
        self.state = self.TENTATIVE
        self.created_at = now
        self.last_seen = self.created_at
        self.became_ghost_at: Optional[float] = None
        self.became_dormant_at: Optional[float] = None
        self.confirmed_at: Optional[float] = None
        self.cameras_seen: set = set()    # which cam_ids have seen this track

        # Quality-scored feature bank (replaces the old deque)
        self.feature_bank = FeatureBank(capacity=bank_capacity)
        if init_feature is not None and init_feature_score > 0:
            self.feature_bank.add(init_feature, init_feature_score)

        from collections import deque
        self.history = deque(maxlen=60)

    # ── Kalman ────────────────────────────────────────────────────────────
    def _F(self, dt: float) -> np.ndarray:
        return np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def _Q(self, dt: float) -> np.ndarray:
        q_p = (self._q_pos * dt) ** 2
        q_v = (self._q_vel * dt) ** 2
        return np.diag([q_p, q_p, q_v, q_v]).astype(np.float64)

    @property
    def H(self) -> np.ndarray:
        return np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)

    @property
    def R(self) -> np.ndarray:
        return np.eye(2, dtype=np.float64) * (self._r ** 2)

    def predict(self, dt: float):
        self._step = reference_steps(dt)
        if self.state in (self.GHOST, self.DORMANT):
            return
        F = self._F(dt)
        Q = self._Q(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += self._step
        self.time_since_update += self._step

    def update(self, measurement_floor: tuple, now: float,
               feature: Optional[np.ndarray] = None,
               feature_score: float = 0.0,
               cam_id: Optional[int] = None):
        z = np.array(measurement_floor, dtype=np.float64)
        was_ghost_or_dormant = self.state in (self.GHOST, self.DORMANT)

        if was_ghost_or_dormant:
            self.x = np.array([z[0], z[1],
                               self.x[2], self.x[3]], dtype=np.float64)
            self.P = np.diag([10.0, 10.0, 1000.0, 1000.0]).astype(np.float64)
            self.became_ghost_at = None
            self.became_dormant_at = None
            if self.ever_confirmed:
                self.state = self.CONFIRMED
            else:
                self.state = self.PROBATIONARY
        else:
            y = z - (self.H @ self.x)
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ self.H) @ self.P

        self.hits += self._step
        self.time_since_update = 0
        self.last_seen = now
        if cam_id is not None:
            self.cameras_seen.add(cam_id)

        if not self.ever_confirmed:
            if (self.state == self.TENTATIVE and
                self.hits >= N_HITS_TO_PROBATIONARY):
                self.state = self.PROBATIONARY

        # Add to feature bank if quality is non-zero
        if feature is not None and feature_score > 0:
            self.feature_bank.add(feature, feature_score)

        if self.state == self.CONFIRMED:
            self.history.append((float(self.x[0]), float(self.x[1])))

    def confirm(self, public_global_id: int, now: float):
        if self.ever_confirmed:
            self.state = self.CONFIRMED
            return
        self.state = self.CONFIRMED
        self.public_global_id = public_global_id
        self.ever_confirmed = True
        self.confirmed_at = now
        self.history.append((float(self.x[0]), float(self.x[1])))

    def to_ghost(self, now: float):
        self.state = self.GHOST
        self.became_ghost_at = now

    def to_dormant(self, now: float):
        self.state = self.DORMANT
        self.became_dormant_at = now

    def mark_missed(self, now: float):
        if self.state == self.GHOST:
            elapsed = now - self.became_ghost_at
            if elapsed > GHOST_TTL_SEC:
                # Promote ghost to dormant rather than deleting
                self.to_dormant(now)
            return

        if self.state == self.DORMANT:
            elapsed = now - self.became_dormant_at
            if elapsed > DORMANT_TTL_SEC:
                self.state = self.DELETED
            return

        if self.state == self.TENTATIVE:
            if self.age > MAX_TENTATIVE_AGE:
                self.state = self.DELETED
            return

        if self.state == self.PROBATIONARY:
            if self.time_since_update > MAX_TIME_SINCE_UPDATE // 2:
                if self.ever_confirmed:
                    self.to_ghost(now)
                else:
                    self.state = self.DELETED
            return

        if self.state == self.CONFIRMED:
            if self.time_since_update > MAX_TIME_SINCE_UPDATE:
                self.to_ghost(now)

    # ── Properties ────────────────────────────────────────────────────────
    @property
    def position(self) -> tuple[float, float]:
        return (float(self.x[0]), float(self.x[1]))

    @property
    def velocity(self) -> tuple[float, float]:
        return (float(self.x[2]), float(self.x[3]))

    @property
    def is_tentative(self): return self.state == self.TENTATIVE

    @property
    def is_probationary(self): return self.state == self.PROBATIONARY

    @property
    def is_confirmed(self): return self.state == self.CONFIRMED

    @property
    def is_ghost(self): return self.state == self.GHOST

    @property
    def is_dormant(self): return self.state == self.DORMANT

    @property
    def is_deleted(self): return self.state == self.DELETED

    @property
    def is_active(self):
        return self.state in (self.TENTATIVE, self.PROBATIONARY, self.CONFIRMED)

    @property
    def ready_to_confirm(self):
        return (self.state == self.PROBATIONARY and
                self.hits >= N_HITS_TO_CONFIRM and
                not self.ever_confirmed)

    def gating_distance(self, point_floor: tuple) -> float:
        z = np.array(point_floor, dtype=np.float64)
        d = z - (self.H @ self.x)
        if self._gate_P is not self.P:               # P is replaced, never changed in place
            self._gate_P = self.P
            self._gate_inv = np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
        return float(np.sqrt(d @ self._gate_inv @ d))

    def euclidean_distance(self, point_floor: tuple) -> float:
        dx = self.x[0] - point_floor[0]
        dy = self.x[1] - point_floor[1]
        return float(np.sqrt(dx * dx + dy * dy))

    def __repr__(self):
        return (f"Track(int={self.internal_id} pub={self.public_global_id} "
                f"state={self.state} hits={self.hits} "
                f"bank={len(self.feature_bank)})")
