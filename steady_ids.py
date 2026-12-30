"""
Keeps the global IDs steady after the cameras are combined. It uses only the past,
so it could run live. Seven rules:

  1. Lock       a camera track keeps its ID until another ID wins 80% of the last 3 s.
  2. Seat       a seat remembers its person, voted by all cameras.
  3. Merge      two IDs that look alike and are never in two places at once become one.
  4. Newcomer   a new ID on somebody already followed becomes their older ID.
  5. Fair merge an ID sitting on a box that does not look like its person does not
                count as "two places at once".
  6. Look check a lock lets go after two photos that clearly fit another ID better.
  7. Moved ID   a little-known ID that jumps to other camera tracks is checked again.
"""
from collections import Counter, defaultdict, deque

import numpy as np

NO_ID = -1
# Cosine similarity of CLIP-ReID features, halfway between the same person and
# different people on one labelled recording.
MERGE_SIM = 0.3044203333556652          # two IDs, average look
PHOTO_SIM = 0.2955938931554556          # one photo and an ID's average look
# Steps are 0.2 s.
LOCK_WINDOW, LOCK_SHARE, LOCK_START = 15, .8, 5
SEAT_WINDOW, SEAT_MIN_VOTES, SEAT_SHARE, SEAT_CHANGE_SHARE, SEAT_EMPTY = 50, 15, .6, .8, 150
SEAT_IN_USE = 5
MIN_PHOTOS, MAX_CLASH, MERGE_EVERY = 25, .03, 5
TRIAL_STEPS, NEWBORN_STEPS = 12, 50


class SteadyIds:
    def __init__(self):
        self.step = -1
        self.alias = {}                      # merged ID -> the ID it became
        self.look, self.photos = {}, Counter()
        self.seen, self.clash = Counter(), Counter()
        self.birth, self.restart = {}, {}
        self.tracks_of = defaultdict(set)    # ID -> camera tracks it was on
        # camera track -> ...
        self.recent = defaultdict(lambda: deque(maxlen=LOCK_WINDOW))
        self.locked, self.locked_since = {}, {}
        self.last_photo, self.doubt, self.released = {}, {}, {}
        self.trial, self.judged = {}, set()
        # seat -> ...
        self.votes, self.owner, self.last_used = defaultdict(deque), {}, {}

    # ── Helpers ───────────────────────────────────────────────────────────
    def root(self, gid):
        while gid in self.alias:
            gid = self.alias[gid]
        return gid

    def began(self, gid):
        return self.restart.get(gid, self.birth.get(gid, -999))

    def unproven(self, gid):
        """Not checked yet: may not replace an older ID."""
        return gid not in self.judged and self.step - self.began(gid) <= NEWBORN_STEPS

    def fit(self, gid, photo):
        look = self.look.get(gid)
        return 0. if look is None else float(look @ photo / np.linalg.norm(look))

    def alike(self, a, b):
        a, b = self.look[a], self.look[b]
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    def join(self, old, new):
        """`old` becomes `new`."""
        self.alias[old] = new
        self.look[new] = self.look[new] + self.look.pop(old)
        self.photos[new] += self.photos[old]
        self.seen[new] += self.seen[old]
        for (x, y), count in list(self.clash.items()):
            if old in (x, y) and {x, y} != {old, new}:
                other = y if x == old else x
                self.clash[min(new, other), max(new, other)] += count

    # ── One time step ─────────────────────────────────────────────────────
    def update(self, boxes):
        """
        boxes: dicts with cam_id, track_id, global_id (-1 = none), seat (or None) and
        photo, a new feature or None. Returns the ID to show for each box.
        """
        self.step += 1
        keys = [(b["cam_id"], b["track_id"]) for b in boxes]
        for key, b in zip(keys, boxes):
            if b["photo"] is not None:
                self.last_photo[key] = b["photo"]
            if b["global_id"] > 0:
                self.birth.setdefault(b["global_id"], self.step)
        self._check_moved(keys, boxes)
        self._merge(keys, boxes)
        self._check_newcomers(keys, boxes)
        raw = [self.root(b["global_id"]) if b["global_id"] > 0 else NO_ID for b in boxes]
        show, rank = list(raw), [0] * len(boxes)
        self._lock(keys, boxes, raw, show, rank)
        self._seats(keys, boxes, raw, show, rank)
        self._once_per_camera(boxes, raw, show, rank)
        return show

    def _check_moved(self, keys, boxes):
        on = defaultdict(set)
        for key, b in zip(keys, boxes):
            if b["global_id"] > 0 and b["global_id"] not in self.alias:
                on[b["global_id"]].add(key)
        for gid, now in on.items():
            home = self.tracks_of[gid]
            if self.photos[gid] < MIN_PHOTOS and home and not now & home:
                older = [k for k in now if k in self.locked
                         and self.root(self.locked[k]) != gid
                         and self.birth.get(self.root(self.locked[k]), self.step) < self.birth[gid]]
                if older:
                    self.restart[gid] = self.step
                    self.judged.discard(gid)
                    self.trial.pop(gid, None)
                    self.look.pop(gid, None)
                    self.photos[gid] = self.seen[gid] = 0
                    self.tracks_of[gid] = set()
                    for pair in [p for p in self.clash if gid in p]:
                        del self.clash[pair]
            self.tracks_of[gid] |= now

    def _merge(self, keys, boxes):
        places = defaultdict(set)
        for key, b in zip(keys, boxes):
            if b["global_id"] < 1:
                continue
            gid = self.root(b["global_id"])
            last = self.last_photo.get(key)
            wrong_look = (self.photos[gid] >= MIN_PHOTOS and last is not None
                          and self.fit(gid, last) < PHOTO_SIM)
            if not wrong_look:
                places[gid].add((b["cam_id"], b["seat"]))
            if b["photo"] is not None:
                self.look[gid] = self.look.get(gid, 0) + b["photo"]
                self.photos[gid] += 1
        for gid in places:
            self.seen[gid] += 1
        present = sorted(places)
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                same_camera = {c for c, _ in places[a]} & {c for c, _ in places[b]}
                two_seats = any(x and y and x != y
                                for _, x in places[a] for _, y in places[b])
                if same_camera or two_seats:
                    self.clash[a, b] += 1
        if self.step % MERGE_EVERY:
            return
        known = sorted(g for g in self.look
                       if self.photos[g] >= MIN_PHOTOS and g not in self.alias)
        best = None
        for i, a in enumerate(known):
            for b in known[i + 1:]:
                if self.clash[a, b] > MAX_CLASH * min(self.seen[a], self.seen[b]):
                    continue
                sim = self.alike(a, b)
                if sim >= MERGE_SIM and (best is None or sim > best[0]):
                    best = (sim, a, b)
        if best:
            self.join(best[2], best[1])

    def _check_newcomers(self, keys, boxes):
        now = defaultdict(list)
        for i, b in enumerate(boxes):
            if b["global_id"] > 0:
                now[self.root(b["global_id"])].append(i)
        for gid, members in now.items():
            if gid in self.judged or self.step - self.began(gid) > NEWBORN_STEPS:
                continue
            trial = self.trial.setdefault(gid, {"steps": 0, "held": Counter(), "away": Counter()})
            trial["steps"] += 1
            mine = {keys[i] for i in members}
            for key in mine:
                if (key in self.locked and self.locked_since[key] < self.began(gid)
                        and self.root(self.locked[key]) != gid):
                    trial["held"][self.root(self.locked[key])] += 1
            for old in trial["held"]:            # is the older ID really somewhere else?
                if old in self.look and any(self._is_on(old, key, b)
                                            for key, b in zip(keys, boxes) if key not in mine):
                    trial["away"][old] += 1
            if trial["steps"] < TRIAL_STEPS:
                continue
            self.judged.add(gid)
            if not trial["held"] or gid not in self.look:
                continue
            look = self.look[gid] / np.linalg.norm(self.look[gid])
            sims = {g: float(look @ v / np.linalg.norm(v)) for g, v in self.look.items()
                    if g != gid and g not in self.alias
                    and self.birth[g] < self.birth[gid] and self.photos[g] >= 5}
            if not sims:
                continue
            old = max(sims, key=sims.get)
            if (trial["held"][old] >= .6 * trial["steps"]
                    and trial["away"][old] <= .2 * trial["steps"] and sims[old] >= MERGE_SIM):
                self.join(gid, old)

    def _is_on(self, gid, key, box):
        if key not in self.last_photo:
            return False
        shown = self.root(box["global_id"]) if box["global_id"] > 0 else NO_ID
        return (gid in (shown, self.root(self.locked.get(key, NO_ID)))
                and self.fit(gid, self.last_photo[key]) >= PHOTO_SIM)

    def _lock(self, keys, boxes, raw, show, rank):
        for i, (key, b) in enumerate(zip(keys, boxes)):
            recent = self.recent[key]
            if raw[i] > 0:
                recent.append(raw[i])
            if key in self.locked:
                self.locked[key] = self.root(self.locked[key])
                if recent and b["photo"] is not None:
                    self._check_look(key, b["photo"], recent)
            if recent:
                top, votes = Counter(self.root(g) for g in recent).most_common(1)[0]
                if key not in self.locked:
                    if votes >= LOCK_START and votes >= LOCK_SHARE * len(recent):
                        self._set_lock(key, top)
                elif (top != self.locked[key] and not self.unproven(top)
                        and len(recent) == LOCK_WINDOW and votes >= LOCK_SHARE * LOCK_WINDOW):
                    self._set_lock(key, top)
            if key in self.locked:
                show[i], rank[i] = self.locked[key], 1

    def _set_lock(self, key, gid):
        self.locked[key], self.locked_since[key] = gid, self.step

    def _check_look(self, key, photo, recent):
        new, old = self.root(recent[-1]), self.locked[key]
        if key in self.released:
            to, before = self.released[key]
            if (self.root(to) != old or self.fit(old, photo) < PHOTO_SIM
                    or self.fit(self.root(before), photo) >= PHOTO_SIM):
                del self.released[key]
        if (new != old and not self.unproven(new) and self.photos[new] >= MIN_PHOTOS
                and self.photos[old] >= 5 and self.fit(new, photo) >= PHOTO_SIM
                and self.fit(old, photo) < PHOTO_SIM):
            gid, count = self.doubt.get(key, (0, 0))
            self.doubt[key] = (new, count + 1 if gid == new else 1)
            if self.doubt[key][1] >= 2:
                self.released[key] = (new, old)
                self._set_lock(key, new)
                recent.clear()
                recent.append(new)
                del self.doubt[key]
        else:
            self.doubt.pop(key, None)

    def _seats(self, keys, boxes, raw, show, rank):
        for b, gid in zip(boxes, raw):
            if b["seat"]:
                self.last_used[b["seat"]] = self.step
                if gid > 0:
                    self.votes[b["seat"]].append((self.step, gid))
        for seat in list(self.last_used):
            votes = self.votes[seat]
            while votes and self.step - votes[0][0] > SEAT_WINDOW:
                votes.popleft()
            if self.step - self.last_used[seat] > SEAT_EMPTY:
                self.owner.pop(seat, None)
                votes.clear()
                del self.last_used[seat]
                continue
            if seat in self.owner:
                self.owner[seat] = self.root(self.owner[seat])
            if len(votes) < SEAT_MIN_VOTES:
                continue
            top, count = Counter(self.root(g) for _, g in votes).most_common(1)[0]
            share = SEAT_CHANGE_SHARE if seat in self.owner else SEAT_SHARE
            if top == self.owner.get(seat) or self.unproven(top) or count < share * len(votes):
                continue
            others = [s for s in self.owner if s != seat and self.owner[s] == top]
            if any(self.step - self.last_used.get(s, -999) <= SEAT_IN_USE for s in others):
                continue                         # that person is sitting somewhere else now
            for s in others:
                del self.owner[s]
            self.owner[seat] = top
        for i, (key, b) in enumerate(zip(keys, boxes)):
            gid = self.owner.get(b["seat"]) if b["seat"] else None
            if gid is None:
                continue
            if key in self.released and gid == self.root(self.released[key][1]):
                continue                         # photos showed this is somebody else
            show[i], rank[i] = gid, 2
            if self.locked.get(key) != gid:
                self._set_lock(key, gid)

    @staticmethod
    def _once_per_camera(boxes, raw, show, rank):
        used = set()
        for i in sorted(range(len(boxes)), key=lambda i: (-(show[i] == raw[i]), -rank[i])):
            cam = boxes[i]["cam_id"]
            if show[i] > 0 and (cam, show[i]) in used:
                show[i] = raw[i] if raw[i] > 0 and (cam, raw[i]) not in used else NO_ID
            if show[i] > 0:
                used.add((cam, show[i]))
