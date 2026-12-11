"""Camera keypoints -> one of the 16 gestures, with simple rules.

"Left" and "right" always mean the PERSON's own left and right, not the side of
the screen. measure() turns keypoints into a few numbers per arm (in shoulder
widths); GestureDetector.update() turns those into a gesture, smoothed over time.
"""

import math
from collections import deque

from .calibration import calib
from .landmarks import (VIS_MIN, NOSE, MOUTH_L, MOUTH_R, L_SHOULDER, R_SHOULDER, L_ELBOW,
                        R_ELBOW, L_WRIST, R_WRIST, L_INDEX, R_INDEX, L_THUMB, R_THUMB)

# ---------------------------------------------------------------------------
# Tuning knobs. All distances are measured in "shoulder widths" (S), so they
# work no matter how close you stand to the camera.
# ---------------------------------------------------------------------------
HEAD_TOP = 0.5         # top of head is about this many S above the nose
KISS_DIST = 0.35       # hand this close to the mouth = kiss
HANDS_TOGETHER = 0.5   # wrists this close = hands together (heart in front of chest)
HEART_TOGETHER = 0.8   # wrists this close above the head = big heart
CROSS_MARGIN = 0.1     # how far the wrists must pass each other for x-ray
FORWARD_Z = 0.15       # wrist this many metres in front of the shoulder = arm forward
FORWARD_RATIO = 0.6    # forearm looks this much shorter than upper arm = points at camera
WINDOW_SEC = 1.2       # how much history we look at for waving / clapping
WAVE_SWING = 0.2       # a swing of the hand must be at least this big (in S)
CLAP_SWING = 0.3       # hands must open / close at least this much per clap
CLAP_CLOSE = 0.4       # hands must come this close during a clap
VOTE_SEC = 0.4         # smoothing: a gesture is reported when it is the answer in
VOTE_SHARE = 0.6       #   at least 60% of the frames of the last 0.4 s
STILL_SEC = 0.4        # held gestures (high five, hand up, shake hand): the wrist must
STILL_RANGE = 0.15     #   stay within this height range (in S) for this long, so a hand
                       #   passing by on its way up doesn't count
SEND_EVERY = 0.2       # gestures mode: send what we see this often (seconds)

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Arm:
    """Measurements for one arm, in shoulder widths."""

    def __init__(self):
        self.visible = False
        self.up = 0.0          # wrist height above its own shoulder (+ = higher)
        self.out = 0.0         # wrist distance outside its own shoulder (+ = outwards)
        self.across = 0.0      # wrist position along the shoulder line (for waving)
        self.mouth = 99.0      # hand distance to mouth
        self.forward = False   # arm points towards the camera
        self.band = "DOWN"     # DOWN / CHEST / FACE / HIGH


def measure(lm, world, w, h):
    """Turn raw keypoints into simple numbers about the body.
    lm = 33 normalized keypoints, world = 33 keypoints in metres (or None)."""
    P = [(p.x * w, p.y * h) for p in lm]  # to pixels so x and y use the same unit
    vis = [p.visibility for p in lm]

    ls, rs = P[L_SHOULDER], P[R_SHOULDER]
    S = dist(ls, rs)
    if S < 20 or vis[L_SHOULDER] < VIS_MIN or vis[R_SHOULDER] < VIS_MIN:
        return None  # shoulders not seen properly

    # Unit vector along the shoulders, from the right shoulder to the left one.
    ux, uy = (ls[0] - rs[0]) / S, (ls[1] - rs[1]) / S
    mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)

    def up(p, ref):
        return (ref[1] - p[1]) / S  # image y grows downwards, so flip it

    def across(p):  # + = towards the person's left, - = towards their right
        return ((p[0] - mid[0]) * ux + (p[1] - mid[1]) * uy) / S

    mouth = ((P[MOUTH_L][0] + P[MOUTH_R][0]) / 2, (P[MOUTH_L][1] + P[MOUTH_R][1]) / 2)
    nose_up = up(P[NOSE], mid)

    arms = {}
    for side, (sh, el, wr, idx, th, sign) in {
        "R": (R_SHOULDER, R_ELBOW, R_WRIST, R_INDEX, R_THUMB, -1),
        "L": (L_SHOULDER, L_ELBOW, L_WRIST, L_INDEX, L_THUMB, +1),
    }.items():
        a = Arm()
        a.visible = vis[wr] > VIS_MIN and vis[el] > VIS_MIN
        a.up = up(P[wr], P[sh])
        a.across = across(P[wr])
        a.out = a.across * sign - 0.5  # the shoulder itself sits at 0.5
        a.mouth = min(dist(P[i], mouth) for i in (wr, idx, th)) / S

        # Is the arm pointing at the camera? Two clues: depth from the world
        # keypoints, and a forearm that looks short because we see it end-on.
        upper = max(dist(P[sh], P[el]), 1.0)
        fore = dist(P[el], P[wr])
        fwd_z = (world[sh].z - world[wr].z) if world else 0.0  # smaller z = closer
        a.forward = fwd_z > FORWARD_Z or fore / upper < FORWARD_RATIO

        high = calib.high_above if calib.high_above is not None else nose_up + HEAD_TOP
        if not a.visible or a.up <= calib.down_below:
            a.band = "DOWN"
        elif a.up <= 0:
            a.band = "CHEST"
        elif a.up <= high:
            a.band = "FACE"
        else:
            a.band = "HIGH"
        arms[side] = a

    R, L = arms["R"], arms["L"]
    return {
        "R": R,
        "L": L,
        "nose_up": nose_up,
        "hands_dist": dist(P[R_WRIST], P[L_WRIST]) / S,
        # Crossed: the right wrist ended up further LEFT than the left wrist.
        "crossed": R.across - L.across > CROSS_MARGIN,
    }


def count_turns(values, min_swing):
    """Count how many times a value changes direction (with swings of at
    least min_swing). Waving side to side or clapping gives several turns."""
    if not values:
        return 0
    ext, direction, turns = values[0], 0, 0
    for v in values[1:]:
        if direction == 0:
            if abs(v - ext) >= min_swing:
                direction, ext = (1 if v > ext else -1), v
        elif direction == 1:
            if v > ext:
                ext = v
            elif ext - v >= min_swing:
                turns, direction, ext = turns + 1, -1, v
        else:
            if v < ext:
                ext = v
            elif v - ext >= min_swing:
                turns, direction, ext = turns + 1, 1, v
    return turns


class History:
    """Keeps the last WINDOW_SEC seconds of a value."""

    def __init__(self):
        self.items = deque()

    def add(self, t, v):
        self.items.append((t, v))
        while self.items and t - self.items[0][0] > WINDOW_SEC:
            self.items.popleft()

    def values(self, seconds=None):
        """All values, or only those from the last `seconds`."""
        if seconds is None or not self.items:
            return [v for _, v in self.items]
        newest = self.items[-1][0]
        return [v for t, v in self.items if newest - t <= seconds]

    def covers(self, seconds):
        """True if we have history going back at least `seconds`."""
        return bool(self.items) and self.items[-1][0] - self.items[0][0] >= seconds

    def clear(self):
        self.items.clear()


class GestureDetector:
    def __init__(self):
        self.hist = {
            "R": History(), "L": History(),        # wrist sideways position (waving)
            "R_up": History(), "L_up": History(),  # wrist height (holding still)
            "hands": History(),                    # distance between wrists (clapping)
        }
        self.votes = deque()  # (time, raw label) of the last VOTE_SEC
        self.stable = "none"

    def update(self, f, t):
        """f = output of measure() (or None). Returns (stable, raw) labels."""
        if f is None:
            for hst in self.hist.values():
                hst.clear()
            raw = "no person"
        else:
            for side in ("R", "L"):
                if f[side].visible:
                    self.hist[side].add(t, f[side].across)
                    self.hist[side + "_up"].add(t, f[side].up)
                else:
                    self.hist[side].clear()
                    self.hist[side + "_up"].clear()
            if f["R"].visible and f["L"].visible:
                self.hist["hands"].add(t, f["hands_dist"])
            else:
                self.hist["hands"].clear()
            raw = self.classify(f)

        # Smoothing: report a label once it wins VOTE_SHARE of the last VOTE_SEC.
        # One wrong frame in between no longer resets anything.
        self.votes.append((t, raw))
        while t - self.votes[0][0] > VOTE_SEC:
            self.votes.popleft()
        if t - self.votes[0][0] >= VOTE_SEC * 0.9:  # window is (nearly) full
            labels = [label for _, label in self.votes]
            best = max(set(labels), key=labels.count)
            if labels.count(best) >= VOTE_SHARE * len(labels):
                self.stable = best
        return self.stable, raw

    def waving(self, side):
        return count_turns(self.hist[side].values(), WAVE_SWING) >= 2

    def holding_still(self, side):
        """The wrist has stayed at about the same height for STILL_SEC."""
        h = self.hist[side + "_up"]
        if not h.covers(STILL_SEC):
            return False
        recent = h.values(STILL_SEC)
        return max(recent) - min(recent) < STILL_RANGE

    def clapping(self):
        d = self.hist["hands"].values()
        return bool(d) and min(d) < CLAP_CLOSE and count_turns(d, CLAP_SWING) >= 2

    def classify(self, f):
        R, L = f["R"], f["L"]
        nose_up = f["nose_up"]

        # --- Kisses: hand(s) at the mouth -------------------------------
        r_kiss = R.visible and R.mouth < KISS_DIST
        l_kiss = L.visible and L.mouth < KISS_DIST
        if r_kiss and l_kiss:
            return "two-hand kiss"
        if r_kiss:
            return "right kiss"
        if l_kiss:
            return "left kiss"

        # --- Two-arm gestures --------------------------------------------
        if R.visible and L.visible:
            raised = ("CHEST", "FACE", "HIGH")
            if self.clapping() and R.band in raised and L.band in raised:
                return "clap"
            above_head = R.up > nose_up + 0.2 and L.up > nose_up + 0.2
            if above_head and f["hands_dist"] < HEART_TOGETHER:
                return "heart"  # big heart: arms over the head, hands touching
            if R.band == "HIGH" and L.band == "HIGH":
                return "hands up"
            front = ("CHEST", "FACE")
            if f["crossed"] and R.band in front and L.band in front:
                return "x-ray"
            if f["hands_dist"] < HANDS_TOGETHER and R.band in front and L.band in front:
                return "right heart"  # small heart with both hands in front of the chest
            if R.out > calib.hug_out and L.out > calib.hug_out and -0.8 < R.up < 0.8 and -0.8 < L.up < 0.8:
                return "hug"

        # --- Both arms down = rest position --------------------------------
        if R.band == "DOWN" and L.band == "DOWN":
            return "release arm"

        # --- One-arm gestures (the other arm must be down) -----------------
        for side, arm, other in (("R", R, L), ("L", L, R)):
            if arm.band == "DOWN" or other.band != "DOWN":
                continue
            moving = self.waving(side)
            still = self.holding_still(side)
            if arm.band == "HIGH":
                if moving:
                    return "high wave"
                if still and side == "R":
                    return "right hand up"
                return "none"
            if arm.band == "FACE":
                if moving:
                    return "face wave"
                return "high five" if still else "none"
            if arm.band == "CHEST":
                if moving:
                    return "reject"  # "no-no" wag of the hand in front of the chest
                if arm.forward and still:
                    return "shake hand"
        return "none"
