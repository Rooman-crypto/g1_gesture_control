"""
body_gestures.py - step 2 of g1_gesture_control
Webcam -> MediaPipe Pose (33 body keypoints) -> rules -> one of the G1 arm gestures.
Press q to quit, c to calibrate (3 poses, saved in calibration.json).

"Left" and "right" always mean the PERSON's own left and right,
not the side of the screen.

    python body_gestures.py          just detect and show gestures
    python body_gestures.py --sim    also send them to g1_player.py (sim or robot)
                                     running on the same computer
                                     (add --sim-host IP if the player runs elsewhere)
    python body_gestures.py --teleop the robot copies your arms (player: g1_player.py --teleop)
    --camera 1                       use another camera
    --width 1920 --height 1080       ask the camera for another image size
"""

import argparse
import json
import math
import statistics
import threading
import os
import socket
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp

from teleop import Teleop, TeleopCalibrator, CALIB_PATH as TELEOP_CALIB_PATH, describe

TELEOP_PREFIX = "T "  # must match g1_player.py

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = "g1_gesture_control"
# MediaPipe pose models (--model). They are downloaded into models/ when needed.
#   lite   fastest, least accurate
#   full   good balance (default)
#   heavy  most accurate, about 2-3x slower than full
MODELS_DIR = os.path.join(HERE, "models")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{0}/float16/1/pose_landmarker_{0}.task")
DETECT_WIDTH = 640  # the image MediaPipe sees is shrunk to this width (faster)

# The gestures we can recognise, with the same ids as the G1 arm action list.
GESTURES = {
    "release arm": 0,
    "shake hand": 1,
    "high five": 2,
    "hug": 3,
    "high wave": 4,
    "clap": 5,
    "face wave": 6,
    "left kiss": 7,
    "heart": 8,
    "right heart": 9,
    "hands up": 10,
    "x-ray": 11,
    "right hand up": 12,
    "reject": 13,
    "right kiss": 14,
    "two-hand kiss": 15,
}

# Pose keypoint numbers (MediaPipe Pose has 33). Only the ones we use:
NOSE = 0
MOUTH_L, MOUTH_R = 9, 10
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22

# Lines to draw for the upper body.
BODY_CONNECTIONS = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (L_WRIST, L_INDEX),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (R_WRIST, R_INDEX),
    (MOUTH_L, MOUTH_R),
]

# ---------------------------------------------------------------------------
# Tuning knobs. All distances are measured in "shoulder widths" (S), so they
# work no matter how close you stand to the camera.
# ---------------------------------------------------------------------------
VIS_MIN = 0.5          # below this visibility a keypoint counts as "not seen"
DOWN_BELOW = -1.1      # wrist more than this many S below the shoulder = arm down
                       #   (this one, HEAD_TOP and HUG_OUT are replaced by calibration)
HEAD_TOP = 0.5         # top of head is about this many S above the nose
KISS_DIST = 0.35       # hand this close to the mouth = kiss
HANDS_TOGETHER = 0.5   # wrists this close = hands together (heart in front of chest)
HEART_TOGETHER = 0.8   # wrists this close above the head = big heart
HUG_OUT = 0.6          # wrists this far outside the shoulders = arms open for a hug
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
SEND_EVERY = 0.2       # --sim: send what we see this often (seconds)

# ---------------------------------------------------------------------------
# Calibration (press c in the window). Measures YOUR rest / arms-up / arms-wide
# poses and sets the limits below from them. Saved in calibration.json.
# ---------------------------------------------------------------------------
CALIB_PATH = os.path.join(HERE, "calibration.json")
CALIB_READY_SEC = 3.0  # countdown before each calibration pose
CALIB_HOLD_SEC = 2.0   # how long each pose is measured


class Calib:
    """The limits that depend on the person and the camera position."""

    def __init__(self):
        self.down_below = DOWN_BELOW  # wrist lower than this = arm down
        self.high_above = None        # wrist higher than this = HIGH (None: nose + HEAD_TOP)
        self.hug_out = HUG_OUT        # wrists further out than this = hug
        self.source = "defaults"

    def load(self, path=CALIB_PATH):
        if not os.path.exists(path):
            return False
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.down_below = data["down_below"]
        self.high_above = data["high_above"]
        self.hug_out = data["hug_out"]
        self.source = "calibrated"
        return True

    def save(self, measured, path=CALIB_PATH):
        data = {"down_below": self.down_below, "high_above": self.high_above,
                "hug_out": self.hug_out, "measured": measured}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)


calib = Calib()  # used by measure() and classify()


def model_path(name):
    """Path of the model file (lite / full / heavy). Downloads it the first
    time; saves to a temp name first, so a broken download never leaves a
    half file behind."""
    path = os.path.join(MODELS_DIR, f"pose_landmarker_{name}.task")
    if not os.path.exists(path):
        os.makedirs(MODELS_DIR, exist_ok=True)
        print(f"Downloading {os.path.basename(path)}...")
        tmp = path + ".part"
        urllib.request.urlretrieve(MODEL_URL.format(name), tmp)
        os.replace(tmp, path)
    return path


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


class Calibrator:
    """Guides you through 3 poses and sets `calib` from your own body.
    Call update() every frame; it returns the text to show on screen."""

    STEPS = [
        ("rest", "Arms relaxed at your sides"),
        ("up", "Both arms straight up"),
        ("wide", "Both arms straight out to the sides"),
    ]

    def __init__(self, t):
        self.step = 0
        self.step_start = t
        self.samples = []
        self.measured = {}
        self.done = False
        self.message = ""

    def update(self, f, t):
        key, instruction = self.STEPS[self.step]
        elapsed = t - self.step_start
        if elapsed < CALIB_READY_SEC:
            left = math.ceil(CALIB_READY_SEC - elapsed)
            again = f"  [{self.message}]" if self.message else ""
            return f"CALIBRATION {self.step + 1}/3: {instruction}  ({left}){again}"

        if f is not None and f["R"].visible and f["L"].visible:
            self.samples.append((f["R"], f["L"], f["nose_up"]))
        if elapsed < CALIB_READY_SEC + CALIB_HOLD_SEC:
            return f"CALIBRATION {self.step + 1}/3: {instruction}  - hold still..."

        # This pose is measured: check it and go to the next one.
        problem = self.finish_step(key)
        if problem:
            print("Calibration:", problem)
            self.message = problem
        else:
            self.message = ""
            self.step += 1
        self.samples = []
        self.step_start = t
        if self.step == len(self.STEPS):
            self.apply()
            self.done = True
        return f"CALIBRATION: {self.message}" if problem else "CALIBRATION: ok, next pose"

    def finish_step(self, key):
        """Store what was measured. Returns a problem text, or None if fine."""
        if len(self.samples) < 10:
            if key == "rest":  # wrists may be out of the picture at rest: that's ok
                self.measured["rest_up"] = None
                return None
            return "could not see both arms, again"
        ups = [a.up for r, l, _ in self.samples for a in (r, l)]
        outs = [a.out for r, l, _ in self.samples for a in (r, l)]
        nose = statistics.median(n for _, _, n in self.samples)
        if key == "rest":
            self.measured["rest_up"] = statistics.median(ups)
        elif key == "up":
            high = statistics.median(ups)
            if high < nose + 0.3:
                return "hands were not above the head, again"
            self.measured["up_up"] = high
            self.measured["nose_up"] = nose
        elif key == "wide":
            wide = statistics.median(outs)
            if wide < 0.5:
                return "arms were not out to the sides, again"
            self.measured["wide_out"] = wide
        return None

    def apply(self):
        m = self.measured
        if m.get("rest_up") is not None:
            # "Down" = below 65% of the way from shoulder to your resting wrist.
            calib.down_below = min(-0.6, max(-1.5, 0.65 * m["rest_up"]))
        # "High" = a bit under half way from your nose to your raised wrists.
        calib.high_above = m["nose_up"] + 0.45 * (m["up_up"] - m["nose_up"])
        # "Hug" = arms at least half as wide as your full stretch.
        calib.hug_out = min(1.2, max(0.3, 0.5 * m["wide_out"]))
        calib.source = "calibrated"
        calib.save(m)
        print(f"Calibration saved to {CALIB_PATH}: down < {calib.down_below:.2f}, "
              f"high > {calib.high_above:.2f}, hug > {calib.hug_out:.2f}")


def draw_body(frame, lm):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in BODY_CONNECTIONS:
        if lm[a].visibility > VIS_MIN and lm[b].visibility > VIS_MIN:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), max(2, h // 240))
    for i in (NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST):
        if lm[i].visibility > VIS_MIN:
            cv2.circle(frame, pts[i], max(6, h // 80), (0, 200, 0), -1)


class LatestFrame:
    """Reads the camera in the background, as fast as it delivers, and keeps
    only the newest frame. Without this, frames queue up whenever processing
    is slower than the camera, and the picture falls further and further behind."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.count = 0          # how many frames the camera has delivered
        self.running = True
        self.fps = 0.0          # camera speed (smoothed)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        last = time.perf_counter()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.running = False
                break
            now = time.perf_counter()
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-6)
            last = now
            with self.lock:
                self.frame = frame
                self.count += 1

    def read(self, seen):
        """Wait for a frame newer than number `seen`. Returns (number, frame),
        or (seen, None) when the camera stopped."""
        while self.running:
            with self.lock:
                if self.count != seen:
                    return self.count, self.frame
            time.sleep(0.001)
        return seen, None

    def stop(self):
        self.running = False


def put(frame, text, pos, scale=0.7, color=(255, 255, 255), thick=2):
    """Write text with a black outline. Sizes are for a 480-pixel-high image
    and grow with bigger images, so the text stays readable."""
    k = frame.shape[0] / 480
    scale, thick = scale * k, max(1, round(thick * k))
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    parser = argparse.ArgumentParser(description="Detect G1 arm gestures from the webcam.")
    parser.add_argument("--sim", action="store_true",
                        help="send detected gestures to g1_player.py (sim or robot)")
    parser.add_argument("--sim-host", default="127.0.0.1",
                        help="IP address of the Linux computer running the player")
    parser.add_argument("--sim-port", type=int, default=9870, help="UDP port of the player")
    parser.add_argument("--camera", type=int, default=0,
                        help="which camera to use (0 = first, 1 = second, ...)")
    parser.add_argument("--width", type=int, default=1920, help="camera image width")
    parser.add_argument("--height", type=int, default=1080, help="camera image height")
    parser.add_argument("--fps", type=int, default=60, help="camera frames per second")
    parser.add_argument("--model", choices=["lite", "full", "heavy"], default="full",
                        help="pose model: lite = fastest, full = default, heavy = most accurate")
    parser.add_argument("--teleop", action="store_true",
                        help="send your arm angles so the robot copies you "
                             "(player: g1_player.py --teleop)")
    parser.add_argument("--mirror", action="store_true",
                        help="teleop: robot mirrors you (your left arm moves its right arm)")
    args = parser.parse_args()

    sock = None
    if args.sim or args.teleop:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        what = "arm angles (teleop)" if args.teleop else "gestures"
        print(f"Sending {what} to {args.sim_host}:{args.sim_port}")
    tele = Teleop(mirror_arms=args.mirror) if args.teleop else None
    if tele is not None:
        if tele.calib:
            print(f"Loaded teleop calibration from {TELEOP_CALIB_PATH}:")
            for line in describe(tele.calib):
                print(line)
        else:
            print("Teleop not calibrated - press c in the window (3 poses).")
    angles = {"L": None, "R": None}

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path(args.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}")
        return
    # MJPG first: most webcams only reach full speed at big sizes in this
    # compressed format (the default raw format is limited by USB to a few fps).
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # Then the size and speed. The camera picks the closest it supports.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always use the newest frame (less delay)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    print(f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps, "
          f"format {fourcc}")

    # A window you can resize by dragging its edge; f toggles fullscreen.
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fullscreen = False

    if calib.load():
        print(f"Loaded calibration from {CALIB_PATH}")
    else:
        print("No calibration yet - using defaults. Press c in the window to calibrate.")

    detector = GestureDetector()
    calibrator = None
    last_printed = None
    last_sent = 0.0
    last_sent_label = None
    last_ts = -1
    fps = 0.0           # frames per second actually processed (shown on screen)
    detect_ms = 0.0     # time MediaPipe needs per frame
    last_frame_time = time.perf_counter()

    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        camera = LatestFrame(cap)
        seen = 0
        while True:
            seen, frame = camera.read(seen)  # always the newest frame
            if frame is None:
                print("Camera stopped")
                break

            # We detect on the NON-mirrored image, so MediaPipe's left/right
            # are the person's real left/right. We mirror only for display.
            # MediaPipe shrinks the image to 256x256 inside anyway, so we hand it
            # a small copy: much faster, same result. The big one is for display.
            small = frame
            if frame.shape[1] > DETECT_WIDTH:
                k_small = DETECT_WIDTH / frame.shape[1]
                small = cv2.resize(frame, None, fx=k_small, fy=k_small,
                                   interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            t_detect = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, ts)
            t_now = time.perf_counter()
            # Smoothed numbers, so they don't jump around on screen.
            detect_ms = 0.9 * detect_ms + 0.1 * (t_now - t_detect) * 1000
            fps = 0.9 * fps + 0.1 / max(t_now - last_frame_time, 1e-6)
            last_frame_time = t_now

            f = None
            lm = None
            world = None
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
                h, w = frame.shape[:2]
                f = measure(lm, world, w, h)
                draw_body(frame, lm)

            now = ts / 1000.0
            stable, raw = detector.update(f, now)

            calib_text = None
            if calibrator is not None and tele is None:
                calib_text = calibrator.update(f, now)
                stable = "calibrating"  # don't send gestures while calibrating
                if calibrator.done:
                    calibrator = None

            if stable != last_printed:
                gid = GESTURES.get(stable)
                print(f"{stable}" + (f"  (id {gid})" if gid is not None else ""))
                last_printed = stable

            # Keep telling the player what we see (also "none" etc.), a few
            # times a second. The player decides when to start a gesture, so
            # nothing is lost if it was busy or a message got lost.
            if tele is not None:
                # Teleoperation: send the arm angles every frame instead of gestures.
                angles = tele.update(lm, world, now)
                if calibrator is not None:  # teleop calibration (the robot keeps copying you)
                    calib_text = calibrator.update(now)
                    if calibrator.done:
                        calibrator = None
                msg = TELEOP_PREFIX + json.dumps(
                    {s: (None if a is None else [round(v, 4) for v in a])
                     for s, a in angles.items()})
                sock.sendto(msg.encode("utf-8"), (args.sim_host, args.sim_port))
            elif sock is not None and (stable != last_sent_label or now - last_sent >= SEND_EVERY):
                sock.sendto(stable.encode("utf-8"), (args.sim_host, args.sim_port))
                last_sent, last_sent_label = now, stable

            frame = cv2.flip(frame, 1)  # mirror for display
            h, w = frame.shape[:2]

            # Label the wrists so you can check which is "R" and "L".
            if lm is not None:
                for i, name in ((R_WRIST, "R"), (L_WRIST, "L")):
                    if lm[i].visibility > VIS_MIN:
                        put(frame, name, (int((1 - lm[i].x) * w) + 8, int(lm[i].y * h)))

            k = h / 480  # text positions grow with the image, like the text
            if calib_text is not None:
                put(frame, calib_text, (int(20 * k), int(50 * k)), 0.8, (0, 165, 255), 2)
            elif tele is not None:
                # Robot arm angles in degrees: pitch roll yaw elbow (-- = not tracked)
                def fmt(a):
                    return "--" if a is None else " ".join(f"{math.degrees(v):+4.0f}" for v in a)
                put(frame, "TELEOP", (int(20 * k), int(50 * k)), 1.2, (0, 255, 0), 3)
                put(frame, f"robot L {fmt(angles['L'])} | R {fmt(angles['R'])}  "
                    "(pitch roll yaw elbow, deg)", (int(170 * k), int(45 * k)), 0.55)
            else:
                put(frame, stable, (int(20 * k), int(50 * k)), 1.2, (0, 255, 255), 3)
            # camera fps = what the webcam delivers, processed = what we keep up with.
            hint = "  (slow: try --model lite)" if detect_ms > 25 and args.model != "lite" else ""
            put(frame, f"camera {camera.fps:.0f} fps | processed {fps:.0f} fps | "
                f"{args.model} model {detect_ms:.0f} ms{hint}", (int(20 * k), int(85 * k)), 0.55)
            source = calib.source
            if tele is not None:
                source = ("teleop calibrated (x = delete)" if tele.calib
                          else "teleop not calibrated")
                if calibrator is not None:
                    source = "c = cancel calibration"
            put(frame, f"{source} | c = calibrate, f = fullscreen, q = quit",
                (int(20 * k), int(115 * k)), 0.55)
            if f is not None:
                debug = (
                    f"raw: {raw} | R {f['R'].band} {f['R'].up:+.2f} "
                    f"L {f['L'].band} {f['L'].up:+.2f} | hands {f['hands_dist']:.2f}"
                )
                put(frame, debug, (int(20 * k), h - int(20 * k)), 0.55)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and calibrator is None:
                calibrator = TeleopCalibrator(tele, now) if tele is not None else Calibrator(now)
            elif key == ord("c") and tele is not None:
                calibrator = None
                print("Teleop calibration cancelled")
            if key == ord("x") and tele is not None and calibrator is None:
                tele.calib = None
                if os.path.exists(TELEOP_CALIB_PATH):
                    os.remove(TELEOP_CALIB_PATH)
                print("Teleop calibration deleted - using the raw camera angles")
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

        camera.stop()
        time.sleep(0.1)  # let the reading thread finish before closing the camera
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
