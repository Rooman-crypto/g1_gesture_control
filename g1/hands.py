"""Hand signs (MediaPipe Hands, 21 keypoints per hand) -> G1 gestures.

Hand signs:
  open_palm    all 5 fingers open         -> high five / shake hand / hug
  wave_hand    open palm swaying          -> high wave / face wave / clap
  point_up     index finger up            -> right hand up / hands up
  thumbs_up    thumb up, other fingers in -> high wave
  peace_sign   index + middle fingers up  -> left kiss / right kiss / two-hand kiss
  pinch_heart  thumb + index pinch        -> right heart / heart
  shaka_kiss   thumb + pinky out          -> right kiss / left kiss / two-hand kiss
  fist_stop    closed fist                -> reject / release arm
  horns_sign   index + pinky out          -> x-ray
"""

from collections import deque
import math
import time

import cv2

from .vision import DETECT_WIDTH, download, put

MODEL_FILE = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

FINGER_TIPS = [4, 8, 12, 16, 20]

# One hand: sign -> G1 gesture
SIDE_MOTION_TO_G1_GESTURE = {
    "Right": {
        "open_palm": "high five",
        "wave_hand": "high wave",
        "point_up": "right hand up",
        "thumbs_up": "high wave",
        "peace_sign": "right kiss",
        "pinch_heart": "right heart",
        "shaka_kiss": "right kiss",
        "fist_stop": "reject",
        "horns_sign": "x-ray",
    },
    "Left": {
        "open_palm": "shake hand",
        "wave_hand": "face wave",
        "point_up": "hands up",
        "thumbs_up": "high wave",
        "peace_sign": "left kiss",
        "pinch_heart": "heart",
        "shaka_kiss": "left kiss",
        "fist_stop": "release arm",
        "horns_sign": "x-ray",
    },
}

# Both hands, matching and mixed: (left sign, right sign) -> G1 gesture
TWO_HAND_COMBOS = {
    # Matching
    ("open_palm", "open_palm"): "hug",
    ("wave_hand", "wave_hand"): "clap",
    ("point_up", "point_up"): "hands up",
    ("thumbs_up", "thumbs_up"): "high wave",
    ("peace_sign", "peace_sign"): "two-hand kiss",
    ("pinch_heart", "pinch_heart"): "heart",
    ("shaka_kiss", "shaka_kiss"): "two-hand kiss",
    ("fist_stop", "fist_stop"): "release arm",
    ("horns_sign", "horns_sign"): "x-ray",

    # Mixed
    ("wave_hand", "open_palm"): "clap",
    ("open_palm", "wave_hand"): "clap",
    ("point_up", "open_palm"): "high five",
    ("open_palm", "pinch_heart"): "hug",
    ("pinch_heart", "open_palm"): "hug",
    ("shaka_kiss", "pinch_heart"): "two-hand kiss",
    ("pinch_heart", "shaka_kiss"): "two-hand kiss",
    ("fist_stop", "open_palm"): "release arm",
    ("open_palm", "fist_stop"): "release arm",
}

COMBO_WINDOW_SEC = 0.85  # signs of both hands this close together make a combo
HOLD_CONFIRM_SEC = 0.30  # a sign must be held this long
WAVE_WINDOW_SEC = 0.80   # a wave is looked for in this much history
COOLDOWN_SEC = 2.00      # after a sign, the same hand waits this long

SIDE_COLORS = {  # (joints, finger tips)
    "Right": ((0, 220, 0), (0, 255, 255)),
    "Left": ((255, 140, 0), (255, 180, 255)),
}


def dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def palm_scale(lm):
    return max(dist2d(lm[0], lm[9]), 1e-4)


def classify_single_frame_pose(lm):
    """
    Classifies static hand shapes:
      - pinch_heart : thumb tip & index tip touching
      - open_palm   : all fingers extended
      - point_up    : only index extended
      - thumbs_up   : thumb points up, other fingers curled
      - peace_sign  : index and middle extended, other fingers curled
      - shaka_kiss  : thumb + pinky extended
      - horns_sign  : index + pinky extended
      - fist_stop   : all fingers curled
    """
    scale = palm_scale(lm)
    wrist = lm[0]

    def is_extended(tip_idx, pip_idx, margin=0.06):
        return (dist2d(wrist, lm[tip_idx]) / scale) > (dist2d(wrist, lm[pip_idx]) / scale + margin)

    def is_curled(tip_idx, pip_idx, margin=0.02):
        return (dist2d(wrist, lm[tip_idx]) / scale) < (dist2d(wrist, lm[pip_idx]) / scale + margin)

    thumb_ext = is_extended(4, 3, margin=0.05) or (dist2d(lm[4], lm[9]) / scale > 0.72)
    index_ext = is_extended(8, 6)
    middle_ext = is_extended(12, 10)
    ring_ext = is_extended(16, 14)
    pinky_ext = is_extended(20, 18)

    index_curled = is_curled(8, 6)
    middle_curled = is_curled(12, 10)
    ring_curled = is_curled(16, 14)
    pinky_curled = is_curled(20, 18)

    pinch_dist = dist2d(lm[4], lm[8]) / scale

    # Pinch / finger heart (thumb + index tips together)
    if pinch_dist < 0.28 and (middle_ext or (middle_curled and ring_curled and pinky_curled)):
        return "pinch_heart"

    # Open palm (all 4 fingers extended)
    if index_ext and middle_ext and ring_ext and pinky_ext:
        return "open_palm"

    # Horns sign (index + pinky extended)
    if index_ext and pinky_ext and middle_curled and ring_curled:
        return "horns_sign"

    # Peace sign (index + middle fingers extended).
    if index_ext and middle_ext and ring_curled and pinky_curled:
        return "peace_sign"

    # Point up (index extended, others curled)
    if index_ext and middle_curled and ring_curled and pinky_curled and not thumb_ext:
        return "point_up"

    # Shaka / kiss sign (thumb + pinky extended)
    if thumb_ext and pinky_ext and index_curled and middle_curled and ring_curled:
        return "shaka_kiss"

    # Thumb clearly above its base, with all four fingers curled.
    if (thumb_ext and index_curled and middle_curled and ring_curled and pinky_curled
            and lm[2].y - lm[4].y > scale * 0.1):
        return "thumbs_up"

    # Closed fist (stop / reset)
    if index_curled and middle_curled and ring_curled and pinky_curled:
        return "fist_stop"

    return None


class HandMotionDetector:
    """Detects both dynamic waving and confirmed hand poses."""

    def __init__(self, hold_sec=HOLD_CONFIRM_SEC, cooldown_sec=COOLDOWN_SEC):
        self.hold_sec = hold_sec
        self.cooldown_sec = cooldown_sec
        self.candidate = None
        self.candidate_since = None
        self.last_fire_time = 0.0
        self.active_label = None
        self.history = deque()  # (t, cx, cy, is_open)

    def clear(self):
        self.candidate = None
        self.candidate_since = None
        self.active_label = None
        self.history.clear()

    def _detect_wave(self):
        """Checks if an open hand oscillated left-right across recent frames."""
        if len(self.history) < 6:
            return False
        if sum(1 for item in self.history if item[3]) < len(self.history) * 0.6:
            return False

        xs = [item[1] for item in self.history]
        if max(xs) - min(xs) < 0.11:
            return False

        direction = 0
        flips = 0
        anchor = xs[0]
        for x in xs[1:]:
            diff = x - anchor
            if abs(diff) >= 0.025:
                new_dir = 1 if diff > 0 else -1
                if direction != 0 and new_dir != direction:
                    flips += 1
                direction = new_dir
                anchor = x
        return flips >= 2

    def update(self, lm, now_sec):
        cx = (lm[0].x + lm[9].x) * 0.5
        cy = (lm[0].y + lm[9].y) * 0.5
        pose = classify_single_frame_pose(lm)
        is_open = pose == "open_palm"

        self.history.append((now_sec, cx, cy, is_open))
        cutoff = now_sec - WAVE_WINDOW_SEC
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

        if now_sec - self.last_fire_time < self.cooldown_sec:
            if not pose:
                self.candidate = None
                self.candidate_since = None
            return self.active_label

        self.active_label = None

        # Prioritize dynamic wave over static open_palm
        if self._detect_wave():
            self.last_fire_time = now_sec
            self.active_label = "wave_hand"
            self.candidate = None
            self.candidate_since = None
            self.history.clear()
            return "wave_hand"

        if pose:
            if pose == self.candidate:
                if self.candidate_since is not None and (now_sec - self.candidate_since) >= self.hold_sec:
                    self.last_fire_time = now_sec
                    self.active_label = pose
                    self.candidate = None
                    self.candidate_since = None
                    return pose
            else:
                self.candidate = pose
                self.candidate_since = now_sec
        else:
            self.candidate = None
            self.candidate_since = None

        return None


class ComboReader:
    """Turns the signs of both hands into one G1 gesture: a two-hand combo if
    both hands show a sign within COMBO_WINDOW_SEC, else the single-hand one."""

    def __init__(self):
        self.pending = {}  # side -> (sign, time seen)

    def update(self, motions, now_sec):
        """motions: side -> sign just recognised this frame (or None).
        Returns a G1 gesture or None."""
        pending = self.pending
        for side, motion in motions.items():
            if motion:
                pending[side] = (motion, now_sec)

        left_m, left_t = pending.get("Left", (None, 0.0))
        right_m, right_t = pending.get("Right", (None, 0.0))

        if left_m and right_m and abs(left_t - right_t) <= COMBO_WINDOW_SEC:
            combo_key = (left_m, right_m)
            if combo_key in TWO_HAND_COMBOS:
                pending.clear()
                return TWO_HAND_COMBOS[combo_key]
            earlier_side = "Left" if left_t <= right_t else "Right"
            m_early, _ = pending.pop(earlier_side)
            return SIDE_MOTION_TO_G1_GESTURE.get(earlier_side, {}).get(m_early)

        # No combo came within the window: play the single-hand gesture.
        for side in ("Left", "Right"):
            m, t_seen = pending.get(side, (None, 0.0))
            if m and (now_sec - t_seen) >= COMBO_WINDOW_SEC:
                del pending[side]
                return SIDE_MOTION_TO_G1_GESTURE.get(side, {}).get(m)
        return None


def get_handedness(result, hand_idx):
    if result.handedness and hand_idx < len(result.handedness):
        cats = result.handedness[hand_idx]
        if cats and cats[0].category_name in ("Left", "Right"):
            return cats[0].category_name
    return "Right" if hand_idx == 0 else "Left"


def draw_landmarks(frame, lm, color_main, color_tip, trail=None):
    h, w = frame.shape[:2]
    k = h / 480  # lines and dots grow with the image
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), max(2, round(2 * k)))
    for idx, p in enumerate(pts):
        radius = 6 if idx in FINGER_TIPS else 4
        col = color_tip if idx in FINGER_TIPS else color_main
        cv2.circle(frame, p, max(radius, round(radius * k)), col, -1)

    if trail and len(trail) >= 2:
        t_pts = [(int(x * w), int(y * h)) for _, x, y, _ in trail]
        for i in range(1, len(t_pts)):
            cv2.line(frame, t_pts[i - 1], t_pts[i], color_tip, max(2, round(2 * k)))


def draw_status(frame, status_lines):
    k = frame.shape[0] / 480
    if not status_lines:
        status_lines = [("no hand", (0, 255, 255))]
    for idx, (line, col) in enumerate(status_lines):
        put(frame, line, (int(20 * k), int((40 + idx * 36) * k)), 0.8, col)


class HandFinder:
    """Runs MediaPipe Hands (up to 2 hands) on camera frames."""

    def __init__(self):
        import mediapipe as mp  # only the camera side needs it
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=download(MODEL_FILE, MODEL_URL)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.last_ts = -1

    def find(self, frame):
        """frame must be mirrored (like a selfie): MediaPipe's Left/Right then
        match your real hands. Returns (result, time in seconds)."""
        small = frame
        if frame.shape[1] > DETECT_WIDTH:  # keypoints are 0..1, so a small copy gives the same
            k = DETECT_WIDTH / frame.shape[1]
            small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        return self.landmarker.detect_for_video(image, ts), ts / 1000.0

    def close(self):
        self.landmarker.close()
