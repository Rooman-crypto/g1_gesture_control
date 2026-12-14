"""
finger_motions.py - intuitive hand signs + matching and mixed double-arm combos
mapped logically to Unitree G1's 16 actions.

Hand Signs:
  1. open_palm    (all 5 fingers open)       -> high five / shake hand / hug
  2. wave_hand    (open palm swaying)        -> high wave / face wave / clap
  3. point_up     (index finger up)          -> right hand up / hands up
  4. pinch_heart  (thumb + index pinch)      -> right heart / heart
  5. shaka_kiss   (thumb + pinky out)        -> right kiss / left kiss / two-hand kiss
  6. fist_stop    (closed fist)              -> reject / release arm
  7. horns_sign   (index + pinky out)        -> x-ray

"""

import argparse
from collections import deque
import math
import os
import socket
import time
import urllib.request

import cv2
import mediapipe as mp

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

FINGER_TIPS = [4, 8, 12, 16, 20]

# Single-hand mappings matching robot action semantics
SIDE_MOTION_TO_G1_GESTURE = {
    "Right": {
        "open_palm": "high five",
        "wave_hand": "high wave",
        "point_up": "right hand up",
        "pinch_heart": "right heart",
        "shaka_kiss": "right kiss",
        "fist_stop": "reject",
        "horns_sign": "x-ray",
    },
    "Left": {
        "open_palm": "shake hand",
        "wave_hand": "face wave",
        "point_up": "hands up",
        "pinch_heart": "heart",
        "shaka_kiss": "left kiss",
        "fist_stop": "release arm",
        "horns_sign": "x-ray",
    },
}

# Both matching AND mixed (asymmetric) two-hand combos: (left_sign, right_sign) -> G1 gesture
TWO_HAND_COMBOS = {
    # Matching two-hand combos
    ("open_palm", "open_palm"): "hug",
    ("wave_hand", "wave_hand"): "clap",
    ("point_up", "point_up"): "hands up",
    ("pinch_heart", "pinch_heart"): "heart",
    ("shaka_kiss", "shaka_kiss"): "two-hand kiss",
    ("fist_stop", "fist_stop"): "release arm",
    ("horns_sign", "horns_sign"): "x-ray",

    # Mixed / asymmetric double-arm combos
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

COMBO_WINDOW_SEC = 0.85
HOLD_CONFIRM_SEC = 0.30
WAVE_WINDOW_SEC = 0.80
COOLDOWN_SEC = 2.00


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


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

    # Point up (index extended, others curled)
    if index_ext and middle_curled and ring_curled and pinky_curled and not thumb_ext:
        return "point_up"

    # Shaka / kiss sign (thumb + pinky extended)
    if thumb_ext and pinky_ext and index_curled and middle_curled and ring_curled:
        return "shaka_kiss"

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


def get_handedness(result, hand_idx):
    if result.handedness and hand_idx < len(result.handedness):
        cats = result.handedness[hand_idx]
        if cats and cats[0].category_name in ("Left", "Right"):
            return cats[0].category_name
    return "Right" if hand_idx == 0 else "Left"


def draw_landmarks(frame, lm, color_main, color_tip, trail=None):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for idx, p in enumerate(pts):
        radius = 6 if idx in FINGER_TIPS else 4
        col = color_tip if idx in FINGER_TIPS else color_main
        cv2.circle(frame, p, radius, col, -1)

    if trail and len(trail) >= 2:
        t_pts = [(int(x * w), int(y * h)) for _, x, y, _ in trail]
        for i in range(1, len(t_pts)):
            cv2.line(frame, t_pts[i - 1], t_pts[i], color_tip, 2)


def main():
    parser = argparse.ArgumentParser(description="Logical Left/Right hand + double-arm combo controller for G1.")
    parser.add_argument("--host", default="127.0.0.1", help="UDP target host for g1_gesture_player.py")
    parser.add_argument("--port", type=int, default=9870, help="UDP target port for g1_gesture_player.py")
    parser.add_argument("--dry-run", action="store_true", help="Do not send UDP packets")
    args = parser.parse_args()

    download_model()

    sock = None if args.dry_run else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam")
        return

    detectors = {
        "Left": HandMotionDetector(),
        "Right": HandMotionDetector(),
    }
    side_colors = {
        "Right": ((0, 220, 0), (0, 255, 255)),
        "Left": ((255, 140, 0), (255, 180, 255)),
    }

    pending_motions = {}
    last_ts = -1
    last_summary = None
    last_sent_cmd = None

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            now_sec = time.monotonic()
            ts = max(int(now_sec * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp_image, ts)

            hands = result.hand_landmarks or []
            seen_sides = set()
            active_motions = {}
            status_lines = []

            for i, lm in enumerate(hands[:2]):
                side = get_handedness(result, i)
                seen_sides.add(side)

                col_main, col_tip = side_colors[side]
                motion = detectors[side].update(lm, now_sec)
                draw_landmarks(frame, lm, col_main, col_tip, trail=detectors[side].history)
                active_motions[side] = motion

                if motion:
                    prev = pending_motions.get(side)
                    if not prev or prev[0] != motion or (now_sec - prev[1]) > COMBO_WINDOW_SEC:
                        pending_motions[side] = (motion, now_sec)

                preview = motion or detectors[side].candidate or "idle"
                mapped = SIDE_MOTION_TO_G1_GESTURE.get(side, {}).get(motion) if motion else None
                line = f"{side} Hand: {preview}" + (f" -> {mapped}" if mapped else "")
                status_lines.append((line, col_tip))

            for side in ("Left", "Right"):
                if side not in seen_sides:
                    detectors[side].clear()

            for side in list(pending_motions.keys()):
                if (now_sec - pending_motions[side][1]) > COMBO_WINDOW_SEC:
                    del pending_motions[side]

            left_m, left_t = pending_motions.get("Left", (None, 0.0))
            right_m, right_t = pending_motions.get("Right", (None, 0.0))

            g1_cmd = None
            if left_m and right_m and abs(left_t - right_t) <= COMBO_WINDOW_SEC:
                combo_key = (left_m, right_m)
                if combo_key in TWO_HAND_COMBOS:
                    g1_cmd = TWO_HAND_COMBOS[combo_key]
                    pending_motions.clear()
                else:
                    earlier_side = "Left" if left_t <= right_t else "Right"
                    m_early, _ = pending_motions.pop(earlier_side)
                    g1_cmd = SIDE_MOTION_TO_G1_GESTURE.get(earlier_side, {}).get(m_early)
            else:
                for side in ("Left", "Right"):
                    m, t_seen = pending_motions.get(side, (None, 0.0))
                    if m and (now_sec - t_seen) >= COMBO_WINDOW_SEC:
                        g1_cmd = SIDE_MOTION_TO_G1_GESTURE.get(side, {}).get(m)
                        del pending_motions[side]
                        break

            if g1_cmd:
                status_lines.append((f"CMD -> {g1_cmd}", (0, 255, 0)))
                if sock and g1_cmd != last_sent_cmd:
                    sock.sendto(g1_cmd.encode("utf-8"), (args.host, args.port))
                    last_sent_cmd = g1_cmd
            elif not pending_motions and not any(active_motions.values()):
                last_sent_cmd = None

            summary = " | ".join(text for text, _ in status_lines) if status_lines else "no hand"
            if summary != last_summary:
                print(summary)
                last_summary = summary

            if status_lines:
                for idx, (line, col) in enumerate(status_lines):
                    cv2.putText(frame, line, (20, 40 + idx * 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            else:
                cv2.putText(frame, "no hand", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("finger_motions", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if sock:
        sock.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()