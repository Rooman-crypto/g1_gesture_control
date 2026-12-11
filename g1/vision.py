"""Webcam and MediaPipe helpers: models, newest-frame reader, drawing."""

import os
import threading
import time
import urllib.request

import cv2

from .landmarks import (VIS_MIN, NOSE, MOUTH_L, MOUTH_R, L_SHOULDER, R_SHOULDER,
                        L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_INDEX, R_INDEX)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder

# MediaPipe pose models (--model). They are downloaded into models/ when needed.
#   lite   fastest, least accurate
#   full   good balance (default)
#   heavy  most accurate, about 2-3x slower than full
MODELS_DIR = os.path.join(HERE, "models")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{0}/float16/1/pose_landmarker_{0}.task")
DETECT_WIDTH = 640  # the image MediaPipe sees is shrunk to this width (faster)

# Lines to draw for the upper body.
BODY_CONNECTIONS = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (L_WRIST, L_INDEX),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (R_WRIST, R_INDEX),
    (MOUTH_L, MOUTH_R),
]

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
