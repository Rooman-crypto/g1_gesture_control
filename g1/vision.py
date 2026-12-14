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

def download(filename, url):
    """Path of a model file in models/. Downloads it the first time; saves to
    a temp name first, so a broken download never leaves a half file behind."""
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        os.makedirs(MODELS_DIR, exist_ok=True)
        print(f"Downloading {filename}...")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def model_path(name):
    """Path of the pose model file (lite / full / heavy)."""
    return download(f"pose_landmarker_{name}.task", MODEL_URL.format(name))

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


def open_camera(index, width, height, fps):
    """Open the webcam as fast and big as it allows. Returns None if it fails."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    # MJPG first: most webcams only reach full speed at big sizes in this
    # compressed format (the default raw format is limited by USB to a few fps).
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # Then the size and speed. The camera picks the closest it supports.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always use the newest frame (less delay)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    print(f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps, "
          f"format {fourcc}")
    return cap


class PoseFinder:
    """Runs MediaPipe Pose on camera frames and keeps speed numbers for the screen."""

    def __init__(self, model_name):
        import mediapipe as mp  # only the camera side needs it
        self.mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path(model_name)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self.last_ts = -1
        self.fps = 0.0        # frames per second actually processed
        self.detect_ms = 0.0  # time MediaPipe needs per frame
        self.last_frame_time = time.perf_counter()

    def find(self, frame):
        """Returns (keypoints or None, world keypoints or None, time in seconds).
        We detect on the NON-mirrored image, so MediaPipe's left/right are the
        person's real left/right. MediaPipe shrinks the image to 256x256 inside
        anyway, so we hand it a small copy: much faster, same result."""
        small = frame
        if frame.shape[1] > DETECT_WIDTH:
            k = DETECT_WIDTH / frame.shape[1]
            small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        t0 = time.perf_counter()
        result = self.landmarker.detect_for_video(image, ts)
        t1 = time.perf_counter()
        # Smoothed numbers, so they don't jump around on screen.
        self.detect_ms = 0.9 * self.detect_ms + 0.1 * (t1 - t0) * 1000
        self.fps = 0.9 * self.fps + 0.1 / max(t1 - self.last_frame_time, 1e-6)
        self.last_frame_time = t1

        lm = world = None
        if result.pose_landmarks:
            lm = result.pose_landmarks[0]
            world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
        return lm, world, ts / 1000.0

    def close(self):
        self.landmarker.close()
