"""
gesture_detect.py - step 1 of g1_gesture_control
Webcam -> MediaPipe hand keypoints -> simple rules -> sign name.
Press q to quit.
"""

import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp

# The "model" is a trained neural network file that MediaPipe uses to find hands.
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Which keypoints to connect with lines when drawing (the "skeleton" of the hand).
# Keypoint numbers: 0 = wrist, 1-4 = thumb, 5-8 = index, 9-12 = middle,
# 13-16 = ring, 17-20 = pinky. In each finger the last number is the fingertip.
HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),  # thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),  # index
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),  # middle
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),  # ring
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),  # pinky + palm edge
]


def download_model():
    """Download the model file once, if it isn't in the folder yet."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def dist(a, b):
    """Distance between two keypoints (only x and y, ignoring depth)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def classify_sign(lm):
    """
    Decide which sign the hand shows. lm = list of 21 keypoints.
    Each keypoint has x and y as "normalized coordinates": 0..1 across the image,
    so 0.5 is the middle no matter the camera resolution.
    Careful: y grows DOWNWARDS in images, so smaller y = higher up.
    """
    wrist = lm[0]

    # A finger is "extended" if its tip is farther from the wrist than its middle joint.
    # (tip, middle joint) for index, middle, ring, pinky:
    fingers = [(8, 6), (12, 10), (16, 14), (20, 18)]
    extended = [dist(wrist, lm[tip]) > dist(wrist, lm[joint]) for tip, joint in fingers]

    # Thumb points up if tip is above its joints and above the index knuckle.
    thumb_up = lm[4].y < lm[3].y < lm[2].y and lm[4].y < lm[5].y

    if all(extended):
        return "open palm"
    if not any(extended):
        return "thumbs up" if thumb_up else "fist"
    return "none"


def draw_hand(frame, lm):
    """Draw keypoints and lines on the image."""
    h, w = frame.shape[:2]
    # Convert normalized 0..1 coordinates to pixels.
    points = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
    for p in points:
        cv2.circle(frame, p, 4, (0, 200, 0), -1)


def main():
    download_model()

    # Running mode VIDEO = we give frames one after another with timestamps,
    # so MediaPipe can track the hand between frames instead of searching from scratch.
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )

    cap = cv2.VideoCapture(0)  # 0 = first webcam
    if not cap.isOpened():
        print("Could not open webcam")
        return

    last_sign = None
    last_ts = -1

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # mirror view, feels natural like a mirror

            # OpenCV gives colors as BGR, MediaPipe wants RGB.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Timestamp in milliseconds; must always increase.
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp_image, ts)

            sign = "no hand"
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]  # first (only) hand
                draw_hand(frame, lm)
                sign = classify_sign(lm)

            # Print only when the sign changes, not every frame.
            if sign != last_sign:
                print(sign)
                last_sign = sign

            cv2.putText(
                frame, sign, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3
            )
            cv2.imshow("g1_gesture_control", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
