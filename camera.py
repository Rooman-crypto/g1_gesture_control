"""
camera.py - step 2 of g1_gesture_control
Webcam -> MediaPipe Pose (33 body keypoints) -> rules -> one of the G1 arm gestures.
Press q to quit, c to calibrate (3 poses, saved in calibration.json).

"Left" and "right" always mean the PERSON's own left and right,
not the side of the screen.

    python camera.py          just detect and show gestures
    python camera.py --sim    also send them to player.py (sim or robot)
                                     running on the same computer
                                     (add --sim-host IP if the player runs elsewhere)
    python camera.py --teleop the robot copies your arms (player: player.py --teleop)
    --camera 1                       use another camera
    --width 1920 --height 1080       ask the camera for another image size
"""

import argparse
import json
import math
import os
import socket
import time

import cv2
import mediapipe as mp

from g1.calibration import calib, Calibrator, CALIB_PATH
from g1.detector import GestureDetector, measure, SEND_EVERY
from g1.gestures import GESTURES, TELEOP_PREFIX
from g1.landmarks import VIS_MIN, R_WRIST, L_WRIST
from g1.teleop import Teleop, CALIB_PATH as TELEOP_CALIB_PATH
from g1.teleop_calibration import TeleopCalibrator, describe
from g1.vision import DETECT_WIDTH, model_path, draw_body, LatestFrame, put

WINDOW = "g1_gesture_control"

def main():
    parser = argparse.ArgumentParser(description="Detect G1 arm gestures from the webcam.")
    parser.add_argument("--sim", action="store_true",
                        help="send detected gestures to player.py (sim or robot)")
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
                             "(player: player.py --teleop)")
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
