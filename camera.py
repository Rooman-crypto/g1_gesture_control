"""
camera.py - the webcam side of g1_gesture_control (Windows or Linux).
Webcam -> MediaPipe Pose -> a gesture, or your arm angles, sent over
the network to player.py.

    python camera.py           gestures: show a gesture, the robot does it
    python camera.py teleop    teleop: the robot copies your arms

The camera finds player.py on the local network by itself. If it doesn't
(e.g. a firewall), give the player's IP: --host 10.0.0.5

In the window: c = calibrate, f = fullscreen, q = quit
               (teleop: c again = cancel calibration, x = delete calibration)
"""

import argparse
import json
import math
import os
import socket
import time

import cv2

from g1.calibration import calib, Calibrator, CALIB_PATH
from g1.detector import GestureDetector, measure, SEND_EVERY
from g1.discovery import PlayerAddress
from g1.gestures import GESTURES, TELEOP_PREFIX, DEFAULT_PORT
from g1.landmarks import VIS_MIN, R_WRIST, L_WRIST
from g1.teleop import Teleop, CALIB_PATH as TELEOP_CALIB_PATH
from g1.teleop_calibration import TeleopCalibrator, describe
from g1.video import VideoSender
from g1.vision import open_camera, PoseFinder, draw_body, LatestFrame, put

WINDOW = "g1_gesture_control"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=["gestures", "teleop"], default="gestures",
                        help="gestures (default) or teleop")
    parser.add_argument("--host", help="IP of the computer running player.py "
                                       "(only needed if it isn't found by itself)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="UDP port of the player")
    parser.add_argument("--mirror", action="store_true",
                        help="teleop: robot mirrors you (your left arm moves its right arm)")
    parser.add_argument("--hand", action="store_true",
                        help="teleop: start in hand mode (the robot's hand goes where yours is; h switches)")
    parser.add_argument("--no-wrists", action="store_true",
                        help="teleop: don't move the robot's wrists (w switches)")
    parser.add_argument("--model", choices=["lite", "full", "heavy"], default="full",
                        help="pose model: lite = fastest, full = default, heavy = most accurate")
    parser.add_argument("--camera", type=int, default=0,
                        help="which camera to use (0 = first, 1 = second, ...)")
    parser.add_argument("--width", type=int, default=1920, help="camera image width")
    parser.add_argument("--height", type=int, default=1080, help="camera image height")
    parser.add_argument("--fps", type=int, default=60, help="camera frames per second")
    parser.add_argument("--no-video", action="store_true",
                        help="don't send the window's picture to the player (for its dashboard)")
    return parser.parse_args()


def fmt_angles(a):
    """Robot arm angles in degrees: pitch roll yaw elbow [wrist roll pitch yaw]
    (-- = not tracked)."""
    return "--" if a is None else " ".join(f"{math.degrees(v):+4.0f}" for v in a)


def draw_screen(frame, lm, f, raw, top_text, top_color, lines):
    """Mirror the picture and write everything on it (lines = small text below the top)."""
    frame = cv2.flip(frame, 1)  # mirror for display, like a mirror
    h, w = frame.shape[:2]
    if lm is not None:  # label the wrists so you can check which is "R" and "L"
        for i, name in ((R_WRIST, "R"), (L_WRIST, "L")):
            if lm[i].visibility > VIS_MIN:
                put(frame, name, (int((1 - lm[i].x) * w) + 8, int(lm[i].y * h)))
    k = h / 480  # text positions grow with the image, like the text
    put(frame, top_text, (int(20 * k), int(50 * k)), 1.0, top_color, 3)
    for n, line in enumerate(lines):
        put(frame, line, (int(20 * k), int((85 + 30 * n) * k)), 0.55)
    if f is not None:
        debug = (f"raw: {raw} | R {f['R'].band} {f['R'].up:+.2f} "
                 f"L {f['L'].band} {f['L'].up:+.2f} | hands {f['hands_dist']:.2f}")
        put(frame, debug, (int(20 * k), h - int(20 * k)), 0.55)
    return frame


def main():
    args = parse_args()
    teleop_mode = args.mode == "teleop"
    player = PlayerAddress(args.host, args.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video = None if args.no_video else VideoSender(sock)
    print(f"Mode: {args.mode}")

    tele = Teleop(mirror_arms=args.mirror, hand_mode=args.hand) if teleop_mode else None
    if tele is not None:
        tele.wrists = not args.no_wrists
    if tele is not None and tele.calib:
        print(f"Loaded teleop calibration from {TELEOP_CALIB_PATH}:")
        for line in describe(tele.calib):
            print(line)
    elif tele is not None:
        print("Teleop not calibrated - press c in the window (3 poses).")
    if not teleop_mode and calib.load():
        print(f"Loaded calibration from {CALIB_PATH}")
    elif not teleop_mode:
        print("No calibration yet - using defaults. Press c in the window to calibrate.")

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    if cap is None:
        print(f"Could not open camera {args.camera}")
        return
    # A window you can resize by dragging its edge; f toggles fullscreen.
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fullscreen = False

    finder = PoseFinder(args.model)
    detector = GestureDetector()
    camera = LatestFrame(cap)
    calibrator = None
    last_printed = None
    last_sent, last_sent_label = 0.0, None
    seen = 0
    while True:
        seen, frame = camera.read(seen)  # always the newest frame
        if frame is None:
            print("Camera stopped")
            break

        lm, world, now = finder.find(frame)

        f = None
        if lm is not None:
            h, w = frame.shape[:2]
            f = measure(lm, world, w, h)
            draw_body(frame, lm)
        stable, raw = detector.update(f, now)
        address, player_text = player.get()

        calib_text = None
        if teleop_mode:
            # Teleoperation: send the arm angles every frame.
            angles = tele.update(lm, world, now)
            if calibrator is not None:  # the robot keeps copying you while calibrating
                calib_text = calibrator.update(now)
                if calibrator.done:
                    calibrator = None
            msg = TELEOP_PREFIX + json.dumps(
                {s: (None if a is None else [round(v, 4) for v in a]) for s, a in angles.items()})
            if address:
                sock.sendto(msg.encode("utf-8"), address)
            top_text = calib_text or ("TELEOP - hand" if tele.hand_mode else "TELEOP - arm shape")
            extra = [f"robot L {fmt_angles(angles['L'])} | R {fmt_angles(angles['R'])}"
                     "  (pitch roll yaw elbow" + (" wrist r p y" if tele.wrists else "") + ", deg)",
                     "w = wrists " + ("on" if tele.wrists else "off (at rest)")]
            status = ("c = cancel calibration" if calibrator is not None
                      else "hand mode (no calibration needed), h = arm shape" if tele.hand_mode
                      else "teleop calibrated (x = delete), h = hand mode" if tele.calib
                      else "teleop not calibrated, h = hand mode")
        else:
            if calibrator is not None:
                calib_text = calibrator.update(f, now)
                stable = "calibrating"  # don't send gestures while calibrating
                if calibrator.done:
                    calibrator = None
            if stable != last_printed:
                gid = GESTURES.get(stable)
                print(f"{stable}" + (f"  (id {gid})" if gid is not None else ""))
                last_printed = stable
            # Keep telling the player what we see (also "none" etc.), a few times
            # a second. The player decides when to start a gesture, so nothing is
            # lost if it was busy or a message got lost.
            if address and (stable != last_sent_label or now - last_sent >= SEND_EVERY):
                sock.sendto(stable.encode("utf-8"), address)
                last_sent, last_sent_label = now, stable
            top_text = calib_text or stable
            status = calib.source
            extra = []

        # camera fps = what the webcam delivers, processed = what we keep up with.
        hint = "  (slow: try --model lite)" if finder.detect_ms > 25 and args.model != "lite" else ""
        info = (f"camera {camera.fps:.0f} fps | processed {finder.fps:.0f} fps | "
                f"{args.model} model {finder.detect_ms:.0f} ms{hint}")
        color = (0, 165, 255) if calib_text else (0, 255, 0) if teleop_mode else (0, 255, 255)
        lines = [f"{player_text} | {info}", f"{status} | c = calibrate, f = fullscreen, q = quit"] + extra
        shown = draw_screen(frame, lm, f, raw, top_text, color, lines)
        cv2.imshow(WINDOW, shown)
        if video is not None:
            video.send(shown, address, now)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("h") and teleop_mode and calibrator is None:
            tele.hand_mode = not tele.hand_mode
            print("Teleop: " + ("hand mode - the robot's hand goes where yours is" if tele.hand_mode
                                else "arm shape mode - the robot copies your arm's shape"))
        if key == ord("w") and teleop_mode:
            tele.wrists = not tele.wrists
            print("Teleop: wrists " + ("follow your hands" if tele.wrists else "off - they stay at rest"))
        if key == ord("c") and teleop_mode and tele.hand_mode:
            print("Calibration is for arm shape mode - press h first")
        elif key == ord("c") and calibrator is None:
            calibrator = TeleopCalibrator(tele, now) if teleop_mode else Calibrator(now)
        elif key == ord("c") and teleop_mode:
            calibrator = None
            print("Teleop calibration cancelled")
        if key == ord("x") and teleop_mode and calibrator is None:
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
    finder.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
