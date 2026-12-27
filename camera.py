"""
camera.py - the webcam side of g1_gesture_control (Windows or Linux).
Webcam -> MediaPipe Pose -> a gesture, or your arm angles, sent over
the network to player.py.

    python camera.py           gestures: show a gesture, the robot does it
    python camera.py teleop    teleop: the robot copies your arms
                               (in hand mode if the player was started
                               with --hand: its hand goes where yours is)

The camera finds player.py on the local network by itself. If it doesn't
(e.g. a firewall), give the player's IP: --host 10.0.0.5

In the window: c = calibrate, f = fullscreen, q = quit
               (teleop: c again = cancel calibration, x = delete calibration)

Without a screen (e.g. over ssh): --no-window. Type the same keys in the
terminal (Linux: and press Enter); the dashboard still shows the picture.
"""

import argparse
import json
import math
import os
import socket
import sys
import time

import cv2

from g1.calibration import calib, Calibrator, CALIB_PATH
from g1.detector import GestureDetector, measure, SEND_EVERY
from g1.discovery import PlayerAddress
from g1.gestures import GESTURES, TELEOP_PREFIX, DEFAULT_PORT
from g1.landmarks import VIS_MIN, R_WRIST, L_WRIST
from g1.teleop import Teleop as HandTeleop
from g1.teleop_classic import Teleop, CALIB_PATH as TELEOP_CALIB_PATH
from g1.teleop_calibration import TeleopCalibrator, describe
from g1.terminal_keys import read_key
from g1.video import VideoSender
from g1.vision import open_camera, PoseFinder, draw_body, LatestFrame, put

WINDOW = "g1_gesture_control"
STATUS_SEC = 5.0  # --no-window: a status line in the terminal this often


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
    parser.add_argument("--model", choices=["lite", "full", "heavy"], default="full",
                        help="pose model: lite = fastest, full = default, heavy = most accurate")
    parser.add_argument("--camera", type=int, default=0,
                        help="which camera to use (0 = first, 1 = second, ...)")
    parser.add_argument("--width", type=int, default=1920, help="camera image width")
    parser.add_argument("--height", type=int, default=1080, help="camera image height")
    parser.add_argument("--fps", type=int, default=60, help="camera frames per second")
    parser.add_argument("--no-video", action="store_true",
                        help="don't send the window's picture to the player (for its dashboard)")
    parser.add_argument("--details", action="store_true",
                        help="write all the numbers on the picture (fps, angles, gestures)")
    parser.add_argument("--no-window", action="store_true",
                        help="no window, for a computer without a screen or over ssh "
                             "(the keys work in the terminal)")
    return parser.parse_args()


def has_screen():
    """Can a window open here? On Linux over ssh usually not."""
    return not sys.platform.startswith("linux") or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def fmt_angles(a):
    """Robot arm angles in degrees: pitch roll yaw elbow (-- = not tracked)."""
    return "--" if a is None else " ".join(f"{math.degrees(v):+4.0f}" for v in a)


def draw_screen(frame, top_text, top_color, lines, details=None):
    """Mirror the picture and write on it: the mode, and lines = small text below it.
    details (--details) = (lm, f, raw): also the wrists' names and the gesture numbers."""
    frame = cv2.flip(frame, 1)  # mirror for display, like a mirror
    h, w = frame.shape[:2]
    lm, f, raw = details or (None, None, None)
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
    window = not args.no_window
    if window and not has_screen():
        print("No screen here: running without a window (--no-window).")
        window = False
    where = "window" if window else "terminal"
    teleop_mode = args.mode == "teleop"
    player = PlayerAddress(args.host, args.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video = None if args.no_video else VideoSender(sock)
    print(f"Mode: {args.mode}")

    tele = Teleop(mirror_arms=args.mirror) if teleop_mode else None
    hand_mode = False  # the player asks for it (its --hand), see below
    if tele is not None and tele.calib:
        print(f"Loaded teleop calibration from {TELEOP_CALIB_PATH}:")
        for line in describe(tele.calib):
            print(line)
    elif tele is not None:
        print(f"Teleop not calibrated - press c in the {where} (3 poses).")
    if not teleop_mode and calib.load():
        print(f"Loaded calibration from {CALIB_PATH}")
    elif not teleop_mode:
        print(f"No calibration yet - using defaults. Press c in the {where} to calibrate.")

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    if cap is None:
        print(f"Could not open camera {args.camera}")
        return
    if window:  # one you can resize by dragging its edge; f toggles fullscreen
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print(f"Keys in the {where}: c = calibrate, q = quit"
          + (", x = delete calibration" if teleop_mode else "") + (", f = fullscreen" if window else "")
          + ("" if window or sys.platform == "win32" else " (then Enter)"))
    fullscreen = False

    finder = PoseFinder(args.model)
    detector = GestureDetector()
    camera = LatestFrame(cap)
    calibrator = None
    last_printed = None
    last_sent, last_sent_label = 0.0, None
    last_status, last_calib_text = 0.0, None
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
        if teleop_mode and (player.mode(address) == "hand") != hand_mode:
            # The player was (re)started with or without --hand: a fresh start
            # in that mode, nothing carried over from the other one.
            hand_mode = not hand_mode
            calibrator = None
            tele = (HandTeleop(mirror_arms=args.mirror, hand_mode=True) if hand_mode
                    else Teleop(mirror_arms=args.mirror))
            print("Teleop: " + ("hand mode (the player's --hand) - the robot's hand goes where "
                                "yours is" if hand_mode else "arm shape - the robot copies your arm"))
        if teleop_mode:
            # Teleoperation: send the arm angles every frame.
            angles = tele.update(lm, world, now)
            if calibrator is not None:  # the robot keeps copying you while calibrating
                calib_text = calibrator.update(now)
                if calibrator.done:
                    calibrator = None
            data = {s: (None if a is None else [round(v, 4) for v in a]) for s, a in angles.items()}
            data["t"] = round(now, 4)  # when the frame was taken: the robot replays your timing
            msg = TELEOP_PREFIX + json.dumps(data)
            if address:
                sock.sendto(msg.encode("utf-8"), address)
            top_text = calib_text or ("TELEOP - hand" if hand_mode else "TELEOP")
            extra = [f"robot L {fmt_angles(angles['L'])} | R {fmt_angles(angles['R'])}"
                     "  (pitch roll yaw elbow, deg)"]
            status = ("c = cancel calibration" if calibrator is not None
                      else "hand mode (no calibration needed)" if hand_mode
                      else "teleop calibrated (x = delete)" if tele.calib
                      else "teleop not calibrated")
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
        if args.details:
            lines = [f"{player_text} | {info}", status] + extra
        else:  # only what needs you
            lines = [] if address else [player_text]
            if teleop_mode and not hand_mode and not tele.calib and calibrator is None:
                lines.append("not calibrated: press c")
        if window or video is not None:
            shown = draw_screen(frame, top_text, color, lines,
                                (lm, f, raw) if args.details else None)
        if window:
            cv2.imshow(WINDOW, shown)
        if video is not None:
            video.send(shown, address, now)

        if window:
            key = cv2.waitKey(1) & 0xFF
        else:
            if calib_text != last_calib_text:  # what to do now, with the countdown
                print(calib_text or "Calibration ended")
                last_calib_text = calib_text
            elif calib_text is None and now - last_status >= STATUS_SEC:
                seen_text = "you are in the picture" if lm is not None else "nobody in the picture"
                print(f"{player_text} | {seen_text} | {info}")
                last_status = now
            key = ord(read_key() or "\0")
        if key == ord("q"):
            break
        if key == ord("c") and teleop_mode and hand_mode:
            print("Calibration is for arm shape mode (a player without --hand)")
        elif key == ord("c") and calibrator is None:
            calibrator = TeleopCalibrator(tele, now) if teleop_mode else Calibrator(now)
        elif key == ord("c") and teleop_mode:
            calibrator = None
            print("Teleop calibration cancelled")
        if key == ord("x") and teleop_mode and calibrator is None and not hand_mode:
            tele.calib = None
            if os.path.exists(TELEOP_CALIB_PATH):
                os.remove(TELEOP_CALIB_PATH)
            print("Teleop calibration deleted - using the raw camera angles")
        if key == ord("f") and window:
            fullscreen = not fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    camera.stop()
    time.sleep(0.1)  # let the reading thread finish before closing the camera
    finder.close()
    cap.release()
    if window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
