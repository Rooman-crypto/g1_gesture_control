"""
hands.py - control the G1 with hand signs instead of the whole body.
Webcam -> MediaPipe Hands (one or both hands) -> a G1 gesture, sent to player.py.

    python hands.py              finds player.py on the local network by itself
    python hands.py --host IP    if it doesn't
    python hands.py --dry-run    only show what it sees, send nothing

One hand: thumbs up, peace sign, open palm, wave, point up, pinch, shaka, fist, horns.
Hold a thumbs-up briefly to make the robot wave.
Both hands at once make combos (two open palms = hug, two waves = clap, ...).
The full table is in g1/hands.py.

In the window: f = fullscreen, q = quit
"""

import argparse
import socket
import time

import cv2

from g1.detector import SEND_EVERY
from g1.discovery import PlayerAddress
from g1.gestures import DEFAULT_PORT
from g1.hands import (HandFinder, HandMotionDetector, ComboReader, SIDE_COLORS,
                      SIDE_MOTION_TO_G1_GESTURE, get_handedness, draw_landmarks, draw_status)
from g1.video import VideoSender
from g1.vision import LatestFrame, open_camera, put

WINDOW = "g1_gesture_control hands"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", help="IP of the computer running player.py "
                                       "(only needed if it isn't found by itself)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="UDP port of the player")
    parser.add_argument("--dry-run", action="store_true", help="do not send anything")
    parser.add_argument("--camera", type=int, default=0,
                        help="which camera to use (0 = first, 1 = second, ...)")
    parser.add_argument("--width", type=int, default=1280, help="camera image width")
    parser.add_argument("--height", type=int, default=720, help="camera image height")
    parser.add_argument("--fps", type=int, default=30, help="camera frames per second")
    parser.add_argument("--no-video", action="store_true",
                        help="don't send the window's picture to the player (for its dashboard)")
    return parser.parse_args()


def main():
    args = parse_args()
    player = None if args.dry_run else PlayerAddress(args.host, args.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video = None if args.no_video else VideoSender(sock)

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    if cap is None:
        print(f"Could not open camera {args.camera}")
        return
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fullscreen = False

    finder = HandFinder()
    camera = LatestFrame(cap)
    detectors = {"Left": HandMotionDetector(), "Right": HandMotionDetector()}
    combos = ComboReader()
    label = "none"   # what we tell the player: the last gesture, or "none"
    last_sent, last_sent_label = 0.0, None
    last_summary = None
    seen = 0
    while True:
        seen, frame = camera.read(seen)
        if frame is None:
            print("Camera stopped")
            break

        frame = cv2.flip(frame, 1)  # mirrored, like a selfie: MediaPipe's Left/Right then match you
        result, now_sec = finder.find(frame)

        hands = result.hand_landmarks or []
        motions = {}  # side -> sign, also while it is held
        fresh = {}    # side -> sign, only in the frame it was recognised
        status_lines = []
        for i, lm in enumerate(hands[:2]):
            side = get_handedness(result, i)
            col_main, col_tip = SIDE_COLORS[side]
            motion = detectors[side].update(lm, now_sec)
            draw_landmarks(frame, lm, col_main, col_tip, trail=detectors[side].history)
            motions[side] = motion
            fresh[side] = motion if detectors[side].last_fire_time == now_sec else None

            preview = motion or detectors[side].candidate or "idle"
            mapped = SIDE_MOTION_TO_G1_GESTURE.get(side, {}).get(motion) if motion else None
            line = f"{side} Hand: {preview}" + (f" -> {mapped}" if mapped else "")
            status_lines.append((line, col_tip))

        for side in ("Left", "Right"):
            if side not in motions:
                detectors[side].clear()

        g1_cmd = combos.update(fresh, now_sec)
        if g1_cmd:
            status_lines.append((f"CMD -> {g1_cmd}", (0, 255, 0)))
            label = g1_cmd
        elif not combos.pending and not any(motions.values()):
            label = "none"  # hands are idle: the same gesture can be played again

        # Keep telling the player the current label a few times a second (like
        # camera.py), so a lost message doesn't lose a gesture. The player plays
        # a gesture once when the label changes to it.
        address = None
        if player is not None:
            address, player_text = player.get()
        else:
            player_text = "dry run: sending nothing"
        if address and (label != last_sent_label or now_sec - last_sent >= SEND_EVERY):
            sock.sendto(label.encode("utf-8"), address)
            last_sent, last_sent_label = now_sec, label

        summary = " | ".join(text for text, _ in status_lines) if status_lines else "no hand"
        if summary != last_summary:
            print(summary)
            last_summary = summary

        draw_status(frame, status_lines)
        k = frame.shape[0] / 480
        put(frame, f"{player_text} | f = fullscreen, q = quit",
            (int(20 * k), frame.shape[0] - int(20 * k)), 0.55)
        cv2.imshow(WINDOW, frame)
        if video is not None:
            video.send(frame, address, now_sec)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    camera.stop()
    time.sleep(0.1)  # let the reading thread finish before closing the camera
    finder.close()
    sock.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
