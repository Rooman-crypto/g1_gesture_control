"""Where the player's gestures come from: the camera (UDP) or the terminal."""

import socket
import threading
import time

from .discovery import announce
from .events import event
from .gestures import NAME_BY_ID, TELEOP_PREFIX, VIDEO_PREFIX, to_gesture_name
from .health import Rate

PENDING_SEC = 3.0  # a gesture seen while busy is still played if the robot is free within this time

# The camera's last message, for the dashboard: when (time.monotonic()) and what;
# and how often it sends. jpeg: the newest picture of the camera window (bytes).
CAMERA = {"last": None, "what": None, "rate": Rate("camera"),
          "jpeg": None, "jpeg_time": None, "video_rate": Rate("camera video")}


class CameraTrigger:
    """Decides when a camera gesture is played.

    The camera keeps sending what it sees (a few times a second), including
    "none", "no person" and "release arm", which count as neutral.
      * A gesture is played once when it appears; holding it does not repeat it.
        To play it again, do something else (e.g. arms down) first.
      * If the robot is busy, the gesture waits up to PENDING_SEC and is played
        as soon as the robot is free, so it is not lost.
    """

    def __init__(self, player):
        self.player = player
        self.lock = threading.Lock()
        self.last = None      # last label from the camera
        self.pending = None   # (gesture, time seen) waiting to be played

    def on_label(self, label):
        with self.lock:
            if label == self.last:
                return  # same as before: nothing new
            self.last = label
            if label not in NAME_BY_ID.values() or label == "release arm":
                return  # neutral: ends the previous gesture, plays nothing
            if label not in self.player.available:
                if self.player.available:  # teleop-only players (sim, hanging) stay quiet
                    print(f"[camera] saw '{label}' (not enabled)")
                return
            print(f"[camera] saw '{label}'")
            self.pending = (label, time.time())

    def run(self):
        while True:
            with self.lock:
                if self.pending and time.time() - self.pending[1] > PENDING_SEC:
                    event(f"[camera] '{self.pending[0]}' waited too long, dropped")
                    self.pending = None
                if self.pending and not self.player.busy():
                    event("[camera] " + self.player.play(self.pending[0]))
                    self.pending = None
            time.sleep(0.02)


def udp_listener(player, port):
    """Gesture names go to the CameraTrigger; arm angles (teleop) go to
    player.on_teleop, if the player has it (only the sim does)."""
    trigger = CameraTrigger(player)
    threading.Thread(target=trigger.run, daemon=True).start()
    on_teleop = getattr(player, "on_teleop", None)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    print(f"Listening for the camera on UDP port {port}")
    warned = False
    while True:
        data, _ = sock.recvfrom(65535)
        if data.startswith(VIDEO_PREFIX):
            CAMERA["jpeg"] = data[len(VIDEO_PREFIX):]
            CAMERA["jpeg_time"] = time.monotonic()
            CAMERA["video_rate"].tick()
            continue
        text = data.decode("utf-8", "ignore")
        CAMERA["what"] = "arm angles" if text.startswith(TELEOP_PREFIX) else text.strip()[:40]
        CAMERA["last"] = time.monotonic()
        CAMERA["rate"].tick()
        if text.startswith(TELEOP_PREFIX):
            if on_teleop is not None:
                on_teleop(text[len(TELEOP_PREFIX):])
            elif not warned:
                print("Got arm angles, but this player has no teleop - ignored")
                warned = True
            continue
        trigger.on_label(to_gesture_name(text))


def terminal_input(player):
    print("Type a gesture name or id (or 'list'):", ", ".join(player.available))
    while True:
        try:
            text = input()
        except EOFError:
            return
        if text.strip() == "list":
            for gid, name in NAME_BY_ID.items():
                mark = "" if name in player.available else "   (not enabled)"
                print(f"  {gid:2d}  {name}{mark}")
            continue
        if text.strip():
            event(player.play(to_gesture_name(text)))


def start_inputs(player, port, hand=False):
    """hand: ask camera.py to read your arm in hand mode (the player's --hand)."""
    print("Teleop: " + ("hand mode (--hand) - camera.py puts the robot's hand where yours is"
                        if hand else "the robot copies your arm's shape"))
    threading.Thread(target=udp_listener, args=(player, port), daemon=True).start()
    threading.Thread(target=announce, kwargs={"mode": "hand" if hand else "shape"},
                     daemon=True).start()  # so the camera finds us
    if player.available:
        threading.Thread(target=terminal_input, args=(player,), daemon=True).start()
    else:
        print("Teleop only here (gestures play only on the standing robot): start camera.py teleop")
