"""
g1_player.py - plays arm gestures on the G1 with unitree_sdk2py.
Runs on the Linux computer (the SDK does not work on Windows).

Gestures come from:
  * body_gestures.py --sim  (UDP, gesture name as text), or
  * typing a gesture name or id in this terminal ('list' shows them).

Two modes:

  SIM    python3 g1_player.py
         Low level: sends joint targets on "rt/lowcmd" 500 times a second, using
         the keyframes in SIM_GESTURES below (the sim has no premade moves).
         For unitree_mujoco only (domain 1, lo).

  TELEOP python3 g1_player.py --teleop
         Sim only: the arms copy yours (camera: body_gestures.py --teleop).
         Speed-limited; arms that are not tracked go back to rest.

  ROBOT  python3 g1_player.py --robot enp2s0
         Uses Unitree's premade arm actions (G1ArmActionClient) on domain 0 and
         the given network interface. The robot's own controller keeps
         balancing while the arms move.

The low-level SIM mode is never used on the real robot: it would command every
motor, legs included, and take over from the balance controller.
"""

import argparse
import json
import math
import socket
import threading
import time

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

TELEOP_PREFIX = "T "  # UDP messages starting with this carry arm angles (JSON)

# Same ids as Unitree's G1 arm action list, so you can type a number too.
NAME_BY_ID = {
    0: "release arm", 1: "shake hand", 2: "high five", 3: "hug", 4: "high wave",
    5: "clap", 6: "face wave", 7: "left kiss", 8: "heart", 9: "right heart",
    10: "hands up", 11: "x-ray", 12: "right hand up", 13: "reject",
    14: "right kiss", 15: "two-hand kiss",
}

# ===========================================================================
# Shared: where gestures come from
# ===========================================================================


def to_gesture_name(text):
    text = text.strip().lower()
    if text.isdigit():
        return NAME_BY_ID.get(int(text), text)
    return text


PENDING_SEC = 3.0  # a gesture seen while busy is still played if the robot is free within this time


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
                print(f"[camera] saw '{label}' (not enabled)")
                return
            print(f"[camera] saw '{label}'")
            self.pending = (label, time.time())

    def run(self):
        while True:
            with self.lock:
                if self.pending and time.time() - self.pending[1] > PENDING_SEC:
                    print(f"[camera] '{self.pending[0]}' waited too long, dropped")
                    self.pending = None
                if self.pending and not self.player.busy():
                    print("[camera]", self.player.play(self.pending[0]))
                    self.pending = None
            time.sleep(0.02)


def udp_listener(player, port):
    trigger = CameraTrigger(player)
    threading.Thread(target=trigger.run, daemon=True).start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    print(f"Listening for gestures on UDP port {port}")
    warned = False
    while True:
        data, _ = sock.recvfrom(4096)
        text = data.decode("utf-8", "ignore")
        if text.startswith(TELEOP_PREFIX):
            if not warned:
                print("Got arm angles - start the player with --teleop for teleoperation")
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
            print(player.play(to_gesture_name(text)))


def start_inputs(player, port):
    threading.Thread(target=udp_listener, args=(player, port), daemon=True).start()
    threading.Thread(target=terminal_input, args=(player,), daemon=True).start()


# ===========================================================================
# SIM mode: low-level joint commands (unitree_mujoco only)
# ===========================================================================

NUM_MOTORS = 29
ARM_START = 15          # motor index of left_shoulder_pitch; 15..28 are the arms
CONTROL_DT = 0.002      # 500 Hz, like Unitree's examples
START_SECONDS = 2.0     # time to move the arms to rest at startup

# Stiffness (kp) and damping (kd) per motor, from Unitree's g1_low_level_example.
KP = [60, 60, 60, 100, 40, 40,   # left leg
      60, 60, 60, 100, 40, 40,   # right leg
      60, 40, 40,                # waist
      40, 40, 40, 40, 40, 40, 40,  # left arm
      40, 40, 40, 40, 40, 40, 40]  # right arm
KD = [1, 1, 1, 2, 1, 1,
      1, 1, 1, 2, 1, 1,
      1, 1, 1,
      1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1]

# --- Arm keyframes for the sim ----------------------------------------------
# Each gesture is a list of keyframes: (seconds to get there, 14 arm angles).
# The 14 angles are in SDK motor order (motors 15..28), left arm then right arm:
#     shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist yaw
# Joint directions on the G1 (radians):
#     shoulder pitch  negative = arm swings forward / up, positive = backwards
#     shoulder roll   left arm: + = out to the side.  right arm: - = out to the side
#     elbow           0 = bent 90 degrees, +1.57 = straight, negative = bent more


def arm(pitch=0.0, roll=0.0, yaw=0.0, elbow=0.0, w_roll=0.0, w_pitch=0.0, w_yaw=0.0):
    return [pitch, roll, yaw, elbow, w_roll, w_pitch, w_yaw]


def mirror(a):
    """The same arm pose for the other side (roll and yaw change sign)."""
    p, r, y, e, wr, wp, wy = a
    return [p, -r, -y, e, -wr, wp, -wy]


def pose(left, right):
    return left + right


# Basic arm positions, written for the LEFT arm; use mirror() for the right one.
REST = arm(pitch=0.25, roll=0.2, elbow=1.1)              # hanging relaxed by the side
UP = arm(pitch=-2.8, roll=0.7, elbow=1.4)                # up over the head, a bit open (V)
OPEN = arm(pitch=-1.2, roll=0.9, elbow=0.9)              # reaching forward and wide
FIVE = arm(pitch=-0.4, roll=1.2, yaw=1.4, elbow=0.0)     # hand beside the head, palm forward
WAVE_A = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=-0.3)  # high, forearm towards the head
WAVE_B = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=0.5)   # ... and leaning outwards

REST_POSE = pose(REST, mirror(REST))


def hold(p, seconds=2.0):
    """Go to pose p, hold it, go back to rest."""
    return [(1.5, p), (seconds, p), (1.5, REST_POSE)]


SIM_GESTURES = {
    "release arm": [(1.5, REST_POSE)],
    "hands up": hold(pose(UP, mirror(UP))),
    "right hand up": hold(pose(REST, mirror(UP))),
    "hug": hold(pose(OPEN, mirror(OPEN))),
    "high five": hold(pose(REST, mirror(FIVE))),
    "high wave": [(1.5, pose(REST, mirror(WAVE_A)))]
    + [(0.4, pose(REST, mirror(w))) for w in (WAVE_B, WAVE_A) * 2 + (WAVE_B,)]
    + [(1.5, REST_POSE)],
}


def smooth(t):
    """0..1 -> 0..1 with a gentle start and stop (no jerks)."""
    return 0.5 - 0.5 * math.cos(math.pi * t)


class GesturePlayer:
    """Turns a list of keyframes into arm joint targets over time.
    New gestures are ignored while one is playing."""

    def __init__(self, start_pose):
        self.available = list(SIM_GESTURES)
        self.lock = threading.Lock()
        self.pose = list(start_pose)  # current arm target (14 values)
        self.keys = [(START_SECONDS, REST_POSE)]
        self.from_pose = list(start_pose)
        self.key_start = None
        self.name = "startup"

    def busy(self):
        with self.lock:
            return bool(self.keys)

    def play(self, name):
        """Start a gesture. Returns a message saying what happened."""
        with self.lock:
            if self.keys:
                return f"busy with '{self.name}', ignored '{name}'"
            if name not in SIM_GESTURES:
                return f"'{name}' is not available in the sim (yet)"
            self.keys = list(SIM_GESTURES[name])
            self.from_pose = list(self.pose)
            self.key_start = None
            self.name = name
            return f"playing '{name}'"

    def step(self, now):
        """Return the arm target for time `now` (seconds)."""
        with self.lock:
            if not self.keys:
                return self.pose
            if self.key_start is None:
                self.key_start = now
            seconds, target = self.keys[0]
            t = min((now - self.key_start) / seconds, 1.0)
            s = smooth(t)
            self.pose = [a + (b - a) * s for a, b in zip(self.from_pose, target)]
            if t >= 1.0:  # this keyframe is done, go to the next one
                self.keys.pop(0)
                self.from_pose = list(target)
                self.key_start = now
                if not self.keys:
                    print(f"done: '{self.name}'")
            return self.pose


# --- Teleoperation: follow the arm angles sent by body_gestures.py --teleop ----

TELEOP_SPEED = 1.2    # rad/s: the fastest any arm joint may move (--speed changes it)
FOLLOW_SEC = 0.3      # the arm covers ~63% of the remaining way in this time, so it
                      #   slows down smoothly near the target instead of stopping hard
REST_SPEED = 0.8      # rad/s: speed when going back to rest
LOST_SEC = 0.5        # no angles for this long = tracking lost -> arms go to rest


class TeleopFollower:
    """Moves the arms towards the latest received angles, never faster than
    `speed` (rad/s). An arm that is not tracked (or no messages at all) goes
    slowly back to rest."""

    def __init__(self, start_pose, speed=TELEOP_SPEED):
        self.speed = speed
        self.lock = threading.Lock()
        self.pose = list(start_pose)
        self.targets = {"L": None, "R": None}  # [pitch, roll, yaw, elbow] or None
        self.last_msg = 0.0
        self.last_step = None
        self.tracking = {"L": False, "R": False}

    def on_message(self, text):
        """text = JSON like {"L": [p, r, y, e] or null, "R": ...}"""
        try:
            data = json.loads(text)
            targets = {s: (list(map(float, data[s]))[:4] if data.get(s) else None)
                       for s in ("L", "R")}
        except (ValueError, TypeError, KeyError):
            return
        with self.lock:
            self.targets = targets
            self.last_msg = time.monotonic()

    def step(self, now):
        with self.lock:
            # dt capped at 2 control ticks: even after a stall the arms can't jump
            dt = 0.0 if self.last_step is None else min(now - self.last_step, 2 * CONTROL_DT)
            self.last_step = now
            fresh = time.monotonic() - self.last_msg < LOST_SEC
            for side, offset in (("L", 0), ("R", 7)):
                target = self.targets[side] if fresh else None
                tracking = target is not None
                if tracking != self.tracking[side]:
                    self.tracking[side] = tracking
                    arm_name = "left" if side == "L" else "right"
                    print(f"{arm_name} arm: {'following you' if tracking else 'lost - back to rest'}")
                goal = (target + [0.0, 0.0, 0.0]) if tracking else REST_POSE[offset:offset + 7]
                max_step = (self.speed if tracking else REST_SPEED) * dt
                follow = 1.0 - math.exp(-dt / FOLLOW_SEC) if tracking else 1.0
                for i in range(7):
                    q = self.pose[offset + i]
                    move = (goal[i] - q) * follow
                    self.pose[offset + i] = q + max(-max_step, min(max_step, move))
            return list(self.pose)


def teleop_listener(follower, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    print(f"Teleop: listening for arm angles on UDP port {port}")
    warned = False
    while True:
        data, _ = sock.recvfrom(4096)
        text = data.decode("utf-8", "ignore")
        if text.startswith(TELEOP_PREFIX):
            follower.on_message(text[len(TELEOP_PREFIX):])
        elif not warned:
            print("Got a gesture name - start the camera with --teleop for teleoperation")
            warned = True


def run_sim(args):
    ChannelFactoryInitialize(args.domain, args.iface)

    # Read the robot state once, to know where the joints are right now.
    state = {}

    def on_state(msg):
        state["msg"] = msg

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()

    print("Waiting for rt/lowstate (is unitree_mujoco running?) ...")
    t0 = time.time()
    while "msg" not in state and time.time() - t0 < 5.0:
        time.sleep(0.05)
    if "msg" in state:
        msg = state["msg"]
        start_q = [msg.motor_state[i].q for i in range(NUM_MOTORS)]
        mode_machine = msg.mode_machine
        print("Got robot state.")
    else:
        print("No robot state received - starting from zero pose.")
        start_q = [0.0] * NUM_MOTORS
        mode_machine = 0

    if args.teleop:
        player = TeleopFollower(start_q[ARM_START:], args.speed)
        threading.Thread(target=teleop_listener, args=(player, args.port), daemon=True).start()
    else:
        player = GesturePlayer(start_q[ARM_START:])
        start_inputs(player, args.port)

    cmd = unitree_hg_msg_dds__LowCmd_()
    crc = CRC()
    legs_and_waist = start_q[:ARM_START]  # hold legs and waist where they are

    next_tick = time.perf_counter()
    while True:
        arms = player.step(time.perf_counter())
        targets = legs_and_waist + list(arms)

        cmd.mode_pr = 0  # PR mode: pitch/roll ankle control, as in the examples
        cmd.mode_machine = mode_machine
        for i in range(NUM_MOTORS):
            m = cmd.motor_cmd[i]
            m.mode = 1  # 1 = motor enabled
            m.q = targets[i]
            m.dq = 0.0
            m.tau = 0.0
            m.kp = KP[i]
            m.kd = KD[i]
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

        next_tick += CONTROL_DT
        time.sleep(max(0.0, next_tick - time.perf_counter()))


# ===========================================================================
# ROBOT mode: Unitree's premade arm actions (G1ArmActionClient)
# ===========================================================================

# Start with the same gestures as in the sim; --all enables every action.
ROBOT_DEFAULT = ["release arm", "hands up", "right hand up", "hug", "high five", "high wave"]

# Actions that stay in their pose: the example holds them 2 s, then releases the arm.
# The others (waves, clap, kisses) go back on their own.
HOLD_ACTIONS = {"shake hand", "high five", "hug", "heart", "right heart",
                "hands up", "x-ray", "right hand up", "reject"}
HOLD_SECONDS = 2.0
SETTLE_SECONDS = 2.0  # pause after each action before accepting the next one


class ActionPlayer:
    """Plays one premade action at a time; ignores new ones while busy."""

    def __init__(self, client, available):
        self.client = client
        self.available = available
        self.lock = threading.Lock()
        self.name = None

    def busy(self):
        with self.lock:
            return self.name is not None

    def play(self, name):
        with self.lock:
            if self.name is not None:
                return f"busy with '{self.name}', ignored '{name}'"
            if name not in self.available:
                return f"'{name}' is not enabled (use --all)"
            if action_map.get(name) is None:
                return f"'{name}' is not in the SDK's action_map"
            self.name = name
        threading.Thread(target=self._run, args=(name,), daemon=True).start()
        return f"playing '{name}'"

    def _run(self, name):
        try:
            code = self.client.ExecuteAction(action_map.get(name))
            print(f"'{name}': robot answered {code} (0 = ok)")
            if name in HOLD_ACTIONS and code == 0:
                time.sleep(HOLD_SECONDS)
                self.client.ExecuteAction(action_map.get("release arm"))
            time.sleep(SETTLE_SECONDS)
        finally:
            with self.lock:
                self.name = None
            print(f"done: '{name}'")


def run_robot(args):
    print("WARNING: REAL ROBOT. Make sure there are no obstacles around the robot,")
    print("and someone holds the remote, ready to stop it.")
    input("Press Enter to continue, Ctrl+C to cancel...")

    ChannelFactoryInitialize(0, args.robot)

    client = G1ArmActionClient()
    client.SetTimeout(10.0)
    client.Init()

    available = list(NAME_BY_ID.values()) if args.all else ROBOT_DEFAULT
    player = ActionPlayer(client, available)
    start_inputs(player, args.port)
    while True:
        time.sleep(1)


# ===========================================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", metavar="IFACE",
                        help="use the REAL robot through this network interface (e.g. enp2s0)")
    parser.add_argument("--all", action="store_true",
                        help="robot mode: enable all 16 actions, not just the basic ones")
    parser.add_argument("--teleop", action="store_true",
                        help="sim mode: copy your arms (camera: body_gestures.py --teleop)")
    parser.add_argument("--speed", type=float, default=TELEOP_SPEED,
                        help=f"teleop: fastest arm joint speed in rad/s (default {TELEOP_SPEED})")
    parser.add_argument("--iface", default="lo", help="sim mode: network interface (default lo)")
    parser.add_argument("--domain", type=int, default=1, help="sim mode: DDS domain id (default 1)")
    parser.add_argument("--port", type=int, default=9870, help="UDP port to listen on")
    args = parser.parse_args()

    try:
        if args.robot and args.teleop:
            parser.error("teleoperation of the real robot is not ready yet - sim only")
        if args.robot:
            run_robot(args)
        else:
            if args.domain == 0:
                parser.error("domain 0 is the real robot - use --robot IFACE instead")
            run_sim(args)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
