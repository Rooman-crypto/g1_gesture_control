"""Teleoperation: follow the arm angles sent by camera.py teleop (sim and robot)."""

import json
import math
import threading
import time

from .sim_poses import REST_POSE
from .teleop import LIMITS

TELEOP_SPEED = 1.2    # rad/s: the fastest any arm joint may move (--speed changes it)
FOLLOW_SEC = 0.3      # the arm covers ~63% of the remaining way in this time, so it
                      #   slows down smoothly near the target instead of stopping hard
REST_SPEED = 0.8      # rad/s: speed when going back to rest
LOST_SEC = 0.5        # no angles for this long = tracking lost -> arms go to rest


class TeleopFollower:
    """Moves the arms towards the latest received angles, never faster than
    `speed` (rad/s). An arm that is not tracked (or no messages at all) goes
    slowly back to rest. `engaged` is True from the first message until the
    arms are back at rest after the last one."""

    def __init__(self, start_pose, control_dt, speed=TELEOP_SPEED, rest_pose=REST_POSE):
        self.speed = speed
        self.control_dt = control_dt  # time between two step() calls
        self.rest = list(rest_pose)   # where untracked arms go (14 values)
        self.lock = threading.Lock()
        self.pose = list(start_pose)
        self.targets = {"L": None, "R": None}  # [pitch, roll, yaw, elbow] or None
        self.last_msg = 0.0
        self.last_step = None
        self.tracking = {"L": False, "R": False}
        self.engaged = False

    def on_message(self, text):
        """text = JSON like {"L": [p, r, y, e] or null, "R": ...}"""
        try:
            data = json.loads(text)
            targets = {s: (list(map(float, data[s]))[:4] if data.get(s) else None)
                       for s in ("L", "R")}
        except (ValueError, TypeError, KeyError, AttributeError):
            return
        for side, t in targets.items():  # never trust the network: check and clamp
            if t is not None:
                if len(t) != 4 or not all(math.isfinite(v) for v in t):
                    return
                targets[side] = [max(lo, min(hi, v)) for v, (lo, hi) in zip(t, LIMITS[side])]
        with self.lock:
            self.targets = targets
            self.last_msg = time.monotonic()
            if not self.engaged:
                self.engaged = True
                print("teleop: the camera sends arm angles - copying your arms")

    def current_targets(self):
        """The angles we follow right now (for the log): {"L": [4] or None, "R": ...}."""
        with self.lock:
            fresh = time.monotonic() - self.last_msg < LOST_SEC
            return {s: (list(t) if fresh and t else None) for s, t in self.targets.items()}

    def take_over(self, pose, rest=None):
        """Start from this arm pose (someone else had the arms until now).
        rest: also make this the pose untracked arms go back to."""
        with self.lock:
            self.pose = list(pose)
            if rest is not None:
                self.rest = list(rest)
            self.last_step = None

    def step(self, now):
        with self.lock:
            # dt capped at 2 control ticks: even after a stall the arms can't jump
            dt = 0.0 if self.last_step is None else min(now - self.last_step, 2 * self.control_dt)
            self.last_step = now
            fresh = time.monotonic() - self.last_msg < LOST_SEC
            for side, offset in (("L", 0), ("R", 7)):
                target = self.targets[side] if fresh else None
                tracking = target is not None
                if tracking != self.tracking[side]:
                    self.tracking[side] = tracking
                    arm_name = "left" if side == "L" else "right"
                    print(f"{arm_name} arm: {'following you' if tracking else 'lost - back to rest'}")
                rest = self.rest[offset:offset + 7]
                goal = (target + rest[4:]) if tracking else rest  # wrists stay as at rest
                max_step = (self.speed if tracking else REST_SPEED) * dt
                follow = 1.0 - math.exp(-dt / FOLLOW_SEC) if tracking else 1.0
                for i in range(7):
                    q = self.pose[offset + i]
                    move = (goal[i] - q) * follow
                    self.pose[offset + i] = q + max(-max_step, min(max_step, move))
            at_rest = max(abs(a - b) for a, b in zip(self.pose, self.rest)) < 1e-3
            if self.engaged and not fresh and at_rest:
                self.engaged = False
                print("teleop: stopped, arms at rest - gestures work again")
            return list(self.pose)

