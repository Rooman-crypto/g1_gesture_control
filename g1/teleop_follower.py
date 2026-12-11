"""Teleoperation in the sim: follow the arm angles sent by camera.py teleop."""

import json
import math
import threading
import time

from .sim_poses import REST_POSE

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

    def __init__(self, start_pose, control_dt, speed=TELEOP_SPEED):
        self.speed = speed
        self.control_dt = control_dt  # time between two step() calls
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
        except (ValueError, TypeError, KeyError):
            return
        with self.lock:
            self.targets = targets
            self.last_msg = time.monotonic()
            if not self.engaged:
                self.engaged = True
                print("teleop: the camera sends arm angles - copying your arms")

    def take_over(self, pose):
        """Start from this arm pose (the gesture player had the arms until now)."""
        with self.lock:
            self.pose = list(pose)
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
                goal = (target + [0.0, 0.0, 0.0]) if tracking else REST_POSE[offset:offset + 7]
                max_step = (self.speed if tracking else REST_SPEED) * dt
                follow = 1.0 - math.exp(-dt / FOLLOW_SEC) if tracking else 1.0
                for i in range(7):
                    q = self.pose[offset + i]
                    move = (goal[i] - q) * follow
                    self.pose[offset + i] = q + max(-max_step, min(max_step, move))
            at_rest = max(abs(a - b) for a, b in zip(self.pose, REST_POSE)) < 1e-3
            if self.engaged and not fresh and at_rest:
                self.engaged = False
                print("teleop: stopped, arms at rest - gestures work again")
            return list(self.pose)

