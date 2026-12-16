"""Teleoperation: follow the arm angles sent by camera.py teleop or the dashboard."""

import json
import math
import threading
import time

from .events import event
from .sim_poses import REST_POSE
from .teleop import LIMITS, WRIST_LIMITS

TELEOP_SPEED = 2.0    # rad/s: the fastest any arm joint may move (--speed changes it)
FOLLOW_SEC = 0.1      # the arm covers ~63% of the remaining way in this time, so it
                      #   slows down smoothly near the target instead of stopping hard
                      #   (camera.py already smooths, adapting to how fast you move)
MAX_DQ = 3.0          # rad/s: the most joint speed we ever send along with a target
REST_SPEED = 0.8      # rad/s: speed when going back to rest
LOST_SEC = 0.5        # no angles for an arm for this long = tracking lost -> it goes to rest;
                      #   a shorter dropout (the camera missing an arm for a few frames)
                      #   just holds it where it was, instead of a twitch towards rest and back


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
        self.seen = {"L": 0.0, "R": 0.0}        # when each arm's angles last came
        self.last_msg = 0.0
        self.last_step = None
        self.tracking = {"L": False, "R": False}
        self.engaged = False

    def on_message(self, text):
        """text = JSON like {"L": [p, r, y, e] or null, "R": ...}; 7 values per
        arm = with wrist roll, pitch, yaw (else the wrists stay at rest)."""
        try:
            data = json.loads(text)
            targets = {s: (list(map(float, data[s]))[:7] if data.get(s) else None)
                       for s in ("L", "R")}
        except (ValueError, TypeError, KeyError, AttributeError):
            return
        for side, t in targets.items():  # never trust the network: check and clamp
            if t is not None:
                if len(t) not in (4, 7) or not all(math.isfinite(v) for v in t):
                    return
                targets[side] = [max(lo, min(hi, v))
                                 for v, (lo, hi) in zip(t, LIMITS[side] + WRIST_LIMITS)]
        with self.lock:
            now = time.monotonic()
            for side, t in targets.items():
                if t is not None:  # an arm not tracked in this message keeps its last angles
                    self.targets[side] = t
                    self.seen[side] = now
            self.last_msg = now
            if not self.engaged:
                self.engaged = True
                event("teleop: arm angles arriving - the arms follow them")

    def _target(self, side, now):
        """The angles this arm follows now, or None (not tracked for LOST_SEC)."""
        t = self.targets[side]
        return t if t is not None and now - self.seen[side] < LOST_SEC else None

    def current_targets(self):
        """The arm angles we follow right now (for the log): {"L": [4] or None, "R": ...}."""
        with self.lock:
            now = time.monotonic()
            return {s: (list(t[:4]) if (t := self._target(s, now)) else None) for s in ("L", "R")}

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
            mono = time.monotonic()
            fresh = mono - self.last_msg < LOST_SEC
            for side, offset in (("L", 0), ("R", 7)):
                target = self._target(side, mono)
                tracking = target is not None
                if tracking != self.tracking[side]:
                    self.tracking[side] = tracking
                    arm_name = "left" if side == "L" else "right"
                    event(f"{arm_name} arm: {'following you' if tracking else 'lost - back to rest'}")
                rest = self.rest[offset:offset + 7]
                if not tracking:
                    goal = rest
                elif len(target) == 7:
                    goal = target
                else:
                    goal = target + rest[4:]  # no wrist angles: wrists stay as at rest
                max_step = (self.speed if tracking else REST_SPEED) * dt
                follow = 1.0 - math.exp(-dt / FOLLOW_SEC) if tracking else 1.0
                for i in range(7):
                    q = self.pose[offset + i]
                    move = (goal[i] - q) * follow
                    self.pose[offset + i] = q + max(-max_step, min(max_step, move))
            at_rest = max(abs(a - b) for a, b in zip(self.pose, self.rest)) < 1e-3
            if self.engaged and not fresh and at_rest:
                self.engaged = False
                event("teleop: stopped, arms at rest")
            return list(self.pose)



class SpeedMeter:
    """The speed the arm targets move at (rad/s per joint), sent to the motors
    with the targets. Without it the motors' damping holds every move back, as
    if the arm were told to stop at each target."""

    def __init__(self):
        self.prev = None
        self.last = None

    def update(self, pose, now):
        dt = None if self.last is None else now - self.last
        dq = [0.0] * len(pose)
        if self.prev is not None and len(self.prev) == len(pose) and dt and dt > 0:
            dq = [max(-MAX_DQ, min(MAX_DQ, (a - b) / dt)) for a, b in zip(pose, self.prev)]
        self.prev, self.last = list(pose), now
        return dq
