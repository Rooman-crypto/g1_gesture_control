"""Teleoperation: follow the arm angles sent by camera.py teleop or the dashboard."""

import json
import math
import threading
import time
from collections import deque

from .events import event
from .sim_poses import REST_POSE
from .teleop import LIMITS

TELEOP_SPEED = 2.0    # rad/s: the fastest any arm joint may move (--speed changes it)
REPLAY_DELAY = 0.08   # s: your motion is replayed this much later than it arrives,
                      #   so the frames just after each moment are there too
REPLAY_SPREAD = 0.04  # s: each moment of the replay is a trend line through the frames
                      #   around it (this far either side, mostly): a steady position
                      #   AND a steady speed, instead of jumping from frame to frame
CLOCK_CREEP = 0.001   # s per s: how fast the camera clock match may drift (see on_message)
FOLLOW_SEC = 0.08     # the arm closes ~63% of a gap to the replayed angles in this time
ACCEL = 15.0          # rad/s^2: the arm speeds up and slows down at most this hard,
                      #   like a real arm: no sudden starts and stops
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
        self.vel = [0.0] * len(start_pose)      # how fast each joint moves now, rad/s
        self.targets = {"L": None, "R": None}  # [pitch, roll, yaw, elbow] or None
        self.seen = {"L": 0.0, "R": 0.0}        # when each arm's angles last came
        self.history = {"L": deque(), "R": deque()}  # (time, angles) of the last frames
        self.offset = None   # our clock - the camera's clock (+ the quickest delivery)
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
            now = time.monotonic()
            when = self._frame_time(data, now)
            for side, t in targets.items():
                if t is not None:  # an arm not tracked in this message keeps its last angles
                    fresh = self.targets[side] is not None and now - self.seen[side] < LOST_SEC
                    h = self.history[side]
                    if not fresh:
                        h.clear()
                    if not h or when > h[-1][0]:
                        h.append((when, t))
                    while h and h[0][0] < now - 0.5:
                        h.popleft()
                    self.targets[side] = t
                    self.seen[side] = now
            self.last_msg = now
            if not self.engaged:
                self.engaged = True
                event("teleop: arm angles arriving - the arms follow them")

    def _frame_time(self, data, now):
        """When the camera took this frame, on our clock. camera.py sends its
        own capture time "t": the camera works through frames unevenly, so
        arrival times would make your motion look jerky. The two clocks are
        matched by the quickest delivery seen (creeping, in case they drift).
        Without "t" (the dashboard): the arrival time."""
        t = data.get("t")
        if not isinstance(t, (int, float)) or not math.isfinite(t):
            return now
        if self.offset is not None:
            self.offset += CLOCK_CREEP * min(max(now - self.last_msg, 0.0), 1.0)
        if self.offset is None or now - t < self.offset:
            self.offset = now - t
        return t + self.offset

    def _target(self, side, now):
        """The angles this arm follows now, or None (not tracked for LOST_SEC)."""
        t = self.targets[side]
        return t if t is not None and now - self.seen[side] < LOST_SEC else None

    def _replay(self, side, now):
        """The angles to follow now and how fast they move: your motion replayed
        REPLAY_DELAY late, as a trend line through your frames around that
        moment, so the arm moves at the speed you moved, without each frame's
        jitter. Returns (None, None) for an arm not tracked."""
        t = self._target(side, now)
        if t is None:
            return None, None
        at = now - REPLAY_DELAY
        h = self.history[side]
        if len(h) < 2 or h[0][0] >= at:
            return list(h[0][1] if h else t), [0.0] * len(t)
        sw = swt = swtt = 0.0
        swq = [0.0] * len(t)
        swtq = [0.0] * len(t)
        for ti, q in h:
            x = ti - at
            w = math.exp(-0.5 * (x / REPLAY_SPREAD) ** 2)
            sw += w
            swt += w * x
            swtt += w * x * x
            for i, v in enumerate(q):
                swq[i] += w * v
                swtq[i] += w * x * v
        if sw < 1e-6:  # no frame near that moment (a gap): hold the latest
            return list(h[-1][1]), [0.0] * len(t)
        det = sw * swtt - swt * swt
        if det < 1e-12 * sw * sw:  # one frame only: no speed
            return [v / sw for v in swq], [0.0] * len(t)
        rate = [(sw * b - swt * a) / det for a, b in zip(swq, swtq)]
        angles = [(a - r * swt) / sw for a, r in zip(swq, rate)]
        if at > h[-1][0] + REPLAY_SPREAD:  # a frame is late: carry on its trend
            return list(h[-1][1]), [0.0] * len(t)  # only briefly, then hold
        return angles, rate

    def current_targets(self):
        """The angles we follow right now (for the log): {"L": [4] or None, "R": ...}."""
        with self.lock:
            now = time.monotonic()
            return {s: (list(t) if (t := self._target(s, now)) else None) for s in ("L", "R")}

    def take_over(self, pose, rest=None):
        """Start from this arm pose (someone else had the arms until now).
        rest: also make this the pose untracked arms go back to."""
        with self.lock:
            self.pose = list(pose)
            self.vel = [0.0] * len(self.pose)
            if rest is not None:
                self.rest = list(rest)
            self.last_step = None

    def hold(self, pose):
        """The keep-out zone cut the pose back: carry on from there, with no speed
        into the body (the joints it changed start again from rest)."""
        with self.lock:
            for i, (a, b) in enumerate(zip(self.pose, pose)):
                if a != b:
                    self.pose[i], self.vel[i] = b, 0.0

    def step(self, now):
        with self.lock:
            # dt capped at 2 control ticks: even after a stall the arms can't jump
            dt = 0.0 if self.last_step is None else min(now - self.last_step, 2 * self.control_dt)
            self.last_step = now
            mono = time.monotonic()
            fresh = mono - self.last_msg < LOST_SEC
            for side, offset in (("L", 0), ("R", 7)):
                target, rate = self._replay(side, mono)
                tracking = target is not None
                if tracking != self.tracking[side]:
                    self.tracking[side] = tracking
                    arm_name = "left" if side == "L" else "right"
                    event(f"{arm_name} arm: {'following you' if tracking else 'lost - back to rest'}")
                rest = self.rest[offset:offset + 7]
                goal = (target + rest[4:]) if tracking else rest  # wrists stay as at rest
                rate = (rate + [0.0] * 3) if tracking else [0.0] * 7
                top = self.speed if tracking else REST_SPEED
                part = slice(offset, offset + 7)
                self.pose[part], self.vel[part] = glide(self.pose[part], self.vel[part],
                                                        goal, rate, top, dt)
            at_rest = max(abs(a - b) for a, b in zip(self.pose, self.rest)) < 1e-3
            if self.engaged and not fresh and at_rest:
                self.engaged = False
                event("teleop: stopped, arms at rest")
            return list(self.pose)



def glide(q, v, goal, rate, top, dt):
    """One step of an arm's joints towards `goal` (which itself moves at
    `rate`): (new angles, new speeds). Moves along with your motion, closes
    any gap within ~FOLLOW_SEC, never faster than `top`, and speeds up and
    brakes at most ACCEL, braking in time to stop on the goal. The joints are
    held back together, by the same fraction, so the hand still heads
    straight for where it should be instead of curving."""
    if dt <= 0.0:
        return list(q), list(v)
    gaps = [gi - qi for qi, gi in zip(q, goal)]
    far = max(map(abs, gaps))
    # how fast the joint furthest away closes its gap and can still stop on
    # the goal; the others close theirs in the same time
    pace = min(1.0 / FOLLOW_SEC, math.sqrt(2.0 * ACCEL / far)) if far > 0.0 else 0.0
    want = [ri + pace * gap for ri, gap in zip(rate, gaps)]
    fastest = max(map(abs, want))
    if fastest > top:
        want = [w * top / fastest for w in want]
    change = [w - vi for w, vi in zip(want, v)]
    step = ACCEL * dt
    biggest = max(map(abs, change))
    if biggest > step:
        change = [c * step / biggest for c in change]
    new_q, new_v = [], []
    for qi, vi, ci, gi, ri in zip(q, v, change, goal, rate):
        vi += ci
        move = vi * dt
        gap = gi - qi
        if gap * move > 0 and abs(move) > abs(gap) and abs(ri) < 1e-9 and abs(vi) <= step:
            new_q.append(gi)  # arrived (no overshoot by rounding)
            new_v.append(0.0)
        else:
            new_q.append(qi + move)
            new_v.append(vi)
    return new_q, new_v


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
