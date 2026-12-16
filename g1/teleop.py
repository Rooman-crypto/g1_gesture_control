"""
teleop.py - turns your 3D arm keypoints (MediaPipe world landmarks) into G1 arm
joint angles, for camera.py teleop. Pure math, no SDK.

How it works: from your shoulder, elbow and wrist we get two directions per arm,
the upper arm and the forearm, measured in a frame fixed to your chest (so
turning your body doesn't matter). Then we solve which G1 shoulder pitch / roll /
yaw and elbow angles point the robot's upper arm and forearm the same way.
The robot copies the SHAPE of your arm, not the exact hand position.

Frames (like the robot's): x forward, y to the left, z up.
G1 arm joint chain (read from the robot model):
    shoulder pitch  about y, with its axis tilted 16 deg about x (TILT)
    shoulder roll   about x       (left arm: + = out, right arm: - = out)
    shoulder yaw    about z       (twists the upper arm)
    elbow           about y       (+pi/2 = straight, 0 = bent 90 deg)
Wrists are not measured (a webcam can't see how they turn) and stay at 0.

Calibration (press c in teleop mode, 3 poses, saved in teleop_calibration.json):
a webcam measures arm angles a bit wrong, differently for every person and
camera position (e.g. straight arms often look slightly bent). We measure 3 poses
whose robot angles we know, and fit for every joint
    robot angle = scale * measured angle + offset.
"""

import json
import math
import os

from .landmarks import (VIS_MIN, NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
                        L_WRIST, R_WRIST, L_HIP, R_HIP)
from .vectors import sub, dot, cross, unit, rot_x, rot_y, rot_z, clamp, angle_diff

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder
CALIB_PATH = os.path.join(HERE, "teleop_calibration.json")

TILT = {"L": 0.2793, "R": -0.2793}  # shoulder pitch axis tilt (rad), from the G1 model
LIMITS = {  # (low, high) for pitch, roll, yaw, elbow, from the G1 model
    "L": [(-3.09, 2.67), (-1.59, 2.25), (-2.62, 2.62), (-1.05, 2.09)],
    "R": [(-3.09, 2.67), (-2.25, 1.59), (-2.62, 2.62), (-1.05, 2.09)],
}

# Smoothing adapts to how fast you move (a "One Euro" filter): a still arm is
# filtered hard (no jitter), a fast one hardly at all (no lag).
STILL_HZ = 1.0       # smoothing of a still arm: lower = steadier, more lag
SPEED_GAIN = 1.0     # how quickly smoothing fades as the arm speeds up (per rad/s)
SPEED_HZ = 1.0       # smoothing of the speed estimate itself
SIDEWAYS_HOLD = 0.3  # arm almost straight out sideways: pitch can't be measured,
                     #   so it is held (fully when the arm is exactly sideways)
STRAIGHT_HOLD = 0.35  # arm almost straight: yaw (twist) can't be measured, held

# --- G1 arm model ------------------------------------------------------------

def arm_directions(side, angles):
    """Forward kinematics: which way the robot's upper arm and forearm point
    for these (pitch, roll, yaw, elbow) angles. Used to check the maths."""
    p, r, y, e = angles
    a = TILT[side]

    def chain(v):  # elbow -> yaw -> roll -> tilted pitch, applied to a local vector
        v = rot_z(v, y)
        v = rot_x(v, r - a)
        v = rot_y(v, p)
        return rot_x(v, a)

    upper = chain((0.0, 0.0, -1.0))
    fore = chain(rot_y((1.0, 0.0, 0.0), e))
    return upper, fore


def solve_angles(side, upper, fore, prev=None):
    """Inverse of arm_directions: G1 angles that point the arm along `upper` and
    `fore` (unit vectors, body frame). `prev` = last angles, used where an angle
    can't be measured (arm straight out sideways, or arm straight)."""
    a = TILT[side]
    v = rot_x(upper, -a)  # undo the tilted pitch axis

    r_t = math.asin(clamp(v[1], -1.0, 1.0))  # roll, measured from the tilted frame
    p = math.atan2(-v[0], -v[2])
    if p > 2.0:
        p -= 2 * math.pi  # arm up and slightly back: use the -pi side (inside the limits)

    # Arm straight out sideways: pitch only spins the arm around itself -> hold it.
    if prev is not None:
        w = clamp(math.cos(r_t) / SIDEWAYS_HOLD, 0.0, 1.0)
        p = prev[0] + w * angle_diff(p, prev[0])

    # Elbow: from the angle between upper arm and forearm.
    bend = math.acos(clamp(dot(upper, fore), -1.0, 1.0))  # 0 = straight
    e = math.pi / 2 - bend

    # Yaw: where the forearm points once pitch and roll are undone.
    f = rot_x(fore, -a)
    f = rot_y(f, -p)
    f = rot_x(f, -r_t)
    y = math.atan2(f[1], f[0])
    w = clamp(math.sin(bend) / STRAIGHT_HOLD, 0.0, 1.0)  # straight arm: twist unknown
    y_prev = prev[2] if prev is not None else 0.0
    y = y_prev + w * angle_diff(y, y_prev)

    return [p, r_t + a, y, e]


def limit(side, angles):
    return [clamp(v, lo, hi) for v, (lo, hi) in zip(angles, LIMITS[side])]


def mirror(angles):
    """The same arm pose for the other side: roll and yaw change sign."""
    p, r, y, e = angles
    return [p, -r, -y, e]


# --- from MediaPipe to angles ---------------------------------------------------

def body_frame(world, vis):
    """Axes fixed to your chest, in MediaPipe's world coordinates:
    y = towards your left shoulder, z = up along your spine, x = forward."""
    ls, rs = world[L_SHOULDER], world[R_SHOULDER]
    y = unit(sub(ls, rs))
    if vis[L_HIP] > VIS_MIN and vis[R_HIP] > VIS_MIN:
        lh, rh = world[L_HIP], world[R_HIP]
        up = sub(((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2, (ls[2] + rs[2]) / 2),
                 ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2, (lh[2] + rh[2]) / 2))
    else:
        up = (0.0, -1.0, 0.0)  # hips not seen: use the camera's up (MediaPipe y is down)
    z = unit(sub(up, tuple(dot(up, y) * c for c in y)))
    x = cross(y, z)
    # Self-check: the nose is always in front of the shoulders. If "forward"
    # points the other way, flip it (protects against a mixed-up axis convention).
    mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2, (ls[2] + rs[2]) / 2)
    if dot(sub(world[NOSE], mid), x) < 0:
        x = (-x[0], -x[1], -x[2])
    return x, y, z


class Teleop:
    """Call update() every frame; returns {"L": [pitch, roll, yaw, elbow] or None,
    "R": ...} for the ROBOT's left and right arm. None = arm not seen (the
    player then moves that arm back to rest)."""

    def __init__(self, mirror_arms=False):
        self.mirror_arms = mirror_arms  # True: your left arm moves the robot's right arm
        self.smoothed = {"L": None, "R": None}  # measured angles, before calibration
        self.speed = {"L": None, "R": None}     # their smoothed speed, rad/s
        self.last_t = None
        self.calib = load_calibration()

    def update(self, lm, world, t):
        dt = 0.03 if self.last_t is None else max(t - self.last_t, 1e-3)
        self.last_t = t

        out = {"L": None, "R": None}
        if lm is None or world is None:
            self.smoothed = {"L": None, "R": None}
            return out
        vis = [p.visibility for p in lm]
        if vis[L_SHOULDER] < VIS_MIN or vis[R_SHOULDER] < VIS_MIN:
            self.smoothed = {"L": None, "R": None}
            return out

        pts = [(p.x, p.y, p.z) for p in world]
        frame = body_frame(pts, vis)

        def to_body(v):
            return tuple(dot(v, axis) for axis in frame)

        for side, (sh, el, wr) in (("L", (L_SHOULDER, L_ELBOW, L_WRIST)),
                                   ("R", (R_SHOULDER, R_ELBOW, R_WRIST))):
            if vis[el] < VIS_MIN or vis[wr] < VIS_MIN:
                self.smoothed[side] = None
                continue
            upper = unit(to_body(sub(pts[el], pts[sh])))
            fore = unit(to_body(sub(pts[wr], pts[el])))
            prev = self.smoothed[side]
            raw = limit(side, solve_angles(side, upper, fore, prev))
            if prev is None:
                new, self.speed[side] = raw, [0.0] * 4
            else:
                new, self.speed[side] = one_euro(prev, self.speed[side], raw, dt)
            self.smoothed[side] = new
            out[side] = limit(side, apply_calibration(self.calib, side, new))

        if self.mirror_arms:
            left = out["R"] and limit("L", mirror(out["R"]))
            right = out["L"] and limit("R", mirror(out["L"]))
            out = {"L": left, "R": right}
        return out

def smoothing_step(hz, dt):
    """How far to move towards a new reading this frame, for a cutoff of hz."""
    return 1.0 - math.exp(-2.0 * math.pi * hz * dt)


def one_euro(prev, speed, raw, dt):
    """One filter step for a list of angles: (new angles, new speeds).
    The faster an angle changes, the higher its cutoff, so the less lag."""
    out, out_speed = [], []
    for q, v, r in zip(prev, speed, raw):
        d = angle_diff(r, q)
        v = v + smoothing_step(SPEED_HZ, dt) * (d / dt - v)
        hz = STILL_HZ + SPEED_GAIN * abs(v)
        out.append(q + smoothing_step(hz, dt) * d)
        out_speed.append(v)
    return out, out_speed


def apply_calibration(calib, side, angles):
    if calib is None:
        return list(angles)
    return [s * v + o for v, (s, o) in zip(angles, calib[side])]


def load_calibration():
    try:
        with open(CALIB_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return {s: [[float(a), float(b)] for a, b in data[s]] for s in ("L", "R")}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_calibration(calib):
    with open(CALIB_PATH, "w", encoding="utf-8") as fh:
        json.dump(calib, fh, indent=1)
