"""
teleop.py - turns your 3D arm keypoints (MediaPipe world landmarks) into G1 arm
joint angles, for body_gestures.py --teleop. Pure math, no SDK.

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
"""

import math

# MediaPipe Pose keypoint numbers
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24

TILT = {"L": 0.2793, "R": -0.2793}  # shoulder pitch axis tilt (rad), from the G1 model
LIMITS = {  # (low, high) for pitch, roll, yaw, elbow, from the G1 model
    "L": [(-3.09, 2.67), (-1.59, 2.25), (-2.62, 2.62), (-1.05, 2.09)],
    "R": [(-3.09, 2.67), (-2.25, 1.59), (-2.62, 2.62), (-1.05, 2.09)],
}

VIS_MIN = 0.5        # shoulder, elbow and wrist must be at least this visible
SMOOTH_SEC = 0.08    # smoothing time: bigger = steadier but slower to follow
SIDEWAYS_HOLD = 0.3  # arm almost straight out sideways: pitch can't be measured,
                     #   so it is held (fully when the arm is exactly sideways)
STRAIGHT_HOLD = 0.35  # arm almost straight: yaw (twist) can't be measured, held


# --- small vector helpers (3-tuples) ----------------------------------------

def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    n = math.sqrt(dot(a, a)) or 1e-9
    return (a[0] / n, a[1] / n, a[2] / n)


def rot_x(v, a):
    c, s = math.cos(a), math.sin(a)
    return (v[0], c * v[1] - s * v[2], s * v[1] + c * v[2])


def rot_y(v, a):
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2])


def rot_z(v, a):
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def angle_diff(a, b):
    """a - b, wrapped to -pi..pi."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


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
        self.smoothed = {"L": None, "R": None}
        self.last_t = None

    def update(self, lm, world, t):
        dt = 0.03 if self.last_t is None else max(t - self.last_t, 1e-3)
        self.last_t = t
        k = 1.0 - math.exp(-dt / SMOOTH_SEC)  # smoothing step for this frame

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
                new = raw
            else:
                new = [q + k * angle_diff(r, q) for q, r in zip(prev, raw)]
            self.smoothed[side] = new
            out[side] = new

        if self.mirror_arms:
            left = out["R"] and limit("L", mirror(out["R"]))
            right = out["L"] and limit("R", mirror(out["L"]))
            out = {"L": left, "R": right}
        return out
