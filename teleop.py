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

Calibration (press c in teleop mode, 3 poses, saved in teleop_calibration.json):
a webcam measures arm angles a bit wrong, differently for every person and
camera position (e.g. straight arms often look slightly bent). We measure 3 poses
whose robot angles we know, and fit for every joint
    robot angle = scale * measured angle + offset.
"""

import json
import math
import os
import statistics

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
SMOOTH_SEC = 0.2     # smoothing time: bigger = steadier but slower to follow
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
        self.smoothed = {"L": None, "R": None}  # measured angles, before calibration
        self.last_t = None
        self.calib = load_calibration()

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
            out[side] = limit(side, apply_calibration(self.calib, side, new))

        if self.mirror_arms:
            left = out["R"] and limit("L", mirror(out["R"]))
            right = out["L"] and limit("R", mirror(out["L"]))
            out = {"L": left, "R": right}
        return out


# --- calibration ----------------------------------------------------------------

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "teleop_calibration.json")
READY_SEC = 3.0   # countdown before each pose
HOLD_SEC = 1.5    # how long each pose is measured
SCALE_RANGE = (0.5, 2.5)  # a fitted scale outside this is surely a bad measurement
JOINTS = ("pitch", "roll", "yaw", "elbow")

# The 3 poses: (name, instruction, upper arm and forearm direction per arm).
# Directions in the body frame: x forward, y left, z up.
POSES = [
    ("rest", "Arms straight down at your sides",
     {"L": ((0, 0, -1), (0, 0, -1)), "R": ((0, 0, -1), (0, 0, -1))}),
    ("forward", "Both arms straight forward",
     {"L": ((1, 0, 0), (1, 0, 0)), "R": ((1, 0, 0), (1, 0, 0))}),
    ("goalpost", "Upper arms out sideways, forearms straight up",
     {"L": ((0, 1, 0), (0, 0, 1)), "R": ((0, -1, 0), (0, 0, 1))}),
]
# Which poses say something about each joint. Pitch can't be measured with the
# arm sideways (goalpost). Yaw is not calibrated: it is only defined with a bent
# elbow, and then its value depends on the (held) pitch, so one pose can't fix it.
USE = {"pitch": ("rest", "forward"), "roll": ("rest", "forward", "goalpost"),
       "yaw": (), "elbow": ("rest", "forward", "goalpost")}
MIN_SAMPLES = 10  # frames an arm must be seen during a pose to measure it


def ideal_angles(side, pose_name):
    """The robot angles that match a calibration pose exactly."""
    upper, fore = dict((n, d) for n, _, d in POSES)[pose_name][side]
    p, r, y, e = solve_angles(side, unit(upper), unit(fore))
    if pose_name == "goalpost":
        p = 0.0  # undefined there (not used); keeps the numbers tidy
    return [p, r, y, e]


def fit_line(measured, target):
    """scale, offset with target = scale * measured + offset (least squares).
    Poses too close together can't give a scale: then offset only."""
    n = len(measured)
    mm, mt = sum(measured) / n, sum(target) / n
    var = sum((m - mm) ** 2 for m in measured)
    scale = 1.0
    if n >= 2 and var / n > 0.3 ** 2 / 4:  # poses at least ~0.3 rad apart
        scale = sum((m - mm) * (t - mt) for m, t in zip(measured, target)) / var
        scale = clamp(scale, *SCALE_RANGE)
    return scale, mt - scale * mm


def make_calibration(measured):
    """measured = {pose_name: {"L": angles or None, "R": ...}} -> calibration
    dict {"L": [[scale, offset] x 4], "R": ...}. An arm that wasn't seen in a
    pose uses the other arm's measurement there (mirrored)."""
    def get(name, side):
        a = measured[name].get(side)
        if a is None:
            other = measured[name].get("R" if side == "L" else "L")
            a = None if other is None else mirror(other)
        return a

    calib = {}
    for side in ("L", "R"):
        calib[side] = []
        for j, joint in enumerate(JOINTS):
            names = [n for n in USE[joint] if get(n, side) is not None]
            if not names:
                calib[side].append([1.0, 0.0])
                continue
            m = [get(n, side)[j] for n in names]
            t = [ideal_angles(side, n)[j] for n in names]
            calib[side].append(list(fit_line(m, t)))
    return calib


def describe(calib):
    """One line per arm for the terminal, e.g. 'pitch x1.10 +5deg'."""
    return [f"  {side}: " + ", ".join(f"{j} x{s:.2f} {math.degrees(o):+.0f}deg"
                                      for j, (s, o) in zip(JOINTS, calib[side]))
            for side in ("L", "R")]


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


def check_pose(pose_name, side, a):
    """Rough check that the person really did the pose (loose: the camera is
    allowed to be quite wrong, that's what we calibrate). Problem text or None."""
    p, r, y, e = (math.degrees(v) for v in a)
    out = r if side == "L" else -r  # + = arm out to the side
    arm = "left" if side == "L" else "right"
    if pose_name == "rest" and (abs(p) > 50 or out > 50):
        return f"{arm} arm not down (pitch {p:+.0f}, out {out:+.0f} deg)"
    if pose_name == "forward" and not -150 < p < -30:
        return f"{arm} arm not forward (pitch {p:+.0f} deg, should be about -90)"
    if pose_name == "goalpost" and out < 40:
        return f"{arm} upper arm not out sideways (out {out:+.0f} deg, should be about 90)"
    if pose_name == "goalpost" and e > 60:
        return f"{arm} elbow not bent (elbow {e:+.0f} deg, should be about 0)"
    return None


class TeleopCalibrator:
    """Guides you through the 3 POSES and gives `tele` a new calibration.
    Call update() every frame, after tele.update(); returns the text to show."""

    def __init__(self, tele, t):
        self.tele = tele
        self.step = 0
        self.step_start = t
        self.samples = []
        self.measured = {}
        self.message = ""
        self.done = False

    def update(self, t):
        name, instruction, _ = POSES[self.step]
        elapsed = t - self.step_start
        head = f"TELEOP CALIBRATION {self.step + 1}/{len(POSES)}: {instruction}"
        if elapsed < READY_SEC:
            again = f"  [{self.message}]" if self.message else ""
            return f"{head}  ({math.ceil(READY_SEC - elapsed)}){again}"
        sm = self.tele.smoothed  # one arm out of the picture is fine
        self.samples.append(tuple(None if sm[s] is None else list(sm[s]) for s in ("L", "R")))
        if elapsed < READY_SEC + HOLD_SEC:
            return f"{head}  - hold still..."

        problem = self.finish_step(name)
        self.message = problem or ""
        if problem:
            print("Teleop calibration:", problem)
        else:
            self.step += 1
        self.samples = []
        self.step_start = t
        if self.step == len(POSES):
            calib = make_calibration(self.measured)
            save_calibration(calib)
            self.tele.calib = calib
            self.done = True
            print(f"Teleop calibration saved to {CALIB_PATH}:")
            for line in describe(calib):
                print(line)
        return f"TELEOP CALIBRATION: {problem}" if problem else "TELEOP CALIBRATION: ok"

    def finish_step(self, name):
        result = {}
        for i, side in enumerate(("L", "R")):
            seen = [s[i] for s in self.samples if s[i] is not None]
            if len(seen) < MIN_SAMPLES:
                result[side] = None
                continue
            a = [statistics.median(v[j] for v in seen) for j in range(4)]
            problem = check_pose(name, side, a)
            if problem:
                return problem + ", again"
            result[side] = a
        if result["L"] is None and result["R"] is None:
            return "could not see your arms (shoulder, elbow and wrist), again"
        print(f"Teleop calibration, {name}: " + " | ".join(
            f"{side} " + ("not seen" if a is None else
                          " ".join(f"{math.degrees(v):+.0f}" for v in a))
            for side, a in result.items()) + "  (pitch roll yaw elbow, deg)")
        self.measured[name] = result
        return None
