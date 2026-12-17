"""Teleop calibration (press c in teleop mode): 3 poses whose robot angles we
know; for every joint we fit  robot angle = scale * measured angle + offset."""

import math
import statistics

from .teleop_classic import solve_angles, mirror, save_calibration, CALIB_PATH
from .vectors import unit, clamp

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
