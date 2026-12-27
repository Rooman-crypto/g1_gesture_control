"""
keepout.py - stops the arms before they hit the robot's own body. Pure maths,
no SDK.

Protected shapes (sizes in keepout.json, changed on the dashboard):
    head      a sphere            (torso frame)
    torso     a rounded box       (torso frame)
    back wall a flat wall behind the back: nothing goes behind it (torso frame)
    pelvis    a rounded box       (pelvis frame, the waist turns the torso on it)
    thighs    one capsule each, hip -> knee (pelvis frame, follow the legs). Off by default.
Points checked on each arm: the lower half of the upper arm and the whole
forearm with the hand, each with a margin around it (the arm's thickness).
The top of the upper arm sits next to the torso by design: not checked.

limit(): an arm pose that would put a point into a shape is cut back along
the way from the last safe pose, so the arm stops at the surface. When you
move along the body the next pose is partly free again, so the arm slides
along with you instead of freezing.

Sizes come from the G1 meshes (Unitree's MuJoCo model). A size can't be set
below the body's real size, and on the real robot head, torso and pelvis
can't be switched off.
"""

import json
import math
import os
import threading

from .events import event

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder
CONFIG_PATH = os.path.join(HERE, "keepout.json")

# --- G1 kinematics (the same table as the dashboard's robot figure) ---------
# Body 2..30 = motor 0..28: (parent body, position in the parent, rotation
# (quaternion w x y z) or None, joint axis). Body 1 = the pelvis, 16 = the torso.
BODIES = [
    (1, (0, 0.0645, -0.1027), None, "y"), (2, (0, 0.052, -0.0305), (0.9962, 0, -0.0873, 0), "x"),
    (3, (0.025, 0, -0.1241), None, "z"), (4, (-0.0783, 0.0021, -0.1773), (0.9962, 0, 0.0873, 0), "y"),
    (5, (0, -0.0001, -0.3), None, "y"), (6, (0, 0, -0.0176), None, "x"),
    (1, (0, -0.0645, -0.1027), None, "y"), (8, (0, -0.052, -0.0305), (0.9962, 0, -0.0873, 0), "x"),
    (9, (0.025, 0, -0.1241), None, "z"), (10, (-0.0783, -0.0021, -0.1773), (0.9962, 0, 0.0873, 0), "y"),
    (11, (0, 0.0001, -0.3), None, "y"), (12, (0, 0, -0.0176), None, "x"),
    (1, (0, 0, 0), None, "z"), (14, (-0.004, 0, 0.044), None, "x"), (15, (0, 0, 0), None, "y"),
    (16, (0.004, 0.1002, 0.2478), (0.9903, 0.1392, 0, -0.0001), "y"),
    (17, (0, 0.038, -0.0138), (0.9903, -0.1392, 0, 0), "x"),
    (18, (0, 0.0062, -0.1032), None, "z"), (19, (0.0158, 0, -0.0805), None, "y"),
    (20, (0.1, 0.0019, -0.01), None, "x"), (21, (0.038, 0, 0), None, "y"), (22, (0.046, 0, 0), None, "z"),
    (16, (0.004, -0.1002, 0.2478), (0.9903, -0.1392, 0, 0.0001), "y"),
    (24, (0, -0.038, -0.0138), (0.9903, 0.1392, 0, 0), "x"),
    (25, (0, -0.0062, -0.1032), None, "z"), (26, (0.0158, 0, -0.0805), None, "y"),
    (27, (0.1, -0.0019, -0.01), None, "x"), (28, (0.038, 0, 0), None, "y"), (29, (0.046, 0, 0), None, "z"),
]
TORSO = 16
ARM_FIRST = {"L": 17, "R": 24}
HAND_LENGTH = 0.16  # m: wrist (yaw joint) -> fingertips of the rubber hand
THIGHS = {"L": (3, 5), "R": (9, 11)}  # hip roll body -> knee body (the whole thigh)

I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def mat(a, b):
    return tuple(tuple(a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] for j in range(3))
                 for i in range(3))


def apply(m, v):
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def apply_t(m, v):  # transpose: world -> body
    return (m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2])


def quat_mat(q):
    w, x, y, z = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))


def axis_mat(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return ((1, 0, 0), (0, c, -s), (0, s, c))
    if axis == "y":
        return ((c, 0, s), (0, 1, 0), (-s, 0, c))
    return ((c, -s, 0), (s, c, 0), (0, 0, 1))


FIXED = {i + 2: (quat_mat(q) if q else None) for i, (_, _, q, _) in enumerate(BODIES)}


def chain(q_of, first, last, root_R=I3, root_p=(0.0, 0.0, 0.0), parent_of_first=None):
    """Positions and rotations of bodies first..last (a single chain, or a
    whole subtree in table order). q_of(body) = its joint angle."""
    R, p = {}, {}
    if parent_of_first is not None:
        R[parent_of_first], p[parent_of_first] = root_R, root_p
    for b in range(first, last + 1):
        parent, pos, _, axis = BODIES[b - 2]
        Rp, pp = R[parent], p[parent]
        off = apply(Rp, pos)
        p[b] = (pp[0] + off[0], pp[1] + off[1], pp[2] + off[2])
        Rb = mat(Rp, FIXED[b]) if FIXED[b] else Rp
        R[b] = mat(Rb, axis_mat(axis, q_of(b)))
    return R, p


def arm_points(side, arm7):
    """The checked points of one arm, in the torso frame: 3 on the lower half
    of the upper arm, 6 along the forearm and the hand."""
    first = ARM_FIRST[side]
    R, p = chain(lambda b: arm7[b - first], first, first + 6, parent_of_first=TORSO)
    yaw, elbow, wrist = p[first + 2], p[first + 3], p[first + 6]
    Rw = R[first + 6]
    tip = apply(Rw, (HAND_LENGTH, 0.0, 0.0))
    hand = (wrist[0] + tip[0], wrist[1] + tip[1], wrist[2] + tip[2])
    pts = [lerp(yaw, elbow, t) for t in (0.5, 0.75, 1.0)]
    pts += [lerp(elbow, hand, t) for t in (0.2, 0.4, 0.6, 0.8, 1.0)]
    return pts


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def body_frames(body15):
    """From the measured legs and waist (motors 0..14): where the torso is on
    the pelvis, and the thighs' ends (pelvis frame)."""
    q = list(body15) + [0.0] * (15 - len(body15))
    R, p = chain(lambda b: q[b - 2], 2, 16, parent_of_first=1)
    thighs = {s: (p[a], p[b]) for s, (a, b) in THIGHS.items()}
    return R[TORSO], p[TORSO], thighs


# --- the shapes -----------------------------------------------------------------
# Measured from the meshes: the torso (with the logo) and the pelvis as boxes,
# the head as a sphere; in metres, in their own frame.
TORSO_CENTER = (0.0075, 0.0, 0.1515)
PELVIS_CENTER = (0.0015, 0.0, -0.0745)
HEAD_CENTER = (0.008, 0.0, 0.384)
TORSO_BACK = -0.069   # x of the torso's back
CORNER = 0.035        # how round the boxes' edges are

# name: (default, lowest, highest) in metres. Lowest = the body itself (no margin).
SIZES = {
    "margin": (0.04, 0.02, 0.10),          # around each arm point: the arm's thickness
    "head_radius": (0.113, 0.103, 0.20),
    "torso_width": (0.236, 0.216, 0.40),
    "torso_depth": (0.173, 0.153, 0.30),
    "torso_height": (0.341, 0.321, 0.45),
    "pelvis_width": (0.156, 0.136, 0.30),
    "pelvis_depth": (0.139, 0.119, 0.25),
    "pelvis_height": (0.175, 0.155, 0.30),
    "back_wall_gap": (0.02, 0.0, 0.10),    # how far behind the torso's back
    "thigh_radius": (0.075, 0.067, 0.15),
}
SWITCHES = {  # name: default. Head, torso, pelvis can only be off in the sim.
    "head": True, "torso": True, "pelvis": True, "back_wall": True, "thighs": False,
}
ALWAYS_ON_ROBOT = ("head", "torso", "pelvis")


def defaults():
    return {**{k: v[0] for k, v in SIZES.items()}, **SWITCHES}


def clean(config, robot):
    """Only known settings, sizes inside their ranges; on the robot the body
    shapes stay on."""
    out = defaults()
    for k, v in (config or {}).items():
        if k in SIZES and isinstance(v, (int, float)) and math.isfinite(v):
            out[k] = min(max(float(v), SIZES[k][1]), SIZES[k][2])
        elif k in SWITCHES and isinstance(v, bool):
            out[k] = v
    if robot:
        for k in ALWAYS_ON_ROBOT:
            out[k] = True
    return out


def box_distance(pt, center, size):
    """Distance from a point to a rounded box (negative = inside)."""
    d = [abs(pt[i] - center[i]) - (size[i] / 2 - CORNER) for i in range(3)]
    outside = math.sqrt(sum(max(x, 0.0) ** 2 for x in d))
    return outside + min(max(d), 0.0) - CORNER


def segment_distance(pt, a, b):
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ap = (pt[0] - a[0], pt[1] - a[1], pt[2] - a[2])
    n = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2
    t = 0.0 if n == 0 else min(max((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / n, 0.0), 1.0)
    return math.dist(pt, (a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t))


class KeepOut:
    """limit() is called every control tick with the arm pose about to be sent."""

    def __init__(self, robot=False, path=CONFIG_PATH):
        self.robot = robot
        self.path = path
        self.lock = threading.Lock()
        self.config = clean(self.load(), robot)
        self.body = body_frames([0.0] * 15)
        self.last = None          # the last pose sent (14), always outside the shapes if it can be
        self.touching = {"L": None, "R": None}  # the shape each arm is held at, or None

    # --- settings ---

    def load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def set(self, changes):
        """New settings from the dashboard: checked, applied, saved."""
        with self.lock:
            self.config = clean({**self.config, **(changes or {})}, self.robot)
            config = dict(self.config)
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(config, fh, indent=1)
        except OSError:
            pass
        return config

    def reset(self):
        return self.set(defaults())

    def info(self):
        """For the dashboard: the settings, their ranges and the shapes' places."""
        with self.lock:
            config = dict(self.config)
        return {"config": config, "sizes": SIZES, "always_on": list(ALWAYS_ON_ROBOT) if self.robot else [],
                "torso_center": TORSO_CENTER, "pelvis_center": PELVIS_CENTER, "head_center": HEAD_CENTER,
                "torso_back": TORSO_BACK, "corner": CORNER, "hand_length": HAND_LENGTH}

    # --- checking ---

    def set_body(self, body15):
        """The measured legs and waist (motors 0..14), each tick or now and then."""
        self.body = body_frames(body15)

    def depth(self, side, arm7, config=None, first_hit=False):
        """How far the arm's deepest point is inside a shape (m, <= 0 = free),
        and that shape's name. first_hit: stop at the first point inside (the
        answer is then only "inside or not")."""
        c = config or self.config
        margin = c["margin"]
        R_t, p_t, thighs = self.body
        worst, name = -1.0, None
        torso_size = (c["torso_depth"], c["torso_width"], c["torso_height"])
        pelvis_size = (c["pelvis_depth"], c["pelvis_width"], c["pelvis_height"])
        wall = TORSO_BACK - c["back_wall_gap"]
        for pt in arm_points(side, arm7):
            hits = []
            if c["torso"]:
                hits.append((margin - box_distance(pt, TORSO_CENTER, torso_size), "torso"))
            if c["head"]:
                hits.append((margin - (math.dist(pt, HEAD_CENTER) - c["head_radius"]), "head"))
            if c["back_wall"]:
                hits.append((margin - (pt[0] - wall), "back wall"))
            if c["pelvis"] or c["thighs"]:
                v = apply(R_t, pt)
                pp = (v[0] + p_t[0], v[1] + p_t[1], v[2] + p_t[2])  # in the pelvis frame
                if c["pelvis"]:
                    hits.append((margin - box_distance(pp, PELVIS_CENTER, pelvis_size), "pelvis"))
                if c["thighs"]:
                    for s, (a, b) in thighs.items():
                        hits.append((margin - (segment_distance(pp, a, b) - c["thigh_radius"]),
                                     "left thigh" if s == "L" else "right thigh"))
            for d, n in hits:
                if d > worst:
                    worst, name = d, n
            if first_hit and worst > 0.0:
                break
        return worst, name

    def limit(self, pose14):
        """The pose to send: pose14, or as far towards it as the arms can go
        without entering a shape. Returns (pose, {side: shape or None})."""
        with self.lock:
            config = self.config
            if self.last is None:
                self.last = list(pose14)
            out = []
            for side, part in (("L", slice(0, 7)), ("R", slice(7, 14))):
                want, have = list(pose14[part]), self.last[part]
                d_want, shape = self.depth(side, want, config)
                if d_want <= 0.0:
                    out += want
                    self.touching[side] = None
                    continue
                d_have, _ = self.depth(side, have, config)
                if d_have > 0.0:  # already in (a shape got bigger, the legs moved): only outwards
                    if d_want <= d_have:
                        out += want
                        self.touching[side] = None  # moving out: not held back
                        continue
                    out += have
                else:  # free -> the furthest free point on the way
                    # one tick moves a joint a few mrad at most: 5 halvings are plenty
                    lo, hi = 0.0, 1.0
                    for _ in range(5):
                        mid = (lo + hi) / 2
                        between = [a + (b - a) * mid for a, b in zip(have, want)]
                        if self.depth(side, between, config, first_hit=True)[0] <= 0.0:
                            lo = mid
                        else:
                            hi = mid
                    out += [a + (b - a) * lo for a, b in zip(have, want)]
                self.touching[side] = shape
            self.last = out
            return list(out), dict(self.touching)

    def take_over(self, pose14):
        """Someone else had the arms (start, the robot's own controller)."""
        with self.lock:
            self.last = list(pose14)


class KeepOutReport:
    """Events when an arm is stopped by the keep-out zone; not again for the same
    arm within QUIET_SEC (sliding along the body touches and frees it constantly)."""
    QUIET_SEC = 2.0

    def __init__(self):
        self.last = {"L": -1e9, "R": -1e9}
        self.shapes = {"L": None, "R": None}

    def update(self, touching, now):
        for side, shape in touching.items():
            if shape and now - self.last[side] > self.QUIET_SEC:
                arm = "left" if side == "L" else "right"
                event(f"keep-out: {arm} arm stopped at the {shape}")
            if shape:
                self.last[side] = now
        self.shapes = dict(touching)
