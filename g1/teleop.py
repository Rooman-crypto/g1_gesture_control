"""
teleop.py - turns your 3D arm keypoints (MediaPipe world landmarks) into G1 arm
joint angles, for camera.py teleop. Pure math, no SDK.

Used only when the player is started with --hand (camera.py then reads your
arm in hand mode). The default reading is teleop_classic.py.

How it works: from your shoulder, elbow and wrist we get two directions per arm,
the upper arm and the forearm, measured in a frame fixed to your chest (so
turning your body doesn't matter). Then we solve which G1 shoulder pitch / roll /
yaw and elbow angles point the robot's upper arm and forearm the same way.
The robot copies the SHAPE of your arm, not the exact hand position.

Depth: a webcam can't measure how far a point is from it; MediaPipe guesses,
and usually guesses too little (an elbow bent towards the camera looks almost
straight). But your upper arm and forearm never change length. We learn their
lengths (the longest they were seen, slowly forgotten), and from how long each
looks across the picture we work out how far it must reach towards or away
from the camera. MediaPipe only has to say which way - that it gets right.

Hand mode (the player's --hand): the robot's hand goes where YOUR
hand is instead. Your hand's position from the middle of your chest is scaled
by (robot arm length / your arm length) - sideways, between your shoulders,
shoulder-to-shoulder instead - and we work out where the robot's
elbow must be to reach it (the elbow swings around the same side as yours).
From the elbow and hand we get the arm directions, and the same solver as above
turns them into angles. Better for two-handed work: hands together = hands
together. The calibration (made for arm shapes) isn't used in hand mode.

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
from .vectors import sub, dot, cross, unit, rot_x, rot_y, rot_z, clamp, angle_diff, arm_diff

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder
CALIB_PATH = os.path.join(HERE, "teleop_calibration.json")

TILT = {"L": 0.2793, "R": -0.2793}  # shoulder pitch axis tilt (rad), from the G1 model
LIMITS = {  # (low, high) for pitch, roll, yaw, elbow, from the G1 model
    "L": [(-3.09, 2.67), (-1.59, 2.25), (-2.62, 2.62), (-1.05, 2.09)],
    "R": [(-3.09, 2.67), (-2.25, 1.59), (-2.62, 2.62), (-1.05, 2.09)],
}
VIS_GOOD = 0.9      # keypoints seen at least this surely are fully trusted; less
                    #   sure ones (e.g. half hidden) move the arm less, down to VIS_MIN

# G1 arm sizes (m), from the robot model: shoulder (roll joint) -> elbow -> wrist.
ROBOT_UPPER = 0.185
ROBOT_FORE = 0.14
ROBOT_SHOULDER_Y = 0.138  # shoulder joints from the middle of the chest, sideways

BONE_GROW_SEC = 3.0       # a learned arm part length grows to a longer measurement this fast
BONE_FORGET = 0.02        # ... and shrinks by this much per second (a new person in view)
DEPTH_SIGN_M = 0.02       # MediaPipe depth differences below this: unsure if towards or away
DEPTH_KEEP_M = 0.05       # an arm part reaching this far towards / away from the camera
                          #   keeps that direction ...
DEPTH_SURE_M = 0.10       # ... unless MediaPipe says the other way by at least this much
                          #   (its unsure flips made the forearm jump towards <-> away)
BODY_HZ = 1.0             # your chest's direction is smoothed this much: it turns slowly,
                          #   but its depth noise made both arms twitch
DEPTH_MARGIN = 0.06       # an arm part looking at least 94% of its length across the
                          #   picture counts as flat to the camera: a slightly too long
                          #   learned length would otherwise bend a straight arm

# Smoothing adapts to how fast you move (a "One Euro" filter): a still arm is
# filtered hard (no jitter), a fast one hardly at all (no lag).
STILL_HZ = 0.8       # smoothing of a still arm: lower = steadier, more lag
SPEED_GAIN = 0.5     # how quickly smoothing fades as the arm speeds up (per rad/s)
SPEED_HZ = 1.0       # smoothing of the speed estimate itself
SIDEWAYS_HOLD = 0.5  # arm (almost) straight out sideways: pitch can't be measured,
                     #   so it is held (fully when the arm is exactly sideways)
TWIST_FROM = 0.35     # rad (20 deg) of elbow bend: below this your twist can't be
                      #   measured (a straight arm looks the same however it turns),
                      #   so the robot's twist eases back to its natural position ...
TWIST_FULL = 0.8      # ... and from this bend (45 deg) on it follows yours fully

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
        p = prev[0] + w * (p - prev[0])  # not wrapped, see arm_diff

    # Elbow: from the angle between upper arm and forearm.
    bend = math.acos(clamp(dot(upper, fore), -1.0, 1.0))  # 0 = straight
    e = math.pi / 2 - bend

    # Yaw: where the forearm points once pitch and roll are undone.
    f = rot_x(fore, -a)
    f = rot_y(f, -p)
    f = rot_x(f, -r_t)
    y = math.atan2(f[1], f[0])
    y_prev = prev[2] if prev is not None else 0.0
    y = y_prev + angle_diff(y, y_prev)
    w = clamp((bend - TWIST_FROM) / (TWIST_FULL - TWIST_FROM), 0.0, 1.0)
    y *= w * w * (3.0 - 2.0 * w)  # (nearly) straight arm: back to the natural twist

    return [p, r_t + a, y, e]


def hand_directions(hand, swivel):
    """Robot upper arm and forearm directions that put its wrist at `hand`
    (body frame, from the robot's shoulder, metres). Out of reach = as close as
    it gets. The elbow can swing around the shoulder-hand line without moving
    the hand: `swivel` is the direction it swings to. Returns (upper, fore)."""
    lu, lf = ROBOT_UPPER, ROBOT_FORE
    n = unit(hand)
    d = clamp(math.sqrt(dot(hand, hand)), abs(lu - lf) + 0.01, 0.999 * (lu + lf))
    along = (lu * lu - lf * lf + d * d) / (2 * d)  # elbow's distance along the line
    out = math.sqrt(max(0.0, lu * lu - along * along))  # ... and away from it
    s = swivel_dir(hand, swivel, None)  # sideways from the shoulder-hand line
    elbow = tuple(along * a + out * b for a, b in zip(n, s))
    wrist = tuple(d * a for a in n)
    return unit(elbow), unit(sub(wrist, elbow))


def sideways(y, half, scale):
    """Your hand's sideways position -> the robot's. Between your shoulders it
    is shoulder-to-shoulder (hands together stay together, a hand under your
    shoulder is under the robot's); beyond them, scaled like your arm's reach."""
    if abs(y) <= half:
        return y * ROBOT_SHOULDER_Y / half
    return math.copysign(ROBOT_SHOULDER_Y + (abs(y) - half) * scale, y)


def swivel_dir(hand, elbow_hint, prev):
    """Which way the elbow points, sideways from the shoulder-hand line: like
    `elbow_hint` (your elbow), or as before if that is unclear (arm straight)."""
    n = unit(hand)
    for v in (elbow_hint, prev, (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)):
        if v is None:
            continue
        s = sub(v, tuple(dot(v, n) * a for a in n))
        if dot(s, s) > 0.15 ** 2 * dot(v, v):
            return unit(s)
    return (0.0, 0.0, -1.0)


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

    def __init__(self, mirror_arms=False, hand_mode=False):
        self.mirror_arms = mirror_arms  # True: your left arm moves the robot's right arm
        self.hand_mode = hand_mode      # True: copy where your hand is, not your arm's shape
        self.bones = {}                 # learned lengths (m): (side, "upper"/"fore") -> length
        self.reach = {}                 # last depth of each arm part (m), + = away from camera
        self.frame = None               # your chest's axes, smoothed
        self.swivel = {"L": None, "R": None}  # hand mode: where the elbow points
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
            self.frame = None
            return out
        vis = [p.visibility for p in lm]
        if vis[L_SHOULDER] < VIS_MIN or vis[R_SHOULDER] < VIS_MIN:
            self.smoothed = {"L": None, "R": None}
            return out

        pts = [(p.x, p.y, p.z) for p in world]
        for side, (sh, el, wr) in (("L", (L_SHOULDER, L_ELBOW, L_WRIST)),
                                   ("R", (R_SHOULDER, R_ELBOW, R_WRIST))):
            if vis[el] >= VIS_MIN and vis[wr] >= VIS_MIN:
                self._fix_depth(side, pts, sh, el, wr, dt)
        frame = self._smooth_frame(body_frame(pts, vis), dt)

        def to_body(v):
            return tuple(dot(v, axis) for axis in frame)

        for side, (sh, el, wr) in (("L", (L_SHOULDER, L_ELBOW, L_WRIST)),
                                   ("R", (R_SHOULDER, R_ELBOW, R_WRIST))):
            if vis[el] < VIS_MIN or vis[wr] < VIS_MIN:
                self.smoothed[side] = None
                continue
            upper = unit(to_body(sub(pts[el], pts[sh])))
            fore = unit(to_body(sub(pts[wr], pts[el])))
            if self.hand_mode:
                upper, fore = self._hand_mode(side, pts, to_body, (sh, el, wr), upper, dt)
            prev = self.smoothed[side]
            raw = limit(side, solve_angles(side, upper, fore, prev))
            if prev is None:
                new, self.speed[side] = raw, [0.0] * 4
            else:
                # less sure keypoints move the arm less (a half hidden arm holds still)
                sure = clamp((min(vis[el], vis[wr]) - VIS_MIN) / (VIS_GOOD - VIS_MIN), 0.0, 1.0)
                raw = [q + sure * d for q, d in zip(prev, arm_diff(raw, prev))]
                new, self.speed[side] = one_euro(prev, self.speed[side], raw, dt)
            self.smoothed[side] = new
            calib = None if self.hand_mode else self.calib
            out[side] = limit(side, apply_calibration(calib, side, new))

        if self.mirror_arms:
            left = out["R"] and limit("L", mirror(out["R"]))
            right = out["L"] and limit("R", mirror(out["L"]))
            out = {"L": left, "R": right}
        return out

    def _smooth_frame(self, frame, dt):
        """Your chest's axes, smoothed, kept at right angles to each other.
        Forward keeps pointing the way it did (a noisy nose depth could flip it
        for a frame)."""
        if self.frame is not None:
            x, y, z = frame
            if dot(x, self.frame[0]) < 0:
                x = tuple(-c for c in x)
            k = smoothing_step(BODY_HZ, dt)
            x, y, z = (tuple(o + k * (n - o) for o, n in zip(old, new))
                       for old, new in zip(self.frame, (x, y, z)))
            y = unit(y)
            z = unit(sub(z, tuple(dot(z, y) * c for c in y)))
            x = unit(sub(sub(x, tuple(dot(x, y) * c for c in y)), tuple(dot(x, z) * c for c in z)))
            frame = (x, y, z)
        self.frame = frame
        return frame

    def _fix_depth(self, side, pts, sh, el, wr, dt):
        """Correct the elbow's and wrist's depth (in place) from the arm lengths."""
        for part, a, b in (("upper", sh, el), ("fore", el, wr)):
            known = self.bones.get((side, part))
            if known is None:  # first sight: MediaPipe's own 3D guess
                known = math.dist(pts[a], pts[b])
            seen = math.hypot(pts[b][0] - pts[a][0], pts[b][1] - pts[a][1])  # across the picture
            self.bones[side, part] = learn_length(known, seen, dt)
        old_elbow = pts[el]
        pts[el] = depth_from_length(pts[sh], pts[el], self.bones[side, "upper"],
                                    self.reach.get((side, "upper")))
        self.reach[side, "upper"] = pts[el][2] - pts[sh][2]
        # the wrist moves with the corrected elbow, then gets its own depth
        wrist = tuple(w + n - o for w, n, o in zip(pts[wr], pts[el], old_elbow))
        pts[wr] = depth_from_length(pts[el], wrist, self.bones[side, "fore"],
                                    self.reach.get((side, "fore")))
        self.reach[side, "fore"] = pts[wr][2] - pts[el][2]

    def _hand_mode(self, side, pts, to_body, joints, upper_h, dt):
        """Hand mode: robot arm directions that put its hand where yours is."""
        sh, el, wr = joints
        length = self.bones[side, "upper"] + self.bones[side, "fore"]
        scale = (ROBOT_UPPER + ROBOT_FORE) / max(length, 0.2)
        chest = tuple((a + b) / 2 for a, b in zip(pts[L_SHOULDER], pts[R_SHOULDER]))
        w = to_body(sub(pts[wr], chest))  # your hand, from the middle of your chest
        half = max(math.dist(pts[L_SHOULDER], pts[R_SHOULDER]) / 2, 0.05)
        y = sideways(w[1], half, scale)
        y0 = ROBOT_SHOULDER_Y if side == "L" else -ROBOT_SHOULDER_Y
        hand = (scale * w[0], y - y0, scale * w[2])  # from the robot's shoulder
        self.swivel[side] = swivel_dir(hand, upper_h, self.swivel[side])
        return hand_directions(hand, self.swivel[side])


def learn_length(known, seen, dt):
    """An arm part's length: grows quickly to a longer measurement, forgets
    slowly. Measured across the picture only (MediaPipe's depth guess is too
    noisy): the longest it looks there is its length, seen flat to the camera."""
    if seen > known:
        return known + (1.0 - math.exp(-dt / BONE_GROW_SEC)) * (seen - known)
    return known * (1.0 - BONE_FORGET * dt)


def depth_from_length(a, b, length, before=None):
    """Point b, with its depth (MediaPipe z) set so that it is `length` from a.
    How far it reaches across the picture (x, y) is trusted; towards or away
    comes from MediaPipe's own guess, softly when that guess is close to 0.
    An arm part looking (almost) full length across the picture gets no depth:
    MediaPipe's depth noise would bend a straight arm.
    before: this part's depth last frame. A part clearly reaching towards (or
    away from) the camera keeps doing so unless MediaPipe is sure it doesn't;
    a real change passes through flat to the camera anyway."""
    dx, dy, dz = sub(b, a)
    sure = length * (1.0 - DEPTH_MARGIN)
    reach = math.sqrt(max(0.0, sure * sure - dx * dx - dy * dy))
    way = math.tanh(dz / DEPTH_SIGN_M)
    if before is not None and abs(before) > DEPTH_KEEP_M and reach > DEPTH_KEEP_M:
        flipped = dz * before < 0 and abs(dz) >= DEPTH_SURE_M  # MediaPipe sure: other way
        way = math.copysign(1.0, dz if flipped else before)
    return (b[0], b[1], a[2] + reach * way)


def smoothing_step(hz, dt):
    """How far to move towards a new reading this frame, for a cutoff of hz."""
    return 1.0 - math.exp(-2.0 * math.pi * hz * dt)


def one_euro(prev, speed, raw, dt):
    """One filter step for an arm's angles: (new angles, new speeds).
    The faster the arm moves, the higher the cutoff, so the less lag. All
    the arm's angles share one cutoff (from its fastest joint): each with
    its own, a slow joint would lag behind a fast one and bend the path."""
    diffs = arm_diff(raw, prev)
    k = smoothing_step(SPEED_HZ, dt)
    out_speed = [v + k * (d / dt - v) for v, d in zip(speed, diffs)]
    hz = STILL_HZ + SPEED_GAIN * max(map(abs, out_speed))
    step = smoothing_step(hz, dt)
    return [q + step * d for q, d in zip(prev, diffs)], out_speed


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
