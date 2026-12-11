"""Arm keyframes for the sim: the 16 gestures as joint angles."""

# --- Arm keyframes for the sim ----------------------------------------------
# Each gesture is a list of keyframes: (seconds to get there, 14 arm angles).
# The 14 angles are in SDK motor order (motors 15..28), left arm then right arm:
#     shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist yaw
# Joint directions on the G1 (radians):
#     shoulder pitch  negative = arm swings forward / up, positive = backwards
#     shoulder roll   left arm: + = out to the side.  right arm: - = out to the side
#     elbow           0 = bent 90 degrees, +1.57 = straight, negative = bent more


def arm(pitch=0.0, roll=0.0, yaw=0.0, elbow=0.0, w_roll=0.0, w_pitch=0.0, w_yaw=0.0):
    return [pitch, roll, yaw, elbow, w_roll, w_pitch, w_yaw]


def mirror(a):
    """The same arm pose for the other side (roll and yaw change sign)."""
    p, r, y, e, wr, wp, wy = a
    return [p, -r, -y, e, -wr, wp, -wy]


def pose(left, right):
    return left + right


# Basic arm positions, written for the LEFT arm; use mirror() for the right one.
REST = arm(pitch=0.25, roll=0.2, elbow=1.1)              # hanging relaxed by the side
UP = arm(pitch=-2.8, roll=0.7, elbow=1.4)                # up over the head, a bit open (V)
OPEN = arm(pitch=-1.2, roll=0.9, elbow=0.9)              # reaching forward and wide
FIVE = arm(pitch=-0.4, roll=1.2, yaw=1.4, elbow=0.0)     # hand beside the head, palm forward
WAVE_A = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=-0.3)  # high, forearm towards the head
WAVE_B = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=0.5)   # ... and leaning outwards

REST_POSE = pose(REST, mirror(REST))


def hold(p, seconds=2.0):
    """Go to pose p, hold it, go back to rest."""
    return [(1.5, p), (seconds, p), (1.5, REST_POSE)]


SIM_GESTURES = {
    "release arm": [(1.5, REST_POSE)],
    "hands up": hold(pose(UP, mirror(UP))),
    "right hand up": hold(pose(REST, mirror(UP))),
    "hug": hold(pose(OPEN, mirror(OPEN))),
    "high five": hold(pose(REST, mirror(FIVE))),
    "high wave": [(1.5, pose(REST, mirror(WAVE_A)))]
    + [(0.4, pose(REST, mirror(w))) for w in (WAVE_B, WAVE_A) * 2 + (WAVE_B,)]
    + [(1.5, REST_POSE)],
}
