"""
g1_arm_poses.py - arm keyframes for the G1 gestures (pure Python, no SDK needed).

Each gesture is a list of keyframes: (seconds to get there, 14 arm joint angles).
The 14 angles are, in SDK motor order (motor index 15..28):
    left:  shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist yaw
    right: shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist yaw

Joint directions on the G1 (radians):
    shoulder pitch  negative = arm swings forward / up, positive = backwards
    shoulder roll   left arm: + = out to the side.  right arm: - = out to the side
    elbow           0 = bent 90 degrees, +1.57 = straight, negative = bent more
"""


def arm(pitch=0.0, roll=0.0, yaw=0.0, elbow=0.0, w_roll=0.0, w_pitch=0.0, w_yaw=0.0):
    return [pitch, roll, yaw, elbow, w_roll, w_pitch, w_yaw]


def mirror(a):
    """The same arm pose for the other side (roll and yaw change sign)."""
    p, r, y, e, wr, wp, wy = a
    return [p, -r, -y, e, -wr, wp, -wy]


def pose(left, right):
    return left + right


# Basic arm positions, written for the LEFT arm; use mirror() for the right one.
REST = arm(pitch=0.25, roll=0.2, elbow=1.1)             # hanging relaxed by the side
UP = arm(pitch=-2.8, roll=0.7, elbow=1.4)               # up over the head, a bit open (V shape)
OPEN = arm(pitch=-1.2, roll=0.9, yaw=0.0, elbow=0.9)    # reaching forward and wide
FIVE = arm(pitch=-0.4, roll=1.2, yaw=1.4, elbow=0.0)    # hand up beside the head, palm forward
WAVE_A = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=-0.3)  # high, forearm leaning towards the head
WAVE_B = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=0.5)   # ... and leaning outwards

REST_POSE = pose(REST, mirror(REST))

GESTURES = {
    "release arm": [
        (1.5, REST_POSE),
    ],
    "hands up": [
        (1.5, pose(UP, mirror(UP))),
        (2.0, pose(UP, mirror(UP))),      # hold
        (1.5, REST_POSE),
    ],
    "right hand up": [
        (1.5, pose(REST, mirror(UP))),
        (2.0, pose(REST, mirror(UP))),
        (1.5, REST_POSE),
    ],
    "hug": [
        (1.5, pose(OPEN, mirror(OPEN))),
        (2.0, pose(OPEN, mirror(OPEN))),
        (1.5, REST_POSE),
    ],
    "high five": [
        (1.5, pose(REST, mirror(FIVE))),
        (2.0, pose(REST, mirror(FIVE))),
        (1.5, REST_POSE),
    ],
    "high wave": [
        (1.5, pose(REST, mirror(WAVE_A))),
        (0.4, pose(REST, mirror(WAVE_B))),
        (0.4, pose(REST, mirror(WAVE_A))),
        (0.4, pose(REST, mirror(WAVE_B))),
        (0.4, pose(REST, mirror(WAVE_A))),
        (0.4, pose(REST, mirror(WAVE_B))),
        (1.5, REST_POSE),
    ],
}
