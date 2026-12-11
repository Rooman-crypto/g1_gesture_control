"""Arm keyframes for the sim: all 16 gestures as joint angles (my own versions -
Unitree's premade moves on the real robot look different)."""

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
# The hand positions in the comments are from the torso (x forward, y left, z up,
# metres; the shoulders are at z 0.25, the mouth at about 0.33). The angles were
# found with the robot model so the hand lands exactly there.
REST = arm(pitch=0.25, roll=0.2, elbow=1.1)              # hanging relaxed by the side
UP = arm(pitch=-2.8, roll=0.7, elbow=1.4)                # up over the head, a bit open (V)
OPEN = arm(pitch=-1.2, roll=0.9, elbow=0.9)              # reaching forward and wide
FIVE = arm(pitch=-0.4, roll=1.2, yaw=1.4, elbow=0.0)     # hand beside the head, palm forward
WAVE_A = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=-0.3)  # high, forearm towards the head
WAVE_B = arm(pitch=-0.3, roll=1.7, yaw=1.4, elbow=0.5)   # ... and leaning outwards
SHAKE_A = arm(pitch=-0.76, roll=0.11, yaw=0.02, elbow=1.03)    # hand forward at belly height
SHAKE_B = arm(pitch=-0.66, roll=0.13, yaw=0.02, elbow=0.65)    # ... 6 cm higher
CLAP_OPEN = arm(pitch=-0.20, roll=0.18, yaw=0.16, elbow=-0.23)  # hands apart in front of the chest
CLAP_SHUT = arm(pitch=-0.52, roll=0.27, yaw=-0.47, elbow=-0.03)  # hands together
FACE_A = arm(pitch=-1.07, roll=0.14, yaw=-0.07, elbow=-0.07)   # hand in front of the face
FACE_B = arm(pitch=-0.87, roll=0.53, yaw=0.41, elbow=-0.10)    # ... and 20 cm to the side
KISS_MOUTH = arm(pitch=-0.59, roll=0.17, yaw=-0.44, elbow=-0.77)  # hand at the mouth
KISS_THROW = arm(pitch=-1.61, roll=0.45, yaw=0.06, elbow=1.35)    # arm stretched forward
HEART_BIG = arm(pitch=-2.82, roll=0.90, yaw=-1.24, elbow=0.56)    # hands touching over the head
HEART_SMALL_L = arm(pitch=-0.93, roll=0.14, yaw=-0.72, elbow=0.12)  # both hands together in
HEART_SMALL_R = arm(pitch=-0.38, roll=0.34, yaw=-0.10, elbow=-0.32)  # front of the right chest
XRAY_L = arm(pitch=-0.44, roll=-0.02, yaw=-0.90, elbow=-0.60)  # forearms crossed in front of
XRAY_R = arm(pitch=-0.97, roll=0.02, yaw=-0.48, elbow=0.07)    # the chest, the right one in front
REJECT_A = arm(pitch=-0.52, roll=0.07, yaw=-0.21, elbow=-0.26)  # hand up in front of the chest
REJECT_B = arm(pitch=-0.42, roll=0.29, yaw=0.33, elbow=-0.23)   # ... wagged to the side

REST_POSE = pose(REST, mirror(REST))


def hold(p, seconds=2.0):
    """Go to pose p, hold it, go back to rest."""
    return [(1.5, p), (seconds, p), (1.5, REST_POSE)]


def repeat(a, b, times, seconds):
    """Go to a, then swing between b and a `times` times (waving, clapping),
    then back to rest."""
    return ([(1.5, a)] + [(seconds, p) for _ in range(times) for p in (b, a)]
            + [(1.5, REST_POSE)])


def kiss(left, right):
    """Hand(s) to the mouth, then 'throw' the kiss forward. left/right: True = that hand."""
    def both(p):
        return pose(p if left else REST, mirror(p) if right else mirror(REST))
    return [(1.5, both(KISS_MOUTH)), (0.6, both(KISS_MOUTH)), (0.6, both(KISS_THROW)),
            (0.8, both(KISS_THROW)), (1.5, REST_POSE)]


def right_only(a):
    return pose(REST, mirror(a))


SIM_GESTURES = {
    "release arm": [(1.5, REST_POSE)],
    "shake hand": repeat(right_only(SHAKE_A), right_only(SHAKE_B), 3, 0.3),
    "high five": hold(right_only(FIVE)),
    "hug": hold(pose(OPEN, mirror(OPEN))),
    "high wave": repeat(right_only(WAVE_A), right_only(WAVE_B), 3, 0.4),
    "clap": repeat(pose(CLAP_OPEN, mirror(CLAP_OPEN)), pose(CLAP_SHUT, mirror(CLAP_SHUT)), 3, 0.3),
    "face wave": repeat(right_only(FACE_A), right_only(FACE_B), 3, 0.4),
    "left kiss": kiss(left=True, right=False),
    "heart": hold(pose(HEART_BIG, mirror(HEART_BIG))),
    "right heart": hold(pose(HEART_SMALL_L, mirror(HEART_SMALL_R))),
    "hands up": hold(pose(UP, mirror(UP))),
    "x-ray": hold(pose(XRAY_L, mirror(XRAY_R))),
    "right hand up": hold(right_only(UP)),
    "reject": repeat(right_only(REJECT_A), right_only(REJECT_B), 3, 0.35),
    "right kiss": kiss(left=False, right=True),
    "two-hand kiss": kiss(left=True, right=True),
}
