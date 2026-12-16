"""The 16 G1 arm gestures and what camera and player share."""

TELEOP_PREFIX = "T "  # UDP messages starting with this carry arm angles (JSON)
VIDEO_PREFIX = b"V "  # ... and these a JPEG of the camera window (for the dashboard)
DEFAULT_PORT = 9870   # UDP port the player listens on
DISCOVERY_PORT = 9871  # the player announces itself here, so the camera finds it
BEACON = "G1_PLAYER"   # ... with this message, once a second, to the local network

# The gestures we can recognise, with the same ids as the G1 arm action list.
GESTURES = {
    "release arm": 0,
    "shake hand": 1,
    "high five": 2,
    "hug": 3,
    "high wave": 4,
    "clap": 5,
    "face wave": 6,
    "left kiss": 7,
    "heart": 8,
    "right heart": 9,
    "hands up": 10,
    "x-ray": 11,
    "right hand up": 12,
    "reject": 13,
    "right kiss": 14,
    "two-hand kiss": 15,
}


NAME_BY_ID = {gid: name for name, gid in GESTURES.items()}


def to_gesture_name(text):
    """'10' or ' Hands Up ' -> 'hands up'."""
    text = text.strip().lower()
    if text.isdigit():
        return NAME_BY_ID.get(int(text), text)
    return text
