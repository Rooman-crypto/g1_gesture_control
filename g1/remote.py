"""The robot's remote (the wireless controller), read from rt/lowstate.

Its buttons are a 16-bit number in wireless_remote bytes 2-3 (the same layout
as in unitree_rl_gym). No unitree_sdk2py here, so it's easy to test.
"""

import struct

BITS = {"R1": 0, "L1": 1, "START": 2, "SELECT": 3, "R2": 4, "L2": 5, "F1": 6, "F2": 7,
        "A": 8, "B": 9, "X": 10, "Y": 11, "UP": 12, "RIGHT": 13, "DOWN": 14, "LEFT": 15}


def remote_keys(msg):
    """The remote's buttons: wireless_remote bytes 2-3."""
    return struct.unpack("<H", bytes(msg.wireless_remote[2:4]))[0]


def held(keys, name):
    """True while the button is held."""
    return bool(keys & (1 << BITS[name]))


class Presses:
    """Turns "held" into "just pressed": one press = one action, however long
    the thumb stays on the button."""

    def __init__(self):
        self.last = 0

    def update(self, keys):
        """The names of the buttons pressed since the last call."""
        new = keys & ~self.last
        self.last = keys
        return {name for name, bit in BITS.items() if new & (1 << bit)}
