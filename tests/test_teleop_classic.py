"""The default teleop reading (g1/teleop_classic.py) still works."""

import math
import unittest

from g1.landmarks import L_ELBOW, L_WRIST, R_ELBOW, R_WRIST
from g1.teleop_classic import Teleop
from test_teleop_hand import BODY, person


def angles_for(arm_points, frames=60):
    tele = Teleop()
    lm = person({**BODY, **arm_points})
    out = None
    for k in range(frames):
        out = tele.update(lm, lm, k / 30)
    return out


class ClassicTest(unittest.TestCase):
    def test_arms_down_are_straight(self):
        out = angles_for({L_ELBOW: (0.0, 0.2, 1.1), L_WRIST: (0.0, 0.2, 0.85),
                          R_ELBOW: (0.0, -0.2, 1.1), R_WRIST: (0.0, -0.2, 0.85)})
        for side in "LR":
            self.assertGreater(out[side][3], math.radians(75))  # elbow: +90 = straight

    def test_forearm_forward_is_bent_90(self):
        out = angles_for({L_ELBOW: (0.0, 0.2, 1.1), L_WRIST: (0.25, 0.2, 1.1),
                          R_ELBOW: (0.0, -0.2, 1.1), R_WRIST: (0.25, -0.2, 1.1)})
        for side in "LR":
            self.assertLess(abs(out[side][3]), math.radians(15))  # elbow: 0 = bent 90


if __name__ == "__main__":
    unittest.main()
