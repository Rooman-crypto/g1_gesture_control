"""The default teleop reading (g1/teleop_classic.py) still works."""

import math
import unittest

from g1.landmarks import L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST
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

    def test_arms_raised_sideways_and_overhead_never_go_behind(self):
        # 2026-12-27, sim: raised out to the sides, leaning a bit back at the top, the
        # smoothing took the short way round (pitch +2.67, over the back): the robot fell
        for lean in (0.0, 0.1, 0.3):
            tele, tops = Teleop(), []
            tele.calib = None
            for k in range(200):
                s = min(1.0, k / 150)
                a = 0.97 * math.pi * s
                d = (-lean * s, math.sin(a), -math.cos(a))
                n = math.sqrt(sum(x * x for x in d))
                d = [x / n for x in d]
                arm = {}
                for elbow, wrist, m in ((L_ELBOW, L_WRIST, 1), (R_ELBOW, R_WRIST, -1)):
                    sx, sy, sz = BODY[L_SHOULDER if m == 1 else R_SHOULDER]
                    e = (sx + 0.28 * d[0], sy + m * 0.28 * d[1], sz + 0.28 * d[2])
                    arm[elbow] = e
                    arm[wrist] = (e[0] + 0.25 * d[0], e[1] + m * 0.1 * d[1], e[2] + 0.25 * d[2])
                lm = person({**BODY, **arm})
                out = tele.update(lm, lm, k / 30)
                tops.append(max(out["L"][0], out["R"][0]))
            self.assertLess(max(tops), 1.2)  # never far behind the body
            for side in "LR":
                self.assertLess(out[side][0], -2.5)  # overhead, the way up in front


if __name__ == "__main__":
    unittest.main()
