"""Hand mode (g1/teleop.py): the robot's hand goes where yours is."""

import math
import random
import unittest
from types import SimpleNamespace

from g1.landmarks import (NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
                          L_WRIST, R_WRIST, L_HIP, R_HIP)
from g1.teleop import (Teleop, arm_directions, hand_directions, solve_angles,
                       ROBOT_UPPER, ROBOT_FORE, ROBOT_SHOULDER_Y)


def wrist_of(side, angles):
    """Robot wrist from its angles, from the robot's shoulder (forward kinematics)."""
    upper, fore = arm_directions(side, angles)
    return tuple(ROBOT_UPPER * u + ROBOT_FORE * f for u, f in zip(upper, fore))


def person(points):
    """Fake MediaPipe output: landmarks given as {index: (x fwd, y left, z up)}."""
    world = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(33)]
    for i, (x, y, z) in points.items():
        world[i] = SimpleNamespace(x=x, y=y, z=z, visibility=1.0)
    return world


BODY = {NOSE: (0.1, 0.0, 1.6), L_SHOULDER: (0.0, 0.18, 1.4), R_SHOULDER: (0.0, -0.18, 1.4),
        L_HIP: (0.0, 0.1, 0.9), R_HIP: (0.0, -0.1, 0.9)}


class HandModeTest(unittest.TestCase):
    def test_robot_wrist_lands_on_the_target(self):
        rnd = random.Random(3)
        for _ in range(200):
            side = rnd.choice("LR")
            d = rnd.uniform(0.12, 0.28)  # elbow clearly bent: twist is measurable
            n = [rnd.gauss(0, 1) for _ in range(3)]
            k = math.sqrt(sum(a * a for a in n))
            hand = tuple(d * a / k for a in n)
            swivel = tuple(rnd.gauss(0, 1) for _ in range(3))
            upper, fore = hand_directions(hand, swivel)
            got = wrist_of(side, solve_angles(side, upper, fore))
            self.assertLess(math.dist(got, hand), 1e-3, (side, hand))

    def test_out_of_reach_points_the_arm_straight_at_it(self):
        hand = (1.0, 0.0, 0.0)
        upper, fore = hand_directions(hand, (0.0, 0.0, -1.0))
        got = wrist_of("L", solve_angles("L", upper, fore))
        self.assertAlmostEqual(got[0], ROBOT_UPPER + ROBOT_FORE, delta=0.01)
        self.assertLess(abs(got[1]) + abs(got[2]), 0.03)

    def test_elbow_swings_to_your_elbow_side(self):
        hand = (0.2, 0.0, 0.0)
        out_, _ = hand_directions(hand, (0.0, 1.0, 0.0))
        down, _ = hand_directions(hand, (0.0, 0.0, -1.0))
        self.assertGreater(out_[1], 0.3)
        self.assertLess(down[2], -0.3)

    def test_hands_together_stay_together(self):
        pts = dict(BODY)
        pts.update({L_ELBOW: (0.2, 0.25, 1.15), R_ELBOW: (0.2, -0.25, 1.15),
                    L_WRIST: (0.35, 0.02, 1.3), R_WRIST: (0.35, -0.02, 1.3)})
        world = person(pts)
        tele = Teleop(hand_mode=True)
        out = tele.update(world, world, 0.0)
        left = wrist_of("L", out["L"])
        right = wrist_of("R", out["R"])
        left = (left[0], left[1] + ROBOT_SHOULDER_Y, left[2])
        right = (right[0], right[1] - ROBOT_SHOULDER_Y, right[2])
        self.assertLess(math.dist(left, right), 0.04)  # your wrists: 4 cm apart
        self.assertGreater(left[0], 0.1)  # in front of the robot

    def test_straight_arms_down_stay_straight(self):
        pts = dict(BODY)
        pts.update({L_ELBOW: (0.0, 0.18, 1.1), R_ELBOW: (0.0, -0.18, 1.1),
                    L_WRIST: (0.0, 0.18, 0.8), R_WRIST: (0.0, -0.18, 0.8)})
        world = person(pts)
        tele = Teleop(hand_mode=True)
        out = tele.update(world, world, 0.0)
        for side in "LR":
            self.assertGreater(out[side][3], 1.4)  # elbow about straight (pi/2)
            wrist = wrist_of(side, out[side])
            self.assertLess(abs(wrist[1]), 0.02)  # under the shoulder, not inwards

    def test_shape_mode_is_unchanged_by_the_flag(self):
        pts = dict(BODY)
        pts.update({L_ELBOW: (0.0, 0.2, 1.1), R_ELBOW: (0.0, -0.2, 1.1),
                    L_WRIST: (0.3, 0.2, 1.1), R_WRIST: (0.3, -0.2, 1.1)})
        world = person(pts)
        tele = Teleop()
        tele.calib = None
        out = tele.update(world, world, 0.0)
        self.assertAlmostEqual(out["L"][3], 0.0, delta=0.05)  # elbow bent 90 deg


if __name__ == "__main__":
    unittest.main()
