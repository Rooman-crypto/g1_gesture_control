"""Teleop (g1/teleop.py): hand mode (the robot's hand goes where yours is) and
the depth correction from arm lengths."""

import math
import random
import unittest
from types import SimpleNamespace

from g1.landmarks import (NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
                          L_WRIST, R_WRIST, L_HIP, R_HIP, L_PINKY, L_INDEX, R_PINKY, R_INDEX)
from g1.teleop import (Teleop, arm_directions, hand_directions, solve_angles, wrist_angles,
                       ROBOT_UPPER, ROBOT_FORE, ROBOT_SHOULDER_Y, TILT)
from g1.vectors import rot_x, rot_y, rot_z


def wrist_of(side, angles):
    """Robot wrist from its angles, from the robot's shoulder (forward kinematics)."""
    upper, fore = arm_directions(side, angles)
    return tuple(ROBOT_UPPER * u + ROBOT_FORE * f for u, f in zip(upper, fore))


def person(points, depth=1.0):
    """Fake MediaPipe output for someone facing the camera. Landmarks are given
    as {index: (forward, left, up)}; MediaPipe has x = right in the picture
    (= your left), y = down, z = depth (away from the camera). depth < 1: the
    camera guesses depth too small, as MediaPipe does."""
    world = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(33)]
    for i, (fwd, left, up) in points.items():
        world[i] = SimpleNamespace(x=left, y=-up, z=-fwd * depth, visibility=1.0)
    return world


BODY = {NOSE: (0.1, 0.0, 1.6), L_SHOULDER: (0.0, 0.18, 1.4), R_SHOULDER: (0.0, -0.18, 1.4),
        L_HIP: (0.0, 0.1, 0.9), R_HIP: (0.0, -0.1, 0.9)}


def hand_of(side, angles):
    """Robot hand direction and palm direction (body frame) for 7 angles."""
    p, r, y, e, wr, wp, wy = angles
    a = TILT[side]

    def body(v):  # hand frame -> forearm -> body
        v = rot_x(rot_y(rot_z(v, wy), wp), wr)
        v = rot_y(v, e)
        v = rot_z(v, y)
        v = rot_x(v, r - a)
        v = rot_y(v, p)
        return rot_x(v, a)

    palm = (0.0, -1.0, 0.0) if side == "L" else (0.0, 1.0, 0.0)
    return body((1.0, 0.0, 0.0)), body(palm)


class HandModeTest(unittest.TestCase):
    def test_wrist_angles_undo_the_hand_pose(self):
        rnd = random.Random(5)
        for _ in range(200):
            side = rnd.choice("LR")
            arm = [rnd.uniform(-2, 1), rnd.uniform(-1, 1), rnd.uniform(-1.5, 1.5), rnd.uniform(-0.8, 1.8)]
            wrist = [rnd.uniform(-1.5, 1.5), rnd.uniform(-1.3, 1.3), rnd.uniform(-1.5, 1.5)]
            hand, palm = hand_of(side, arm + wrist)
            got = wrist_angles(side, arm, hand, palm)
            for g, w in zip(got, wrist):
                self.assertAlmostEqual(g, w, places=6)

    def test_hand_straight_on_the_forearm_palm_inwards_is_wrist_zero(self):
        # elbow bent 90 deg, forearms forward, thumbs up: palms face each other
        pts = dict(BODY)
        pts.update({L_ELBOW: (0.0, 0.18, 1.1), R_ELBOW: (0.0, -0.18, 1.1),
                    L_WRIST: (0.25, 0.18, 1.1), R_WRIST: (0.25, -0.18, 1.1),
                    L_INDEX: (0.33, 0.18, 1.12), L_PINKY: (0.33, 0.18, 1.08),
                    R_INDEX: (0.33, -0.18, 1.12), R_PINKY: (0.33, -0.18, 1.08)})
        world = person(pts)
        tele = Teleop()
        tele.calib = None
        out = tele.update(world, world, 0.0)
        for side in "LR":
            self.assertEqual(len(out[side]), 7)
            for v in out[side][4:]:
                self.assertAlmostEqual(v, 0.0, delta=0.1)
        tele.wrists = False
        self.assertEqual(len(tele.update(world, world, 0.03)["L"]), 4)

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

    def test_depth_comes_from_arm_lengths(self):
        # Seen first with arms straight out to the sides (lengths measured well),
        # then with forearms forward and down (elbow bent 45 deg), depth
        # guessed at 40% (which alone would make the elbow look bent ~22 deg).
        side_out = dict(BODY)
        side_out.update({L_ELBOW: (0.0, 0.48, 1.4), R_ELBOW: (0.0, -0.48, 1.4),
                         L_WRIST: (0.0, 0.763, 1.4), R_WRIST: (0.0, -0.763, 1.4)})
        forward = dict(BODY)
        forward.update({L_ELBOW: (0.0, 0.18, 1.1), R_ELBOW: (0.0, -0.18, 1.1),
                        L_WRIST: (0.2, 0.18, 0.9), R_WRIST: (0.2, -0.18, 0.9)})
        tele = Teleop()
        tele.calib = None
        t = 0.0
        for _ in range(60):
            world = person(side_out)
            tele.update(world, world, t)
            t += 1 / 30
        tele.smoothed = {"L": None, "R": None}  # judge the new pose alone
        world = person(forward, depth=0.4)
        out = tele.update(world, world, t)
        for side in "LR":
            self.assertAlmostEqual(out[side][3], math.pi / 4, delta=0.08)  # bent 45 deg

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
