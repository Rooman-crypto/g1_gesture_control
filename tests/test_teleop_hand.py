"""Teleop (g1/teleop.py): hand mode (the robot's hand goes where yours is) and
the depth correction from arm lengths."""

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
        for _ in range(300):
            world = person(side_out)
            tele.update(world, world, t)
            t += 1 / 30
        tele.smoothed = {"L": None, "R": None}  # judge the new pose alone
        world = person(forward, depth=0.4)
        out = tele.update(world, world, t)
        for side in "LR":
            # bent 45 deg; a little less is fine (straight arms are kept straight)
            self.assertAlmostEqual(out[side][3], math.pi / 4, delta=0.12)

    def test_straight_arms_stay_straight_with_noisy_camera(self):
        # Arms hanging straight, the camera's guesses a little off every frame:
        # learned lengths a bit too long, depth noise. Elbows must stay straight.
        rnd = random.Random(7)
        down = dict(BODY)
        down.update({L_ELBOW: (0.0, 0.18, 1.1), R_ELBOW: (0.0, -0.18, 1.1),
                     L_WRIST: (0.0, 0.18, 0.82), R_WRIST: (0.0, -0.18, 0.82)})
        tele = Teleop()
        tele.calib = None
        t, out = 0.0, None
        for _ in range(150):
            noisy = {i: (f + rnd.gauss(0, 0.03), l + rnd.gauss(0, 0.006), u + rnd.gauss(0, 0.006))
                     for i, (f, l, u) in down.items()}
            world = person(noisy)
            out = tele.update(world, world, t)
            t += 1 / 30
        for side in "LR":
            self.assertGreater(out[side][3], math.pi / 2 - 0.2)  # bent less than ~11 deg

    def test_noisy_chest_depth_does_not_shake_the_arms(self):
        # Arms held still forward; only your shoulders', hips' and nose's depth
        # is noisy (as MediaPipe's is). The arms' angles must stay steady.
        rnd = random.Random(11)
        pts = dict(BODY)
        pts.update({L_ELBOW: (0.0, 0.18, 1.1), R_ELBOW: (0.0, -0.18, 1.1),
                    L_WRIST: (0.27, 0.18, 1.1), R_WRIST: (0.27, -0.18, 1.1)})
        tele = Teleop()
        tele.calib = None
        pitches = []
        for k in range(150):
            noisy = {i: ((f + rnd.gauss(0, 0.03)) if i in BODY else f, l, u)
                     for i, (f, l, u) in pts.items()}
            world = person(noisy)
            out = tele.update(world, world, k / 30)
            if k > 30:
                pitches.append(out["L"][0])
        self.assertLess(max(pitches) - min(pitches), math.radians(6))

    def test_forearm_towards_the_camera_does_not_flip(self):
        # Elbow bent, forearm pointing towards the camera and down. MediaPipe's
        # depth guess for the forearm is small and noisy, sometimes the wrong
        # way: the elbow must not jump between "towards" and "away".
        rnd = random.Random(4)
        side_out = dict(BODY)
        side_out.update({L_ELBOW: (0.0, 0.48, 1.4), R_ELBOW: (0.0, -0.48, 1.4),
                         L_WRIST: (0.0, 0.763, 1.4), R_WRIST: (0.0, -0.763, 1.4)})
        tele = Teleop()
        tele.calib = None
        t = 0.0
        for _ in range(300):
            world = person(side_out)
            tele.update(world, world, t)
            t += 1 / 30
        elbows = []
        for k in range(90):
            pts = dict(BODY)
            pts.update({L_ELBOW: (0.0, 0.18, 1.1), R_ELBOW: (0.0, -0.18, 1.1)})
            fwd = 0.2 * 0.25 + rnd.gauss(0, 0.04)  # depth guessed at 25%, noisy
            pts.update({L_WRIST: (fwd, 0.18, 0.9), R_WRIST: (fwd, -0.18, 0.9)})
            world = person(pts)
            out = tele.update(world, world, t)
            t += 1 / 30
            if k > 10:
                elbows.append(out["L"][3])
        self.assertLess(max(elbows) - min(elbows), math.radians(12))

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
