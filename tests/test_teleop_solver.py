"""The angle solver (g1/teleop.py): calm where your arm can't be measured."""

import math
import random
import unittest

import g1.teleop as T


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def noisy(v, rnd, deg=3.0):
    return unit(tuple(x + rnd.gauss(0.0, math.radians(deg)) for x in v))


def follow(frames):
    """Angles through the solver and smoothing, as camera.py does (30 fps)."""
    prev, speed, out = None, [0.0] * 4, []
    for upper, fore in frames:
        raw = T.limit("L", T.solve_angles("L", upper, fore, prev))
        if prev is None:
            prev = raw
        else:
            prev, speed = T.one_euro(prev, speed, raw, 1 / 30)
        out.append(prev)
    return out


class SolverTest(unittest.TestCase):
    def test_a_straight_arm_does_not_twist(self):
        # arm hanging (bend 5 deg), still, with camera noise: the twist can't
        # be measured, so the robot keeps its natural twist instead of spinning
        rnd = random.Random(4)
        bend = math.radians(5)
        fore = (math.sin(bend), 0.0, -math.cos(bend))
        out = follow([(noisy((0, 0, -1), rnd), noisy(fore, rnd)) for _ in range(300)])
        self.assertLess(max(abs(a[2]) for a in out), math.radians(5))

    def test_a_bent_arm_twists_with_you(self):
        # elbow bent 90 deg, upper arm down, forearm swings 90 deg across:
        # that is a twist the robot copies
        rnd = random.Random(5)
        frames = []
        for k in range(60):
            a = math.radians(-30 + 90 * k / 59)
            frames.append((noisy((0, 0, -1), rnd, 2), noisy((math.cos(a), math.sin(a), 0), rnd, 2)))
        out = follow(frames)
        self.assertGreater(out[-1][2] - out[5][2], math.radians(70))


if __name__ == "__main__":
    unittest.main()
