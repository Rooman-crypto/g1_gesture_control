"""TeleopFollower (g1/teleop_follower.py): the arm replays your motion."""

import json
import unittest
from unittest import mock

import g1.teleop_follower as tf


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def run(angle_at, seconds, fps=30.0, control_dt=0.002):
    """Feed messages at fps with the left shoulder pitch = angle_at(t); return
    [(t, commanded pitch)] every control tick."""
    clock = Clock()
    out = []
    with mock.patch.object(tf.time, "monotonic", clock), mock.patch.object(tf, "event"):
        f = tf.TeleopFollower([0.0] * 14, control_dt, 2.0, rest_pose=[0.0] * 14)
        next_msg = 0.0
        t = 0.0
        while t < seconds:
            if t >= next_msg:
                f.on_message(json.dumps({"L": [angle_at(t), 0.0, 0.0, 0.0], "R": None}))
                next_msg += 1.0 / fps
            pose = f.step(clock.t)
            out.append((t, pose[0]))
            t += control_dt
            clock.t += control_dt
    return out


def speeds(out, start, end):
    pts = [(t, q) for t, q in out if start <= t <= end]
    return [(q1 - q0) / (t1 - t0) for (t0, q0), (t1, q1) in zip(pts, pts[1:])]


class FollowerTest(unittest.TestCase):
    def test_arm_moves_at_your_speed(self):
        # you move at 1 rad/s for 1.5 s: the arm moves at 1 rad/s too, steadily
        out = run(lambda t: min(max(t - 0.5, 0.0), 1.5), 3.0)
        v = speeds(out, 1.0, 1.8)
        self.assertAlmostEqual(sum(v) / len(v), 1.0, delta=0.05)
        self.assertLess(max(v), 1.1)  # no rushing ahead and waiting
        self.assertGreater(min(v), 0.95)

    def test_arm_arrives_and_stays(self):
        out = run(lambda t: min(max(t - 0.5, 0.0), 1.5), 3.0)
        self.assertAlmostEqual(out[-1][1], 1.5, delta=0.01)
        self.assertLess(max(q for _, q in out), 1.5 + 0.01)  # no overshoot

    def test_a_jump_is_still_limited_to_the_speed_cap(self):
        out = run(lambda t: 0.0 if t < 0.5 else 1.5, 2.0)
        self.assertLess(max(speeds(out, 0.0, 2.0)), 2.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
