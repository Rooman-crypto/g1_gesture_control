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
        # a smooth 1 rad move in 1 s (peak 1.9 rad/s): the arm's speed follows
        # yours, a little late, without rushing ahead and waiting
        def you(t):
            s = min(max(t - 0.5, 0.0), 1.0)
            return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        for control_dt in (0.002, 0.02):  # simulator / real robot
            out = run(you, 2.5, control_dt=control_dt)
            for t, q in out:
                if 0.6 <= t <= 1.6:  # at most ~0.1 s behind you, never ahead
                    self.assertGreater(q, you(t - 0.1) - 0.01)
                    self.assertLess(q, you(t) + 0.01)
            self.assertLess(max(q for _, q in out), 1.0 + 0.005)  # no overshoot
            self.assertAlmostEqual(out[-1][1], 1.0, delta=1e-3)
            self.assertLess(max(speeds(out, 0.0, 2.5)), 2.0 + 1e-6)

    def test_arm_speeds_up_and_brakes_smoothly(self):
        # you jump (the camera lost you for a moment): the arm doesn't start
        # or stop suddenly
        out = run(lambda t: 0.0 if t < 0.5 else 1.0, 2.0)
        v = speeds(out, 0.0, 2.0)
        accel = [(b - a) / 0.002 for a, b in zip(v, v[1:])]
        self.assertLess(max(map(abs, accel)), tf.ACCEL + 0.5)

    def test_arm_arrives_and_stays(self):
        out = run(lambda t: min(max(t - 0.5, 0.0), 1.5), 3.0)
        self.assertAlmostEqual(out[-1][1], 1.5, delta=0.01)
        # stopping dead from 1 rad/s (no real arm does): the arm brakes, a
        # little past where you stopped (< 2 deg), then settles there
        self.assertLess(max(q for _, q in out), 1.5 + 0.035)

    def test_the_hand_heads_straight_for_the_target(self):
        # a jump in two joints, one 3x further: they move together, so the
        # shorter one is always ~1/3 of the way of the longer one
        clock = Clock()
        with mock.patch.object(tf.time, "monotonic", clock), mock.patch.object(tf, "event"):
            f = tf.TeleopFollower([0.0] * 14, 0.002, 2.0, rest_pose=[0.0] * 14)
            for _ in range(500):
                clock.t += 0.002
                if round(clock.t * 1000) % 40 == 0:
                    f.on_message(json.dumps({"L": [1.2, 0.4, 0.0, 0.0], "R": None}))
                pose = f.step(clock.t)
                self.assertAlmostEqual(pose[1], pose[0] / 3, delta=0.02)
            self.assertAlmostEqual(pose[0], 1.2, delta=0.01)

    def test_uneven_frame_delivery_is_replayed_evenly(self):
        # frames taken every 40 ms but arriving 0-60 ms late at random:
        # with the camera's capture times ("t") the arm still moves steadily
        import random
        rnd = random.Random(3)
        clock = Clock()
        with mock.patch.object(tf.time, "monotonic", clock), mock.patch.object(tf, "event"):
            f = tf.TeleopFollower([0.0] * 14, 0.002, 2.0, rest_pose=[0.0] * 14)
            inbox, out = [], []
            for i in range(1500):
                t = i * 0.002
                if i % 20 == 0:  # the camera takes a frame; you move at 0.8 rad/s
                    angle = 0.8 * min(max(t - 0.5, 0.0), 1.5)
                    msg = json.dumps({"L": [angle, 0.0, 0.0, 0.0], "R": None, "t": 5.0 + t})
                    inbox.append((t + rnd.uniform(0.0, 0.06), msg))
                    inbox.sort()
                while inbox and inbox[0][0] <= t:
                    f.on_message(inbox.pop(0)[1])
                out.append((t, f.step(clock.t)[0]))
                clock.t += 0.002
        v = speeds(out, 1.0, 1.8)
        self.assertGreater(min(v), 0.7)
        self.assertLess(max(v), 0.9)

    def test_a_jump_is_still_limited_to_the_speed_cap(self):
        out = run(lambda t: 0.0 if t < 0.5 else 1.5, 2.0)
        self.assertLess(max(speeds(out, 0.0, 2.0)), 2.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
