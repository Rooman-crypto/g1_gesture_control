import math
import os
import unittest

from g1.policy import (ARM_COMMAND_IDS, observation, phase, projected_gravity, tilt_degrees,
                       PHASE_PERIOD)
from g1.policy_legs import (PolicyLegs, STAND_UP_SEC, START_BLEND_SEC, UPRIGHT_SEC, ROBOT_STAND_UP_SEC,
                            HOLD_SEC, LIMITS)

POLICY_FILE = os.environ.get("G1_POLICY", "D:/g1_teleop_v3/policy.onnx")
UPRIGHT = [1.0, 0.0, 0.0, 0.0]


def quat_about_y(deg):
    a = math.radians(deg) / 2
    return [math.cos(a), 0.0, math.sin(a), 0.0]


class ObservationTest(unittest.TestCase):
    def test_gravity_upright_and_pitched(self):
        self.assertEqual(projected_gravity(UPRIGHT), [-0.0, -0.0, -1.0])
        g = projected_gravity(quat_about_y(30))  # leaning forward 30 degrees
        for a, b in zip(g, [0.5, 0.0, -math.cos(math.radians(30))]):
            self.assertAlmostEqual(a, b, places=6)
        self.assertAlmostEqual(tilt_degrees(g), 30.0, places=4)

    def test_imu_pitch_correction(self):
        from g1.policy import imu_correction, correct_imu
        # the IMU reads 6 degrees back (pitch -6) while the robot is upright
        measured = quat_about_y(-6)
        q, gyro = correct_imu(measured, [0.0, 0.0, 0.5], imu_correction(-6))
        self.assertAlmostEqual(tilt_degrees(projected_gravity(q)), 0.0, places=6)
        for a, b in zip(gyro, [0.0, 0.0, 0.5]):  # a turn about the vertical stays one
            self.assertAlmostEqual(a, b, delta=0.06)
        # really leaning forward 10 degrees: corrected, it reads 10
        q, _ = correct_imu(quat_about_y(4), [0, 0, 0], imu_correction(-6))
        g = projected_gravity(q)
        self.assertAlmostEqual(tilt_degrees(g), 10.0, places=6)
        self.assertGreater(g[0], 0)  # forward, like quat_about_y(+10)
        # facing another way (turned 60 degrees): still upright after the correction
        w, z = math.cos(math.radians(30)), math.sin(math.radians(30))
        a, b = measured[0], measured[2]  # measured = rotation about y: (a, 0, b, 0)
        turned = [w * a, -z * b, w * b, z * a]  # yaw * measured
        q, _ = correct_imu(turned, [0, 0, 0], imu_correction(-6))
        self.assertAlmostEqual(tilt_degrees(projected_gravity(q)), 0.0, places=6)

    def test_phase_is_zero_when_standing(self):
        self.assertEqual(phase(0.37, 0.0), [0.0, 0.0])
        self.assertEqual(phase(0.37, 0.1), [0.0, 0.0])  # training: <= 0.1 is standing
        s, c = phase(PHASE_PERIOD / 4, 0.5)
        self.assertAlmostEqual(s, 1.0)
        self.assertAlmostEqual(c, 0.0)

    def test_order_and_size(self):
        default = [0.25 * i for i in range(29)]  # exact in binary
        q = [d + 0.5 for d in default]
        dq = [float(i) for i in range(29)]
        targets = [0.0] * 29
        for i in ARM_COMMAND_IDS:
            targets[i] = default[i] + 1.0
        last = [7.0] * 15
        obs = observation([1, 2, 3], UPRIGHT, -0.4, targets, q, dq, default, last, 0.0)
        self.assertEqual(len(obs), 92)
        self.assertEqual(obs[0:3], [1, 2, 3])
        self.assertEqual(obs[5], -1.0)                 # gravity z
        self.assertEqual(obs[6:9], [0.0, 0.0, -0.4])   # turn command
        self.assertEqual(obs[9:17], [1.0] * 8)         # arm targets minus default
        self.assertEqual(obs[17:19], [0.0, 1.0])       # phase at t = 0, turning
        for a in obs[19:48]:
            self.assertAlmostEqual(a, 0.5)
        self.assertEqual(obs[48:77], dq)
        self.assertEqual(obs[77:92], last)


class FakePolicy:
    def __init__(self):
        self.default = [0.1] * 29
        self.kp = [50.0] * 29
        self.kd = [2.0] * 29
        self.steps = 0
        self.turns = []

    def reset(self):
        self.steps = 0

    def step(self, gyro, quat, turn, arm_targets, q, dq):
        self.steps += 1
        self.turns.append(turn)
        return [0.2] * 15


class PolicyLegsTest(unittest.TestCase):
    DT = 0.002

    def run_ticks(self, legs, n, quat=UPRIGHT, t0=0.0):
        out = None
        for i in range(n):
            out = legs.step(t0 + i * self.DT, [0, 0, 0], quat, [0.0] * 29, [0.0] * 29, [0.0] * 29)
        return out

    def test_stands_up_then_policy_runs_at_50_hz(self):
        p = FakePolicy()
        legs = PolicyLegs(p, [0.0] * 29, self.DT)
        targets, _, _ = self.run_ticks(legs, int(STAND_UP_SEC / 2 / self.DT))
        self.assertTrue(0.0 < targets[0] < 0.1)        # on its way to the default pose
        self.assertEqual(p.steps, 0)
        self.run_ticks(legs, int(STAND_UP_SEC / 2 / self.DT) + 1)
        self.assertEqual(legs.state, "policy")
        p.steps = 0
        targets, kp, _ = self.run_ticks(legs, 100)    # 0.2 s
        self.assertEqual(p.steps, 10)
        held = legs.held[0]
        self.assertTrue(held < targets[0] < 0.2)      # still blending in from the held pose
        self.assertEqual(kp, [50.0] * 15)
        targets, _, _ = self.run_ticks(legs, int(START_BLEND_SEC / self.DT))
        self.assertEqual(targets, [0.2] * 15)         # blended in: the policy's own targets

    def test_fall_makes_legs_soft_and_upright_restarts(self):
        legs = PolicyLegs(FakePolicy(), [0.0] * 29, self.DT)
        self.run_ticks(legs, int(STAND_UP_SEC / self.DT) + 5)
        _, kp, kd = self.run_ticks(legs, 1, quat=quat_about_y(60))
        self.assertEqual(legs.state, "fallen")
        self.assertEqual(kp, [0.0] * 15)
        self.assertEqual(kd, [2.0] * 15)
        self.run_ticks(legs, int(UPRIGHT_SEC / self.DT) - 10)
        self.assertEqual(legs.state, "fallen")
        self.run_ticks(legs, 20)
        self.assertEqual(legs.state, "standing up")

    def test_turn_is_clamped_and_springs_back(self):
        p = FakePolicy()
        legs = PolicyLegs(p, [0.0] * 29, self.DT)
        self.assertEqual(legs.set_turn(5.0, 10.0), 0.6)
        self.assertEqual(legs.turn(10.3), 0.6)
        self.assertEqual(legs.turn(10.6), 0.0)  # the page stopped sending it

    def test_turn_command_changes_are_logged(self):
        from unittest import mock
        p = FakePolicy()
        legs = PolicyLegs(p, [0.0] * 29, self.DT)
        self.run_ticks(legs, int(STAND_UP_SEC / self.DT) + 1)
        with mock.patch("g1.policy_legs.event") as ev:
            legs.set_turn(0.4, 100.0)
            self.run_ticks(legs, 50, t0=100.0)    # turning: logged once
            legs.set_turn(0.45, 100.1)
            self.run_ticks(legs, 50, t0=100.1)    # a small change: not logged
            self.run_ticks(legs, 500, t0=101.0)   # the page stopped sending: stop logged
        texts = [c.args[0] for c in ev.call_args_list]
        self.assertEqual(len(texts), 2, texts)
        self.assertIn("+0.40", texts[0])
        self.assertIn("stop", texts[1])

    def test_shows_how_fast_it_really_turns(self):
        legs = PolicyLegs(FakePolicy(), [0.0] * 29, self.DT)
        for i in range(500):  # 1 s turning left at 0.4 rad/s
            legs.step(i * self.DT, [0, 0, 0.4], UPRIGHT, [0.0] * 29, [0.0] * 29, [0.0] * 29)
        self.assertAlmostEqual(legs.status(1.0)["yaw_rate"], 0.4, places=2)


class RobotPolicyLegsTest(unittest.TestCase):
    """The real robot: no automatic start, a guard stops it for good."""
    DT = 0.002

    def tick(self, legs, n=1, quat=UPRIGHT, dq=None):
        out = None
        for _ in range(n):
            out = legs.step(0.0, [0, 0, 0], quat, [0.0] * 29, dq or [0.0] * 29, [0.0] * 29)
        return out

    def ready_legs(self):
        p = FakePolicy()
        legs = PolicyLegs(p, [0.0] * 29, self.DT, robot=True)
        self.tick(legs, int(ROBOT_STAND_UP_SEC / self.DT) + 1)
        return p, legs

    def test_waits_for_start(self):
        p, legs = self.ready_legs()
        self.assertEqual(legs.state, "ready")
        self.tick(legs, 1000)
        self.assertEqual((legs.state, p.steps), ("ready", 0))
        legs.start()
        self.tick(legs, 10)
        self.assertEqual((legs.state, p.steps), ("policy", 1))

    def test_start_only_when_ready(self):
        p = FakePolicy()
        legs = PolicyLegs(p, [0.0] * 29, self.DT, robot=True)
        self.assertIn("only when", legs.start())
        self.tick(legs, 10)
        self.assertEqual(legs.state, "standing up")

    def test_stop_goes_back_to_the_pose_and_waits(self):
        p, legs = self.ready_legs()
        legs.start()
        self.tick(legs, 50)
        legs.stop()
        self.tick(legs, 1)
        self.assertEqual(legs.state, "holding")
        targets, _, _ = self.tick(legs, int(HOLD_SEC / self.DT) + 1)
        self.assertEqual(legs.state, "ready")
        self.assertEqual(targets, [0.1] * 15)

    def test_tilt_trips_and_never_restarts(self):
        p, legs = self.ready_legs()
        self.tick(legs, 1, quat=quat_about_y(30))  # not running yet: no guard
        self.assertEqual(legs.state, "ready")
        legs.start()
        self.tick(legs, 5)
        _, kp, _ = self.tick(legs, 1, quat=quat_about_y(25))
        self.assertEqual(legs.state, "tripped")
        self.assertIn("tilted", legs.trip)
        self.assertEqual(kp, [0.0] * 15)
        self.tick(legs, int(5 / self.DT))  # upright for 5 s: stays stopped
        self.assertEqual(legs.state, "tripped")

    def test_fast_joint_trips(self):
        p, legs = self.ready_legs()
        dq = [0.0] * 29
        dq[3] = -25.0
        self.tick(legs, 1, dq=dq)
        self.assertEqual(legs.state, "tripped")
        self.assertIn("left knee", legs.trip)

    def test_bad_output_trips(self):
        p, legs = self.ready_legs()
        p.step = lambda *a: [float("nan")] * 15
        legs.start()
        self.tick(legs, 1)
        self.assertEqual(legs.state, "tripped")

    def test_targets_stay_inside_the_limits(self):
        p, legs = self.ready_legs()
        p.step = lambda *a: [5.0] * 15
        legs.start()
        targets, _, _ = self.tick(legs, 1)
        for t, (lo, hi) in zip(targets, LIMITS):
            self.assertLess(t, hi)
            self.assertGreater(t, lo)

    def test_turns_slower_than_the_sim(self):
        _, legs = self.ready_legs()
        self.assertEqual(legs.set_turn(0.6, 0.0), 0.3)


@unittest.skipUnless(os.path.exists(POLICY_FILE), f"no policy file at {POLICY_FILE}")
class RealPolicyTest(unittest.TestCase):
    def test_still_default_stance_gives_nearby_targets(self):
        try:
            from g1.policy import Policy
            p = Policy(POLICY_FILE)
        except ImportError:
            self.skipTest("onnxruntime or numpy not installed")
        q = list(p.default)
        for _ in range(50):
            targets = p.step([0, 0, 0], UPRIGHT, 0.0, q, q, [0.0] * 29)
        self.assertEqual(len(targets), 15)
        self.assertLess(max(abs(a - b) for a, b in zip(targets, p.default)), 0.5)
        self.assertEqual(len(p.kp), 29)


if __name__ == "__main__":
    unittest.main()
