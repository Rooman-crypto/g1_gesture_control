import math
import os
import unittest

from g1.policy import (ARM_COMMAND_IDS, observation, phase, projected_gravity, tilt_degrees,
                       PHASE_PERIOD)
from g1.policy_legs import PolicyLegs, STAND_UP_SEC, UPRIGHT_SEC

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
        self.assertEqual(targets, [0.2] * 15)
        self.assertEqual(kp, [50.0] * 15)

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

    def test_shows_how_fast_it_really_turns(self):
        legs = PolicyLegs(FakePolicy(), [0.0] * 29, self.DT)
        for i in range(500):  # 1 s turning left at 0.4 rad/s
            legs.step(i * self.DT, [0, 0, 0.4], UPRIGHT, [0.0] * 29, [0.0] * 29, [0.0] * 29)
        self.assertAlmostEqual(legs.status(1.0)["yaw_rate"], 0.4, places=2)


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
