"""StallGuard (g1/stall.py): an arm pushing hard against something gets soft."""

import types
import unittest
from unittest import mock

import g1.stall as st

NAMES = [f"j{i}" for i in range(29)]


def motors(q, dq=0.0, tau=0.0, joint=17):
    """29 motors at rest; `joint` at angle q, speed dq, torque tau."""
    out = [types.SimpleNamespace(q=0.0, dq=0.0, tau_est=0.0) for _ in range(29)]
    out[joint] = types.SimpleNamespace(q=q, dq=dq, tau_est=tau)
    return out


def run(guard, seconds, make, cmd):
    t = 0.0
    while t < seconds:
        guard.update(t, make(t), cmd, None)
        t += 0.02
        if guard.soft["L"]:
            return t
    return None


class StallTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(st, "event")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_hard_push_trips_quickly(self):
        # like the real log: the shoulder yaw at full torque, 1 rad short of
        # its target, trembling a little (which the 2 s rule never caught)
        cmd = [0.0] * 14
        cmd[2] = 1.0
        guard = st.StallGuard(NAMES)
        when = run(guard, 3.0, lambda t: motors(0.4, 0.2 if int(t * 50) % 3 else -0.2, 28.8), cmd)
        self.assertIsNotNone(when)
        self.assertLess(when, 0.5)

    def test_a_fast_move_is_not_a_stall(self):
        # the arm far behind its target but moving fast: not stuck
        cmd = [0.0] * 14
        cmd[2] = 1.0
        guard = st.StallGuard(NAMES)
        self.assertIsNone(run(guard, 3.0, lambda t: motors(0.4, 2.0, 28.8), cmd))

    def test_a_gentle_push_still_waits(self):
        # 5 Nm: no hurry, the old 2 s rule
        cmd = [0.0] * 14
        cmd[2] = 1.0
        guard = st.StallGuard(NAMES)
        when = run(guard, 3.0, lambda t: motors(0.4, 0.0, 5.0), cmd)
        self.assertIsNotNone(when)
        self.assertGreater(when, 1.9)


    def test_a_soft_arm_sagging_under_its_weight_is_not_stuck(self):
        # sim log, policy gains (kp 14.25): the shoulder held 0.33 rad short
        # of its target with 4.7 Nm, still - just gravity
        cmd = [0.0] * 14
        cmd[0] = 1.47
        guard = st.StallGuard(NAMES)
        guard.set_arm_kp([14.251] * 5 + [16.778] * 2 + [14.251] * 5 + [16.778] * 2)
        self.assertIsNone(run(guard, 5.0, lambda t: motors(1.14, tau=4.7, joint=15), cmd))
        # but blocked far from the target and pushing, it still trips
        self.assertIsNotNone(run(guard, 5.0, lambda t: motors(-0.4, tau=12.0, joint=15), cmd))


if __name__ == "__main__":
    unittest.main()
