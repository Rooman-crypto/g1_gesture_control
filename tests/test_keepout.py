import math
import os
import tempfile
import time
import unittest

from g1 import keepout
from g1.keepout import ARM_FIRST, KeepOut, TORSO, apply, chain, defaults
from g1.sim_poses import REST_POSE

# Reference positions in the torso frame, worked out from Unitree's g1.xml (with
# its meshes' own code, not this table): rest pose, and an odd pose with every joint moved.
REST_REF = {"left_elbow": (-0.0296, 0.18258, 0.0683), "left_hand_10cm": (0.023, 0.24159, -0.20467),
            "right_elbow": (-0.0296, -0.18257, 0.0683)}
ODD = [0.1 * ((i % 7) - 3) for i in range(29)]
ODD_REF = {"left_elbow": (0.05653, 0.12654, 0.06813), "left_hand_10cm": (0.33148, 0.08448, 0.03874),
           "right_elbow": (0.05831, -0.16316, 0.06955), "right_hand_10cm": (0.33637, -0.17886, 0.04084)}


def arm_bodies(side, arm7):
    first = ARM_FIRST[side]
    return chain(lambda b: arm7[b - first], first, first + 6, parent_of_first=TORSO)


def positions(q29):
    out = {}
    for side, name, part in (("L", "left", slice(15, 22)), ("R", "right", slice(22, 29))):
        R, p = arm_bodies(side, q29[part])
        f = ARM_FIRST[side]
        out[f"{name}_elbow"] = p[f + 3]
        tip = apply(R[f + 6], (0.1, 0, 0))
        out[f"{name}_hand_10cm"] = tuple(a + b for a, b in zip(p[f + 6], tip))
    return out


class KeepOutTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "keepout.json")

    def tearDown(self):
        self.dir.cleanup()

    def test_arm_positions_match_the_model(self):
        for q, ref in (([0.0] * 15 + list(REST_POSE), REST_REF), (ODD, ODD_REF)):
            got = positions(q)
            for name, want in ref.items():
                self.assertLess(math.dist(got[name], want), 0.002, name)

    def test_rest_pose_is_free(self):
        k = KeepOut(path=self.path)
        k.set({"thighs": True})
        for side, part in (("L", slice(0, 7)), ("R", slice(7, 14))):
            self.assertLessEqual(k.depth(side, REST_POSE[part])[0], 0.0, side)

    def test_hand_into_the_chest_stops_at_the_surface(self):
        k = KeepOut(path=self.path)
        k.limit(list(REST_POSE))
        # right arm swung forward and in, elbow bent: the hand would go through the chest
        into = list(REST_POSE)
        into[7:11] = [-0.8, -0.2, 1.4, -0.9]
        pose, touching = k.limit(into)
        self.assertEqual(touching["R"], "torso")
        self.assertIsNone(touching["L"])
        depth, _ = k.depth("R", pose[7:14])
        self.assertLessEqual(depth, 0.0)
        self.assertGreater(depth, -0.01)  # it got close: stopped at the surface, not far away
        self.assertEqual(pose[:7], list(REST_POSE[:7]))  # the other arm is free

    def test_arm_behind_the_back_is_stopped(self):
        k = KeepOut(path=self.path)
        k.limit(list(REST_POSE))
        back = list(REST_POSE)
        back[0], back[3] = 1.2, 0.3  # left arm swung far back
        _, touching = k.limit(back)
        self.assertEqual(touching["L"], "back wall")
        k.set({"back_wall": False})
        _, touching = k.limit(back)
        self.assertIsNone(touching["L"])

    def test_a_pose_already_inside_may_only_move_out(self):
        k = KeepOut(path=self.path)
        inside = list(REST_POSE)
        inside[7:11] = [-0.8, -0.2, 1.4, -0.9]
        k.set({"torso": False})
        k.limit(inside)  # allowed while the torso was off
        k.set({"torso": True})
        pose, _ = k.limit(list(REST_POSE))  # out: allowed
        self.assertEqual(pose, list(REST_POSE))

    def test_settings_stay_in_range_and_the_robot_keeps_the_body_on(self):
        k = KeepOut(robot=True, path=self.path)
        c = k.set({"head_radius": 0.01, "torso_width": 9.0, "torso": False, "thighs": True, "bogus": 1})
        self.assertEqual(c["head_radius"], keepout.SIZES["head_radius"][1])
        self.assertEqual(c["torso_width"], keepout.SIZES["torso_width"][2])
        self.assertTrue(c["torso"])
        self.assertTrue(c["thighs"])
        self.assertNotIn("bogus", c)
        self.assertEqual(KeepOut(robot=True, path=self.path).config, c)  # saved
        self.assertEqual(k.reset(), {**defaults(), "torso": True})

    def test_fast_enough_for_500_hz(self):
        k = KeepOut(path=self.path)
        k.set({"thighs": True})
        k.limit(list(REST_POSE))
        into = list(REST_POSE)
        into[7:11] = [-0.8, -0.2, 1.4, -0.9]
        t = time.perf_counter()
        for _ in range(50):
            k.take_over(list(REST_POSE))
            k.limit(into)  # the slow case: one arm cut back
        per_tick = (time.perf_counter() - t) / 50
        self.assertLess(per_tick, 0.002, f"{per_tick * 1000:.2f} ms")


if __name__ == "__main__":
    unittest.main()
