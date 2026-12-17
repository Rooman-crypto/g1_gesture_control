"""The player's announcement (g1/discovery.py) carries its teleop mode."""

import unittest

from g1.discovery import BEACON, parse_beacon


class BeaconTest(unittest.TestCase):
    def test_hand_mode(self):
        self.assertEqual(parse_beacon(f"{BEACON} ab12cd34 hand".encode()), ("ab12cd34", "hand"))

    def test_default_is_arm_shape(self):
        self.assertEqual(parse_beacon(f"{BEACON} ab12cd34 shape".encode()), ("ab12cd34", "shape"))

    def test_an_older_player_counts_as_arm_shape(self):
        self.assertEqual(parse_beacon(f"{BEACON} ab12cd34".encode()), ("ab12cd34", "shape"))

    def test_anything_else_is_ignored(self):
        self.assertIsNone(parse_beacon(b"hello"))
        self.assertIsNone(parse_beacon(f"{BEACON} a b c".encode()))


if __name__ == "__main__":
    unittest.main()
