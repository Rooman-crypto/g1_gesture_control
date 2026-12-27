import unittest

import socket

from launcher.command import camera_commands, player_commands, stop_player

FORM = {"mode": "sim", "hanging": True, "iface": "enp4s0", "policy": "", "imu-pitch": "3.0",
        "speed": "1.5", "temp-stop": "80", "turn-max": "0.3"}


def player(**changes):
    return player_commands({**FORM, **changes})[2:]  # without python and player.py


class LauncherCommandTests(unittest.TestCase):
    def test_sim_ignores_hanging_and_the_interface(self):
        self.assertEqual(player(), ["--sim", "--speed", "1.5"])

    def test_robot_hanging_with_policy(self):
        self.assertEqual(player(mode="robot", policy="v4.onnx"),
                         ["--robot", "enp4s0", "--hanging", "--policy", "v4.onnx",
                          "--imu-pitch", "3.0", "--speed", "1.5"])

    def test_no_policy_on_the_standing_robot(self):
        self.assertEqual(player(mode="robot", hanging=False, policy="v4.onnx"),
                         ["--robot", "enp4s0", "--speed", "1.5"])

    def test_only_changed_thresholds_are_sent(self):
        self.assertEqual(player(**{"temp-stop": "85"})[-2:], ["--temp-stop", "85"])

    def test_keepout_can_be_switched_off_in_every_mode(self):
        self.assertNotIn("--no-keepout", player(keepout=True))
        self.assertIn("--no-keepout", player(keepout=False))
        self.assertIn("--no-keepout", player(mode="robot", keepout=False))
        self.assertIn("--no-keepout", player(mode="robot", hanging=False, keepout=False))

    def test_hand_mode_checkbox(self):
        self.assertEqual(player(hand=True)[-1], "--hand")
        self.assertNotIn("--hand", player(hand=False))

    def test_camera(self):
        cmd = camera_commands({"camera": "1", "resolution": "1280x720, 30 fps", "model": "fast",
                               "host": "", "mirror": False})
        self.assertEqual(cmd[1:], ["camera.py", "teleop", "--camera", "1", "--width", "1280",
                                   "--height", "720", "--fps", "30", "--model", "lite"])

    def test_camera_window_checkbox(self):
        self.assertIn("--no-window", camera_commands({"no-window": True}))
        self.assertNotIn("--no-window", camera_commands({"no-window": False}))

    def test_stop_without_a_player_says_so(self):
        with socket.socket() as s:  # a port nobody listens on
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.assertEqual(stop_player(port), (False, "unreachable"))


if __name__ == "__main__":
    unittest.main()
