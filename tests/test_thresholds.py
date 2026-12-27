import argparse
import unittest

from g1 import battery, thresholds


def parse(*options):
    parser = argparse.ArgumentParser()
    thresholds.add_options(parser)
    return parser.parse_args(list(options))


class ThresholdTests(unittest.TestCase):
    def tearDown(self):
        thresholds.set_from_args(parse())  # back to the defaults for the other tests

    def test_defaults_are_inside_their_ranges(self):
        self.assertIsNone(thresholds.check(parse()))
        self.assertEqual(thresholds.changed(), {})

    def test_out_of_range_is_refused(self):
        self.assertIn("--temp-stop", thresholds.check(parse("--temp-stop", "120")))
        self.assertIn("--tilt-stop", thresholds.check(parse("--tilt-stop", "40")))
        self.assertIn("--turn-max", thresholds.check(parse("--turn-max", "-0.1")))

    def test_levels_must_be_in_order(self):
        self.assertIsNotNone(thresholds.check(parse("--temp-warn", "85", "--temp-stop", "80")))
        self.assertIsNotNone(thresholds.check(parse("--battery-low", "20", "--battery-empty", "20")))

    def test_set_values_are_used(self):
        thresholds.set_from_args(parse("--battery-low", "40", "--battery-empty", "30", "--temp-stop", "85"))
        self.assertEqual(battery.level(35), "low")
        self.assertEqual(battery.level(30), "empty")
        self.assertEqual(thresholds.changed(), {"battery_low": 40, "battery_empty": 30, "temp_stop": 85})


if __name__ == "__main__":
    unittest.main()
