import unittest
from types import SimpleNamespace
from unittest import mock

from g1 import battery
from g1.battery import Battery, level


class BatteryTest(unittest.TestCase):
    def warnings(self, *percents):
        """The warnings while the battery reads these percents, one after the other."""
        b = Battery(monitor=None)
        with mock.patch.object(battery, "event") as event:
            for soc in percents:
                b.on_bms("rt/lf/bmsstate", SimpleNamespace(soc=soc))
            return [c.args[0] for c in event.call_args_list if "warn" in c.args]

    def test_level(self):
        self.assertEqual([level(p) for p in (None, 100, 26, 25, 16, 15, 0)],
                         [None, "ok", "ok", "low", "low", "empty", "empty"])

    def test_each_level_warns_once(self):
        found = self.warnings(30, 26, 25, 24, 26, 25, 16, 15, 14, 15)
        self.assertEqual(len(found), 2)
        self.assertIn("battery low: 25%", found[0])
        self.assertIn("almost empty: 15%", found[1])

    def test_starting_almost_empty_warns_once(self):
        found = self.warnings(9, 9, 8)
        self.assertEqual(len(found), 1)
        self.assertIn("almost empty: 9%", found[0])


if __name__ == "__main__":
    unittest.main()
