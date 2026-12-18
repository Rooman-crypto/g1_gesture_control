import unittest
from types import SimpleNamespace

from g1.remote import BITS, Presses, held, remote_keys


def keys(*names):
    return sum(1 << BITS[n] for n in names)


class RemoteTest(unittest.TestCase):
    def test_keys_from_message(self):
        k = keys("A", "SELECT")
        msg = SimpleNamespace(wireless_remote=[0, 0, k & 0xFF, k >> 8] + [0] * 36)
        self.assertEqual(remote_keys(msg), k)
        self.assertTrue(held(k, "A"))
        self.assertTrue(held(k, "SELECT"))
        self.assertFalse(held(k, "B"))

    def test_one_press_one_action(self):
        p = Presses()
        self.assertEqual(p.update(keys("A")), {"A"})
        self.assertEqual(p.update(keys("A")), set())  # still held: nothing new
        self.assertEqual(p.update(keys("A", "X")), {"X"})
        self.assertEqual(p.update(0), set())
        self.assertEqual(p.update(keys("A")), {"A"})  # pressed again

    def test_held_at_start_doesnt_count(self):
        p = Presses()
        p.update(keys("START"))  # what the player does before its loop
        self.assertEqual(p.update(keys("START")), set())


if __name__ == "__main__":
    unittest.main()
