import unittest
from types import SimpleNamespace

from g1.dashboard import Dashboard
from g1.monitor import Monitor


class Page:
    """Takes the answers instead of a browser."""

    def __init__(self, dash):
        self.dash = dash
        dash.send_json = lambda req, data: setattr(self, "answer", data)

    def get(self, path):
        self.dash.get(SimpleNamespace(path=path))
        return self.answer


class DashboardTest(unittest.TestCase):
    def test_waits_until_the_player_runs(self):
        dash = Dashboard(port=0)
        page = Page(dash)
        dash.waiting("type hanging")
        info, state = page.get("/api/info"), page.get("/api/state")
        self.assertEqual((info["kind"], info["gestures"], info["can_damp"]), ("waiting", [], False))
        self.assertEqual(state["waiting"], "type hanging")
        self.assertEqual(state["run"], info["run"])
        self.assertEqual(page.get("/api/history"), [])
        for do in ("damp", "play", "pause", "teleop", "turn", "policy"):
            self.assertFalse(dash.control({"do": do})["ok"])

        damped = []
        arms = SimpleNamespace(available=[], paused=False, mode_text=lambda: "idle",
                               follower=SimpleNamespace(speed=1.0))
        dash.attach("hanging", Monitor("hanging", log=False), arms, damp=lambda: damped.append(1))
        info2, state2 = page.get("/api/info"), page.get("/api/state")
        self.assertEqual((info2["kind"], info2["can_damp"]), ("hanging", True))
        self.assertNotIn("waiting", state2)
        self.assertEqual(state2["run"], info2["run"])
        self.assertNotEqual(info2["run"], info["run"])  # an open page loads itself again
        self.assertTrue(dash.control({"do": "damp"})["ok"])
        self.assertEqual(damped, [1])


if __name__ == "__main__":
    unittest.main()
