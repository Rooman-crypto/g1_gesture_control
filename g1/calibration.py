"""Gesture calibration (press c in gestures mode): measures YOUR rest /
arms-up / arms-wide poses and sets the limits the rules use. Saved in
calibration.json next to camera.py."""

import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder
DOWN_BELOW = -1.1      # wrist more than this many shoulder widths below the shoulder = arm down
HUG_OUT = 0.6          # wrists this far outside the shoulders = arms open for a hug

CALIB_PATH = os.path.join(HERE, "calibration.json")
CALIB_READY_SEC = 3.0  # countdown before each calibration pose
CALIB_HOLD_SEC = 2.0   # how long each pose is measured


class Calib:
    """The limits that depend on the person and the camera position."""

    def __init__(self):
        self.down_below = DOWN_BELOW  # wrist lower than this = arm down
        self.high_above = None        # wrist higher than this = HIGH (None: nose + HEAD_TOP)
        self.hug_out = HUG_OUT        # wrists further out than this = hug
        self.source = "defaults"

    def load(self, path=CALIB_PATH):
        if not os.path.exists(path):
            return False
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.down_below = data["down_below"]
        self.high_above = data["high_above"]
        self.hug_out = data["hug_out"]
        self.source = "calibrated"
        return True

    def save(self, measured, path=CALIB_PATH):
        data = {"down_below": self.down_below, "high_above": self.high_above,
                "hug_out": self.hug_out, "measured": measured}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)


calib = Calib()  # used by measure() and classify()

class Calibrator:
    """Guides you through 3 poses and sets `calib` from your own body.
    Call update() every frame; it returns the text to show on screen."""

    STEPS = [
        ("rest", "Arms relaxed at your sides"),
        ("up", "Both arms straight up"),
        ("wide", "Both arms straight out to the sides"),
    ]

    def __init__(self, t):
        self.step = 0
        self.step_start = t
        self.samples = []
        self.measured = {}
        self.done = False
        self.message = ""

    def update(self, f, t):
        key, instruction = self.STEPS[self.step]
        elapsed = t - self.step_start
        if elapsed < CALIB_READY_SEC:
            left = math.ceil(CALIB_READY_SEC - elapsed)
            again = f"  [{self.message}]" if self.message else ""
            return f"CALIBRATION {self.step + 1}/3: {instruction}  ({left}){again}"

        if f is not None and f["R"].visible and f["L"].visible:
            self.samples.append((f["R"], f["L"], f["nose_up"]))
        if elapsed < CALIB_READY_SEC + CALIB_HOLD_SEC:
            return f"CALIBRATION {self.step + 1}/3: {instruction}  - hold still..."

        # This pose is measured: check it and go to the next one.
        problem = self.finish_step(key)
        if problem:
            print("Calibration:", problem)
            self.message = problem
        else:
            self.message = ""
            self.step += 1
        self.samples = []
        self.step_start = t
        if self.step == len(self.STEPS):
            self.apply()
            self.done = True
        return f"CALIBRATION: {self.message}" if problem else "CALIBRATION: ok, next pose"

    def finish_step(self, key):
        """Store what was measured. Returns a problem text, or None if fine."""
        if len(self.samples) < 10:
            if key == "rest":  # wrists may be out of the picture at rest: that's ok
                self.measured["rest_up"] = None
                return None
            return "could not see both arms, again"
        ups = [a.up for r, l, _ in self.samples for a in (r, l)]
        outs = [a.out for r, l, _ in self.samples for a in (r, l)]
        nose = statistics.median(n for _, _, n in self.samples)
        if key == "rest":
            self.measured["rest_up"] = statistics.median(ups)
        elif key == "up":
            high = statistics.median(ups)
            if high < nose + 0.3:
                return "hands were not above the head, again"
            self.measured["up_up"] = high
            self.measured["nose_up"] = nose
        elif key == "wide":
            wide = statistics.median(outs)
            if wide < 0.5:
                return "arms were not out to the sides, again"
            self.measured["wide_out"] = wide
        return None

    def apply(self):
        m = self.measured
        if m.get("rest_up") is not None:
            # "Down" = below 65% of the way from shoulder to your resting wrist.
            calib.down_below = min(-0.6, max(-1.5, 0.65 * m["rest_up"]))
        # "High" = a bit under half way from your nose to your raised wrists.
        calib.high_above = m["nose_up"] + 0.45 * (m["up_up"] - m["nose_up"])
        # "Hug" = arms at least half as wide as your full stretch.
        calib.hug_out = min(1.2, max(0.3, 0.5 * m["wide_out"]))
        calib.source = "calibrated"
        calib.save(m)
        print(f"Calibration saved to {CALIB_PATH}: down < {calib.down_below:.2f}, "
              f"high > {calib.high_above:.2f}, hug > {calib.hug_out:.2f}")
