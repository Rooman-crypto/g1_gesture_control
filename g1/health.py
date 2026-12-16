"""Loop health: is the control loop on time, does the robot's state keep
arriving, how often does the camera send. For the dashboard and the log.
A long gap (a stall) is also an event, so you see it in the terminal."""

import threading
import time

from .events import event

LATE = 2.0        # a control tick more than this many periods after the last one is late
WARN_EVERY = 10.0  # s: at most one stall warning this often (per thing measured)


class Rate:
    """Counts the ticks of something that should happen regularly. Every second
    it keeps a report of that second: how many per second, the longest gap
    between two ticks, and how many gaps were late."""

    def __init__(self, name, period=None, stall=None):
        """period: the expected time between ticks (s), or None if there is none.
        stall: a gap longer than this (s) is a warning event, or None."""
        self.name = name
        self.period = period
        self.stall = stall
        self.lock = threading.Lock()
        self.last = None
        self.start = None     # this second's window: when it started ...
        self.count = 0        # ... and what happened in it
        self.worst = 0.0
        self.late = 0
        self.report = None    # the last full second: {"rate", "worst_ms", "late"}
        self.late_total = 0
        self.last_warn = -1e9

    def tick(self):
        now = time.perf_counter()
        stalled = None  # the gap to warn about
        with self.lock:
            if self.last is None:
                self.start = now
            else:
                gap = now - self.last
                self.worst = max(self.worst, gap)
                if self.period and gap > LATE * self.period:
                    self.late += 1
                    self.late_total += 1
                if self.stall and gap > self.stall and now - self.last_warn > WARN_EVERY:
                    self.last_warn = now
                    stalled = gap
            self.last = now
            self.count += 1
            if now - self.start >= 1.0:
                self.report = {"rate": round(self.count / (now - self.start), 1),
                               "worst_ms": round(self.worst * 1000, 1), "late": self.late}
                self.start, self.count, self.worst, self.late = now, 0, 0.0, 0
        if stalled is not None:  # outside the lock: event() prints
            event(f"WARNING: {self.name}: nothing for {stalled * 1000:.0f} ms", "warn")

    def status(self):
        """For the dashboard: the last full second, and how long ago the last tick was."""
        with self.lock:
            if self.last is None:
                return None
            return dict(self.report or {}, ago_ms=round((time.perf_counter() - self.last) * 1000, 1),
                        period_ms=self.period and round(self.period * 1000, 2),
                        late_total=self.late_total)

    def worst_ms(self):
        """The longest gap of the last full second (for the log), or None."""
        report = self.report
        return report and report["worst_ms"]
