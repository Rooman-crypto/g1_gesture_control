"""What happened during a run, in one place: teleop starting and stopping,
gestures, dashboard clicks, warnings, notes. Every event is printed, kept for
the dashboard, and written into the log (its "event" column)."""

import collections
import threading
import time

KEEP = 300  # the dashboard shows the last ones

_lock = threading.Lock()
_events = collections.deque(maxlen=KEEP)
_count = 0


def event(text, kind="info"):
    """kind: "info", "warn" (shown in red/yellow) or "note" (typed on the dashboard)."""
    global _count  # pylint: disable=global-statement
    print(text)
    with _lock:
        _count += 1
        _events.append({"n": _count, "time": time.monotonic(),
                        "clock": time.strftime("%H:%M:%S"), "kind": kind, "text": text})


def since(n):
    """The events numbered after n (the newest has the biggest number)."""
    with _lock:
        return [e for e in _events if e["n"] > n]


def recent(count=60):
    with _lock:
        return list(_events)[-count:]
