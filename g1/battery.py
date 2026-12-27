"""Battery percentage, from the battery management system (BmsState_.soc).

Which DDS topic the G1 publishes it on isn't documented clearly, so we
listen on the likely names and use whichever one answers (and say which, in
the terminal). Only listening: nothing is sent to the robot. If none answers,
the dashboard keeps showing the voltage only.

Low battery only warns (terminal, log, a banner on the dashboard): nothing
here ever stops or moves the robot.
"""

import threading
import time

from . import thresholds
from .events import event

TOPICS = ("rt/lf/bmsstate", "rt/bmsstate")  # the likely names
# the warning levels: see thresholds.py (battery_low, battery_empty)


def level(soc):
    """"ok", "low" or "empty" for a battery %, None when it isn't known."""
    if soc is None:
        return None
    if soc <= thresholds.get("battery_empty"):
        return "empty"
    return "low" if soc <= thresholds.get("battery_low") else "ok"


WARNINGS = {
    "low": "WARNING: battery low: {}% - finish soon",
    "empty": "WARNING: battery almost empty: {}% - stop now and charge it",
}


class Battery:
    def __init__(self, monitor):
        self.monitor = monitor
        self.lock = threading.Lock()
        self.soc = None     # %, or None while nothing arrived
        self.topic = None   # the topic it came on
        self.time = None    # when (time.monotonic())
        self.warned = set()  # the levels already warned about: each once a run
        self.subs = []

    def start(self):
        """Call after ChannelFactoryInitialize. Never fails: no battery % is fine."""
        try:
            from unitree_sdk2py.core.channel import ChannelSubscriber
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import BmsState_
        except ImportError:
            print("Battery %: this unitree_sdk2py has no BmsState_ - voltage only")
            return
        for topic in TOPICS:
            try:
                sub = ChannelSubscriber(topic, BmsState_)
                sub.Init(lambda msg, topic=topic: self.on_bms(topic, msg), 10)
                self.subs.append(sub)
            except Exception as e:  # pylint: disable=broad-except
                print(f"Battery %: can't listen on {topic} ({type(e).__name__}: {e})")
        self.monitor.battery = self

    def on_bms(self, topic, msg):
        soc = int(msg.soc)
        with self.lock:
            first = self.topic is None
            if first:
                self.topic = topic
            elif topic != self.topic:
                return
            self.soc, self.time = soc, time.monotonic()
        if first:
            event(f"battery: {soc}% (found on topic {topic})")
        now = level(soc)
        if now in WARNINGS and now not in self.warned:
            self.warned.add(now)
            event(WARNINGS[now].format(soc), "warn")

    def percent(self):
        """The battery %, or None if nothing arrived in the last 5 s."""
        with self.lock:
            if self.time is None or time.monotonic() - self.time > 5.0:
                return None
            return self.soc
