"""Battery percentage, from the battery management system (BmsState_.soc).

Which DDS topic the G1 publishes it on isn't documented clearly, so we
listen on the likely names and use whichever one answers (and say which, in
the terminal). Only listening: nothing is sent to the robot. If none answers,
the dashboard keeps showing the voltage only.
"""

import threading
import time

from .events import event

TOPICS = ("rt/lf/bmsstate", "rt/bmsstate")  # the likely names
SOC_WARN = 20  # %: battery low warning


class Battery:
    def __init__(self, monitor):
        self.monitor = monitor
        self.lock = threading.Lock()
        self.soc = None     # %, or None while nothing arrived
        self.topic = None   # the topic it came on
        self.time = None    # when (time.monotonic())
        self.warned = False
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
        if soc < SOC_WARN and not self.warned:
            self.warned = True
            event(f"WARNING: battery low: {soc}%", "warn")

    def percent(self):
        """The battery %, or None if nothing arrived in the last 5 s."""
        with self.lock:
            if self.time is None or time.monotonic() - self.time > 5.0:
                return None
            return self.soc
