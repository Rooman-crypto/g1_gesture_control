"""player.py without --sim or --robot: find out what is there.

  sim         unitree_mujoco publishes rt/lowstate on domain 1, lo (this computer)
  real robot  a network card has an address in the G1's network 192.168.123.x

A wrong guess can't hurt the real robot: the sim's low-level commands only go
to domain 1 on lo, where the robot never listens. Robot mode still asks you
to press Enter before anything moves."""

import subprocess
import sys

from .netinfo import interfaces

ROBOT_NET = "192.168.123."  # the G1's own network (the robot is 192.168.123.161)
PROBE_SEC = 2.0             # how long to listen for the sim

# Runs in a separate Python: the SDK can be started only once per program, and
# the player still has to start it for the mode it finds.
_PROBE = """
import sys, time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
ChannelFactoryInitialize(int(sys.argv[1]), sys.argv[2])
got = []
sub = ChannelSubscriber("rt/lowstate", LowState_)
sub.Init(lambda msg: got.append(1), 10)
start = time.time()
while not got and time.time() - start < float(sys.argv[3]):
    time.sleep(0.05)
sys.exit(0 if got else 1)
"""


def sim_running(domain, iface):
    try:
        done = subprocess.run([sys.executable, "-c", _PROBE, str(domain), iface, str(PROBE_SEC)],
                              capture_output=True, timeout=PROBE_SEC + 10)
        return done.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def robot_interfaces():
    """[(name, ip)] of the network cards on the robot's network."""
    return [(name, ip) for name, ip, _ in interfaces() if ip.startswith(ROBOT_NET)]


def detect(domain, iface):
    """Returns ("sim", None), ("robot", interface name) or (None, why not)."""
    print("Looking for the sim and the robot...")
    robots = robot_interfaces()
    if sim_running(domain, iface):
        if robots:
            print(f"(The real robot is connected too, on {robots[0][0]}: "
                  f"python3 player.py --robot {robots[0][0]})")
        return "sim", None
    if len(robots) == 1:
        return "robot", robots[0][0]
    if robots:
        names = ", ".join(name for name, _ in robots)
        return None, f"Several networks lead to the robot ({names}): use --robot NAME."
    return None, (f"Found neither the sim (unitree_mujoco on domain {domain}, {iface}) "
                  f"nor the robot (a network card with a {ROBOT_NET}x address).\n"
                  "Start the sim first, or plug in the robot - or say it: --sim / --robot NAME.")
