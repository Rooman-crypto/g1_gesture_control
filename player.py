"""
player.py - the robot side of g1_gesture_control. Runs on Linux (needs unitree_sdk2py).

    python3 player.py                  the sim (unitree_mujoco, domain 1, lo)
    python3 player.py --robot enp2s0   the real robot, on this network interface

Both play the gestures camera.py sends, and copy your arms while it sends arm
angles (camera.py teleop) - they switch by themselves. You can also type a
gesture name or id in this terminal ('list' shows them).

Sim: low-level joint commands on rt/lowcmd (every motor). Never used on the
real robot, it would take over from its balance controller. Robot: premade
actions (G1ArmActionClient) and teleop on rt/arm_sdk (arms only, the robot
keeps balancing).
"""

import argparse

from g1.gestures import DEFAULT_PORT
from g1.teleop_follower import TELEOP_SPEED


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", metavar="IFACE",
                        help="use the REAL robot through this network interface (e.g. enp2s0)")
    parser.add_argument("--speed", type=float, default=TELEOP_SPEED,
                        help=f"teleop: fastest arm joint speed in rad/s (default {TELEOP_SPEED})")
    parser.add_argument("--iface", default="lo", help="sim mode: network interface (default lo)")
    parser.add_argument("--domain", type=int, default=1, help="sim mode: DDS domain id (default 1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="UDP port to listen on")
    args = parser.parse_args()

    try:
        if args.robot:
            from g1.robot_player import run_robot  # the SDK is only imported when needed
            run_robot(args)
        else:
            if args.domain == 0:
                parser.error("domain 0 is the real robot - use --robot IFACE instead")
            from g1.sim_player import run_sim
            run_sim(args)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
