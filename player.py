"""
player.py - plays arm gestures on the G1 with unitree_sdk2py.
Runs on the Linux computer (the SDK does not work on Windows).

Gestures come from:
  * camera.py --sim  (UDP, gesture name as text), or
  * typing a gesture name or id in this terminal ('list' shows them).

Two modes:

  SIM    python3 player.py
         Low level: sends joint targets on "rt/lowcmd" 500 times a second, using
         the keyframes in SIM_GESTURES below (the sim has no premade moves).
         For unitree_mujoco only (domain 1, lo).

  TELEOP python3 player.py --teleop
         Sim only: the arms copy yours (camera: camera.py --teleop).
         Speed-limited; arms that are not tracked go back to rest.

  ROBOT  python3 player.py --robot enp2s0
         Uses Unitree's premade arm actions (G1ArmActionClient) on domain 0 and
         the given network interface. The robot's own controller keeps
         balancing while the arms move.

The low-level SIM mode is never used on the real robot: it would command every
motor, legs included, and take over from the balance controller.
"""

import argparse

from g1.teleop_follower import TELEOP_SPEED


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", metavar="IFACE",
                        help="use the REAL robot through this network interface (e.g. enp2s0)")
    parser.add_argument("--all", action="store_true",
                        help="robot mode: enable all 16 actions, not just the basic ones")
    parser.add_argument("--teleop", action="store_true",
                        help="sim mode: copy your arms (camera: camera.py --teleop)")
    parser.add_argument("--speed", type=float, default=TELEOP_SPEED,
                        help=f"teleop: fastest arm joint speed in rad/s (default {TELEOP_SPEED})")
    parser.add_argument("--iface", default="lo", help="sim mode: network interface (default lo)")
    parser.add_argument("--domain", type=int, default=1, help="sim mode: DDS domain id (default 1)")
    parser.add_argument("--port", type=int, default=9870, help="UDP port to listen on")
    args = parser.parse_args()

    try:
        if args.robot and args.teleop:
            parser.error("teleoperation of the real robot is not ready yet - sim only")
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
