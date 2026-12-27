"""
player.py - the robot side of g1_gesture_control. Runs on Linux (needs unitree_sdk2py).

    python3 player.py                  finds the sim or the real robot by itself
    python3 player.py --sim            the sim (unitree_mujoco, domain 1, lo)
    python3 player.py --robot eth0     the real robot, on this network interface
    python3 player.py --robot eth0 --hanging
                                       the real robot hanging from its gantry:
                                       Unitree's controller off

All copy your arms while camera.py sends arm angles (camera.py teleop) or the
dashboard's sliders move. The standing robot also plays the gestures camera.py
sends (Unitree's premade actions; also during teleop: teleop lets go of the
arms, the action plays, teleop takes them again) - type a gesture name or id
in its terminal too ('list' shows them). Sim and hanging: teleop only.

    --hand    camera.py teleop reads your arm in hand mode: the robot's hand
              goes where yours is (newer, less tested). Default: the robot
              copies your arm's shape.

    python3 player.py --sim --policy policy.onnx
              a trained policy (unitree_rl_mjlab, task Unitree-G1-Teleop-Flat)
              balances the legs and the waist while teleop moves the arms;
              turn on the spot with the dashboard's turn slider.
              Needs: pip install onnxruntime numpy
    python3 player.py --robot eth0 --hanging --policy policy.onnx
              the same on the real robot, ONLY on the gantry: it starts when
              you press START, and any guard switches it to damping mode
              (see g1/policy_legs.py). Never without the rope.

Every run is logged to logs/ (joints, torques, temperatures, tilt), with a
status line every few seconds and a summary at the end. The dashboard
(a web page, the link is printed at the start) shows it all live.

Sim: low-level joint commands on rt/lowcmd (every motor). Never used on the
real robot, it would take over from its balance controller. Robot: premade
actions (G1ArmActionClient) and teleop on rt/arm_sdk (arms only, the robot
keeps balancing). Hanging: like the sim, on the real robot hanging (its feet
off the ground), teleop only; SELECT on the remote or Ctrl+C switches it to damping
mode (all joints soft).
"""

import argparse
import hashlib

from g1.dashboard import DEFAULT_PORT as DASHBOARD_PORT, Dashboard
from g1 import thresholds
from g1.gestures import DEFAULT_PORT
from g1.teleop_follower import TELEOP_SPEED


def settings_text(args):
    """How the player was started, for the log: every option that is set, and
    the policy file's fingerprint (every export is called policy.onnx)."""
    parts = [f"{k}={v}" for k, v in sorted(vars(args).items()) if v not in (None, False)]
    if args.policy:
        try:
            with open(args.policy, "rb") as f:
                parts.append("policy sha256 " + hashlib.sha256(f.read()).hexdigest()[:12])
        except OSError:
            pass
    return "settings: " + " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="use the sim, don't look")
    parser.add_argument("--robot", metavar="IFACE",
                        help="use the REAL robot through this network interface (e.g. eth0)")
    parser.add_argument("--hanging", action="store_true",
                        help="real robot hanging from its gantry: switch off Unitree's "
                             "controller and move every motor ourselves")
    parser.add_argument("--speed", type=float, default=TELEOP_SPEED,
                        help=f"teleop: fastest arm joint speed in rad/s (default {TELEOP_SPEED})")
    parser.add_argument("--hand", action="store_true",
                        help="teleop: camera.py reads your arm in hand mode (the robot's hand "
                             "goes where yours is; with depth from your arm lengths)")
    parser.add_argument("--policy", metavar="FILE.onnx",
                        help="a trained policy balances the legs and the waist "
                             "(sim, or the real robot with --hanging)")
    parser.add_argument("--imu-pitch", type=float, default=0.0, metavar="DEG",
                        help="with --policy: the IMU's pitch reading (degrees, + = forward) "
                             "when the robot is really upright; taken out of what the "
                             "policy sees (default 0)")
    parser.add_argument("--no-keepout", action="store_true",
                        help="sim only: no keep-out zone, the arms may go through the body "
                             "(on the real robot the zone is always on)")
    parser.add_argument("--iface", default="lo", help="sim mode: network interface (default lo)")
    parser.add_argument("--domain", type=int, default=1, help="sim mode: DDS domain id (default 1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="UDP port to listen on")
    parser.add_argument("--dashboard", type=int, default=DASHBOARD_PORT, metavar="PORT",
                        help=f"web dashboard port (default {DASHBOARD_PORT}, 0 = no dashboard)")
    parser.add_argument("--no-log", action="store_true",
                        help="don't write a log to logs/ (every run is logged by default)")
    thresholds.add_options(parser)
    args = parser.parse_args()

    if args.sim and args.robot:
        parser.error("--sim or --robot, not both")
    if args.sim and args.hanging:
        parser.error("--hanging is for the real robot")
    if args.no_keepout and args.robot:
        parser.error("--no-keepout is only for the sim: the real robot keeps its keep-out zone")
    if args.imu_pitch and not args.policy:
        parser.error("--imu-pitch only matters with --policy")
    if abs(args.imu_pitch) > 15:
        parser.error("--imu-pitch: more than 15 degrees off is not a calibration error")
    if args.policy and args.robot and not args.hanging:
        parser.error("--policy on the real robot only with --hanging (on the gantry)")
    if args.domain == 0 and not args.robot:
        parser.error("domain 0 is the real robot - use --robot IFACE instead")
    problem = thresholds.check(args)
    if problem:
        parser.error(problem)
    thresholds.set_from_args(args)
    dashboard = Dashboard(args.dashboard)
    dashboard.start()  # first of all, so the page is there while the player still asks and waits
    try:
        if not args.sim and not args.robot:
            dashboard.waiting("Looking for the sim or the real robot...")
            from g1.detect import detect
            kind, found = detect(args.domain, args.iface)
            if kind is None:
                print(found)
                return
            if kind == "robot":
                if args.no_keepout:
                    print(f"Found the REAL ROBOT's network on {found}: --no-keepout is "
                          "only for the sim.")
                    return
                if args.policy and not args.hanging:
                    print(f"Found the REAL ROBOT's network on {found}: --policy there "
                          "only with --hanging (on the gantry).")
                    return
                args.robot = found
                print(f"Found the REAL ROBOT's network on {found}.")
            elif args.hanging:
                print("Found the sim, but --hanging is for the real robot.")
                return
            else:
                print("Found the sim.")
        from g1.events import event
        event(settings_text(args))  # the log's first row
        if args.hanging:
            from g1.hanging_player import run_hanging
            run_hanging(args, dashboard)
        elif args.robot:
            from g1.robot_player import run_robot  # the SDK is only imported when needed
            run_robot(args, dashboard)
        else:
            from g1.sim_player import run_sim
            run_sim(args, dashboard)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
