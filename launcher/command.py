import sys


def player_commands(values):
    """The form's values -> the command that starts the player, as a list."""
    robot = values["mode"] == "robot"
    # on the robot a policy only works in hanging mode
    policy_ok = values["policy"] != "" and (not robot or values["hanging"])

    cmd = [sys.executable, "player.py"]
    for key, value in values.items():
        if value == "" or key == "iface":  # iface goes with --robot
            continue
        elif key == "mode":
            cmd += ["--robot", values["iface"]] if robot else ["--sim"]
        elif key == "hanging":
            if robot and value:
                cmd += ["--hanging"]
        elif key in ("policy", "imu-pitch"):
            if policy_ok:
                cmd += [f"--{key}", value]
        else:
            cmd += [f"--{key}", value]
    return cmd
