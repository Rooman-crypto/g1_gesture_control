"""Turns the form's values into commands and starts them. No tkinter here."""

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent  # where player.py and camera.py are

# terminal programs on Linux and what goes before the command; the first one found is used
TERMINALS = [
    ("gnome-terminal", "--"),
    ("konsole", "-e"),
    ("xfce4-terminal", "-x"),
    ("xterm", "-e"),
]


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


def camera_commands(values):
    """The form's values -> the command that starts the camera, as a list."""
    cmd = [sys.executable, "camera.py", "teleop"]
    for key, value in values.items():
        if value == "" or value is False:
            continue
        elif value is True:  # a checkbox: only its name
            cmd += [f"--{key}"]
        else:
            cmd += [f"--{key}", value]
    return cmd


def start(cmd):
    """Run the command in its own terminal window. The window stays open at the
    end, so errors can be read. Never kill the player from here: only Ctrl+C in
    its terminal (or SELECT on the remote) puts the robot in damping mode."""
    print(shlex.join(cmd))
    if sys.platform == "win32":
        subprocess.Popen(f'cmd /c "{subprocess.list2cmdline(cmd)} & pause"',
                         cwd=PROJECT_DIR, creationflags=subprocess.CREATE_NEW_CONSOLE)
        return
    for name, option in TERMINALS:
        if shutil.which(name):
            keep_open = ["bash", "-c", '"$@"; read -rp "Finished. Press Enter to close."', "bash"]
            subprocess.Popen([name, option] + keep_open + cmd, cwd=PROJECT_DIR)
            return
    raise OSError("No terminal program found (tried "
                  + ", ".join(name for name, _ in TERMINALS) + ")")
