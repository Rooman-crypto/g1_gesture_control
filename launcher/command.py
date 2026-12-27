"""Turns the form's values into commands and starts them. No tkinter here."""

import json
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from g1.thresholds import THRESHOLDS

PROJECT_DIR = Path(__file__).resolve().parent.parent  # where player.py and camera.py are

RESOLUTIONS = {  # the name in the window -> width, height, frames per second
    "1920x1080, 60 fps": (1920, 1080, 60),
    "1920x1080, 30 fps": (1920, 1080, 30),
    "1280x720, 60 fps": (1280, 720, 60),
    "1280x720, 30 fps": (1280, 720, 30),
    "640x480, 30 fps": (640, 480, 30),
}

MODELS = {"fast": "lite", "balanced": "full", "accurate": "heavy"}  # in the window -> --model

# terminal programs on Linux and what goes before the command; the first one found is used
TERMINALS = [
    ("gnome-terminal", "--"),
    ("konsole", "-e"),
    ("xfce4-terminal", "-x"),
    ("xterm", "-e"),
]


def policy_used(values):
    """Is there a policy, and does the player accept one in this mode?"""
    # on the robot a policy only works in hanging mode
    return values["policy"] != "" and (values["mode"] == "sim" or values["hanging"])


def player_commands(values):
    """The form's values -> the command that starts the player, as a list."""
    robot = values["mode"] == "robot"

    cmd = [sys.executable, "player.py"]
    for key, value in values.items():
        if value == "" or key == "iface":  # iface goes with --robot
            continue
        elif key == "mode":
            cmd += ["--robot", values["iface"]] if robot else ["--sim"]
        elif key == "hanging":
            if robot and value:
                cmd += ["--hanging"]
        elif key == "keepout":
            if not value:
                cmd += ["--no-keepout"]
        elif key == "hand":
            if value:
                cmd += ["--hand"]
        elif key.replace("-", "_") in THRESHOLDS:
            if float(value) != THRESHOLDS[key.replace("-", "_")][0]:  # only the changed ones
                cmd += [f"--{key}", value]
        elif key in ("policy", "imu-pitch"):
            if policy_used(values):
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
        elif key == "model":
            cmd += ["--model", MODELS[value]]
        elif key == "resolution":
            width, height, fps = RESOLUTIONS[value]
            cmd += ["--width", str(width), "--height", str(height), "--fps", str(fps)]
        else:
            cmd += [f"--{key}", value]
    return cmd


def stop_player(port):
    """Ask the player on this computer to stop, like the dashboard's stop button:
    hanging = damping mode, sim = it just ends. Never kills it (that would skip
    the damping). Returns (sent, the player's answer or why it failed)."""
    request = urllib.request.Request(
        f"http://localhost:{port}/api/control", data=json.dumps({"do": "damp"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as answer:
            reply = json.load(answer)
    except (OSError, ValueError):  # not running, no dashboard, or no answer
        return False, "unreachable"
    return bool(reply.get("ok")), str(reply.get("message", ""))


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
