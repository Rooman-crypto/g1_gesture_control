"""ROBOT mode: Unitree's premade arm actions (G1ArmActionClient), domain 0.
The robot's own controller keeps balancing while the arms move."""

import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map

from .gestures import NAME_BY_ID
from .inputs import start_inputs

# Start with the same gestures as in the sim; --all enables every action.
ROBOT_DEFAULT = ["release arm", "hands up", "right hand up", "hug", "high five", "high wave"]

# Actions that stay in their pose: the example holds them 2 s, then releases the arm.
# The others (waves, clap, kisses) go back on their own.
HOLD_ACTIONS = {"shake hand", "high five", "hug", "heart", "right heart",
                "hands up", "x-ray", "right hand up", "reject"}
HOLD_SECONDS = 2.0
SETTLE_SECONDS = 2.0  # pause after each action before accepting the next one


class ActionPlayer:
    """Plays one premade action at a time; ignores new ones while busy."""

    def __init__(self, client, available):
        self.client = client
        self.available = available
        self.lock = threading.Lock()
        self.name = None

    def busy(self):
        with self.lock:
            return self.name is not None

    def play(self, name):
        with self.lock:
            if self.name is not None:
                return f"busy with '{self.name}', ignored '{name}'"
            if name not in self.available:
                return f"'{name}' is not enabled (use --all)"
            if action_map.get(name) is None:
                return f"'{name}' is not in the SDK's action_map"
            self.name = name
        threading.Thread(target=self._run, args=(name,), daemon=True).start()
        return f"playing '{name}'"

    def _run(self, name):
        try:
            code = self.client.ExecuteAction(action_map.get(name))
            print(f"'{name}': robot answered {code} (0 = ok)")
            if name in HOLD_ACTIONS and code == 0:
                time.sleep(HOLD_SECONDS)
                self.client.ExecuteAction(action_map.get("release arm"))
            time.sleep(SETTLE_SECONDS)
        finally:
            with self.lock:
                self.name = None
            print(f"done: '{name}'")


def run_robot(args):
    print("WARNING: REAL ROBOT. Make sure there are no obstacles around the robot,")
    print("and someone holds the remote, ready to stop it.")
    input("Press Enter to continue, Ctrl+C to cancel...")

    ChannelFactoryInitialize(0, args.robot)

    client = G1ArmActionClient()
    client.SetTimeout(10.0)
    client.Init()

    available = list(NAME_BY_ID.values()) if args.all else ROBOT_DEFAULT
    player = ActionPlayer(client, available)
    start_inputs(player, args.port)
    while True:
        time.sleep(1)
