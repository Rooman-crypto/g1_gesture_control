"""ROBOT mode, domain 0: gestures play Unitree's premade arm actions
(G1ArmActionClient); while the camera sends arm angles, the arms copy yours
(robot_teleop.py, rt/arm_sdk). The robot's own controller keeps balancing."""

import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

from .events import event
from .gestures import NAME_BY_ID
from .battery import Battery
from .inputs import start_inputs
from .monitor import Monitor
from .keepout import KeepOut, KeepOutReport
from .robot_teleop import RobotTeleop, ARM_SDK_DT
from .sim_player import block_reason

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
            problem = self.problem(name)
            if problem:
                return problem
            self.name = name
        threading.Thread(target=self._run, args=(name,), daemon=True).start()
        return f"playing '{name}'"

    def problem(self, name):
        """Why this name can't be played, or None."""
        if name not in self.available:
            return f"'{name}' is not a gesture ('list' shows them)"
        if action_map.get(name) is None:
            return f"'{name}' is not in the SDK's action_map"
        return None

    def _run(self, name):
        try:
            code = self.client.ExecuteAction(action_map.get(name))
            event(f"'{name}': robot answered {code} (0 = ok)")
            if name in HOLD_ACTIONS and code == 0:
                time.sleep(HOLD_SECONDS)
                self.client.ExecuteAction(action_map.get("release arm"))
            time.sleep(SETTLE_SECONDS)
        finally:
            with self.lock:
                self.name = None
            event(f"done: '{name}'")


class RobotArms:
    """Premade actions, or teleop - never both at once. A gesture asked for
    during teleop waits until teleop has handed the arms back to the robot
    (FADE_OUT_SEC), plays, and then teleop takes the arms again."""

    def __init__(self, actions, teleop):
        self.actions = actions
        self.teleop = teleop
        self.available = actions.available
        self.follower = teleop.follower
        self.paused = False  # teleop paused (dashboard)
        self.queued = None   # a gesture waiting for teleop to let go of the arms
        self.lock = threading.Lock()  # so an action and teleop can't start together

    def busy(self):
        return self.queued is not None or self.actions.busy()

    def play(self, name):
        with self.lock:
            if self.teleop.mode == "off":
                return self.actions.play(name)
            if self.queued is not None:
                return f"busy with '{self.queued}', ignored '{name}'"
            problem = self.actions.problem(name)
            if problem:
                return problem
            self.queued = name
            return f"'{name}': teleop gives the arms back first, then it plays"

    def on_teleop(self, text):
        self.teleop.follower.on_message(text)

    def step(self, now, block=None):
        with self.lock:
            if self.queued is not None and self.teleop.mode == "off":
                event(self.actions.play(self.queued))
                self.queued = None
            if self.queued is not None:
                block = block or f"playing '{self.queued}'"
            self.teleop.step(now, allowed=not self.actions.busy(), block=block)

    def mode_text(self):
        """What the arms do now, for the log."""
        name = self.actions.name
        if name is not None:
            return f"action:{name}"
        return "idle" if self.teleop.mode == "off" else f"teleop:{self.teleop.mode}"


def run_robot(args, dashboard):
    print("WARNING: REAL ROBOT. Make sure there are no obstacles around the robot,")
    print("and someone holds the remote, ready to stop it.")
    dashboard.waiting("REAL ROBOT: clear the space around it, then press Enter in the player's terminal.")
    input("Press Enter to continue, Ctrl+C to cancel...")

    dashboard.waiting("Connecting to the robot...")
    ChannelFactoryInitialize(0, args.robot)

    client = G1ArmActionClient()
    client.SetTimeout(10.0)
    client.Init()

    pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
    pub.Init()
    keepout = None if args.no_keepout else KeepOut(robot=True)
    teleop = RobotTeleop(pub, args.speed, keepout)
    teleop.report = KeepOutReport()
    monitor = Monitor("robot", log=not args.no_log, loop_dt=ARM_SDK_DT)
    Battery(monitor).start()  # battery %, if the robot sends it

    def on_state(msg):
        teleop.on_state(msg)
        monitor.on_state(msg)

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)

    arms = RobotArms(ActionPlayer(client, list(NAME_BY_ID.values())), teleop)
    start_inputs(arms, args.port, hand=args.hand)
    dashboard.attach("robot", monitor, arms, keepout=keepout)
    try:
        next_tick = time.perf_counter()
        while True:
            monitor.loop.tick()
            teleop.gains = monitor.stall.gains()
            arms.step(time.perf_counter(), block_reason(monitor, arms))
            on = teleop.mode != "off"
            monitor.tick(arms.mode_text(), teleop.follower.current_targets(),
                         teleop.last_arms if on else None, teleop.weight)
            next_tick += ARM_SDK_DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))
    finally:
        teleop.release()  # Ctrl+C: hand the arms back to the robot gently
        monitor.close()
