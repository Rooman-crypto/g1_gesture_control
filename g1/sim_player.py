"""SIM mode: low-level joint commands on rt/lowcmd, 500 times a second.
For unitree_mujoco only - never the real robot: it would command every motor,
legs included, and take over from the balance controller."""

import math
import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

from .dashboard import Dashboard
from .events import event
from .inputs import start_inputs
from .monitor import Monitor
from .sim_poses import SIM_GESTURES, REST_POSE
from .teleop_follower import TeleopFollower, TELEOP_SPEED

NUM_MOTORS = 29
ARM_START = 15          # motor index of left_shoulder_pitch; 15..28 are the arms
CONTROL_DT = 0.002      # 500 Hz, like Unitree's examples
MONITOR_EVERY = 10      # monitor (log, temperatures) every 10th tick = 50 Hz
START_SECONDS = 2.0     # time to move the arms to rest at startup

# Stiffness (kp) and damping (kd) per motor, from Unitree's g1_low_level_example.
KP = [60, 60, 60, 100, 40, 40,   # left leg
      60, 60, 60, 100, 40, 40,   # right leg
      60, 40, 40,                # waist
      40, 40, 40, 40, 40, 40, 40,  # left arm
      40, 40, 40, 40, 40, 40, 40]  # right arm
KD = [1, 1, 1, 2, 1, 1,
      1, 1, 1, 2, 1, 1,
      1, 1, 1,
      1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1]

def smooth(t):
    """0..1 -> 0..1 with a gentle start and stop (no jerks)."""
    return 0.5 - 0.5 * math.cos(math.pi * t)


class GesturePlayer:
    """Turns a list of keyframes into arm joint targets over time.
    New gestures are ignored while one is playing."""

    def __init__(self, start_pose):
        self.available = list(SIM_GESTURES)
        self.lock = threading.Lock()
        self.pose = list(start_pose)  # current arm target (14 values)
        self.keys = [(START_SECONDS, REST_POSE)]
        self.from_pose = list(start_pose)
        self.key_start = None
        self.name = "startup"
        self.clock = 0.0       # gesture time: like real time, but a stall
        self.last_now = None   # (a late tick) can't make the arms jump

    def busy(self):
        with self.lock:
            return bool(self.keys)

    def play(self, name):
        """Start a gesture. Returns a message saying what happened."""
        with self.lock:
            if self.keys:
                return f"busy with '{self.name}', ignored '{name}'"
            if name not in SIM_GESTURES:
                return f"'{name}' is not available in the sim (yet)"
            self.keys = list(SIM_GESTURES[name])
            self.from_pose = list(self.pose)
            self.key_start = None
            self.name = name
            return f"playing '{name}'"

    def go_to(self, pose, seconds, name):
        """Move to a pose now, whatever was playing."""
        with self.lock:
            self.keys = [(seconds, list(pose))]
            self.from_pose = list(self.pose)
            self.key_start = None
            self.name = name

    def take_over(self, pose):
        """Teleop has the arms: start the next gesture from where they are."""
        with self.lock:
            self.pose = list(pose)

    def step(self, now):
        """Return the arm target for time `now` (seconds)."""
        with self.lock:
            if self.last_now is not None:
                self.clock += min(now - self.last_now, 2 * CONTROL_DT)
            self.last_now = now
            now = self.clock
            if not self.keys:
                return self.pose
            if self.key_start is None:
                self.key_start = now
            seconds, target = self.keys[0]
            t = min((now - self.key_start) / seconds, 1.0)
            s = smooth(t)
            self.pose = [a + (b - a) * s for a, b in zip(self.from_pose, target)]
            if t >= 1.0:  # this keyframe is done, go to the next one
                self.keys.pop(0)
                self.from_pose = list(target)
                self.key_start = now
                if not self.keys:
                    event(f"done: '{self.name}'")
            return self.pose

class SimArms:
    """The arms of the sim (and of the hanging robot): gesture keyframes, or
    your arms while arm angles arrive (camera.py teleop, or the dashboard).
    A gesture can be played during teleop: it takes the arms, and when it is
    done they go smoothly back to following you."""

    def __init__(self, start_pose, speed=TELEOP_SPEED):
        self.gestures = GesturePlayer(start_pose)
        self.teleop = TeleopFollower(start_pose, CONTROL_DT, speed)
        self.available = self.gestures.available
        self.follower = self.teleop
        self.blocked = False  # teleop not allowed now (motors too hot, or paused)
        self.paused = False   # teleop paused (dashboard)

    def busy(self):
        return self.gestures.busy()

    def play(self, name):
        message = self.gestures.play(name)
        if self.teleop.engaged and message.startswith("playing"):
            message += " - then teleop again"
        return message

    def on_teleop(self, text):
        self.teleop.on_message(text)

    def mode_text(self):
        """What the arms do now, for the log."""
        if self.gestures.busy():
            return f"gesture:{self.gestures.name}"
        return "teleop" if self.teleop.engaged and not self.blocked else "idle"

    def step(self, now, block=None):
        """block: why teleop isn't allowed now ("too hot", "paused") or None.
        Blocked, the arms go to rest instead of following you."""
        if block is None:
            self.blocked = False
        elif not self.blocked:
            self.blocked = True
            if self.teleop.engaged and not self.gestures.busy():
                self.gestures.go_to(REST_POSE, 3.0, f"rest ({block})")
        if self.teleop.engaged and not self.blocked and not self.gestures.busy():
            pose = self.teleop.step(now)
            self.gestures.take_over(pose)
        else:
            pose = self.gestures.step(now)
            self.teleop.take_over(pose)
        return pose


def run_sim(args):
    ChannelFactoryInitialize(args.domain, args.iface)

    # Read the robot state once, to know where the joints are right now.
    state = {}
    monitor = Monitor("sim", log=not args.no_log, loop_dt=CONTROL_DT)

    def on_state(msg):
        state["msg"] = msg
        monitor.on_state(msg)

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()

    print("Waiting for rt/lowstate (is unitree_mujoco running?) ...")
    t0 = time.time()
    while "msg" not in state and time.time() - t0 < 5.0:
        time.sleep(0.05)
    if "msg" in state:
        msg = state["msg"]
        start_q = [msg.motor_state[i].q for i in range(NUM_MOTORS)]
        mode_machine = msg.mode_machine
        print("Got robot state.")
    else:
        print("No robot state received - starting from zero pose.")
        start_q = [0.0] * NUM_MOTORS
        mode_machine = 0

    player = SimArms(start_q[ARM_START:], args.speed)
    start_inputs(player, args.port)
    Dashboard("sim", monitor, player, args.dashboard).start()

    cmd = unitree_hg_msg_dds__LowCmd_()
    crc = CRC()
    legs_and_waist = start_q[:ARM_START]  # hold legs and waist where they are

    next_tick = time.perf_counter()
    ticks = 0
    try:
        while True:
            monitor.loop.tick()
            arms = player.step(time.perf_counter(), block_reason(monitor, player))
            send(pub, cmd, crc, mode_machine, legs_and_waist + list(arms),
                 arm_kp(KP, monitor.stall.gains()))
            ticks += 1
            if ticks % MONITOR_EVERY == 0:
                monitor.tick(player.mode_text(), player.teleop.current_targets(), arms)
            next_tick += CONTROL_DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))
    finally:
        monitor.close()


def block_reason(monitor, arms):
    """Why teleop isn't allowed right now, or None."""
    if monitor.too_hot:
        return "too hot"
    return "paused" if arms.paused else None


def arm_kp(kp, gains):
    """kp with the arms' part scaled by the stall guard's gains (1 = normal)."""
    return list(kp[:ARM_START]) + [k * g for k, g in zip(kp[ARM_START:], gains)]


def send(pub, cmd, crc, mode_machine, targets, kp=KP, kd=KD):
    """One rt/lowcmd message: every motor to its target with stiffness kp, damping kd."""
    cmd.mode_pr = 0  # PR mode: pitch/roll ankle control, as in the examples
    cmd.mode_machine = mode_machine
    for i in range(NUM_MOTORS):
        m = cmd.motor_cmd[i]
        m.mode = 1  # 1 = motor enabled
        m.q = targets[i]
        m.dq = 0.0
        m.tau = 0.0
        m.kp = kp[i]
        m.kd = kd[i]
    cmd.crc = crc.Crc(cmd)
    pub.Write(cmd)
