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

from .battery import Battery
from .events import event
from .keepout import KeepOut, KeepOutReport
from .inputs import start_inputs
from .monitor import Monitor
from .sim_poses import REST_POSE
from .teleop_follower import TeleopFollower, SpeedMeter, TELEOP_SPEED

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


class ArmMover:
    """Moves the arms smoothly to a pose: at the start (to rest) and when teleop
    is stopped (too hot, paused)."""

    def __init__(self, start_pose, rest=REST_POSE):
        self.lock = threading.Lock()
        self.pose = list(start_pose)  # current arm target (14 values)
        self.target = list(rest)
        self.from_pose = list(start_pose)
        self.seconds = START_SECONDS
        self.start = None
        self.name = "startup"  # what the move is for, or None when there is none
        self.clock = 0.0       # move time: like real time, but a stall
        self.last_now = None   # (a late tick) can't make the arms jump

    def busy(self):
        with self.lock:
            return self.name is not None

    def go_to(self, pose, seconds, name):
        """Move to a pose now, whatever was moving."""
        with self.lock:
            self.target, self.seconds, self.name = list(pose), seconds, name
            self.from_pose = list(self.pose)
            self.start = None

    def take_over(self, pose):
        """Teleop has the arms: the next move starts from where they are."""
        with self.lock:
            self.pose = list(pose)

    def step(self, now):
        """Return the arm target for time `now` (seconds)."""
        with self.lock:
            if self.last_now is not None:
                self.clock += min(now - self.last_now, 2 * CONTROL_DT)
            self.last_now = now
            if self.name is None:
                return self.pose
            if self.start is None:
                self.start = self.clock
            t = min((self.clock - self.start) / self.seconds, 1.0)
            s = smooth(t)
            self.pose = [a + (b - a) * s for a, b in zip(self.from_pose, self.target)]
            if t >= 1.0:
                self.name = None
            return self.pose


class SimArms:
    """The arms of the sim (and of the hanging robot): your arms while arm angles
    arrive (camera.py teleop, or the dashboard), otherwise at rest. Teleop
    only: Unitree's premade gestures play only on the standing robot."""

    def __init__(self, start_pose, speed=TELEOP_SPEED, rest=REST_POSE, keepout=None):
        self.keepout = keepout  # KeepOut: stops the arms at the body's surface, or None
        self.report = KeepOutReport()
        if keepout is not None:
            keepout.take_over(start_pose)
        self.rest = list(rest)  # where the arms go when nobody moves them (14 values)
        self.mover = ArmMover(start_pose, rest)
        self.teleop = TeleopFollower(start_pose, CONTROL_DT, speed, rest)
        self.available = []  # no gestures here
        self.follower = self.teleop
        self.blocked = False  # teleop not allowed now (motors too hot, or paused)
        self.paused = False   # teleop paused (dashboard)
        self.meter = SpeedMeter()
        self.speeds = [0.0] * len(start_pose)  # how fast the arm targets move now

    def busy(self):
        return self.mover.busy()

    def play(self, name):
        return f"teleop only here: gestures play only on the standing robot (ignored '{name}')"

    def on_teleop(self, text):
        self.teleop.on_message(text)

    def mode_text(self):
        """What the arms do now, for the log."""
        if self.mover.busy():
            return f"move:{self.mover.name}"
        return "teleop" if self.teleop.engaged and not self.blocked else "idle"

    def step(self, now, block=None):
        """block: why teleop isn't allowed now ("too hot", "paused") or None.
        Blocked, the arms go to rest instead of following you."""
        if block is None:
            self.blocked = False
        elif not self.blocked:
            self.blocked = True
            if self.teleop.engaged:
                self.mover.go_to(self.rest, 3.0, f"rest ({block})")
        following = self.teleop.engaged and not self.blocked and not self.mover.busy()
        pose = self.teleop.step(now) if following else self.mover.step(now)
        if self.keepout is not None:
            wanted = pose
            pose, touching = self.keepout.limit(pose)
            self.report.update(touching, now)
            if following and pose != wanted:
                self.teleop.hold(pose)
        if following:
            self.mover.take_over(pose)
        else:
            self.teleop.take_over(pose)
        self.speeds = self.meter.update(pose, now)
        return pose


def run_sim(args, dashboard):
    dashboard.waiting("Waiting for the sim (is unitree_mujoco running?)...")
    ChannelFactoryInitialize(args.domain, args.iface)

    # Read the robot state once, to know where the joints are right now.
    state = {}
    monitor = Monitor("sim", log=not args.no_log, loop_dt=CONTROL_DT)
    Battery(monitor).start()  # battery %, if the robot sends it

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
    elif getattr(args, "policy", None):
        raise SystemExit("No robot state from the sim: the policy needs it. Is unitree_mujoco running?")
    else:
        print("No robot state received - starting from zero pose.")
        start_q = [0.0] * NUM_MOTORS
        mode_machine = 0

    legs = None
    kp, kd = KP, KD
    rest = REST_POSE
    if getattr(args, "policy", None):
        from .policy import Policy  # numpy and onnxruntime only with a policy
        from .policy_legs import PolicyLegs
        policy = Policy(args.policy)
        print(f"Policy: {args.policy} - it balances the legs and the waist, teleop moves the arms.")
        legs = PolicyLegs(policy, start_q, CONTROL_DT, imu_pitch=getattr(args, "imu_pitch", 0.0))
        kp, kd = policy.kp, policy.kd  # the gains it was trained with, arms too
        rest = policy.default[ARM_START:]  # the arms rest where they did in training
        monitor.stall.set_arm_kp(policy.kp[ARM_START:])  # soft arms sag more: not "stuck"

    keepout = None
    if args.no_keepout:
        event("keep-out zone: off (--no-keepout)")
    else:
        keepout = KeepOut(robot=False)
        keepout.set_body(start_q[:ARM_START])
    player = SimArms(start_q[ARM_START:], args.speed, rest, keepout)
    start_inputs(player, args.port, hand=args.hand)
    stop = threading.Event()  # set by the dashboard's (or the launcher's) Stop button
    dashboard.attach("sim", monitor, player, damp=stop.set, legs=legs, keepout=keepout)

    cmd = unitree_hg_msg_dds__LowCmd_()
    crc = CRC()
    legs_and_waist = start_q[:ARM_START]  # without a policy: hold legs and waist where they are
    legs_kp, legs_kd = list(kp[:ARM_START]), list(kd[:ARM_START])

    next_tick = time.perf_counter()
    ticks = 0
    try:
        while True:
            monitor.loop.tick()
            if stop.is_set():
                event("Stop pressed on the dashboard: the player ends")
                break
            now = time.perf_counter()
            arms = player.step(now, block_reason(monitor, player))
            if legs is not None:
                msg = state["msg"]
                q = [msg.motor_state[i].q for i in range(NUM_MOTORS)]
                dq = [msg.motor_state[i].dq for i in range(NUM_MOTORS)]
                legs_and_waist, legs_kp, legs_kd = legs.step(
                    now, list(msg.imu_state.gyroscope), list(msg.imu_state.quaternion),
                    q, dq, [0.0] * ARM_START + list(arms))
            send(pub, cmd, crc, mode_machine, list(legs_and_waist) + list(arms),
                 legs_kp + arm_kp(kp, monitor.stall.gains())[ARM_START:],
                 legs_kd + list(kd[ARM_START:]), dq=arm_dq(player.speeds))
            ticks += 1
            if ticks % MONITOR_EVERY == 0:
                monitor.tick(player.mode_text(), player.teleop.current_targets(), arms)
                if keepout is not None and "msg" in state:  # the legs and the waist move the pelvis and thighs
                    keepout.set_body([state["msg"].motor_state[i].q for i in range(ARM_START)])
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


def arm_dq(speeds):
    """Target joint speeds for all motors: the arms' speeds, 0 for legs and waist."""
    return [0.0] * ARM_START + list(speeds)


def send(pub, cmd, crc, mode_machine, targets, kp=KP, kd=KD, dq=None):
    """One rt/lowcmd message: every motor to its target with stiffness kp, damping kd,
    moving at speed dq (None = 0: hold still)."""
    cmd.mode_pr = 0  # PR mode: pitch/roll ankle control, as in the examples
    cmd.mode_machine = mode_machine
    for i in range(NUM_MOTORS):
        m = cmd.motor_cmd[i]
        m.mode = 1  # 1 = motor enabled
        m.q = targets[i]
        m.dq = dq[i] if dq else 0.0
        m.tau = 0.0
        m.kp = kp[i]
        m.kd = kd[i]
    cmd.crc = crc.Crc(cmd)
    pub.Write(cmd)
