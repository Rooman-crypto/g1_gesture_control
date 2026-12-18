"""HANGING mode: the real robot hangs from its gantry or harness, Unitree's own
controller is switched off and we command every motor on rt/lowcmd, like in
the sim. Nothing can fall over, so it's the safe way to try teleop and the
gestures on the real arms.

Teleop only: the arms copy yours (camera.py teleop or the dashboard's sliders).
The legs and waist are held where they hang. Stop: SELECT on the remote or
Ctrl+C or "damping mode" on the dashboard - the robot switches to damping
mode (all joints soft), which is harmless while it hangs.

With --policy FILE.onnx the trained policy balances the legs and the waist
(see policy_legs.py). The robot still hangs from the gantry: it only lets the
feet carry the weight while the rope is ready to catch it. The legs move to
the policy's default pose and hold it; START on the remote (or the dashboard)
starts the policy. Any guard (joint too fast, tilt over 20 degrees, robot
state not arriving, a bad policy output) switches the whole robot to damping
mode and ends the player.
"""

import struct
import threading
import time

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

from .events import event
from .battery import Battery
from .dashboard import Dashboard
from .inputs import start_inputs
from .monitor import Monitor
from .sim_poses import REST_POSE
from .sim_player import (SimArms, send, arm_kp, arm_dq, block_reason, KP, KD, NUM_MOTORS, ARM_START,
                         CONTROL_DT, MONITOR_EVERY)

SELECT_BIT = 3       # the remote's SELECT button in wireless_remote (as in unitree_rl_gym)
START_BIT = 2        # the remote's START button
STATE_LATE_SEC = 0.05  # with a policy: no robot state for this long = stop (it arrives 500 times a second)
RAMP_SEC = 2.0       # stiffness grows from 0 to full in this time: no jerk at the start
DAMP_KD = 8.0        # damping when stopping (Unitree's create_damping_cmd)
DAMP_SEC = 1.0       # keep sending the damping command this long


def remote_keys(msg):
    """The remote's buttons: wireless_remote bytes 2-3."""
    return struct.unpack("<H", bytes(msg.wireless_remote[2:4]))[0]


def select_pressed(msg):
    """True while SELECT is held on the remote."""
    return bool(remote_keys(msg) & (1 << SELECT_BIT))


def start_pressed(msg):
    """True while START is held on the remote."""
    return bool(remote_keys(msg) & (1 << START_BIT))


POLICY_CHECKLIST = """
POLICY on the REAL ROBOT - the policy moves the legs. Before you go on:
  - the robot hangs from the gantry or harness; the rope stays on the whole time
  - someone holds the remote, thumb on SELECT (= damping mode, everything soft)
  - nobody stands within reach of the legs; the area around it is clear
  - the battery is well charged
  - this policy stood and turned well in the sim (player.py --sim --policy)
Steps: the legs move to the policy's pose (4 s) while it hangs; lower it until
the feet are flat on the floor and the rope is just slack; START on the remote
starts the policy. First runs: arms resting (no teleop), no turning."""


def release_controller():
    """Switch off Unitree's controller (like Unitree's g1_low_level_example).
    True when it's off."""
    msc = MotionSwitcherClient()
    msc.SetTimeout(5.0)
    msc.Init()
    for _ in range(10):
        status, result = msc.CheckMode()
        if status != 0 or result is None:
            print(f"No answer from the robot's motion switcher (status {status}) - trying again")
        elif not result.get("name"):
            return True
        else:
            print(f"Switching off Unitree's controller ('{result['name']}')...")
            msc.ReleaseMode()
        time.sleep(1.0)
    return False


def run_hanging(args):
    print("HANGING MODE on the REAL ROBOT: Unitree's balance controller gets switched OFF.")
    print("The robot must hang from its gantry or harness with its feet OFF the ground.")
    print("Standing on the floor, it would collapse.")
    if input('Type "hanging" when it hangs: ').strip().lower() != "hanging":
        print("Cancelled - nothing was sent to the robot.")
        return
    policy = None
    if getattr(args, "policy", None):
        from .policy import Policy  # numpy and onnxruntime only with a policy
        policy = Policy(args.policy)  # a broken file stops us here, before the robot is touched
        print(POLICY_CHECKLIST)
        if input('Type "policy" when all of that is true: ').strip().lower() != "policy":
            print("Cancelled - nothing was sent to the robot.")
            return

    ChannelFactoryInitialize(0, args.robot)
    if not release_controller():
        print("Could not switch off Unitree's controller - nothing was sent to the robot.")
        return
    print("Unitree's controller is off.")

    state = {}
    monitor = Monitor("hanging", log=not args.no_log, loop_dt=CONTROL_DT)
    Battery(monitor).start()  # battery %, if the robot sends it

    def on_state(msg):
        state["msg"] = msg
        state["time"] = time.perf_counter()
        monitor.on_state(msg)

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()

    t0 = time.time()
    while "msg" not in state and time.time() - t0 < 5.0:
        time.sleep(0.05)
    if "msg" not in state:
        print("No rt/lowstate from the robot - nothing was sent. Check the cable and --robot IFACE.")
        monitor.close()
        return
    msg = state["msg"]
    start_q = [msg.motor_state[i].q for i in range(NUM_MOTORS)]
    mode_machine = msg.mode_machine
    hold = start_q[:ARM_START]  # legs and waist stay where they hang

    legs = None
    kp_all, kd_all, rest = KP, KD, REST_POSE
    if policy is not None:
        from .policy_legs import PolicyLegs
        legs = PolicyLegs(policy, start_q, CONTROL_DT, robot=True,
                          imu_pitch=getattr(args, "imu_pitch", 0.0))
        if legs.imu_fix is not None:
            print(f"IMU pitch correction: it reads {args.imu_pitch:+.1f} degrees when upright.")
        kp_all, kd_all = policy.kp, policy.kd  # the gains it was trained with, arms too
        rest = policy.default[ARM_START:]      # the arms rest where they did in training
        monitor.stall.set_arm_kp(policy.kp[ARM_START:])  # soft arms sag more: not "stuck"
    legs_kp, legs_kd = list(kp_all[:ARM_START]), list(kd_all[:ARM_START])

    player = SimArms(start_q[ARM_START:], args.speed, rest)
    start_inputs(player, args.port, hand=args.hand)
    damp = threading.Event()  # set by the dashboard's "damping mode" button
    Dashboard("hanging", monitor, player, args.dashboard, damp=damp.set, legs=legs).start()
    print("STOP: SELECT on the remote, Ctrl+C here or 'damping mode' on the dashboard "
          "- the robot switches to damping mode.")

    cmd = unitree_hg_msg_dds__LowCmd_()
    crc = CRC()
    start = next_tick = time.perf_counter()
    ticks = 0
    try:
        while True:
            monitor.loop.tick()
            now = time.perf_counter()
            if select_pressed(state["msg"]):
                event("SELECT pressed on the remote")
                break
            if damp.is_set():
                event("Damping mode pressed on the dashboard")
                break
            ramp = min(1.0, (now - start) / RAMP_SEC)
            arms = player.step(now, block_reason(monitor, player))
            if legs is not None:
                if now - state["time"] > STATE_LATE_SEC:
                    event(f"[policy] STOP: no robot state for {(now - state['time']) * 1000:.0f} ms", "warn")
                    break
                msg = state["msg"]
                if start_pressed(msg) and legs.state == "ready":
                    event(f"[remote] {legs.start()}")
                q = [msg.motor_state[i].q for i in range(NUM_MOTORS)]
                dq = [msg.motor_state[i].dq for i in range(NUM_MOTORS)]
                hold, legs_kp, legs_kd = legs.step(
                    now, list(msg.imu_state.gyroscope), list(msg.imu_state.quaternion),
                    q, dq, [0.0] * ARM_START + list(arms))
                if legs.trip:
                    break
            kp = [k * ramp for k in legs_kp] + arm_kp([k * ramp for k in kp_all], monitor.stall.gains())[ARM_START:]
            send(pub, cmd, crc, mode_machine, list(hold) + list(arms), kp,
                 list(legs_kd) + list(kd_all[ARM_START:]), arm_dq(player.speeds))
            ticks += 1
            if ticks % MONITOR_EVERY == 0:
                monitor.tick(player.mode_text(), player.teleop.current_targets(), arms)
            next_tick += CONTROL_DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))
    finally:
        event("Damping mode: all joints soft...")
        end = time.perf_counter() + DAMP_SEC
        while time.perf_counter() < end:
            send(pub, cmd, crc, mode_machine, [0.0] * NUM_MOTORS,
                 [0.0] * NUM_MOTORS, [DAMP_KD] * NUM_MOTORS)
            time.sleep(CONTROL_DT)
        print("The robot is in damping mode. To use Unitree's controller again, restart the robot.")
        monitor.close()
