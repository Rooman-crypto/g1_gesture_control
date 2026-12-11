"""
wave_sim.py - G1 (29 DoF) waves its right hand. SIMULATOR ONLY (unitree_mujoco).

Run the simulator first (with the elastic band on, so the robot hangs safely),
then:  python wave_sim.py

Do NOT run this on the real robot: it sends low-level commands to every motor
and does not switch off the robot's own control program.
"""

import math
import time

from unitree_sdk2py.core.channel import (
    ChannelPublisher,
    ChannelSubscriber,
    ChannelFactoryInitialize,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

# Must match the simulator's config (DOMAIN_ID and INTERFACE in config.py / config.yaml).
DOMAIN_ID = 1
INTERFACE = "lo"

NUM_MOTORS = 29
DT = 0.002  # send a command every 2 ms (500 times per second)

# Right arm motor numbers (see g1_joint_index_dds.md)
R_SHOULDER_PITCH = 22
R_SHOULDER_ROLL = 23
R_SHOULDER_YAW = 24
R_ELBOW = 25

# "Hand up" pose for the right arm (radians):
# roll -1.3 = upper arm out to the side, yaw -1.57 = turn it so the forearm points up,
# elbow 0 = forearm straight up.
WAVE_POSE = {
    R_SHOULDER_PITCH: 0.0,
    R_SHOULDER_ROLL: -1.3,
    R_SHOULDER_YAW: -1.57,
    R_ELBOW: 0.0,
}

WAVE_AMPLITUDE = 0.5  # how far the forearm swings left/right (radians)
WAVE_SPEED = 1.0  # waves per second

RAISE_TIME = 2.0  # seconds to lift the arm
WAVE_TIME = 4.0  # seconds of waving
LOWER_TIME = 2.0  # seconds to put the arm back

# Stiffness (kp) and damping (kd) per motor, same as Unitree's example.
# kp = how strongly the motor pulls toward the target angle,
# kd = how much it resists moving fast (stops shaking).
KP = [
    60,
    60,
    60,
    100,
    40,
    40,
    60,
    60,
    60,
    100,
    40,
    40,
    60,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
    40,
]
KD = [
    1,
    1,
    1,
    2,
    1,
    1,
    1,
    1,
    1,
    2,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
]

low_state = None


def on_low_state(msg: LowState_):
    """Called every time the simulator sends the robot's state."""
    global low_state
    low_state = msg


def smooth(r):
    """0..1 -> 0..1, but starts and ends slowly, so the arm doesn't jerk."""
    r = min(max(r, 0.0), 1.0)
    return r * r * (3 - 2 * r)


def mix(a, b, r):
    """Go from a to b; r=0 gives a, r=1 gives b."""
    return a + (b - a) * r


def arm_targets(t, start_q):
    """Target angles for the right arm motors at time t (seconds since start)."""
    targets = {}

    if t < RAISE_TIME:
        # Phase 1: lift the arm from where it was to the hand-up pose.
        r = smooth(t / RAISE_TIME)
        for j, q in WAVE_POSE.items():
            targets[j] = mix(start_q[j], q, r)

    elif t < RAISE_TIME + WAVE_TIME:
        # Phase 2: wave by swinging the elbow back and forth (sine wave).
        tw = t - RAISE_TIME
        targets.update(WAVE_POSE)
        targets[R_ELBOW] = WAVE_POSE[R_ELBOW] + WAVE_AMPLITUDE * math.sin(
            2 * math.pi * WAVE_SPEED * tw
        )

    else:
        # Phase 3: put the arm back to where it started (then stay there).
        r = smooth((t - RAISE_TIME - WAVE_TIME) / LOWER_TIME)
        for j, q in WAVE_POSE.items():
            targets[j] = mix(q, start_q[j], r)

    return targets


def main():
    ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)

    publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
    publisher.Init()
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    subscriber.Init(on_low_state, 10)

    print("Waiting for the simulator...")
    while low_state is None:
        time.sleep(0.1)

    # Remember where every motor is right now. All motors we don't move stay here.
    start_q = [low_state.motor_state[i].q for i in range(NUM_MOTORS)]

    cmd = unitree_hg_msg_dds__LowCmd_()
    crc = CRC()
    print("Waving! Ctrl+C to stop.")

    t0 = time.time()
    while True:
        t = time.time() - t0
        targets = arm_targets(t, start_q)

        cmd.mode_pr = 0  # 0 = normal pitch/roll mode for ankles and waist
        cmd.mode_machine = (
            low_state.mode_machine
        )  # robot type id, copied from the state
        for i in range(NUM_MOTORS):
            m = cmd.motor_cmd[i]
            m.mode = 1  # 1 = motor on
            m.q = targets.get(
                i, start_q[i]
            )  # arm motors get the wave, others hold still
            m.dq = 0.0
            m.tau = 0.0
            m.kp = KP[i]
            m.kd = KD[i]

        cmd.crc = crc.Crc(
            cmd
        )  # checksum, the robot ignores messages without a correct one
        publisher.Write(cmd)
        time.sleep(DT)


if __name__ == "__main__":
    main()
