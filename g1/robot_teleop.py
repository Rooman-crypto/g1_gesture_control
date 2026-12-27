"""REAL ROBOT teleop: the G1's arms copy yours, through rt/arm_sdk.

rt/arm_sdk is Unitree's channel for moving only the upper body while the
robot's own controller keeps balancing on its legs (used by Unitree's
g1_arm7_sdk_dds_example and by xr_teleoperate). motor_cmd[29].q is a weight:
0 = the robot's controller has the arms, 1 = we have them. We fade it in and
out, never jump:

    off  -> in   arm angles arrive (and no premade action is playing): start from
                 where the arms are now, fade the weight 0 -> 1
    in   -> on   weight reached 1
    on   -> out  tracking stopped and the arms are back where they started
    out  -> off  weight faded 1 -> 0: the robot's controller has the arms again

The waist is held where it was when teleop started; the legs are never touched.
"""

import time

from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

from .events import event
from .teleop_follower import TeleopFollower, SpeedMeter, TELEOP_SPEED

ARM_SDK_DT = 0.02           # 50 Hz, like Unitree's example
WEIGHT_INDEX = 29           # motor_cmd[29].q = the weight (not a motor)
WAIST = (12, 13, 14)        # waist yaw, roll, pitch: held still
ARM_START = 15              # motors 15..28 = left arm, right arm
KP, KD = 60.0, 1.5          # stiffness and damping, from Unitree's example
FADE_IN_SEC = 1.0
FADE_OUT_SEC = 2.0


class RobotTeleop:
    def __init__(self, publisher, speed=TELEOP_SPEED, keepout=None):
        self.pub = publisher
        self.keepout = keepout  # KeepOut: stops the arms at the body's surface, or None
        self.report = None      # set by the player (keepout.KeepOutReport)
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.crc = CRC()
        self.state = None  # latest rt/lowstate message
        self.follower = TeleopFollower([0.0] * 14, ARM_SDK_DT, speed)
        self.mode = "off"
        self.weight = 0.0
        self.waist = [0.0, 0.0, 0.0]
        self.warned = False
        self.last_arms = None  # the last arm angles sent
        self.meter = SpeedMeter()  # how fast the arm targets move, sent with them
        self.gains = [1.0] * 14  # arm kp multipliers (stall guard: a stuck arm gets soft)

    def on_state(self, msg):
        self.state = msg

    def active(self):
        """True while we have (part of) the arms, or angles are waiting to take them."""
        return self.mode != "off" or self.follower.engaged

    def step(self, now, allowed, block=None):
        """Call every ARM_SDK_DT. allowed = no premade action is playing.
        block = why teleop isn't allowed now ("too hot", "paused") or None:
        give the arms back, don't take them."""
        if block and self.mode in ("in", "on"):
            self.mode = "out"
            event(f"teleop: {block} - giving the arms back to the robot")
        if self.mode == "off":
            if not (self.follower.engaged and allowed and not block):
                return
            if self.state is None:
                if not self.warned:
                    print("teleop: no rt/lowstate from the robot yet - waiting")
                    self.warned = True
                return
            q = [self.state.motor_state[i].q for i in range(ARM_START + 14)]
            arms_now = q[ARM_START:ARM_START + 14]
            self.follower.take_over(arms_now, rest=arms_now)  # end where we started
            if self.keepout is not None:
                self.keepout.take_over(arms_now)
                self.keepout.set_body(q[:ARM_START])
            self.waist = [q[i] for i in WAIST]
            self.mode = "in"
            event("teleop: taking the arms (rt/arm_sdk)")

        arms = self.follower.step(now)
        if self.keepout is not None:
            if self.state is not None:  # the legs and the waist move the pelvis and thighs
                self.keepout.set_body([self.state.motor_state[i].q for i in range(ARM_START)])
            wanted = arms
            arms, touching = self.keepout.limit(arms)
            if self.report is not None:
                self.report.update(touching, now)
            if arms != wanted:
                self.follower.hold(arms)
        if self.mode == "out" and self.follower.engaged and not block:
            self.mode = "in"  # you came back while we were letting go
        if self.mode == "in":
            self.weight = min(1.0, self.weight + ARM_SDK_DT / FADE_IN_SEC)
            if self.weight >= 1.0:
                self.mode = "on"
        elif self.mode == "on" and not self.follower.engaged:
            self.mode = "out"
            event("teleop: giving the arms back to the robot")
        elif self.mode == "out":
            self.weight = max(0.0, self.weight - ARM_SDK_DT / FADE_OUT_SEC)
            if self.weight <= 0.0:
                self.mode = "off"
                event("teleop: the robot's controller has the arms again")
        self.publish(arms, self.meter.update(arms, now))

    def publish(self, arms, speeds=None):
        """speeds: how fast each arm target moves (rad/s), None = hold still."""
        self.last_arms = list(arms)  # for the log
        cmd = self.cmd
        cmd.motor_cmd[WEIGHT_INDEX].q = self.weight
        dq = [0.0] * 3 + list(speeds or [0.0] * 14)
        for n, (i, q) in enumerate(list(zip(WAIST, self.waist)) + list(enumerate(arms, ARM_START))):
            m = cmd.motor_cmd[i]
            m.q = q
            m.dq = dq[n]
            m.tau = 0.0
            m.kp = KP * (self.gains[i - ARM_START] if i >= ARM_START else 1.0)
            m.kd = KD
        cmd.crc = self.crc.Crc(cmd)
        self.pub.Write(cmd)

    def release(self):
        """Stopping the program: fade the weight out where the arms are now."""
        if self.mode == "off":
            return
        event("teleop: letting go of the arms...")
        arms = list(self.follower.pose)
        while self.weight > 0.0:
            self.weight = max(0.0, self.weight - ARM_SDK_DT / FADE_OUT_SEC)
            self.publish(arms)
            time.sleep(ARM_SDK_DT)
        self.mode = "off"
