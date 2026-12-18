"""The legs and the waist with --policy: the trained policy balances the robot
while teleop moves the arms.

  standing up  the legs and the waist move smoothly to the policy's default
               pose, then:
                 sim:   the policy takes over by itself
                 robot: "ready" - it holds the pose until you start the policy
                        (START on the remote, or the dashboard)
  policy       the policy moves them, 50 times a second (its first
               START_BLEND_SEC blend in from the held pose: no jerk at the start)
  holding      the policy was stopped: back to the default pose, then "ready"

Guards. Each one stops the policy:
  - a leg or waist joint moving faster than any step needs (a shaking or
    runaway policy)
  - the body tilting too far (sim 45 degrees; robot 20 degrees)
  - a policy output that isn't a number
  sim:   "fallen" - the legs go soft; lift the robot upright (the sim's elastic
         band) and hold it there 2 s: it stands up again.
  robot: "tripped" - the player switches the whole robot to damping mode and
         ends. Never an automatic restart on the real robot.
The leg and waist targets are always kept inside the joints' limits.

Turning: the dashboard's turn slider (rad/s, left is +). It stays where you
set it while the page keeps sending it; the page stops (closed, hidden) = 0."""

import math
import threading

from .events import event
from .policy import (NUM_ACTIONS, POLICY_DT, TURN_MAX, FALLEN_TILT, projected_gravity, tilt_degrees,
                     imu_correction, correct_imu)

STAND_UP_SEC = 2.0   # s: the move to the default pose (sim)
ROBOT_STAND_UP_SEC = 4.0  # s: the same on the real robot: slower
START_BLEND_SEC = 0.5  # s: the policy's targets blend in from the held pose this long
HOLD_SEC = 1.0       # s: the move back to the default pose when the policy is stopped
UPRIGHT_TILT = 15.0  # degrees: fallen (sim), it stands up again once this upright ...
UPRIGHT_SEC = 2.0    # ... for this long
ROBOT_TILT = 20.0    # degrees: the real robot tilting more = stop
ROBOT_TURN_MAX = 0.3  # rad/s: the real robot turns at most this fast (half of training's)
MAX_JOINT_SPEED = 20.0  # rad/s: a leg or waist joint faster than this = stop
TURN_SEC = 0.5       # s: a turn from the dashboard counts this long (the page resends it)
TURN_LOG_STEP = 0.1  # rad/s: the turn command is logged (an event) when it changes this much
YAW_SMOOTH = 0.01    # per control tick: how fast the shown turning speed follows the gyro (~0.2 s)
LIMIT_MARGIN = 0.02  # rad: targets stay this far inside the joint limits

# Leg and waist joint limits (rad), motor order 0..14, from Unitree's G1 model.
LIMITS = [
    (-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576),    # left hip pitch, roll, yaw
    (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),  # left knee, ankle pitch, roll
    (-2.5307, 2.8798), (-2.9671, 0.5236), (-2.7576, 2.7576),    # right hip pitch, roll, yaw
    (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),  # right knee, ankle pitch, roll
    (-2.618, 2.618), (-0.52, 0.52), (-0.52, 0.52),              # waist yaw, roll, pitch
]
JOINTS = ["left hip pitch", "left hip roll", "left hip yaw", "left knee", "left ankle pitch",
          "left ankle roll", "right hip pitch", "right hip roll", "right hip yaw", "right knee",
          "right ankle pitch", "right ankle roll", "waist yaw", "waist roll", "waist pitch"]


def smooth(t):
    """0..1 -> 0..1 with a gentle start and stop."""
    return t * t * (3.0 - 2.0 * t)


def clamp_to_limits(targets):
    return [max(lo + LIMIT_MARGIN, min(hi - LIMIT_MARGIN, t)) for t, (lo, hi) in zip(targets, LIMITS)]


class PolicyLegs:
    def __init__(self, policy, start_q, control_dt, robot=False, imu_pitch=0.0):
        """policy: a policy.Policy. start_q: the 29 joint angles now.
        robot: the real robot (no automatic start or restart, stricter guards).
        imu_pitch: degrees the IMU reads when the robot is really upright (its
        mounting or calibration error; + = forward). Taken out of what the policy
        and the tilt guard see."""
        self.policy = policy
        self.imu_fix = imu_correction(imu_pitch) if imu_pitch else None
        self.dt = control_dt
        self.robot = robot
        self.every = max(1, round(POLICY_DT / control_dt))  # control ticks per policy step
        self.turn_max = ROBOT_TURN_MAX if robot else TURN_MAX
        self.max_tilt = ROBOT_TILT if robot else FALLEN_TILT
        self.lock = threading.Lock()
        self.turn_value, self.turn_time = 0.0, -1e9
        self.request = None  # "start" or "stop", from another thread
        self.logged_turn = 0.0  # the turn command last written to the log
        self.trip = None     # robot: why the guards stopped it (the player then damps and ends)
        self.tilt = 0.0
        self.yaw_rate = 0.0  # rad/s: how fast the body really turns (pelvis gyro, smoothed)
        self.held = list(start_q[:NUM_ACTIONS])  # the pose the policy starts from
        self._move_to_default(start_q[:NUM_ACTIONS], "standing up",
                              ROBOT_STAND_UP_SEC if robot else STAND_UP_SEC)

    # ---- from the dashboard and the remote (any thread) ----------------------

    def set_turn(self, value, now):
        """value: rad/s, + = left. Clamped to what's allowed here."""
        with self.lock:
            self.turn_value = max(-self.turn_max, min(self.turn_max, float(value)))
            self.turn_time = now
            return self.turn_value

    def turn(self, now):
        with self.lock:
            return self.turn_value if now - self.turn_time < TURN_SEC else 0.0

    def start(self):
        """Start the policy (it must be "ready"). A message for the user."""
        if self.state != "ready":
            return f"the policy can start only when the legs are ready (now: {self.state})"
        with self.lock:
            self.request = "start"
        return "starting the policy"

    def stop(self):
        """Stop the policy: the legs go back to the default pose and hold it."""
        if self.state != "policy":
            return f"the policy isn't running (now: {self.state})"
        with self.lock:
            self.request = "stop"
        return "stopping the policy: holding the default pose"

    def status(self, now):
        return {"state": self.state, "turn": round(self.turn(now), 2), "tilt": round(self.tilt, 1),
                "yaw_rate": round(self.yaw_rate, 2), "turn_max": self.turn_max,
                "can_start": self.state == "ready", "can_stop": self.state == "policy"}

    # ---- the control loop --------------------------------------------------

    def _move_to_default(self, from_targets, state, seconds):
        self.state = state
        self.from_q = list(from_targets)
        self.move_sec = seconds
        self.ticks = 0
        self.targets = list(self.from_q)

    def _stop(self, reason):
        """A guard fired."""
        if self.robot:
            self.state, self.trip = "tripped", reason
            event(f"[policy] STOP: {reason}", "warn")
        else:
            self.state, self.ticks = "fallen", 0
            event(f"[policy] {reason}: legs soft. Lift it upright to restart.", "warn")

    def _log_turn(self, turn):
        """An event (in the log too) when the turn command changes, starts or stops."""
        if abs(turn - self.logged_turn) >= TURN_LOG_STEP or (turn == 0) != (self.logged_turn == 0):
            self.logged_turn = turn
            event(f"[policy] turn command {turn:+.2f} rad/s" + (" (stop)" if turn == 0 else ""))

    def step(self, now, gyro, quat, q, dq, arm_targets):
        """One control tick: (targets, kp, kd) for the 15 leg and waist motors.
        gyro, quat: the pelvis IMU (quat w, x, y, z); q, dq: the 29 joints;
        arm_targets: the 29-motor target list (its arm part is what the arms are sent)."""
        if self.imu_fix is not None:
            quat, gyro = correct_imu(quat, gyro, self.imu_fix)
        self.tilt = tilt_degrees(projected_gravity(quat))
        self.yaw_rate += YAW_SMOOTH * (gyro[2] - self.yaw_rate)
        kp = self.policy.kp[:NUM_ACTIONS]
        kd = self.policy.kd[:NUM_ACTIONS]
        with self.lock:
            request, self.request = self.request, None

        if self.state not in ("fallen", "tripped"):
            fast = max(range(NUM_ACTIONS), key=lambda i: abs(dq[i]))
            if abs(dq[fast]) > MAX_JOINT_SPEED:
                self._stop(f"{JOINTS[fast]} moving {abs(dq[fast]):.0f} rad/s")
            elif self.state == "policy" and self.tilt > self.max_tilt:
                self._stop(f"tilted {self.tilt:.0f} degrees")
        if self.state in ("fallen", "tripped"):
            if self.state == "fallen":
                self.ticks = self.ticks + 1 if self.tilt < UPRIGHT_TILT else 0
                if self.ticks * self.dt >= UPRIGHT_SEC:
                    event("[policy] upright again: standing up")
                    self._move_to_default(q[:NUM_ACTIONS], "standing up", STAND_UP_SEC)
            if self.state in ("fallen", "tripped"):
                return list(q[:NUM_ACTIONS]), [0.0] * NUM_ACTIONS, kd

        if self.state == "policy" and request == "stop":
            event("[policy] stopped: back to the default pose")
            self._move_to_default(self.targets, "holding", HOLD_SEC)
        if self.state == "ready" and request == "start":
            self._start_policy()
            event("[policy] started: the policy has the legs")

        if self.state in ("standing up", "holding"):
            self.ticks += 1
            s = smooth(min(1.0, self.ticks * self.dt / self.move_sec))
            self.targets = [a + (b - a) * s for a, b in zip(self.from_q, self.policy.default)]
            if s >= 1.0:
                if self.robot or self.state == "holding":
                    self.state = "ready"
                    event("[policy] legs ready at the default pose: START on the remote "
                          "or 'Start policy' on the dashboard starts the policy")
                else:
                    self._start_policy()
                    event("[policy] the policy has the legs now")
        elif self.state == "policy":
            if self.ticks % self.every == 0:
                turn = self.turn(now)
                self._log_turn(turn)
                targets = self.policy.step(gyro, quat, turn, arm_targets, q, dq)
                if not all(math.isfinite(t) for t in targets):
                    self._stop("the policy's output isn't a number")
                    return list(q[:NUM_ACTIONS]), [0.0] * NUM_ACTIONS, kd
                self.targets = targets
            self.ticks += 1
            blend = self.ticks * self.dt / START_BLEND_SEC
            if blend < 1.0:
                w = smooth(blend)
                return clamp_to_limits([h + (t - h) * w for h, t in zip(self.held, self.targets)]), kp, kd
        return clamp_to_limits(self.targets), kp, kd

    def _start_policy(self):
        self.state, self.ticks = "policy", 0
        self.held = list(self.targets)
        self.policy.reset()
