"""The legs and the waist in the sim with --policy: the trained policy balances
the robot while teleop moves the arms. SIM ONLY.

  standing up  the legs and the waist move smoothly to the policy's default
               pose (2 s), then the policy takes over
  policy       the policy moves them, 50 times a second
  fallen       the body tilted more than 45 degrees: the policy stops and the
               legs go soft (damping only). Lift the robot upright (the sim's
               elastic band) and hold it there 2 s: it stands up again.

Turning: the dashboard's turn slider (rad/s, left is +). It stays where you
set it while the page keeps sending it; the page stops (closed, hidden) = 0."""

import threading

from .events import event
from .policy import NUM_ACTIONS, POLICY_DT, TURN_MAX, FALLEN_TILT, projected_gravity, tilt_degrees

STAND_UP_SEC = 2.0   # s: the move to the default pose before the policy starts
UPRIGHT_TILT = 15.0  # degrees: fallen, it stands up again once this upright ...
UPRIGHT_SEC = 2.0    # ... for this long
TURN_SEC = 0.5       # s: a turn from the dashboard counts this long (the page resends it)
YAW_SMOOTH = 0.01    # per control tick: how fast the shown turning speed follows the gyro (~0.2 s)


def smooth(t):
    """0..1 -> 0..1 with a gentle start and stop."""
    return t * t * (3.0 - 2.0 * t)


class PolicyLegs:
    def __init__(self, policy, start_q, control_dt):
        """policy: a policy.Policy. start_q: the 29 joint angles now."""
        self.policy = policy
        self.dt = control_dt
        self.every = max(1, round(POLICY_DT / control_dt))  # control ticks per policy step
        self.lock = threading.Lock()
        self.turn_value, self.turn_time = 0.0, -1e9
        self.tilt = 0.0
        self.yaw_rate = 0.0  # rad/s: how fast the body really turns (pelvis gyro, smoothed)
        self._stand_up(start_q)

    # ---- turning (dashboard) -------------------------------------------------

    def set_turn(self, value, now):
        """value: rad/s, + = left. Clamped to what the policy was trained for."""
        with self.lock:
            self.turn_value = max(-TURN_MAX, min(TURN_MAX, float(value)))
            self.turn_time = now
            return self.turn_value

    def turn(self, now):
        with self.lock:
            return self.turn_value if now - self.turn_time < TURN_SEC else 0.0

    def status(self, now):
        return {"state": self.state, "turn": round(self.turn(now), 2), "tilt": round(self.tilt, 1),
                "yaw_rate": round(self.yaw_rate, 2)}

    # ---- the control loop --------------------------------------------------

    def _stand_up(self, q):
        self.state = "standing up"
        self.from_q = list(q[:NUM_ACTIONS])
        self.ticks = 0
        self.targets = list(self.from_q)

    def step(self, now, gyro, quat, q, dq, arm_targets):
        """One control tick: (targets, kp, kd) for the 15 leg and waist motors.
        gyro, quat: the pelvis IMU (quat w, x, y, z); q, dq: the 29 joints;
        arm_targets: the 29-motor target list (its arm part is what the arms are sent)."""
        self.tilt = tilt_degrees(projected_gravity(quat))
        self.yaw_rate += YAW_SMOOTH * (gyro[2] - self.yaw_rate)
        kp = self.policy.kp[:NUM_ACTIONS]
        kd = self.policy.kd[:NUM_ACTIONS]
        if self.state != "fallen" and self.tilt > FALLEN_TILT:
            self.state, self.ticks = "fallen", 0
            event(f"[policy] fallen ({self.tilt:.0f} degrees): legs soft. Lift it upright to restart.", "warn")
        if self.state == "fallen":
            self.ticks = self.ticks + 1 if self.tilt < UPRIGHT_TILT else 0
            if self.ticks * self.dt >= UPRIGHT_SEC:
                event("[policy] upright again: standing up")
                self._stand_up(q)
            else:
                return list(q[:NUM_ACTIONS]), [0.0] * NUM_ACTIONS, kd
        if self.state == "standing up":
            self.ticks += 1
            s = smooth(min(1.0, self.ticks * self.dt / STAND_UP_SEC))
            self.targets = [a + (b - a) * s for a, b in zip(self.from_q, self.policy.default)]
            if s >= 1.0:
                self.state, self.ticks = "policy", 0
                self.policy.reset()
                event("[policy] the policy has the legs now")
            return list(self.targets), kp, kd
        if self.ticks % self.every == 0:
            self.targets = self.policy.step(gyro, quat, self.turn(now), arm_targets, q, dq)
        self.ticks += 1
        return list(self.targets), kp, kd
