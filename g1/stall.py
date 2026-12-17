"""Stall protection: an arm that pushes hard but can't move (caught on the
harness, a leg, its own hand...) is made soft, so its motors don't cook.

Seen in a real hanging log: the right arm, sent to rest, was blocked 24°
from its target and pushed with 17 Nm for 13 s; its shoulder heated from
55 to 123 °C. The temperature stop couldn't help - going to rest was the
blocked move.

The rule (checked on the real logs: it fires only on the stalls in them):
one joint of an arm is more than STALL_ERR from where it's commanded, pushes
more than STALL_TAU and doesn't move, for STALL_SEC. Then that arm's
stiffness (kp) goes down to SOFT_GAIN of normal. It gets stiff again,
slowly, when every joint is within FREE_ERR of its command for FREE_SEC (in teleop: move
your arm to where the robot's arm is), or with "stiffen" on the dashboard.
Only the arms we command are watched (not during Unitree's own actions).

A HARD push trips much sooner: STALL_HARD_TAU for STALL_HARD_SEC (and "not
moving" means under STALL_HARD_DQ - a joint pressed that hard trembles).
Seen in a real hanging log: the right hand pressed into the robot's body,
the shoulder yaw at its full 28.8 Nm went from 42 to 80 °C in under 2 s.
The 2 s rule never fired: the joint trembled faster than STALL_DQ.
Checked on all real logs: at 20 Nm it adds only that log's two pushes.

Softer arms (the policy's arm gains, kp ~14 instead of 40) sag further under
their own weight: an arm held out hangs ~0.3 rad below its target with ~5 Nm,
which the rule above would call stuck (seen in a sim log). So the distances
(STALL_ERR, FREE_ERR) grow as the stiffness shrinks: set_arm_kp().
"""

import threading

from .events import event

STALL_ERR = 0.25    # rad (14°) from the command ...
STALL_TAU = 3.0     # Nm pushing ...
STALL_DQ = 0.05     # rad/s: ... and not moving ...
STALL_SEC = 2.0     # ... this long = stuck
STALL_HARD_TAU = 20.0  # Nm: pushing this hard ...
STALL_HARD_DQ = 0.5    # rad/s: ... and hardly moving ...
STALL_HARD_SEC = 0.3   # ... this long = stuck (its motor heats up within seconds)
SOFT_GAIN = 0.1     # a stuck arm keeps this much of its stiffness
SOFTEN_SEC = 0.3    # how fast it gets soft ...
STIFFEN_SEC = 2.0   # ... and stiff again
FREE_ERR = 0.2      # rad (11°): every joint this close to its command ...
NORMAL_KP = 40.0    # the arm stiffness the distances above are for
FREE_SEC = 0.5      # ... this long = free again. Not tighter: a soft arm sags under
                    # gravity (a real one hung 9° off, so 0.1 rad kept it soft for good);
                    # a still-blocked arm stays over STALL_ERR, so it stays soft

ARMS = {"L": range(15, 22), "R": range(22, 29)}
SIDE_NAME = {"L": "left arm", "R": "right arm"}


class StallGuard:
    def __init__(self, joint_names):
        self.names = joint_names
        self.lock = threading.Lock()
        self.gain = {"L": 1.0, "R": 1.0}   # kp multiplier, what the players use
        self.soft = {"L": False, "R": False}
        self.stuck_since = {"L": None, "R": None}
        self.hard_since = {"L": None, "R": None}
        self.free_since = {"L": None, "R": None}
        self.last = None
        self.err_scale = [1.0] * 14  # per arm joint: NORMAL_KP / its kp (see set_arm_kp)

    def set_arm_kp(self, kp):
        """The 14 arm joints' stiffness, when it isn't the normal 40."""
        with self.lock:
            self.err_scale = [max(1.0, NORMAL_KP / k) for k in kp]

    def update(self, now, motors, arms_cmd, weight):
        """Call regularly (the monitor: 50 Hz). motors: rt/lowstate motor_state;
        arms_cmd: the 14 arm angles we command, or None; weight: rt/arm_sdk
        weight (standing robot) or None."""
        messages = []
        with self.lock:
            dt = 0.0 if self.last is None else min(now - self.last, 0.1)
            self.last = now
            ours = arms_cmd is not None and (weight is None or weight >= 0.99)
            for side, motors_of_arm in ARMS.items():
                if ours:
                    stuck, hard, close = None, None, True
                    for i in motors_of_arm:
                        m = motors[i]
                        err = arms_cmd[i - 15] - m.q
                        scale = self.err_scale[i - 15]
                        if abs(err) > FREE_ERR * scale:
                            close = False
                        if (abs(err) > STALL_ERR * scale and abs(m.tau_est) > STALL_TAU
                                and abs(m.dq) < STALL_DQ):
                            if stuck is None or abs(m.tau_est) > abs(stuck[2]):
                                stuck = (i, err, m.tau_est)
                        if (abs(err) > STALL_ERR * scale and abs(m.tau_est) > STALL_HARD_TAU
                                and abs(m.dq) < STALL_HARD_DQ):
                            if hard is None or abs(m.tau_est) > abs(hard[2]):
                                hard = (i, err, m.tau_est)
                    if not self.soft[side]:
                        self.free_since[side] = None
                        if stuck is None:
                            self.stuck_since[side] = None
                        elif self.stuck_since[side] is None:
                            self.stuck_since[side] = now
                        if hard is None:
                            self.hard_since[side] = None
                        elif self.hard_since[side] is None:
                            self.hard_since[side] = now
                        if (self.stuck_since[side] is not None
                                and now - self.stuck_since[side] >= STALL_SEC):
                            fired = stuck
                        elif (self.hard_since[side] is not None
                                and now - self.hard_since[side] >= STALL_HARD_SEC):
                            fired = hard
                        else:
                            fired = None
                        if fired is not None:
                            self.soft[side] = True
                            i, err, tau = fired
                            messages.append((
                                f"STUCK: {SIDE_NAME[side]} pushes but can't move ({self.names[i]} "
                                f"{abs(tau):.1f} Nm, {abs(err) * 57.3:.0f}° from its target) - "
                                f"made soft. It gets stiff again when it's back near its target "
                                f"(or 'stiffen' on the dashboard)", "warn"))
                    else:
                        self.stuck_since[side] = self.hard_since[side] = None
                        if not close:
                            self.free_since[side] = None
                        elif self.free_since[side] is None:
                            self.free_since[side] = now
                        elif now - self.free_since[side] >= FREE_SEC:
                            self.soft[side] = False
                            messages.append((f"{SIDE_NAME[side]}: free again - getting stiff", "info"))
                else:
                    self.stuck_since[side] = self.hard_since[side] = self.free_since[side] = None
                goal = SOFT_GAIN if self.soft[side] else 1.0
                rate = (1.0 - SOFT_GAIN) * dt / (SOFTEN_SEC if self.soft[side] else STIFFEN_SEC)
                g = self.gain[side]
                self.gain[side] = max(goal, g - rate) if g > goal else min(goal, g + rate)
        for text, kind in messages:  # outside the lock: event() prints
            event(text, kind)

    def stiffen(self):
        """The dashboard's button: make the soft arms stiff again (slowly)."""
        with self.lock:
            sides = [s for s in ARMS if self.soft[s]]
            for s in sides:
                self.soft[s] = False
        return sides

    def gains(self):
        """The kp multiplier for each of the 14 arm motors (left arm, right arm)."""
        return [self.gain["L"]] * 7 + [self.gain["R"]] * 7

    def status(self):
        with self.lock:
            return {s: {"soft": self.soft[s], "gain": round(self.gain[s], 2)} for s in ARMS}
