"""Watches the robot (or the sim) through rt/lowstate: writes a log, shows a
status line, warns about hot motors and a low battery, and prints a summary
at the end. It only reports - except when an ARM motor gets too hot, then
teleop stops until it cools down (the robot keeps standing), and when an arm
is stuck (stall.py), then that arm gets soft."""

import collections
import csv
import os
import threading
import time

from . import events, thresholds
from .health import Rate
from .stall import StallGuard

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder
LOGS_DIR = os.path.join(HERE, "logs")

NUM_MOTORS = 29
ARM_MOTORS = range(15, 29)
JOINT_NAMES = (
    [f"{s} {j}" for s in "LR" for j in ("hip pitch", "hip roll", "hip yaw", "knee",
                                        "ankle pitch", "ankle roll")]
    + ["waist yaw", "waist roll", "waist pitch"]
    + [f"{s} {j}" for s in "LR" for j in ("shoulder pitch", "shoulder roll", "shoulder yaw",
                                          "elbow", "wrist roll", "wrist pitch", "wrist yaw")]
)

# temperatures: see thresholds.py (temp_warn, temp_stop)
VOLT_WARN = 44.0   # V: battery low warning (motor supply voltage)
STATUS_SEC = 10.0  # a status line this often
LOG_SEC = 0.02     # a log row this often (50 per second)
SNAPSHOT_SEC = 0.1  # the dashboard's picture of the robot is updated this often
HISTORY_SEC = 30    # the dashboard's graphs show this much


def column(name):
    return name.lower().replace(" ", "_")


class Monitor:
    def __init__(self, kind, log=True, loop_dt=None):
        """kind: 'robot', 'hanging' or 'sim' (the start of the log file name).
        loop_dt: the player's control period; it calls loop.tick() every period."""
        self.state = None
        self.loop = Rate("control loop", loop_dt, stall=loop_dt and max(0.05, 5 * loop_dt))
        self.state_rate = Rate("robot state (rt/lowstate)", stall=0.25)
        self.stall = StallGuard(JOINT_NAMES)
        self.battery = None  # battery.py sets itself here when it listens
        self.min_soc = None  # the players scale the arms' kp by stall.gains()
        self.broken = False
        self.too_hot = False  # an arm motor is too hot: no teleop
        self.file = self.writer = self.path = None
        if log:
            os.makedirs(LOGS_DIR, exist_ok=True)
            self.path = os.path.join(LOGS_DIR, f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
            self.file = open(self.path, "w", newline="")
            self.writer = csv.writer(self.file)
            header = ["t", "mode", "weight"]
            header += [f"target_{s}_{j}" for s in "LR" for j in ("pitch", "roll", "yaw", "elbow")]
            header += [f"cmd_{column(n)}" for n in JOINT_NAMES[15:]]
            for n in JOINT_NAMES:
                header += [f"{x}_{column(n)}" for x in ("q", "dq", "tau", "temp", "err")]
            header += ["roll", "pitch", "yaw", "gyro_x", "gyro_y", "gyro_z", "volt",
                       "loop_ms", "stiff_L", "stiff_R", "soc", "event"]
            self.writer.writerow(header)
            print(f"Logging to {os.path.relpath(self.path, HERE)}")
        self.t0 = time.monotonic()
        self.last_tick = None
        self.next_log = self.last_flush = self.last_status = 0.0
        self.teleop_sec = 0.0
        self.max_temp = [0] * NUM_MOTORS
        self.max_tau = [0.0] * NUM_MOTORS
        self.max_tilt = 0.0
        self.min_volt = None
        self.warned_temp = set()
        self.warned_err = set()
        self.warned_volt = False
        self.snapshot = None   # the latest numbers, for the dashboard
        self.next_snapshot = 0.0
        self.history = collections.deque(maxlen=int(HISTORY_SEC / SNAPSHOT_SEC) + 10)
        self.history_lock = threading.Lock()
        self.event_n = 0  # the events up to this number are in the log already

    def warn(self, text):
        events.event(text, "warn")

    def on_state(self, msg):
        self.state = msg
        self.state_rate.tick()

    def tick(self, mode, targets=None, arms_cmd=None, weight=None):
        """Call often (any rate). mode: a short text of what the player does now.
        targets: {"L": [4] or None, "R": ...} from the camera; arms_cmd: the 14
        arm angles we command (or None). A bug in here never stops the robot's
        control loop: the monitor just switches itself off."""
        if self.broken:
            return
        try:
            self._tick(mode, targets, arms_cmd, weight)
        except Exception as e:  # pylint: disable=broad-except
            self.broken = True
            self.too_hot = False
            self.warn(f"WARNING: monitor stopped ({type(e).__name__}: {e}) - "
                      "no more log or temperatures")

    def _tick(self, mode, targets, arms_cmd, weight):
        now = time.monotonic()
        if self.last_tick is not None and mode.startswith("teleop"):
            self.teleop_sec += now - self.last_tick
        self.last_tick = now
        s = self.state
        if s is None:
            return
        motors = [s.motor_state[i] for i in range(NUM_MOTORS)]
        temps = [max(m.temperature) for m in motors]
        rpy = list(s.imu_state.rpy)
        volts = [m.vol for m in motors if m.vol > 1.0]
        volt = sum(volts) / len(volts) if volts else None
        tilt = max(abs(rpy[0]), abs(rpy[1])) * 57.2958

        for i, m in enumerate(motors):
            self.max_temp[i] = max(self.max_temp[i], temps[i])
            self.max_tau[i] = max(self.max_tau[i], abs(m.tau_est))
        self.max_tilt = max(self.max_tilt, tilt)
        if volt is not None:
            self.min_volt = volt if self.min_volt is None else min(self.min_volt, volt)
        soc = self.battery.percent() if self.battery else None
        if soc is not None:
            self.min_soc = soc if self.min_soc is None else min(self.min_soc, soc)
        self._check(motors, temps, volt)
        self.stall.update(now, motors, arms_cmd, weight)

        if self.writer and now >= self.next_log:
            # on a fixed schedule, so a tick a little early isn't skipped
            self.next_log = max(self.next_log + LOG_SEC, now - LOG_SEC)
            row = [f"{now - self.t0:.3f}", mode, "" if weight is None else f"{weight:.3f}"]
            for side in "LR":
                t = (targets or {}).get(side)
                row += [f"{v:.4f}" for v in t] if t else [""] * 4
            row += [f"{v:.4f}" for v in arms_cmd] if arms_cmd else [""] * 14
            for m, temp in zip(motors, temps):
                row += [f"{m.q:.4f}", f"{m.dq:.3f}", f"{m.tau_est:.2f}", temp, m.motorstate]
            row += [f"{v:.4f}" for v in rpy] + [f"{v:.4f}" for v in s.imu_state.gyroscope]
            row.append("" if volt is None else f"{volt:.2f}")
            loop_ms = self.loop.worst_ms()  # the longest control-loop gap of the last second
            row.append("" if loop_ms is None else loop_ms)
            row += [f"{self.stall.gain[s]:.2f}" for s in "LR"]
            row.append("" if soc is None else soc)
            new = events.since(self.event_n)
            if new:
                self.event_n = new[-1]["n"]
            # the dashboard splits the log at commas, so an event text has none
            row.append(" | ".join(e["text"].replace(",", ";").replace("\n", " ") for e in new))
            self.writer.writerow(row)
            if now - self.last_flush > 1.0:  # so a crash loses at most a second
                self.file.flush()
                self.last_flush = now

        if now >= self.next_snapshot:
            self.next_snapshot = now + SNAPSHOT_SEC
            self.snapshot = {  # replaced as a whole, so readers never see half of it
                "time": now, "t": round(now - self.t0, 2), "mode": mode, "weight": weight,
                "q": [round(m.q, 4) for m in motors],
                "tau": [round(m.tau_est, 2) for m in motors],
                "temp": temps, "err": [m.motorstate for m in motors],
                "targets": targets, "cmd": [round(v, 4) for v in arms_cmd] if arms_cmd else None,
                "rpy": [round(v, 4) for v in rpy], "volt": volt and round(volt, 2), "soc": soc,
                "too_hot": self.too_hot,
            }
            with self.history_lock:
                self.history.append(self.snapshot)

        if now - self.last_status >= STATUS_SEC:
            self.last_status = now
            hot = max(range(NUM_MOTORS), key=lambda i: temps[i])
            text = f"[status] hottest: {JOINT_NAMES[hot]} {temps[hot]}°C"
            if volt is not None:
                text += f" | battery {volt:.1f} V" + ("" if soc is None else f" {soc}%")
            print(text + f" | tilt {tilt:.1f}°")

    def recent(self):
        """The snapshots of the last HISTORY_SEC seconds (for a newly opened dashboard)."""
        with self.history_lock:
            return list(self.history)

    def _check(self, motors, temps, volt):
        temp_warn, temp_stop = thresholds.get("temp_warn"), thresholds.get("temp_stop")
        temp_ok = temp_stop - thresholds.TEMP_RESUME_BELOW
        for i, t in enumerate(temps):
            if t >= temp_warn and i not in self.warned_temp:
                self.warned_temp.add(i)
                self.warn(f"WARNING: {JOINT_NAMES[i]} is hot: {t}°C")
            elif t < temp_warn - 5:
                self.warned_temp.discard(i)
        hottest_arm = max(ARM_MOTORS, key=lambda i: temps[i])
        if not self.too_hot and temps[hottest_arm] >= temp_stop:
            self.too_hot = True
            self.warn(f"TOO HOT: {JOINT_NAMES[hottest_arm]} {temps[hottest_arm]}°C - teleop stops "
                      f"until the arms are below {temp_ok}°C")
        elif self.too_hot and temps[hottest_arm] < temp_ok:
            self.too_hot = False
            self.warn("Arm motors cooled down - teleop works again")
        for i, m in enumerate(motors):
            if m.motorstate and i not in self.warned_err:
                self.warned_err.add(i)
                self.warn(f"WARNING: {JOINT_NAMES[i]} reports error flags {m.motorstate:#x}")
        if volt is not None and volt < VOLT_WARN and not self.warned_volt:
            self.warned_volt = True
            self.warn(f"WARNING: battery low: {volt:.1f} V")

    def close(self):
        """Print the summary and close the log."""
        if self.writer and not self.broken and events.since(self.event_n):
            self.next_log = 0.0  # one last row: the events of the end (why the player stopped)
            self.tick("stopped")
        if self.state is not None:
            run = time.monotonic() - self.t0
            hot = max(range(NUM_MOTORS), key=lambda i: self.max_temp[i])
            arms = sorted(ARM_MOTORS, key=lambda i: -self.max_tau[i])[:3]
            print(f"Summary: ran {run / 60:.1f} min, teleop {self.teleop_sec / 60:.1f} min")
            print(f"  hottest: {JOINT_NAMES[hot]} {self.max_temp[hot]}°C | most tilt "
                  f"{self.max_tilt:.1f}°" + ("" if self.min_volt is None
                                            else f" | lowest battery {self.min_volt:.1f} V")
                  + ("" if self.min_soc is None else f" {self.min_soc}%"))
            print("  highest arm torques: " + ", ".join(
                f"{JOINT_NAMES[i]} {self.max_tau[i]:.1f} Nm" for i in arms))
        if self.file:
            self.file.close()
            print(f"  log: {os.path.relpath(self.path, HERE)}")
