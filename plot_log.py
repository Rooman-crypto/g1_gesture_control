"""
plot_log.py - graphs of a player.py log, to see what happened in a test.

    python plot_log.py                     the newest log in logs/
    python plot_log.py logs/robot_xxx.csv  a given log
    python plot_log.py --save              save a .png next to the log instead of showing it

Top to bottom: left and right arm (camera target dashed, measured solid),
legs (knees and ankles: steps and swaying show here), body tilt, arm torques,
the hottest motors. Shaded: teleop on.

Needs matplotlib (pip install matplotlib).
"""

import argparse
import csv
import glob
import os

from g1.monitor import LOGS_DIR, JOINT_NAMES, column

ARM_JOINTS = ("shoulder pitch", "shoulder roll", "shoulder yaw", "elbow")
TARGETS = ("pitch", "roll", "yaw", "elbow")
LEG_JOINTS = ("L knee", "R knee", "L ankle pitch", "R ankle pitch", "L hip roll", "R hip roll")
TORQUE_JOINTS = ("L shoulder pitch", "L shoulder roll", "L elbow",
                 "R shoulder pitch", "R shoulder roll", "R elbow")
HOTTEST = 6  # how many motors in the temperature graph
NAN = float("nan")


def read_log(path):
    """{column name: list of floats (NaN where empty: a gap in the graph)}."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, rows = rows[0], rows[1:]
    data = {}
    for i, name in enumerate(header):
        if name in ("mode", "event"):  # text
            data[name] = [r[i] for r in rows]
        else:
            data[name] = [float(r[i]) if r[i] != "" else NAN for r in rows]
    return data


def shade_teleop(ax, t, modes):
    start = None
    for x, mode in zip(t + [None], modes + ["end"]):
        on = mode.startswith("teleop")
        if on and start is None:
            start = x
        elif not on and start is not None:
            ax.axvspan(start, x if x is not None else t[-1], color="0.9", zorder=0)
            start = None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", help="log file (default: the newest in logs/)")
    parser.add_argument("--save", action="store_true", help="save a .png instead of showing")
    args = parser.parse_args()
    path = args.log
    if path is None:
        logs = sorted(glob.glob(os.path.join(LOGS_DIR, "*.csv")), key=os.path.getmtime)
        if not logs:
            print(f"No logs in {LOGS_DIR}")
            return
        path = logs[-1]
    print(f"Plotting {path}")

    import matplotlib  # only this script needs it
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = read_log(path)
    t = d["t"]
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(13, 15))
    for ax in axes:
        shade_teleop(ax, t, d["mode"])
        ax.grid(alpha=0.3)

    for ax, side in zip(axes[:2], "LR"):
        for k, (joint, target) in enumerate(zip(ARM_JOINTS, TARGETS)):
            color = f"C{k}"
            ax.plot(t, d[f"q_{column(f'{side} {joint}')}"], color=color, label=joint)
            ax.plot(t, d[f"target_{side}_{target}"], color=color, ls="--", lw=1)
        ax.set_ylabel(f"{'left' if side == 'L' else 'right'} arm (rad)")
        ax.legend(loc="upper right", fontsize=8, ncol=4)

    for name in LEG_JOINTS:
        axes[2].plot(t, d[f"q_{column(name)}"], label=name)
    axes[2].set_ylabel("legs (rad)")
    axes[2].legend(loc="upper right", fontsize=8, ncol=3)

    for name in ("roll", "pitch"):
        axes[3].plot(t, [v * 57.2958 for v in d[name]], label=name)
    axes[3].set_ylabel("body tilt (°)")
    axes[3].legend(loc="upper right", fontsize=8)

    for name in TORQUE_JOINTS:
        axes[4].plot(t, d[f"tau_{column(name)}"], label=name)
    axes[4].set_ylabel("arm torque (Nm)")
    axes[4].legend(loc="upper right", fontsize=8, ncol=2)

    hottest = sorted(JOINT_NAMES, key=lambda n: -max((v for v in d[f"temp_{column(n)}"] if v == v), default=0))
    for name in hottest[:HOTTEST]:
        axes[5].plot(t, d[f"temp_{column(name)}"], label=name)
    axes[5].set_ylabel("temperature (°C)")
    axes[5].legend(loc="upper left", fontsize=8, ncol=3)
    axes[5].set_xlabel("time (s)   shaded = teleop on")

    fig.suptitle(os.path.basename(path))
    fig.tight_layout()
    if args.save:
        out = os.path.splitext(path)[0] + ".png"
        fig.savefig(out, dpi=90)
        print(f"Saved {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
