"""The player's safety thresholds. Each can be changed with an option
(player.py --temp-stop 85 ...), but only within its range: a typo must not
switch a protection off. set_from_args() is called once at the start; the
code reads them with get()."""

# name: (default, lowest, highest, unit, what it does)
THRESHOLDS = {
    "temp_warn": (65, 40, 85, "°C", "any motor this hot: a warning"),
    "temp_stop": (80, 50, 90, "°C", "an arm motor this hot pauses teleop (until 10 °C cooler)"),
    "tilt_stop": (20.0, 5.0, 25.0, "°", "real robot with a policy: tilting more = damping mode"),
    "joint_speed_stop": (20.0, 5.0, 25.0, "rad/s", "a leg or waist joint faster = damping mode"),
    "turn_max": (0.3, 0.0, 0.6, "rad/s", "real robot with a policy: the fastest turn"),
    "battery_low": (25, 10, 50, "%", "battery this low: 'finish soon' warning"),
    "battery_empty": (15, 5, 40, "%", "battery this low: 'stop now' warning"),
}
TEMP_RESUME_BELOW = 10  # °C under temp_stop: teleop works again

_values = {name: limit[0] for name, limit in THRESHOLDS.items()}


def get(name):
    return _values[name]


def option(name):
    return "--" + name.replace("_", "-")


def add_options(parser):
    for name, (default, low, high, unit, text) in THRESHOLDS.items():
        metavar = {"°C": "C", "°": "DEG", "rad/s": "RAD_S", "%": "PERCENT"}[unit]
        parser.add_argument(option(name), type=type(default), default=default, metavar=metavar,
                            help=f"{text} (default {default}, {low}..{high} {unit})"
                            .replace("%", "%%"))  # argparse reads % as a placeholder


def check(args):
    """A message for the first threshold that is out of its range (or None)."""
    for name, (_, low, high, unit, _) in THRESHOLDS.items():
        value = getattr(args, name)
        if not low <= value <= high:
            return f"{option(name)} {value}: must be {low}..{high} {unit}"
    if args.temp_warn > args.temp_stop:
        return "--temp-warn must not be higher than --temp-stop"
    if args.battery_empty >= args.battery_low:
        return "--battery-empty must be lower than --battery-low"
    return None


def set_from_args(args):
    for name in THRESHOLDS:
        _values[name] = getattr(args, name)


def changed():
    """The thresholds that aren't at their defaults, for the log."""
    return {n: v for n, v in _values.items() if v != THRESHOLDS[n][0]}
