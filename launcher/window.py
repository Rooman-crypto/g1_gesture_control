import argparse
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from g1.thresholds import THRESHOLDS, check

from launcher.command import (
    MODELS,
    PROJECT_DIR,
    RESOLUTIONS,
    camera_commands,
    player_commands,
    policy_used,
    start,
    stop_player,
)
from launcher.local import LOCAL_FIELDS, load_local, save_local
from launcher.presets import load_presets, save_presets
from launcher.style import LINE, apply_style, px, use_real_pixels
from launcher.texts import LANGUAGES, t
from launcher.tooltip import HelpMark

DASHBOARD_PORT = 8080  # the player's default --dashboard port
POLICIES_DIR = PROJECT_DIR / "policies"
LIMIT_GROUPS = {  # the limits card's two halves
    "limits_arms": ("temp-warn", "temp-stop", "battery-low", "battery-empty"),
    "limits_legs": ("tilt-stop", "joint-speed-stop", "turn-max"),
}


def limit_field(name):
    """A threshold from g1/thresholds.py as a form field: a Spinbox within its range."""
    default, low, high, _, _ = THRESHOLDS[name.replace("-", "_")]
    step = 1 if isinstance(default, int) else 0.5 if high > 1 else 0.05
    return (default, ttk.Spinbox, {"from_": low, "to": high, "increment": step})


class LauncherWindow(tk.Tk):
    def __init__(self):
        use_real_pixels()  # before the window exists
        super().__init__()

        # name: (default value, widget, the widget's own settings)
        self.defaults = {
            "ROBOT": {
                "mode": (
                    "robot",
                    ttk.Combobox,
                    {"values": ["robot", "sim"], "state": "readonly"},
                ),
                "hanging": (True, ttk.Checkbutton, {}),
                "iface": ("enp4s0", ttk.Combobox, {"values": ["enp4s0"]}),
                "policy": ("", "file", {}),
                "imu-pitch": (
                    3.0,
                    ttk.Spinbox,
                    {"from_": -15, "to": 15, "increment": 0.5},
                ),
                "speed": (
                    1.5,
                    ttk.Spinbox,
                    {"from_": 0.5, "to": 3.0, "increment": 0.1},
                ),
                "keepout": (True, ttk.Checkbutton, {}),
            },
            "CAMERA": {
                "camera": (0, ttk.Spinbox, {"from_": 0, "to": 9, "increment": 1}),
                "resolution": (
                    next(iter(RESOLUTIONS)),
                    ttk.Combobox,
                    {"values": list(RESOLUTIONS), "state": "readonly"},
                ),
                "model": (
                    "balanced",
                    ttk.Combobox,
                    {"values": list(MODELS), "state": "readonly"},
                ),
                "host": ("", ttk.Entry, {}),
                "mirror": (True, ttk.Checkbutton, {}),
            },
            "LIMITS": {name: limit_field(name) for group in LIMIT_GROUPS.values() for name in group},
        }
        self.arguments = {name: field for part in self.defaults.values() for name, field in part.items()}
        self.vars = {}
        self.fields = {}
        self.translated = []  # (widget, text key): what changes with the language
        self.presets = load_presets()
        apply_style(self)

        self.columnconfigure((0, 1), weight=1, uniform="cards")  # stretch with the window
        self.rowconfigure(2, weight=1)
        self.build_header()
        self.build_card("ROBOT", 0, self.start_robot)
        self.build_card("CAMERA", 1, self.start_camera)
        self.build_limits()
        dashboard_btn = ttk.Button(self, style="Footer.TButton", command=self.open_dashboard)
        dashboard_btn.grid(row=4, column=0, columnspan=2, sticky="ew", padx=px(14), pady=px((0, 14)))
        self.translated.append((dashboard_btn, "open_dashboard"))

        self.vars["mode"].trace_add("write", self.mode_changed)
        self.vars["hanging"].trace_add("write", self.mode_changed)
        self.load_last_used()
        self.mode_changed()
        self.language_changed()
        self.language.trace_add("write", self.language_changed)

    # --- building the window ---

    def build_header(self):
        header = ttk.Frame(self, style="Header.TFrame", padding=px((16, 10)))
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Frame(self, bg=LINE, height=px(1)).grid(row=1, column=0, columnspan=2, sticky="ew")
        header.columnconfigure(1, weight=1)  # the empty space between title and presets

        title = ttk.Label(header, style="Title.TLabel")
        preset_label = ttk.Label(header, style="Dim.TLabel")
        self.preset = tk.StringVar()
        self.preset_box = ttk.Combobox(
            header, textvariable=self.preset, values=list(self.presets), width=18
        )
        self.preset_box.bind("<<ComboboxSelected>>", self.preset_chosen)
        save_btn = ttk.Button(header, command=self.save_preset)
        delete_btn = ttk.Button(header, command=self.delete_preset)
        self.language = tk.StringVar(value="English")
        languages = ttk.Frame(header, style="Header.TFrame")
        for column, name in enumerate(LANGUAGES):  # one button each, the chosen one is lit
            ttk.Radiobutton(
                languages, text=name, value=name, variable=self.language, style="Choice.TRadiobutton"
            ).grid(row=0, column=column, padx=px((4, 0)))

        title.grid(row=0, column=0, sticky="w")
        preset_label.grid(row=0, column=2, padx=px((24, 8)))
        self.preset_box.grid(row=0, column=3)
        save_btn.grid(row=0, column=4, padx=px((8, 0)))
        delete_btn.grid(row=0, column=5, padx=px((8, 0)))
        languages.grid(row=0, column=6, padx=px((20, 0)))
        self.translated += [
            (title, "title"),
            (preset_label, "preset"),
            (save_btn, "save"),
            (delete_btn, "delete"),
        ]

    def build_card(self, section, column, start_function):
        card = ttk.Frame(self, style="Card.TFrame", padding=px(16))
        card.grid(row=2, column=column, sticky="nsew", pady=px(14),
                  padx=px((14, 6) if column == 0 else (6, 14)))
        card.columnconfigure(1, weight=1)

        section_label = ttk.Label(card, style="Section.TLabel")
        section_label.grid(row=0, column=0, columnspan=3, sticky="w", pady=px((0, 8)))
        self.translated.append((section_label, section))

        arguments = self.defaults[section]
        for row, name in enumerate(arguments, start=1):
            self.add_field(card, row, name)

        last = len(arguments) + 1
        card.rowconfigure(last, weight=1)  # both Start buttons at the bottom of their cards
        buttons = ttk.Frame(card, style="Inner.TFrame")
        buttons.grid(row=last, column=0, columnspan=3, sticky="sew", pady=px((14, 0)))
        buttons.columnconfigure(0, weight=1)
        submit_btn = ttk.Button(buttons, style="Start.TButton", command=start_function)
        submit_btn.grid(row=0, column=0, sticky="ew")
        self.translated.append((submit_btn, f"start_{section}"))
        if section == "ROBOT":
            self.stop_btn = ttk.Button(buttons, style="Stop.TButton", command=self.stop_robot)
            self.stop_btn.grid(row=0, column=1, sticky="ew", padx=px((8, 0)))
            self.stop_armed = None  # the timer of the first click, while waiting for the second
            self.translated.append((self.stop_btn, "stop_ROBOT"))

    def build_limits(self):
        """The safety thresholds, folded away until "Show" is pressed."""
        card = ttk.Frame(self, style="Card.TFrame", padding=px(16))
        card.grid(row=3, column=0, columnspan=2, sticky="ew", padx=px(14), pady=px((0, 14)))
        card.columnconfigure(1, weight=1)
        section_label = ttk.Label(card, style="Section.TLabel")
        section_label.grid(row=0, column=0, sticky="w")
        self.limits_summary = ttk.Label(card, style="Dim.TLabel")
        self.limits_summary.grid(row=0, column=1, sticky="w", padx=px(14))
        self.limits_btn = ttk.Button(card, command=self.toggle_limits)
        self.limits_btn.grid(row=0, column=2)
        self.translated.append((section_label, "LIMITS"))

        self.limits_body = ttk.Frame(card, style="Inner.TFrame")
        self.limits_body.grid(row=1, column=0, columnspan=3, sticky="ew", pady=px((12, 0)))
        self.limits_body.columnconfigure((0, 1), weight=1, uniform="halves")
        for column, (title, names) in enumerate(LIMIT_GROUPS.items()):
            half = ttk.Frame(self.limits_body, style="Inner.TFrame")
            half.grid(row=0, column=column, sticky="new", padx=px((0, 20) if column == 0 else (20, 0)))
            half.columnconfigure(1, weight=1)
            heading = ttk.Label(half, style="Dim.TLabel")
            heading.grid(row=0, column=0, columnspan=3, sticky="w", pady=px((0, 4)))
            self.translated.append((heading, title))
            for row, name in enumerate(names, start=1):
                self.add_field(half, row, name, width=8)
                self.vars[name].trace_add("write", self.show_limits_summary)
        self.limits_body.grid_remove()  # folded at the start

    def toggle_limits(self):
        if self.limits_body.winfo_ismapped():
            self.limits_body.grid_remove()
        else:
            self.limits_body.grid()
        self.show_limits_summary()

    def show_limits_summary(self, *args):
        shown = self.limits_body.winfo_manager() != ""
        self.limits_btn.config(text=self.text("hide" if shown else "show"))
        changed = [f"{name} {var.get()}" for name, var in self.vars.items()
                   if name in self.defaults["LIMITS"] and not self.is_default(name)]
        self.limits_summary.config(
            text=self.text("limits_changed").format(", ".join(changed)) if changed
            else self.text("limits_default")
        )

    def is_default(self, name):
        try:
            return float(self.vars[name].get()) == float(self.arguments[name][0])
        except ValueError:
            return False

    def add_field(self, parent, row, name, width=17):
        """One setting: its name, a "?" that explains it, and the field."""
        default, widget, options = self.arguments[name]
        name_box = ttk.Frame(parent, style="Inner.TFrame")
        name_box.grid(row=row, column=0, sticky="w", padx=px((0, 14)), pady=px(5))
        label = ttk.Label(name_box)
        label.grid(row=0, column=0)
        HelpMark(name_box, lambda: self.text(f"help_{name}")).grid(row=0, column=1, padx=px((5, 0)))
        self.translated.append((label, name))
        self.build_argument_widget(parent, row, name, default, widget, options, width)

    def build_argument_widget(self, card, row, name, default, widget, options, width=17):
        if widget == ttk.Checkbutton:
            var = tk.BooleanVar(value=default)
            field = widget(card, variable=var, **options)
        elif widget == "file":
            var = tk.StringVar(value=default)
            field = ttk.Entry(card, textvariable=var, width=12)
            self.browse_btn = ttk.Button(card, command=lambda: self.browse(var))
            self.browse_btn.grid(row=row, column=2, padx=px((8, 0)))
            self.translated.append((self.browse_btn, "browse"))
        else:  # Combobox, Entry or Spinbox
            var = tk.StringVar(value=default)
            field = widget(card, textvariable=var, width=width, **options)

        field.grid(row=row, column=1, columnspan=1 if widget == "file" else 2, sticky="ew", pady=px(5))
        self.vars[name] = var
        self.fields[name] = field

    # --- languages ---

    def text(self, key):
        return t(key, LANGUAGES[self.language.get()])

    def language_changed(self, *args):
        self.title(self.text("title"))
        for widget, key in self.translated:
            widget.config(text=self.text(key))
        self.show_limits_summary()
        save_local({"language": self.language.get()})

    # --- values and presets ---

    def return_values(self, section):
        return {name: self.vars[name].get() for name in self.defaults[section]}

    def set_value(self, name, value):
        """Fill in one field; a value it can't have (an old or edited file) is ignored."""
        default, _, options = self.arguments[name]
        if isinstance(value, bool) != isinstance(default, bool):
            return
        if not isinstance(value, bool):
            value = str(value)
        if options.get("state") == "readonly" and value not in options["values"]:
            return
        self.vars[name].set(value)

    def load_last_used(self):
        """The language, preset and settings used last on this computer."""
        local = load_local()
        if local.get("language") in LANGUAGES:
            self.language.set(local["language"])
        if local.get("preset") in self.presets:
            self.preset.set(local["preset"])
            self.apply_preset(local["preset"])
        for name in LOCAL_FIELDS:
            if name in local:
                self.set_value(name, local[name])

    def apply_preset(self, preset):
        """Arguments the preset doesn't have go back to their defaults, except
        the ones that belong to this computer."""
        for name, (default, _, _) in self.arguments.items():
            if name not in LOCAL_FIELDS:
                self.set_value(name, default)
                self.set_value(name, self.presets[preset].get(name, default))

    def preset_chosen(self, event):
        self.preset_box.selection_clear()
        self.apply_preset(self.preset.get())
        save_local({"preset": self.preset.get()})

    def save_preset(self):
        """Save the form under the name typed in the preset box."""
        name = self.preset.get().strip()
        if name == "":
            messagebox.showinfo(self.text("title"), self.text("preset_name"))
            return
        if name in self.presets and not self.ask("preset_replace", name):
            return
        values = {n: var.get() for n, var in self.vars.items() if n not in LOCAL_FIELDS}
        if self.store_presets({**self.presets, name: values}):
            self.preset.set(name)
            save_local({"preset": name})

    def delete_preset(self):
        name = self.preset.get().strip()
        if name not in self.presets or not self.ask("preset_delete", name):
            return
        if self.store_presets({n: v for n, v in self.presets.items() if n != name}):
            self.preset.set("")

    def store_presets(self, presets):
        try:
            save_presets(presets)
        except OSError as error:
            messagebox.showerror(self.text("title"), str(error))
            return False
        self.presets = presets
        self.preset_box.config(values=list(presets))
        return True

    def ask(self, key, name):
        return messagebox.askyesno(self.text("title"), self.text(key).format(name))

    # --- buttons ---

    def start_robot(self):
        values = {**self.return_values("ROBOT"), **self.return_values("LIMITS")}
        problem = self.check_limits(values)
        if problem:
            messagebox.showerror(self.text("title"), problem)
            return
        if values["mode"] == "robot" and values["iface"].strip() == "":
            messagebox.showerror(self.text("title"), self.text("iface_missing"))
            return
        if policy_used(values) and not (PROJECT_DIR / values["policy"]).is_file():
            messagebox.showerror(
                self.text("title"), self.text("policy_missing").format(values["policy"])
            )
            return
        self.run(player_commands(values), values)

    def stop_robot(self):
        """Two clicks within 3 s, like on the dashboard: one stray click doesn't stop the show."""
        if self.stop_armed is None:
            self.stop_btn.config(text=self.text("stop_again"))
            self.stop_armed = self.after(3000, self.disarm_stop)
            return
        self.disarm_stop()
        sent, answer = stop_player(DASHBOARD_PORT)
        if sent:
            self.stop_btn.config(text=self.text("stop_sent"))
            self.after(3000, lambda: self.stop_btn.config(text=self.text("stop_ROBOT")))
        elif answer == "unreachable":
            messagebox.showerror(self.text("title"), self.text("stop_unreachable"))
        elif answer.startswith("not running yet"):
            messagebox.showerror(self.text("title"), self.text("stop_not_ready"))
        else:  # standing mode: Unitree's controller has the legs, there's no stop request
            messagebox.showerror(self.text("title"), self.text("stop_no_button"))

    def disarm_stop(self):
        if self.stop_armed is not None:
            self.after_cancel(self.stop_armed)
            self.stop_armed = None
        self.stop_btn.config(text=self.text("stop_ROBOT"))

    def check_limits(self, values):
        """The same check the player makes, so a mistake shows here, not in its terminal."""
        numbers = {}
        for name in self.defaults["LIMITS"]:
            kind = type(self.arguments[name][0])
            try:
                numbers[name.replace("-", "_")] = kind(values[name])
            except ValueError:
                return self.text("limit_not_number").format(self.text(name), values[name])
        return check(argparse.Namespace(**numbers))

    def start_camera(self):
        values = self.return_values("CAMERA")
        self.run(camera_commands(values), values)

    def open_dashboard(self):
        """The player's web page. It exists only while the player runs: on this
        computer, or on the one whose IP is filled in."""
        host = self.vars["host"].get().strip() or "localhost"
        webbrowser.open(f"http://{host}:{DASHBOARD_PORT}")

    def run(self, cmd, values):
        save_local({name: values[name] for name in LOCAL_FIELDS if name in values})
        try:
            start(cmd)
        except OSError as error:
            messagebox.showerror(self.text("title"), f"{self.text('start_failed')} {error}")

    def browse(self, var):
        path = filedialog.askopenfilename(
            filetypes=[(self.text("policy_files"), "*.onnx")],
            initialdir=POLICIES_DIR if POLICIES_DIR.is_dir() else PROJECT_DIR,
        )
        if not path:  # the user pressed Cancel
            return
        path = Path(path).resolve()
        if path.is_relative_to(PROJECT_DIR):  # short, so presets work on every computer
            path = path.relative_to(PROJECT_DIR)
        var.set(path.as_posix())

    def mode_changed(self, *args):
        """Grey out the arguments the player doesn't use in this mode."""
        robot = self.vars["mode"].get() == "robot"
        state = "normal" if robot else "disabled"
        self.fields["iface"].config(state=state)
        self.fields["hanging"].config(state=state)
        if robot:  # always on there: show it ticked
            self.vars["keepout"].set(True)
        self.fields["keepout"].config(state="disabled" if robot else "normal")

        # on the robot a policy only works in hanging mode
        policy_ok = not robot or self.vars["hanging"].get()
        state = "normal" if policy_ok else "disabled"
        self.fields["policy"].config(state=state)
        self.fields["imu-pitch"].config(state=state)
        self.browse_btn.config(state=state)
