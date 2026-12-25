import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, ttk

from launcher.command import camera_commands, player_commands, start
from launcher.local import LOCAL_FIELDS, load_local, save_local
from launcher.style import apply_style
from launcher.texts import LANGUAGES, t

DASHBOARD_PORT = 8080  # the player's default --dashboard port


class LauncherWindow(tk.Tk):
    def __init__(self):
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
            },
            "CAMERA": {
                "camera": (0, ttk.Spinbox, {"from_": 0, "to": 9, "increment": 1}),
                "model": (
                    "full",
                    ttk.Combobox,
                    {"values": ["lite", "full", "heavy"], "state": "readonly"},
                ),
                "host": ("", ttk.Entry, {}),
                "mirror": (True, ttk.Checkbutton, {}),
            },
        }
        local = load_local()  # what was used last on this computer
        apply_style(self)
        self.translated = []  # (widget, text key): what changes with the language
        title = ttk.Label(self, style="Title.TLabel")
        title.grid(row=0, column=0, sticky="w", padx=10, pady=(15, 5))
        self.translated.append((title, "title"))

        self.language = tk.StringVar(value="English")
        if local.get("language") in LANGUAGES:
            self.language.set(local["language"])
        language_box = ttk.Combobox(
            self, textvariable=self.language, values=list(LANGUAGES), state="readonly", width=9
        )
        language_box.grid(row=0, column=1, sticky="e", padx=10, pady=(15, 5))
        self.language.trace_add("write", self.language_changed)
        self.language.trace_add(
            "write", lambda *args: save_local({"language": self.language.get()})
        )
        self.vars = {}
        self.fields = {}

        start_functions = {"ROBOT": self.start_robot, "CAMERA": self.start_camera}
        for column, (section, arguments) in enumerate(self.defaults.items()):
            self.columnconfigure(column, weight=1, minsize=300)  # stretch with the window
            section_label = ttk.Label(self, style="Section.TLabel")
            section_label.grid(row=1, column=column, sticky="w", padx=10, pady=5)
            self.translated.append((section_label, section))
            for row, (name, (default, widget, options)) in enumerate(
                arguments.items(), start=2  # below the title and the section's name
            ):
                frame = ttk.LabelFrame(self, padding=10)
                self.translated.append((frame, name))
                frame.grid(row=row, column=column, sticky="ew", padx=10, pady=5)
                default = local.get(name, default)
                self.build_argument_widget(frame, name, default, widget, options)
            submit_btn = ttk.Button(
                self,
                style="Start.TButton",
                command=start_functions[section],
            )
            self.translated.append((submit_btn, f"start_{section}"))
            submit_btn.grid(
                row=len(arguments) + 2, column=column, sticky="ew", padx=10, pady=(5, 15)
            )

        dashboard_btn = ttk.Button(self, command=self.open_dashboard)
        dashboard_btn.grid(
            row=self.grid_size()[1], column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 15)
        )
        self.translated.append((dashboard_btn, "open_dashboard"))

        self.vars["mode"].trace_add("write", self.mode_changed)
        self.vars["hanging"].trace_add("write", self.mode_changed)
        self.mode_changed()
        self.language_changed()

    def text(self, key):
        return t(key, LANGUAGES[self.language.get()])

    def language_changed(self, *args):
        self.title(self.text("title"))
        for widget, key in self.translated:
            widget.config(text=self.text(key))

    def return_values(self, section):
        return {name: self.vars[name].get() for name in self.defaults[section]}

    def start_robot(self):
        values = self.return_values("ROBOT")
        if values["mode"] == "robot" and values["iface"].strip() == "":
            messagebox.showerror(self.text("title"), self.text("iface_missing"))
            return
        self.run(player_commands(values), values)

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

    def build_argument_widget(self, frame, name, default, widget, options):
        frame.columnconfigure(0, weight=1)

        if widget == ttk.Checkbutton:
            var = tk.BooleanVar(value=default)
            field = widget(frame, variable=var, **options)
        elif widget == "file":
            var = tk.StringVar(value=default)
            field = ttk.Entry(frame, textvariable=var)
            self.browse_btn = ttk.Button(frame, command=lambda: self.browse(var))
            self.translated.append((self.browse_btn, "browse"))
            self.browse_btn.grid(row=0, column=1, padx=5)
        else:  # Combobox, Entry or Spinbox
            var = tk.StringVar(value=default)
            field = widget(frame, textvariable=var, **options)

        field.grid(row=0, column=0, sticky="ew")
        self.vars[name] = var
        self.fields[name] = field

    def browse(self, var):
        path = filedialog.askopenfilename(filetypes=[(self.text("policy_files"), "*.onnx")])
        if path:  # empty if the user pressed Cancel
            var.set(path)

    def mode_changed(self, *args):
        """Grey out the arguments the player doesn't use in this mode."""
        robot = self.vars["mode"].get() == "robot"
        state = "normal" if robot else "disabled"
        self.fields["iface"].config(state=state)
        self.fields["hanging"].config(state=state)

        # on the robot a policy only works in hanging mode
        policy_ok = not robot or self.vars["hanging"].get()
        state = "normal" if policy_ok else "disabled"
        self.fields["policy"].config(state=state)
        self.fields["imu-pitch"].config(state=state)
        self.browse_btn.config(state=state)
