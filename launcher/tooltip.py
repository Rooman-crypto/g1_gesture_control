"""The small "?" next to a setting: hover over it (or click it) to read what the setting does."""

import tkinter as tk
from tkinter import ttk

from launcher.style import BORDER, DIM, FIELD, TEXT, px


class HelpMark(ttk.Label):
    def __init__(self, parent, get_text):
        super().__init__(parent, text="?", style="Help.TLabel", cursor="question_arrow")
        self.get_text = get_text  # a function: the text in the chosen language
        self.tip = None
        self.bind("<Enter>", self.show)
        self.bind("<Leave>", self.hide)
        self.bind("<Button-1>", self.toggle)

    def show(self, event=None):
        self.configure(foreground=TEXT)
        if self.tip is not None:
            return
        self.tip = tk.Toplevel(self, bg=BORDER, padx=1, pady=1)  # BORDER = a 1 pixel frame
        self.tip.overrideredirect(True)  # no title bar
        tk.Label(self.tip, text=self.get_text(), bg=FIELD, fg=TEXT, justify="left",
                 wraplength=px(320), padx=px(10), pady=px(7),
                 font=ttk.Style().lookup("TLabel", "font")).pack()
        self.tip.update_idletasks()
        x = self.winfo_rootx() + self.winfo_width() + px(6)
        right_edge = self.winfo_screenwidth() - self.tip.winfo_reqwidth() - px(4)
        self.tip.geometry(f"+{min(x, right_edge)}+{self.winfo_rooty() - px(4)}")

    def hide(self, event=None):
        self.configure(foreground=DIM)
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None

    def toggle(self, event=None):
        self.hide() if self.tip is not None else self.show()
