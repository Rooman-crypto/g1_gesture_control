"""The launcher's look: the same dark colours as the dashboard."""

from tkinter import font, ttk

BG = "#0f1218"
CARD = "#171b23"
LINE = "#262c38"
TEXT = "#dfe3ea"
DIM = "#8b93a5"
BLUE = "#5b9cf5"
BLUE_LIGHT = "#7db1f8"
OFF = "#4d5566"  # text of greyed out fields


def apply_style(root):
    root.configure(bg=BG)
    family = font.nametofont("TkDefaultFont").actual("family")  # the computer's own font
    style = ttk.Style(root)
    style.theme_use("clam")  # the built-in theme that lets us change every colour

    style.configure(".", background=BG, foreground=TEXT, bordercolor=LINE,
                    lightcolor=LINE, darkcolor=LINE, focuscolor=BLUE)
    style.configure("Title.TLabel", font=(family, 16, "bold"))
    style.configure("Section.TLabel", foreground=DIM, font=(family, 10, "bold"))

    style.configure("TLabelframe", background=CARD)
    style.configure("TLabelframe.Label", background=BG, foreground=DIM)

    for field in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(field, fieldbackground=BG, foreground=TEXT, insertcolor=TEXT,
                        background=LINE, arrowcolor=TEXT, padding=5,
                        selectbackground=BLUE, selectforeground=BG)
        style.map(field,
                  fieldbackground=[("disabled", CARD), ("readonly", BG)],
                  foreground=[("disabled", OFF)],
                  arrowcolor=[("disabled", OFF)],
                  background=[("disabled", CARD)],
                  bordercolor=[("focus", BLUE)],
                  selectbackground=[("readonly", BG)],
                  selectforeground=[("readonly", TEXT)])

    style.configure("TCheckbutton", background=CARD, indicatorbackground=BG,
                    indicatorforeground=BG, indicatorsize=16)
    style.map("TCheckbutton",
              background=[("active", CARD)],
              indicatorbackground=[("disabled", CARD), ("selected", BLUE)],
              indicatorforeground=[("disabled", OFF)])

    style.configure("TButton", background=LINE, padding=5)
    style.map("TButton",
              background=[("disabled", CARD), ("active", OFF)],
              foreground=[("disabled", OFF)])
    style.configure("Start.TButton", background=BLUE, foreground=BG, padding=10,
                    font=(family, 11, "bold"))
    style.map("Start.TButton", background=[("active", BLUE_LIGHT)])

    # the Combobox's drop-down list is a plain tk widget, so ttk styles don't reach it
    root.option_add("*TCombobox*Listbox.background", CARD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", BLUE)
    root.option_add("*TCombobox*Listbox.selectForeground", BG)
