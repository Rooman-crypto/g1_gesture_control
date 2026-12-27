"""The launcher's look: the dashboard's colours, rounded cards, fields and buttons.

ttk can't round corners, so the shapes are pictures drawn here. ttk keeps their
corners and fills the rest by REPEATING the picture's middle: a small middle
means thousands of copies and a slow window, so the boxes are made large (a
widget smaller than the picture just uses a part of it) and not see-through.

Sharpness: Windows stretches the picture of an app that doesn't say it handles
display scaling (125%, 150%...), which blurs everything. use_real_pixels() says
so, and every size here is multiplied by SCALE to stay as big as before."""

import base64
import math
import struct
import sys
import tkinter as tk
import zlib
from tkinter import font, ttk

BG = "#0f1218"
CARD = "#171b23"
LINE = "#262c38"
FIELD = "#11151c"
BUTTON = "#232a38"
BUTTON_HOVER = "#2b3445"
BORDER = "#323a4b"
TEXT = "#dfe3ea"
DIM = "#8b93a5"
OFF = "#4d5566"  # text of greyed out fields
BLUE = "#5b9cf5"
BLUE_HOVER = "#7db1f8"
RED = "#ec5f67"
RED_HOVER = "#f2868c"

SCALE = 1.0  # screen pixels per design pixel: 1.25 at 125% display scaling


def use_real_pixels():
    """Call before the window is made: Windows then doesn't blur it."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):  # older Windows: it stays a bit blurry
            pass


def px(value):
    """A size in design pixels (or a tuple of them) -> screen pixels."""
    if isinstance(value, tuple):
        return tuple(px(v) for v in value)
    return round(value * SCALE)


def rgb(color):
    return [int(color[i:i + 2], 16) for i in (1, 3, 5)]


def line_distance(x, y, x1, y1, x2, y2):
    """How far the point (x, y) is from the line between two points."""
    dx, dy = x2 - x1, y2 - y1
    k = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(x - x1 - k * dx, y - y1 - k * dy)


def picture(root, size, radius=0, fill=None, border=None, stroke=(), stroke_color=TEXT):
    """A rounded box (if there's a fill) and a line through the `stroke` points,
    with smooth edges and a transparent background."""
    size, radius = px(size), radius * SCALE
    stroke = [(x * SCALE, y * SCALE) for x, y in stroke]
    rows = b""
    for j in range(size):
        rows += b"\0"
        for i in range(size):
            x, y = i + 0.5, j + 0.5
            color, alpha = [0, 0, 0], 0.0
            if fill:
                half = size / 2
                dx, dy = abs(x - half) - half + radius, abs(y - half) - half + radius
                edge = math.hypot(max(dx, 0), max(dy, 0)) + min(max(dx, dy), 0) - radius
                alpha = max(0.0, min(1.0, 0.5 - edge))
                inside = max(0.0, min(1.0, -0.5 - edge))  # the border is 1 pixel wide
                color = [b + inside * (f - b) for f, b in zip(rgb(fill), rgb(border or fill))]
            if stroke:
                near = min(line_distance(x, y, *a, *b) for a, b in zip(stroke, stroke[1:]))
                ink = max(0.0, min(1.0, 1.4 * SCALE - near))
                color = [c + ink * (s - c) for c, s in zip(color, rgb(stroke_color))] if fill \
                    else rgb(stroke_color)
                alpha = max(alpha, ink)
            rows += bytes(round(c) for c in color) + bytes([round(255 * alpha)])

    return photo(root, size, size, 6, rows)


def box_picture(root, width, height, radius, fill, border, outside):
    """A large rounded box with a 1 pixel border; the corners show `outside`,
    the parent's colour. Only the corners are worked out pixel by pixel."""
    width, height, radius = px(width), px(height), radius * SCALE
    def pixel(x, y):  # distances from the nearest corner's sides
        edge = math.hypot(max(radius - x, 0), max(radius - y, 0)) - radius
        if x >= radius or y >= radius:
            edge = -min(x, y)
        cover = max(0.0, min(1.0, 0.5 - edge))
        inside = max(0.0, min(1.0, -0.5 - edge))
        return bytes(round(o + cover * (b + inside * (f - b) - o))
                     for f, b, o in zip(rgb(fill), rgb(border), rgb(outside)))

    corner = math.ceil(radius) + 2
    rows = []
    for j in range(corner):
        left = [pixel(i + 0.5, j + 0.5) for i in range(corner)]
        rows.append(b"\0" + b"".join(left) + left[-1] * (width - 2 * corner)
                    + b"".join(reversed(left)))
    middle = [rows[-1]] * (height - 2 * corner)
    return photo(root, width, height, 2, b"".join(rows + middle + rows[::-1]))


def photo(root, width, height, kind, rows):
    """Pixel rows -> a tkinter picture, by way of a PNG (kind 2 = RGB, 6 = with transparency)."""
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))

    header = struct.pack(">IIBBBBB", width, height, 8, kind, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))
    image = tk.PhotoImage(master=root, data=base64.b64encode(png))
    root.style_images.append(image)  # tkinter forgets pictures nobody holds on to
    return image


def make_shapes(root, style):
    def box(fill, border, outside=CARD):
        return box_picture(root, 480, 48, 7, fill, border, outside)

    def shape(name, *pictures, padding=0):
        # width, height: the smallest size; without them a widget can't be smaller than its picture
        style.element_create(name, "image", *pictures, border=px(9), width=px(18), height=px(18),
                             padding=px(padding), sticky="nsew")

    def button(name, normal, hover, border, outside=CARD):
        shape(name, box(normal, border, outside),
              ("disabled", box(CARD, LINE, outside)),
              ("active", box(hover, border, outside)),
              ("focus", box(normal, TEXT if normal in (BLUE, RED) else BLUE, outside)))

    def arrow(name, points):
        style.element_create(name, "image", picture(root, 14, stroke=points, stroke_color=DIM),
                             ("disabled", picture(root, 14, stroke=points, stroke_color=LINE)),
                             ("active", picture(root, 14, stroke=points, stroke_color=TEXT)),
                             sticky="")

    style.element_create("Card.box", "image", box_picture(root, 600, 600, 10, CARD, LINE, BG),
                         border=px(12), width=px(24), height=px(24), sticky="nsew")
    shape("Round.field", box(FIELD, BORDER), ("disabled", box(CARD, LINE)),
          ("focus", box(FIELD, BLUE)), padding=px((0, 2, 7, 2)))
    button("Round.button", BUTTON, BUTTON_HOVER, BORDER)
    button("Footer.button", BUTTON, BUTTON_HOVER, BORDER, BG)
    button("Start.button", BLUE, BLUE_HOVER, BLUE)
    button("Stop.button", RED, RED_HOVER, RED)
    shape("Choice.button", box(CARD, CARD),  # invisible until chosen
          ("selected", box(BUTTON, BLUE)), ("active", box(BUTTON_HOVER, BORDER)),
          ("focus", box(CARD, BLUE)))
    arrow("Round.downarrow", [(3, 5), (7, 9), (11, 5)])
    arrow("Round.uparrow", [(3, 9), (7, 5), (11, 9)])

    tick = [(4.5, 9), (8, 12.5), (13.5, 5.5)]
    style.element_create(
        "Round.indicator", "image", picture(root, 18, 5, FIELD, BORDER),
        ("disabled", "selected", picture(root, 18, 5, CARD, LINE, tick, OFF)),
        ("disabled", picture(root, 18, 5, CARD, LINE)),
        ("selected", picture(root, 18, 5, BLUE, BLUE, tick, BG)),
        ("focus", picture(root, 18, 5, FIELD, BLUE)), sticky="")


def make_layouts(style):
    def text(kind):
        return (f"{kind}.padding", {"expand": 1, "sticky": "nsew", "children": [
            (f"{kind}.textarea", {"sticky": "nsew"})]})

    def button(shape):
        return [(shape, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [
                ("Button.label", {"sticky": "nsew"})]})]})]

    style.layout("Card.TFrame", [("Card.box", {"sticky": "nsew"})])
    style.layout("TEntry", [("Round.field", {"sticky": "nsew", "children": [text("Entry")]})])
    style.layout("TCombobox", [("Round.field", {"sticky": "nsew", "children": [
        ("Round.downarrow", {"side": "right", "sticky": "ns"}), text("Combobox")]})])
    style.layout("TSpinbox", [("Round.field", {"sticky": "nsew", "children": [
        ("null", {"side": "right", "sticky": "", "children": [
            ("Round.uparrow", {"side": "top", "sticky": "e"}),
            ("Round.downarrow", {"side": "bottom", "sticky": "e"})]}), text("Spinbox")]})])
    style.layout("TButton", button("Round.button"))
    style.layout("Footer.TButton", button("Footer.button"))
    style.layout("Start.TButton", button("Start.button"))
    style.layout("Stop.TButton", button("Stop.button"))
    style.layout("Choice.TRadiobutton", button("Choice.button"))
    style.layout("TCheckbutton", [("Round.indicator", {"side": "left", "sticky": ""})])


def apply_style(root):
    global SCALE
    SCALE = root.winfo_fpixels("1i") / 96  # 96 dots per inch = 100% scaling
    root.style_images = []
    root.configure(bg=BG)
    family = font.nametofont("TkDefaultFont").actual("family")  # the computer's own font
    normal = (family, 10)
    style = ttk.Style(root)
    style.theme_use("clam")  # the built-in theme that lets us change every colour
    make_shapes(root, style)
    make_layouts(style)

    # `background` is what shows behind the rounded corners: the colour of the parent
    def look(name, background, **options):
        style.configure(name, background=background, **options)
        style.map(name, background=[("disabled", background), ("!disabled", background)],
                  foreground=[("disabled", OFF)])

    look("TFrame", BG)
    look("Header.TFrame", CARD)
    look("Card.TFrame", BG)
    look("TLabel", CARD, foreground=TEXT, font=normal)
    look("Dim.TLabel", CARD, foreground=DIM, font=normal)
    look("Help.TLabel", CARD, foreground=DIM, font=(family, 9, "bold"))
    look("Inner.TFrame", CARD)
    look("Title.TLabel", CARD, foreground=TEXT, font=(family, 12, "bold"))
    look("Section.TLabel", CARD, foreground=DIM, font=(family, 9, "bold"))
    look("TCheckbutton", CARD)
    look("TButton", CARD, foreground=TEXT, font=normal, padding=px((12, 6)), anchor="center")
    look("Footer.TButton", BG)
    look("Start.TButton", CARD, foreground=BG, font=(family, 11, "bold"), padding=px((12, 9)))
    look("Stop.TButton", CARD, foreground=BG, font=(family, 11, "bold"), padding=px((12, 9)))
    look("Choice.TRadiobutton", CARD, foreground=DIM, font=normal, padding=px((10, 5)))
    style.map("Choice.TRadiobutton", foreground=[("selected", TEXT), ("active", TEXT)])
    for field in ("TEntry", "TCombobox", "TSpinbox"):
        look(field, CARD, foreground=TEXT, insertcolor=TEXT, padding=px((9, 5, 4, 5)),
             selectbackground=BLUE, selectforeground=BG)
        # a list to pick from isn't text to edit: no highlight on the picked value
        style.map(field, selectbackground=[("readonly", FIELD), ("disabled", CARD)],
                  selectforeground=[("disabled", OFF), ("readonly", TEXT)])

    # the Combobox's drop-down list is a plain tk widget, so ttk styles don't reach it
    for option, value in {"background": FIELD, "foreground": TEXT, "selectBackground": BLUE,
                          "selectForeground": BG, "font": normal, "borderWidth": 0,
                          "highlightThickness": 0}.items():
        root.option_add(f"*TCombobox*Listbox.{option}", value)
