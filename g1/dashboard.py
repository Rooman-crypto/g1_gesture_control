"""The dashboard: a web page served by player.py, to watch the robot from any
browser on the network (http://<player's IP>:8080) and control it a little:
play a gesture, pause teleop, change the teleop speed, move the arms with
sliders (remote teleop), and in hanging mode switch the robot to damping mode. No mode switching. Python's standard library only.
It starts before the player does (waiting(): what the player waits for, e.g.
an answer in the terminal); attach() then gives it the running player.
If anything goes wrong here, the player keeps running without it."""

import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import events
from .events import event
from .inputs import CAMERA
from . import thresholds
from .monitor import JOINT_NAMES, LOGS_DIR, VOLT_WARN
from .netinfo import interfaces
from .teleop import LIMITS

DEFAULT_PORT = 8080
SPEED_RANGE = (0.2, 3.0)  # rad/s: what the speed slider may set
VIDEO_GONE_SEC = 5.0  # the camera video stream ends after this long without a picture
REMOTE_SEC = 1.0  # remote teleop counts as on while the page sent angles this recently
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")



def keepout_text(config):
    """The keep-out settings in one line, for the log."""
    on = [k for k in ("head", "torso", "back_wall", "pelvis", "thighs") if config.get(k)]
    sizes = [f"{k} {v * 100:.1f} cm" for k, v in config.items() if isinstance(v, float)]
    return "on: " + ", ".join(on) + "; " + ", ".join(sizes)

class Dashboard:
    def __init__(self, port=DEFAULT_PORT):
        self.port = port
        self.kind = self.monitor = self.arms = self.damp = self.legs = None
        self.ready = False       # attach() was called: the player runs
        self.wait_text = "The player is starting"
        self.started = time.time()  # with ready: tells an open page that the player changed
        self.remote_last = -1e9  # when the page last sent arm angles (time.monotonic())

    def waiting(self, text):
        """What the player waits for before it runs, shown on the page."""
        self.wait_text = text

    def attach(self, kind, monitor, arms, damp=None, legs=None, keepout=None):
        """The player runs now: show it and take its controls.
        kind: 'sim', 'robot' or 'hanging'. arms: the player's arms object
        (mode_text(), available, play(), paused, follower). damp: call it to
        switch the robot to damping mode (hanging mode), or None. legs: the
        policy's legs (set_turn(), status()) with --policy, or None.
        keepout: the KeepOut zone (sizes changed from the page), or None."""
        self.kind, self.monitor, self.arms = kind, monitor, arms
        self.damp, self.legs, self.keepout = damp, legs, keepout
        self.ready = True  # last: the page's requests come from other threads

    def run_id(self):
        return f"{self.started:.3f}{'' if self.ready else ' waiting'}"

    def start(self):
        if not self.port:
            return
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # no line per request in the terminal
                pass

            def do_GET(self):
                try:
                    dash.get(self)
                except Exception as e:  # pylint: disable=broad-except
                    self.send_error(500, f"{type(e).__name__}: {e}")

            def do_POST(self):
                try:
                    if self.path != "/api/control":
                        self.send_error(404)
                        return
                    body = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10000))
                    dash.send_json(self, dash.control(json.loads(body or b"{}")))
                except Exception as e:  # pylint: disable=broad-except
                    self.send_error(400, f"{type(e).__name__}: {e}")

        try:
            server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        except OSError as e:
            print(f"Dashboard: can't use port {self.port} ({e}) - running without it")
            return
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        ips = [ip for name, ip, _ in interfaces() if not ip.startswith("127.")]
        links = [f"http://{ip}:{self.port}" for ip in ips] or [f"http://<this computer's IP>:{self.port}"]
        print(f"Dashboard: {'  '.join(links)}  (on this computer: http://localhost:{self.port})")

    # ---- requests -----------------------------------------------------------

    def get(self, req):
        path = req.path.split("?")[0]
        if path == "/":
            with open(PAGE, "rb") as f:
                self.send(req, f.read(), "text/html; charset=utf-8")
        elif path == "/api/info":
            ready = self.ready
            self.send_json(req, {
                "run": self.run_id(),
                "kind": self.kind if ready else "waiting", "joints": JOINT_NAMES,
                "temp_warn": thresholds.get("temp_warn"), "temp_stop": thresholds.get("temp_stop"),
                "volt_warn": VOLT_WARN, "soc_low": thresholds.get("battery_low"),
                "soc_empty": thresholds.get("battery_empty"),
                "gestures": self.arms.available if ready else [], "can_damp": self.damp is not None,
                "speed_range": SPEED_RANGE, "limits": LIMITS,
                "policy": self.legs is not None,
                "turn_max": self.legs.turn_max if self.legs is not None else 0,
                "keepout": self.keepout.info() if ready and self.keepout is not None else None,
            })
        elif path == "/api/state":
            self.send_json(req, self.state())
        elif path == "/api/history":
            self.send_json(req, self.monitor.recent() if self.ready else [])
        elif path == "/camera.mjpg":
            send_video(req)
        elif path == "/api/logs":
            self.send_json(req, list_logs())
        elif path.startswith("/logs/"):
            send_log(req, path[len("/logs/"):])
        else:
            req.send_error(404)

    def state(self):
        if not self.ready:
            return {"run": self.run_id(), "waiting": self.wait_text,
                    "events": [dict(e, t=0) for e in events.recent()]}
        now = time.monotonic()
        snap = self.monitor.snapshot
        cam = None if CAMERA["last"] is None else {
            "ago": round(now - CAMERA["last"], 1), "what": CAMERA["what"]}
        return {
            "run": self.run_id(),
            "activity": self.arms.mode_text(),
            "camera": cam,
            "robot": snap,
            "age": None if snap is None else round(now - snap["time"], 2),
            "monitor_ok": not self.monitor.broken,
            "events": [dict(e, t=round(e["time"] - self.monitor.t0, 2)) for e in events.recent()],
            "paused": self.arms.paused,
            "speed": round(self.arms.follower.speed, 2),
            "remote": now - self.remote_last < REMOTE_SEC,
            "stall": self.monitor.stall.status(),
            "health": {"loop": self.monitor.loop.status(), "state": self.monitor.state_rate.status(),
                       "camera": CAMERA["rate"].status(), "video": CAMERA["video_rate"].status()},
            "video_ago": None if CAMERA["jpeg_time"] is None else round(now - CAMERA["jpeg_time"], 1),
            "legs": None if self.legs is None else self.legs.status(time.perf_counter()),
            "keepout": None if self.keepout is None else {
                "touching": dict(self.keepout.touching), "config": self.keepout.config},
        }

    def control(self, c):
        """One click on the page: {"do": "play"|"pause"|"speed"|"damp", ...}."""
        if not self.ready:
            return {"ok": False, "message": f"not running yet: {self.wait_text}"}
        do = c.get("do")
        if do == "teleop":
            return self.remote_teleop(c)
        if do == "turn":  # sent ~10 times a second while the turn slider is held: no event
            if self.legs is None:
                return {"ok": False, "message": "no policy: start the player with --policy"}
            value = self.legs.set_turn(c.get("value", 0.0), time.perf_counter())
            return {"ok": True, "message": f"turning {value:+.2f} rad/s"}
        if do == "policy" and self.legs is not None:
            message = self.legs.start() if c.get("on") else self.legs.stop()
            event(f"[dashboard] {message}")
            return {"ok": True, "message": message}
        if do == "play":
            name = str(c.get("name", ""))
            if name not in self.arms.available:
                return {"ok": False, "message": f"'{name}' isn't available here"}
            message = self.arms.play(name)
        elif do == "pause":
            self.arms.paused = bool(c.get("on"))
            message = "teleop paused" if self.arms.paused else "teleop resumed"
        elif do == "speed":
            lo, hi = SPEED_RANGE
            self.arms.follower.speed = max(lo, min(hi, float(c.get("value"))))
            message = f"teleop speed {self.arms.follower.speed:.1f} rad/s"
        elif do == "stiffen":
            sides = self.monitor.stall.stiffen()
            message = ("stiffening the " + " and ".join({"L": "left", "R": "right"}[s] for s in sides)
                       + " arm" if sides else "no arm is soft")
        elif do == "note":
            text = " ".join(str(c.get("text", "")).split())[:200]
            if not text:
                return {"ok": False, "message": "empty note"}
            event(f"note: {text}", "note")
            return {"ok": True, "message": "note saved in the log"}
        elif do == "keepout" and self.keepout is not None:
            config = self.keepout.reset() if c.get("reset") else self.keepout.set(c.get("set"))
            event(f"[dashboard] keep-out zone: {keepout_text(config)}")
            return {"ok": True, "message": "keep-out zone saved", "config": config}
        elif do == "damp" and self.damp is not None:
            self.damp()
            message = "stopping the player" if self.kind == "sim" else "damping mode"
        else:
            return {"ok": False, "message": f"unknown control {do!r}"}
        event(f"[dashboard] {message}")
        return {"ok": True, "message": message}

    def remote_teleop(self, c):
        """Arm angles from the page's sliders, ~10 a second:
        {"do": "teleop", "L": [pitch, roll, yaw, elbow] (rad) or null, "R": ...}.
        They go where the camera's arm angles go (the follower checks and clamps them)."""
        now = time.monotonic()
        if CAMERA["what"] == "arm angles" and now - CAMERA["last"] < REMOTE_SEC:
            return {"ok": False, "message": "camera.py teleop is sending arm angles - stop it first"}
        if now - self.remote_last >= REMOTE_SEC:
            event("[dashboard] remote teleop: the arms follow the sliders")
        self.remote_last = now
        self.arms.on_teleop(json.dumps({s: c.get(s) for s in "LR"}))
        return {"ok": True, "message": "remote teleop"}

    @staticmethod
    def send(req, body, ctype):
        req.send_response(200)
        req.send_header("Content-Type", ctype)
        req.send_header("Content-Length", str(len(body)))
        req.send_header("Cache-Control", "no-store")
        req.end_headers()
        req.wfile.write(body)

    def send_json(self, req, data):
        self.send(req, json.dumps(data).encode(), "application/json")


def send_video(req):
    """The camera window's pictures as they arrive (MJPEG: one HTTP answer that
    keeps sending JPEGs; an <img> shows it as video). It ends when the page
    goes away, or after VIDEO_GONE_SEC without a new picture."""
    req.send_response(200)
    req.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
    req.send_header("Cache-Control", "no-store")
    req.end_headers()
    sent, last_new = None, time.monotonic()
    try:
        while time.monotonic() - last_new < VIDEO_GONE_SEC:
            jpg = CAMERA["jpeg"]
            if jpg is not None and jpg is not sent:
                req.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                req.wfile.flush()
                sent, last_new = jpg, time.monotonic()
            time.sleep(0.02)
    except OSError:  # the page was closed
        pass


def list_logs():
    """The logs in logs/, newest first: name, size, when."""
    if not os.path.isdir(LOGS_DIR):
        return []
    found = []
    for name in os.listdir(LOGS_DIR):
        if name.endswith(".csv"):
            st = os.stat(os.path.join(LOGS_DIR, name))
            found.append((st.st_mtime, {"name": name, "size": st.st_size,
                                        "time": time.strftime("%Y-%m-%d %H:%M",
                                                              time.localtime(st.st_mtime))}))
    return [entry for _, entry in sorted(found, key=lambda x: -x[0])]


def send_log(req, name):
    """The raw CSV; the browser reads it (so the player isn't kept busy)."""
    if os.path.basename(name) != name or not name.endswith(".csv"):
        req.send_error(404)
        return
    path = os.path.join(LOGS_DIR, name)
    if not os.path.isfile(path):
        req.send_error(404)
        return
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size  # a log still being written keeps growing
        req.send_response(200)
        req.send_header("Content-Type", "text/csv; charset=utf-8")
        req.send_header("Content-Length", str(size))
        req.end_headers()
        shutil.copyfileobj(LimitedReader(f, size), req.wfile)


class LimitedReader:
    """Reads at most `size` bytes (the length we promised in the header)."""

    def __init__(self, f, size):
        self.f, self.left = f, size

    def read(self, n=-1):
        n = self.left if n < 0 else min(n, self.left)
        data = self.f.read(n)
        self.left -= len(data)
        return data
