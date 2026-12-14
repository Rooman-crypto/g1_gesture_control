"""The dashboard: a web page served by player.py, to watch the robot from any
browser on the network (http://<player's IP>:8080). Python's standard library
only. If anything goes wrong here, the player keeps running without it."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .inputs import CAMERA
from .monitor import JOINT_NAMES, TEMP_WARN, TEMP_STOP, VOLT_WARN
from .netinfo import interfaces

DEFAULT_PORT = 8080
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")


class Dashboard:
    def __init__(self, kind, monitor, arms, port=DEFAULT_PORT):
        """kind: 'sim', 'robot' or 'hanging'. arms: the player's arms object
        (mode_text(), available)."""
        self.kind = kind
        self.monitor = monitor
        self.arms = arms
        self.port = port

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
            self.send_json(req, {
                "kind": self.kind, "joints": JOINT_NAMES,
                "temp_warn": TEMP_WARN, "temp_stop": TEMP_STOP, "volt_warn": VOLT_WARN,
            })
        elif path == "/api/state":
            self.send_json(req, self.state())
        elif path == "/api/history":
            self.send_json(req, self.monitor.recent())
        else:
            req.send_error(404)

    def state(self):
        now = time.monotonic()
        snap = self.monitor.snapshot
        cam = None if CAMERA["last"] is None else {
            "ago": round(now - CAMERA["last"], 1), "what": CAMERA["what"]}
        return {
            "activity": self.arms.mode_text(),
            "camera": cam,
            "robot": snap,
            "age": None if snap is None else round(now - snap["time"], 2),
            "monitor_ok": not self.monitor.broken,
            "events": list(self.monitor.events),
        }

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
