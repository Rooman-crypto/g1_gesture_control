"""How the camera finds the player without an IP address: the player sends a
short broadcast message to the local network once a second (announce), the
camera listens for it (PlayerFinder) and sends to whoever announced.
The message also says how the player wants your arm read in teleop: "hand"
(started with --hand) or "shape" (the default). Older players say nothing,
which counts as "shape"."""

import socket
import threading
import time
import uuid

from .gestures import BEACON, DISCOVERY_PORT
from .netinfo import interfaces

FORGET_SEC = 3.0  # a player not heard from for this long is gone


def broadcast_addresses():
    """The broadcast address of every network this computer is on, so a computer
    with several networks (VM, Wi-Fi + cable) announces on all of them."""
    found = {"<broadcast>"}
    for _, _, brd in interfaces():
        if brd and brd not in ("0.0.0.0", "127.255.255.255"):
            found.add(brd)
    return sorted(found)


def announce(port=DISCOVERY_PORT, mode="shape"):
    """Player side: runs forever (start it in a thread). mode: "shape" or "hand"."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    # A random id per running player: heard over two networks it is still one player.
    msg = f"{BEACON} {uuid.uuid4().hex[:8]} {mode}".encode()
    while True:
        sent = False
        for target in broadcast_addresses():  # every network (this computer hears it too)
            try:
                sock.sendto(msg, (target, port))
                sent = True
            except OSError:
                pass
        if not sent:  # no network at all: a camera on this computer can still find us
            try:
                sock.sendto(msg, ("127.0.0.1", port))
            except OSError:
                pass
        time.sleep(1.0)


def parse_beacon(data):
    """A player's announcement -> (player id, teleop mode), or None."""
    words = data.decode(errors="ignore").split()
    if len(words) not in (2, 3) or words[0] != BEACON:
        return None
    return words[1], ("hand" if words[2:] == ["hand"] else "shape")


class PlayerFinder:
    """Camera side: remembers which players announced themselves lately."""

    def __init__(self, port=DISCOVERY_PORT):
        self.lock = threading.Lock()
        self.seen = {}  # player id -> (ip, last time heard, teleop mode)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("", port))
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        while True:
            try:
                data, (ip, _) = self.sock.recvfrom(64)
            except OSError:
                return
            heard = parse_beacon(data)
            if heard is not None:
                player_id, mode = heard
                with self.lock:
                    self.seen[player_id] = (ip, time.monotonic(), mode)

    def players(self):
        """One IP per player heard from in the last FORGET_SEC."""
        now = time.monotonic()
        with self.lock:
            return sorted(ip for ip, t, _ in self.seen.values() if now - t < FORGET_SEC)

    def mode_of(self, ip):
        """The teleop mode the player at this IP asks for ("shape" if unknown)."""
        now = time.monotonic()
        with self.lock:
            for seen_ip, t, mode in self.seen.values():
                if seen_ip == ip and now - t < FORGET_SEC:
                    return mode
        return "shape"


class PlayerAddress:
    """Where to send: --host if given, else the one player that announced itself.
    Two or more players on the network: send to none of them (which robot would
    move?) until --host says which one."""

    def __init__(self, host, port):
        self.host, self.port = host, port
        try:  # with --host too: the player's announcement says its teleop mode
            self.finder = PlayerFinder()
        except OSError:
            if not host:
                raise
            self.finder = None  # only the mode is unknown then: "shape"
        self.last = "start"

    def get(self):
        """(ip, port) or None, and a short text for the screen."""
        if self.host or self.finder is None:
            address, text = (self.host, self.port), f"player {self.host}"
        else:
            found = self.finder.players()
            if len(found) == 1:
                address, text = (found[0], self.port), f"player {found[0]}"
            elif found:
                address, text = None, f"{len(found)} players found ({', '.join(found)}) - use --host"
            else:
                address, text = None, "looking for player.py..."
        if text != self.last:
            print(text)
            self.last = text
        return address, text

    def mode(self, address):
        """How the player at `address` wants your arm read: "hand" or "shape"."""
        if address is None or self.finder is None:
            return "shape"
        return self.finder.mode_of(address[0])
