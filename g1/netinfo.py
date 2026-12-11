"""The networks of this computer (Linux): name, IPv4 address, broadcast address."""

import socket

SIOCGIFADDR = 0x8915
SIOCGIFBRDADDR = 0x8919


def interfaces():
    """[(name, ip, broadcast)] for every network card with an IPv4 address.
    Empty on Windows or if anything goes wrong (callers have a fallback)."""
    found = []
    try:
        import fcntl
        import struct
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        def ask(name, request):
            res = fcntl.ioctl(probe.fileno(), request, struct.pack("256s", name.encode()[:15]))
            return socket.inet_ntoa(res[20:24])

        for _, name in socket.if_nameindex():
            try:
                ip = ask(name, SIOCGIFADDR)
            except OSError:
                continue  # no IPv4 address
            try:
                brd = ask(name, SIOCGIFBRDADDR)
            except OSError:
                brd = None  # e.g. lo
            found.append((name, ip, brd))
        probe.close()
    except Exception:
        return []
    return found
