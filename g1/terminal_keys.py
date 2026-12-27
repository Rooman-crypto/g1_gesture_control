"""Keys typed in the terminal, for camera.py --no-window. Never waits."""

import sys


def read_key():
    """The key typed since the last call (lower case), or "" for none.
    Linux: type it and press Enter. Windows: the key alone is enough."""
    if sys.stdin is None or not sys.stdin.isatty():  # started without a terminal: no keys
        return ""
    if sys.platform == "win32":
        import msvcrt
        return msvcrt.getwch().lower() if msvcrt.kbhit() else ""
    import select
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower()[:1]
    return ""
