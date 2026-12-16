"""The camera window's picture on the dashboard: camera.py / hands.py send a
small JPEG of what their window shows to the player, a few times a second,
the same way as the gestures (UDP). The player keeps the newest one and the
dashboard shows it. --no-video on the camera side: send no pictures."""

import cv2

from .gestures import VIDEO_PREFIX

VIDEO_FPS = 25        # pictures per second
VIDEO_WIDTH = 640     # pixels (the height follows)
MAX_BYTES = 60000     # one UDP message (the limit is ~65 kB)


class VideoSender:
    def __init__(self, sock, fps=VIDEO_FPS, width=VIDEO_WIDTH):
        self.sock = sock
        self.every = 1.0 / fps
        self.width = width
        self.next = -1e9  # when the next picture is due

    def send(self, frame, address, now):
        """frame: the picture the window shows (BGR). Sends it if it's time."""
        if address is None or now < self.next:
            return
        # on a schedule, so a camera loop a bit slower than `every` still sends at `fps`
        self.next = max(self.next + self.every, now - self.every)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.width, round(h * self.width / w)), interpolation=cv2.INTER_AREA)
        for quality in (70, 50, 30):  # a busy picture is bigger: lower the quality until it fits
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok and len(jpg) + len(VIDEO_PREFIX) <= MAX_BYTES:
                try:
                    self.sock.sendto(VIDEO_PREFIX + jpg.tobytes(), address)
                except OSError:  # e.g. the network is gone for a moment: just skip this picture
                    pass
                return
