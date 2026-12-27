"""Small vector helpers for 3-tuples."""

import math

def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    n = math.sqrt(dot(a, a)) or 1e-9
    return (a[0] / n, a[1] / n, a[2] / n)


def rot_x(v, a):
    c, s = math.cos(a), math.sin(a)
    return (v[0], c * v[1] - s * v[2], s * v[1] + c * v[2])


def rot_y(v, a):
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2])


def rot_z(v, a):
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def angle_diff(a, b):
    """a - b, wrapped to -pi..pi."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def arm_diff(new, old):
    """new - old for an arm's [pitch, roll, yaw, elbow]. The pitch is not wrapped:
    the shortest way round from an arm at the side to one overhead can go behind
    the back, where the shoulder has a limit (and a person's arm can't go)."""
    return [new[0] - old[0]] + [angle_diff(a, b) for a, b in zip(new[1:], old[1:])]
