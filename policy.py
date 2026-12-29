"""Heuristic policy. Only read pose estimates and send wrist setpoints (mm, rad)."""

from math import atan2, cos, sin, pi, hypot
import numpy as np

Q = pi / 2


def rot(a, x=1, y=0):
    return np.array([x * cos(a) - y * sin(a), x * sin(a) + y * cos(a)])


def run(task, sample, move):
    def see(k):
        # Average a short burst. Treat angles straddling pi correctly.
        n = 12 if task in ("cube", "pods") else 6
        xy, z, a = zip(*(sample(k) for _ in range(n)))
        return sum(xy) / n, sum(z) / n, atan2(sum(map(sin, a)), sum(map(cos, a)))

    def lift(k, u, v, off, w, h, high):
        # Follow the local grasp feature, rechecking it before closing.
        for _ in range(4):
            p, _, a = see(k)
            q = p + rot(a, u, v)
            move(q, high, a + off, 0, w + 5)
            p, _, a = see(k)
            new = p + rot(a, u, v)
            if hypot(*(new - q)) > 3:
                continue
            q = new
            move(q, h, a + off, 0, w + 5)
            p, _, b = see(k)
            if hypot(*(p + rot(b, u, v) - q)) > 3 or cos(b - a) < 0.996:
                move(q, high, a + off, 0, w + 5)
                continue
            move(q, h, a + off, 0, w - 2)
            move(q, high, a + off, 0, w - 2)
            if see(k)[1] > high - 15:
                return q, a
            move(q, high, a + off, 0, w + 5)
        raise RuntimeError("grasp failed: " + k)

    if task in ("jepa", "disturb"):
        # x/y offset, approach angle, half-thickness of each stroke.
        grips = {
            "J": (14, 6, 0, 7),
            "E": (-17, 15, 0, 7),
            "P": (-17, -17, 0, 7),
            "A": (-18.6, -26, -0.285, 6),
        }
        for _ in range(12):
            for k, (u, v, off, w) in grips.items():
                g = see("goal" + k)[0]
                p, _, a = see(k)
                if hypot(*(p - g)) > 3 or abs(a) > 0.045:
                    break
            else:
                move(np.array([230, 160]), 162, 0, 0, 18)
                return
            lift(k, u, v, off, w, 9, 75)
            q = g + [u, v]
            move(q, 75, off, 0, w - 2)
            p, _, a = see(k)
            q += g - p
            move(q, 10, off - a, 0, w - 2)
            move(q, 10, off - a, 0, w + 5)
            move(q, 75, off - a, 0, w + 5)
        raise RuntimeError("placement budget exceeded")

    if task == "cube":
        p, _, a = see("base")
        for z, w in [(115, 39), (18, 39), (18, 29), (52, 29)]:
            move(p, z, a, -Q, w, 1)
        xy, z, yaw = see("base")
        p, a = (p + xy) / 2, (a + yaw) / 2
        if z < 45:
            raise RuntimeError("lower grip")
        for h, w in [(135, 39), (31.7, 39), (31.7, 29)]:
            move(p, z + h, a, 0, w)
        b = a + Q
        move(p, z + 31.7, b, 0, 29)
        # Correct relative twist, not the world yaw of the whole cube.
        b += 0.92 * (Q - (see("top")[2] - see("base")[2]))
        move(p, z + 31.7, b, 0, 29)
        for w in (31, 31.6, 39):
            move(p, z + 31.7, b, 0, w)
        move(p, 160, b, 0, 39)
        move(p, 18, a, -Q, 29, 1)
        move(p, 18, a, -Q, 39, 1)
        move(p + rot(a, 0, 154), 125, a, -Q, 39, 1)
        move(p + rot(a, -142), 165, b, 0, 39)
        return

    def insert(k, g, b, v, w, h, high, drop):
        q, a = lift(k, 0, v, 0, w, h, high)
        move(q, high, a, Q, w - 2)
        move(g, high, b, Q, w - 2)
        move(g, (high + drop) / 2 + 26, b, Q, w - 2)
        p, _, _ = see(k)
        # Remove lateral in-hand offset after rotating upright.
        xy = g + (g - p)
        move(xy, drop, b, Q, w - 2)
        move(xy, drop, b, Q, w + 4)
        move(xy, high, b, Q, w + 4)

    if task == "marker":
        insert("pen", see("cup")[0], 0, 34, 8, 9, 214, 114)
    elif task == "pods":
        p, _, a = see("case")
        for k, s in [("L", -15), ("R", 15)]:
            # If the palm could hit the lid, slide the bud clear first.
            x = see(k)[0]
            d = x - p
            if hypot(*d) < 91:
                t = atan2(d[1], d[0])
                move(x, 137, t + Q, 0, 0.2)
                move(x, 18.5, t + Q, 0, 0.2)
                x = x + rot(t, 24)
                move(x, 18.5, t + Q, 0, 0.2)
                move(x, 137, t + Q, 0, 0.2)
            insert(k, p + rot(a, s), a, 0, 7, 8, 138, 40.5)
            pos, z, _ = see(k)
            if hypot(*(pos - p - rot(a, s))) > 4 or abs(z - 34) > 2:
                raise RuntimeError("earbud not seated: " + k)
        # Push the lid from behind, then press down with the fingertips.
        for y, z in [(45, 106), (44, 69), (-3, 69), (-3, 54), (-3, 110)]:
            move(p + rot(a, 0, y), z, a, 0, 0.2)
    else:
        raise ValueError(task)
    move(np.array([175, 154]), 190, 0, 0, 18)
