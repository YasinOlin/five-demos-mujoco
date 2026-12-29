#!/usr/bin/env python3
"""Five tabletop tasks. Run: python five_demos.py [task] [--view | --rgbd].
Install: python -m pip install numpy mujoco
Simulator only. The two delimiters below enclose the complete task policy.
Credits: Junhan Sun / RoboParty, INTACT-Zero task videos, and Jiayi Weng,
Beating Neural Nets with Code (heuristic learning). Independent implementation.
"""
import os
import sys
if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")
import math
import time
from xml.etree import ElementTree as ET
import mujoco as mj

# --- BEGIN POLICY ---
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
# --- END POLICY ---


# WORLD
"""Procedural tabletop models. All construction parameters below use mm and radians."""


TASKS = ("jepa", "cube", "marker", "pods", "disturb")
PALETTE = ("#1974dc", "#12a177", "#df425c", "#eda421")
STEEL, INK, PAPER = "#879aab", "#20344a", "#edf2fa"


def vec(x):
    return " ".join(f"{n:.10g}" for n in x)


def xyz(x):
    return vec(n * 0.001 for n in x)


def rgba(color):
    return vec(int(color[j : j + 2], 16) / 255 for j in (1, 3, 5)) + " 1"


def geom(p, s, color, kind="box", physical=True, rotation=(0, 0, 0), extra=""):
    attr = "" if physical else 'contype="0" conaffinity="0" mass="0" group="2"'
    return (
        f'<geom type="{kind}" pos="{xyz(p)}" size="{xyz(s)}" '
        f'rgba="{rgba(color)}" euler="{vec(rotation)}" {attr} {extra}/>'
    )


def art(p, s, c, kind="box", rotation=(0, 0, 0)):
    return geom(p, s, c, kind, False, rotation)


def body(name, p, a=0, free=True):
    return f'<body name="{name}" pos="{xyz(p)}" euler="0 0 {a}">' + (
        "<freejoint/>" if free else ""
    )


def wrist(i):
    # 3 linear servos, yaw, roll and two opposing fingers. Tool center is
    # the midpoint between fingertip pads; no grasp constraints or suction.
    w = f'<body name="hand{i}" gravcomp="1"><inertial pos="0 0 0" mass=".19" diaginertia=".00035 .00035 .00035"/>'
    actuators = ""

    def axis(j, vector, k, d, kind):
        nonlocal actuators
        name = f"u{i}_{j}"
        actuators += f'<position joint="{name}" kp="{k}" kv="{d}"/>'
        return f'<joint name="{name}" type="{kind}" axis="{vector}"/>'

    for j, v in enumerate(("1 0 0", "0 1 0", "0 0 1")):
        w += axis(j, v, 5500, 67, "slide")
    w += axis(3, "0 0 1", 23, 0.22, "hinge") + axis(4, "1 0 0", 23, 0.22, "hinge")
    color = ("#176b89", "#c16c37")[i]
    w += geom((0, 0, 60), (48, 12, 11), INK)
    w += geom((0, 0, 83), (16, 12), STEEL, "cylinder")
    w += geom((0, 0, 105), (19, 11), color, "cylinder")
    w += art((0, 0, 108), (19.4, 1.5), PAPER, "cylinder")
    for j, sign in enumerate((-1, 1)):
        w += (
            f'<body name="pad{i}_{j}" gravcomp="1">'
            '<inertial pos="0 0 .017" mass=".014" diaginertia=".000005 .000005 .000001"/>'
        )
        w += axis(5 + j, f"{sign} 0 0", 1800, 10, "slide")
        w += geom(
            (sign * 2.4, 0, 1),
            (2.4, 5, 6),
            "#344456",
            extra='friction="1.45 .014 .0002" condim="4" priority="2"',
        )
        w += geom((sign * 3.5, 0, 29), (2.2, 4.8, 22), STEEL)
        w += art((sign * 4, 0, 49), (5, 7, 5), color)
        w += "</body>"
    return w + "</body>", actuators


def letters(rng):
    # Each bar is a collision box. No transparent rectangular grasp plate.
    bars = {
        "J": [(14, 4, 7, 26), (0, -24, 14, 6), (-14, -18, 7, 11)],
        "E": [(-17, 0, 7, 36), (3, 30, 13, 6), (2, 0, 12, 6), (3, -30, 13, 6)],
        "P": [(-17, 0, 7, 36), (2, 30, 14, 6), (2, 0, 14, 6), (14, 16, 6, 10)],
        "A": [(-11, 0, 6, 36, -0.285), (11, 0, 6, 36, 0.285), (0, -10, 11, 5.5)],
    }
    slots = rng.permutation(4)
    target = rng.uniform((-28, -126), (28, -98))
    w = ""
    for i, name in enumerate("JEPA"):
        x = (slots[i] - 1.5) * 132 + rng.uniform(-14, 14)
        y = rng.uniform(39, 116)
        w += body(name, (x, y, 8.05), rng.uniform(-pi, pi))
        for u, v, dx, dy, *a in bars[name]:
            w += geom((u, v, 0), (dx, dy, 8), PALETTE[i], rotation=(0, 0, a[0] if a else 0))
        w += "</body>"
        x, y = target + [(i - 1.5) * 94, 0]
        w += body("goal" + name, (x, y, 0), free=False)
        w += art((0, -44, 0.08), (32, 1.4, 0.06), PALETTE[i])
        for side in [-1, 1]:
            w += art((side * 32, -41, 0.08), (0.9, 3, 0.06), PALETTE[i])
        w += "</body>"
    return w


def cube(rng):
    x, y = rng.uniform((-65, -40), (65, 40))
    w = body("base", (x, y, 21.05), rng.uniform(-0.66, 0.66))

    def section(rows):
        c = geom((0, 0, 0), (31.5, 31.5, 10.5 * rows), "#172334")
        colors = ["#dc3b48", "#2168ce", "#ec7736", "#179f6d"]
        for side in range(4):
            a = side * pi / 2
            for u in (-21, 0, 21):
                for k in range(rows):
                    z = (k - (rows - 1) / 2) * 21
                    c += art(
                        (32 * cos(a) - u * sin(a), 32 * sin(a) + u * cos(a), z),
                        (0.52, 9.4, 9.4),
                        colors[side],
                        rotation=(0, 0, a),
                    )
        if rows == 1:
            for u in (-21, 0, 21):
                for v in (-21, 0, 21):
                    c += art((u, v, 11), (9.4, 9.4, 0.52), "#ffcc2f")
            c += art((0, -22, 11.62), (5, 2, 0.12), INK)
        return c

    w += section(2) + body("top", (0, 0, 31.7), free=False)
    w += (
        '<joint name="twist" axis="0 0 1" type="hinge" damping=".00055" frictionloss=".0015"/>'
    )
    return w + section(1) + "</body></body>"


def marker(rng):
    x, y = rng.uniform((-140, -65), (-55, 65))
    w = body("pen", (x, y, 8.05), rng.uniform(-pi, pi))
    w += geom((0, 0, 0), (8, 72, 8), PAPER, extra='mass=".031"')
    w += art((0, 58, 0), (8.18, 14, 8.18), "#2868cd")
    for v, h in [(39, 1), (-64, 6)]:
        w += art((0, v, 0), (8.14, h, 8.14), INK)
    w += art((0, 6, 8.1), (4, 17, 0.12), "#88a8c8")
    x, y = rng.uniform((53, -61), (142, 61))
    w += "</body>" + body("cup", (x, y, 0), free=False)
    for j in range(16):
        a = j * pi / 8
        w += geom((25 * cos(a), 25 * sin(a), 40), (2, 5.1, 40), "#288492", rotation=(0, 0, a))
        w += art(
            (25 * cos(a), 25 * sin(a), 77), (2.15, 5.12, 2), "#88ddcf", rotation=(0, 0, a)
        )
    return w + geom((0, 0, 2), (26, 2), "#296879", "cylinder") + "</body>"


def pods(rng):
    w = ""
    for i, k in enumerate(("L", "R")):
        x, y = rng.uniform((-132, -65), (-88, 65))
        w += body(k, (x if not i else -x, y, 7.05), rng.uniform(-pi, pi))
        w += geom((0, 0, 0), (7, 7, 7), "#fefefe", extra='mass=".0044"')
        w += geom((0, -18.5, 0), (3.5, 11.5, 3.5), "#fdfdfd", extra='mass=".0011"')
        w += art((0, -28, 0), (3.6, 1, 3.6), STEEL)
        w += art((0, 2, 7.12), (4, 1.7, 0.15), INK)
        w += art((0, -3, 7.12), (2, 1, 0.15), PALETTE[i])
        w += "</body>"
    x, y = rng.uniform((-12, -20), (12, 20))
    a = rng.uniform(-0.46, 0.46)
    w += body("case", (x, y, 0), a, False) + geom((0, 0, 2), (31, 17, 2), PAPER)
    for s in [-1, 1]:
        w += geom((s * 29, 0, 19), (2, 17, 15), PAPER)
        w += geom((0, s * 14.25, 19), (27, 2.75, 15), PAPER)
        w += art((s * 15, -17.1, 27), (2, 0.2, 1), PALETTE[int(s > 0)])
        # Shoulder inside each socket, leaving a 12 x 12 mm stem channel.
        for sign in [-1, 1]:
            w += geom((s * 15 + sign * 9, 0, 15.5), (3, 11.5, 11.5), "#afc4d8")
            w += geom((s * 15, sign * 8.75, 15.5), (6, 2.75, 11.5), "#afc4d8")
    w += geom((0, 0, 19), (3, 11.5, 15), PAPER)
    w += art((0, -17.2, 19), (1.2, 0.3, 1.2), "#23b485")
    w += geom((0, 16, 38.3), (28, 1, 4.5), STEEL)
    w += body("lid", (0, 17, 46), free=False)
    w += '<joint name="lid_angle" type="hinge" axis="1 0 0" range="-1.77 0" damping=".00012" frictionloss=".00015" armature=".000005"/>'
    w += geom((0, -17, 0), (31, 17, 3), PAPER, extra='mass=".012"')
    w += art((0, -17, 3.05), (10, 1.4, 0.1), STEEL)
    return w + "</body></body>"


def scene(task, rng, optical=False):
    density = rng.uniform(372, 548)
    mu = rng.uniform(0.55, 0.82)
    w = geom((0, 0, -14), (460, 336, 14), "#bacbd8", extra=f'friction="{mu} .002 .0001"')
    for x in range(-400, 401, 50):
        w += art((x, 0, 0.015), (0.22, 335, 0.01), "#aebfcd")
    for y in range(-300, 301, 50):
        w += art((0, y, 0.015), (459, 0.22, 0.01), "#aebfcd")
    w += {"jepa": letters, "disturb": letters, "cube": cube, "marker": marker, "pods": pods}[
        task
    ](rng)
    acts = ""
    for i in range(2 if task == "cube" else 1):
        hand, servo = wrist(i)
        w += hand
        acts += servo
    xml = f'''<mujoco model="Five | {task}">
      <compiler angle="radian"/>
      <option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="30" iterations="32" tolerance="1e-9"/>
      <default><geom density="{density}" solref=".005 1" solimp=".96 .99 .001" friction=".62 .003 .0001"/></default>
      <statistic center="0 0 .035" extent=".75"/>
      <visual><global offwidth="1280" offheight="720" azimuth="90" elevation="-55"/>
        <quality shadowsize="2048" offsamples="2"/><map znear=".006" zfar="6"/>
        <headlight ambient=".48 .48 .50" diffuse=".34 .34 .35" specular=".08 .08 .08"/></visual>
      <worldbody>
        <light pos="-.35 -.28 .87" dir=".38 .25 -1" diffuse=".46 .44 .40" specular=".15 .15 .15" type="directional"/>
        {w}
      </worldbody><actuator>{acts}</actuator></mujoco>'''
    if optical:

        xml = with_cameras(xml)
    return mj.MjModel.from_xml_string(xml)


# OPTICS
"""Optional optical measurements from rendered RGB + depth: paired colour dots.
Two calibrated orthographic cameras look down and up through a clear worktop.
Each marker is on an actual surface. Robot occlusion is enabled.
"""


# Local points, mm. The first two go on the underside except for cube 'top'.
# A third goes on the positive-Y end of objects that will be rotated upright.
DOTS = {
    "J": [(14, 24, -8.1), (-13, -24, -8.1)],
    "E": [(-17, 30, -8.1), (10, -30, -8.1)],
    "P": [(-17, -29, -8.1), (13, 28, -8.1)],
    "A": [(-19, -29, -8.1), (5, 22, -8.1)],
    "base": [(-22, -17, -21.1), (22, 17, -21.1)],
    "top": [(-21, -21, 11.65), (21, 21, 11.65)],
    "case": [(-24, 0, -0.1), (24, 0, -0.1)],
    "cup": [(-18, 0, -0.1), (18, 0, -0.1)],
    "pen": [(0, -56, -8.35), (0, 56, -8.35), (0, 72.3, 0)],
    "L": [(0, -23, -3.7), (0, 3, -7.2), (0, 7.25, 0)],
    "R": [(0, -23, -3.7), (0, 3, -7.2), (0, 7.25, 0)],
    **{"goal" + letter: [(-32, -44, -0.1), (32, -44, -0.1)] for letter in "JEPA"},
}


def tags(k):
    return 5 + 5 * (list(DOTS).index(k) * 3 + np.arange(len(DOTS[k])))


def with_cameras(xml):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    # The opaque surface and its grid are replaced by transparent glass in
    # the optical stream only. Fingers, fixtures and handled objects remain.
    for g in world.findall("geom"):
        g.set("group", "5")
    for b in world.iter("body"):
        k = b.get("name")
        if k not in DOTS:
            continue
        for j, (pos, code) in enumerate(zip(DOTS[k], tags(k))):
            r = 2.35 if k in ("L", "R") else 3.9
            if k.startswith("goal"):
                r = 1.7
            ET.SubElement(
                b,
                "geom",
                type="cylinder",
                pos=" ".join(str(v * 0.001) for v in pos),
                size=f"{r * 0.001} .000045",
                euler="1.5707963 0 0" if j == 2 else "0 0 0",
                rgba=f"1 {code / 255:.9f} 1 1",
                group="4",
                mass="0",
                contype="0",
                conaffinity="0",
            )
    for sign, name in [(1, "above"), (-1, "below")]:
        ET.SubElement(
            world,
            "camera",
            name=name,
            pos=f"0 0 {sign * 0.6}",
            xyaxes=f"1 0 0 0 {sign} 0",
            projection="orthographic",
            fovy=".4",
        )
    root.find("visual/quality").set("offsamples", "0")
    return ET.tostring(root, encoding="unicode")


class DotsCamera:
    W, H = 960, 640

    def __init__(self, m, d):
        self.r = mj.Renderer(m, height=self.H, width=self.W)
        self.d = d
        self.opt = mj.MjvOption()
        self.opt.geomgroup[4] = 1
        self.opt.geomgroup[5] = 0
        self.cache = {}
        self.frames = 0

    def close(self):
        self.r.close()

    def snap(self, view):
        # Use the same image for a burst of measurements taken within 24 ms.
        # Avoid stale frames across robot moves. No access to object poses.
        if view in self.cache and self.d.time - self.cache[view][0] < 0.023:
            return self.cache[view][1]
        r = self.r
        r.update_scene(self.d, camera=view, scene_option=self.opt)
        sc = r.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        for j in range(sc.nlight):
            l = sc.lights[j]
            l.ambient[:] = 1.0 if j == 0 else 0.0
            l.diffuse[:] = 0.0
            l.specular[:] = 0.0
        r.disable_depth_rendering()
        rgb = r.render()
        r.enable_depth_rendering()
        z = r.render()
        self.frames += 1
        # The magenta channel selects the fiducials, green encodes their IDs.
        mask = (rgb[:, :, 0] > 252) & (rgb[:, :, 2] > 252) & (rgb[:, :, 1] < 231)
        rows, cols = np.where(mask)
        green = rgb[rows, cols, 1].astype(int)
        dots = {}
        sign = 1 if view == "above" else -1
        for code in np.unique(green):
            take = green == code
            if take.sum() < 8:
                continue
            x = (cols[take].mean() + 0.5 - self.W / 2) * 400 / self.H
            y = sign * (self.H / 2 - 0.5 - rows[take].mean()) * 400 / self.H
            depth = float(np.median(z[rows[take], cols[take]]))
            dots[int(code)] = np.array([x, y, sign * (600 - 1000 * depth)])
        self.cache[view] = (self.d.time, dots)
        return dots

    def read(self, k):
        keys = tags(k)
        points = DOTS[k]
        if len(keys) == 3:
            tip = self.snap("above").get(keys[2])
            if tip is not None:
                return tip[:2], tip[2] - points[2][1], 0.0
        blobs = self.snap("above" if k == "top" else "below")
        if keys[0] not in blobs or keys[1] not in blobs:
            raise RuntimeError(f"optical marker occluded: {k}")
        p, q = blobs[keys[0]], blobs[keys[1]]
        u, v = np.array(points[:2])
        dx, dy, _ = q - p
        sx, sy, _ = v - u
        a = math.atan2(dy * sx - dx * sy, dx * sx + dy * sy)
        c, s = math.cos(a), math.sin(a)
        x, y, h = (u + v) / 2
        return (p[:2] + q[:2]) / 2 - [x * c - y * s, x * s + y * c], (p[2] + q[2]) / 2 - h, a


# BENCH
"""MuJoCo environment and observer. No task-specific motion primitives."""



def heading(b):
    return math.atan2(b.xmat[3], b.xmat[0])


class Table:
    def __init__(self, task, seed, noise=1, record=False, verbose=False, optical=False):
        self.task, self.seed = task, seed
        self.noise = noise
        self.verbose = verbose
        r, v, f = [
            np.random.default_rng(s)
            for s in np.random.SeedSequence([seed, TASKS.index(task)]).spawn(3)
        ]
        self.camera = v
        self.bias = {}
        self.m = m = scene(task, r, optical)
        self.d = d = mj.MjData(m)
        self.optics = None
        if optical:

            self.optics = DotsCamera(m, d)
        self.frames = [] if record else None
        self.trajectory = []
        self.events = []
        self.displacements = []
        self.both = False
        self.peaks = {}
        self.shoves = []
        self.starts = {}
        self.count = 0
        self.prev = []
        for i in range(m.nu // 7):
            pose = [(2 * i - 1) * 165, 175, 182, 0, 0, 26]
            self.prev.append(pose)
            a = m.joint(f"u{i}_0").qposadr[0]
            d.qpos[a : a + 7] = d.ctrl[7 * i : 7 * i + 7] = self.controls(pose)
        if task == "pods":
            d.joint("lid_angle").qpos[0] = -1.76
        self.items = {
            "jepa": "JEPA",
            "disturb": "JEPA",
            "cube": ["base"],
            "marker": ["pen"],
            "pods": "LR",
        }[task]
        mj.mj_forward(m, d)
        for k in self.items:
            b = d.body(k)
            self.starts[k] = (b.xpos.copy(), heading(b))
            self.peaks[k] = 0.0
        self.kick = None
        if task == "disturb":
            # External pushes are timed by the environment, never by the policy.
            # A first push during approach and a second after one release.
            self.shoves = [
                ("J", f.uniform(0.30, 0.50), -1, f.uniform(0.95, 1.10)),
                (f.choice(list("JEP")), None, 1, f.uniform(0.95, 1.10)),
            ]
            self.directions = f.uniform(-0.27, 0.27, 2)
            self.eccentric = f.uniform(-0.004, 0.004, 2)
        self.step(60)

    @staticmethod
    def controls(p):
        x, y, z, a, r, w = p
        return np.array((0.001 * x, 0.001 * y, 0.001 * z, a, r, 0.001 * w, 0.001 * w))

    def see(self, k):
        self.step(2)
        if self.optics:
            return self.optics.read(k)
        if k not in self.bias:
            self.bias[k] = self.camera.normal(size=4) * [0.12, 0.12, 0.12, 0.002]
        b = self.d.body(k)
        x, y, z = 1000 * b.xpos
        dx, dy, dz, a = (
            self.camera.normal(size=4) * [0.50, 0.50, 0.50, 0.009] + self.bias[k]
        ) * self.noise
        return np.array([x + dx, y + dy]), z + dz, heading(b) + a

    def disturb(self):
        d, m = self.d, self.m
        if self.events:
            start, name, xy = self.events[-1]
            if d.time - start <= 0.182:
                dist = 1000 * np.linalg.norm(d.body(name).xpos[:2] - xy[:2])
                self.displacements[-1] = max(self.displacements[-1], dist)
        if self.kick:
            k, end, p = self.kick
            if d.time >= end:
                d.xfrc_applied[m.body(k).id] = 0
                self.kick = None
            return
        if not self.shoves:
            return
        k, when, sign, strength = self.shoves[0]
        b = d.body(k)
        if when is None:
            if (
                np.linalg.norm(b.xpos[:2] - d.body("goal" + k).xpos[:2]) > 0.008
                or b.xpos[2] > 0.010
                or d.body("hand0").xpos[2] < 0.049
            ):
                return
        elif d.time < when:
            return
        self.shoves.pop(0)
        self.kick = (k, d.time + 0.052, b.xpos.copy())
        self.events.append((d.time, str(k), b.xpos.copy()))
        self.displacements.append(0.0)
        f = sign * strength * m.body(k).mass[0] * 15.5
        a = self.directions[len(self.events) - 1]
        d.xfrc_applied[m.body(k).id] = [
            f * math.sin(a),
            f * math.cos(a),
            0,
            0,
            0,
            f * self.eccentric[len(self.events) - 1],
        ]
        if self.verbose:
            print(" PUSH", d.time, k, b.xpos)

    def step(self, n):
        if self.task == "disturb" and (
            self.kick or self.shoves or self.d.time - self.events[-1][0] < 0.19
        ):
            for _ in range(0, n, 2):
                self.disturb()
                mj.mj_step(self.m, self.d, nstep=2)
        else:
            mj.mj_step(self.m, self.d, nstep=n)
        if self.frames is not None:
            self.frames.append((float(self.d.time), self.d.qpos.copy(), len(self.events)))

    def move(self, xy, z, a, r, w, i=0):
        if not (0 <= w <= 43 and 6 <= z <= 300 and np.max(abs(xy)) <= 360):
            raise RuntimeError("out of workspace")
        self.count += 1
        if self.count > 140 or self.d.time > 75:
            raise RuntimeError("timeout")
        start = self.prev[i]
        goal = [*xy, z, a, r, w]
        dxy = np.linalg.norm(np.subtract(goal[:3], start[:3]))
        dt = max(
            0.095,
            dxy / 348,
            abs(a - start[3]) / 3.9,
            abs(r - start[4]) / 3.1,
            abs(w - start[5]) / 120,
        )
        n = math.ceil(dt / 0.004)
        ramp = np.linspace(0, 1, n + 1)[1:]
        u0 = self.controls(start)
        ctrl = u0 + np.outer(ramp * ramp * (3 - 2 * ramp), self.controls(goal) - u0)
        for c in ctrl:
            self.d.ctrl[7 * i : 7 * i + 7] = c
            self.step(2)
        self.step(24)
        self.prev[i] = goal
        for k in self.items:
            self.peaks[k] = max(self.peaks[k], self.d.body(k).xpos[2] * 1000.0)
        if self.task == "cube" and self.d.body("base").xpos[2] > 0.045:
            pairs = {
                frozenset(self.m.body(j).name for j in self.m.geom_bodyid[c.geom])
                for c in self.d.contact
                if c.dist <= 0
            }
            if all(
                {obj, f"pad{arm}_{j}"} in pairs
                for obj, arm in [("base", 1), ("top", 0)]
                for j in range(2)
            ):
                self.both = True
        self.trajectory.append((float(self.d.time), i, *goal))
        if self.verbose:
            print(
                f"{self.d.time:5.2f} {i}",
                np.round(goal, 2),
                " ".join(k + str((1000 * self.d.body(k).xpos).round(2)) for k in self.items),
                "lid",
                round(self.d.joint("lid_angle").qpos[0], 3) if self.task == "pods" else "",
                "rot",
                round(self.d.joint("twist").qpos[0], 3) if self.task == "cube" else "",
            )

    def play(self):
        self.error = ""
        try:
            run(self.task, self.see, self.move)
        except RuntimeError as e:
            self.error = str(e)
        finally:
            if self.optics:
                self.optics.close()
        for j in range(40):
            self.step(6)
        mj.mj_forward(self.m, self.d)
        return self


def judge(env):
    """Independent scoring from settled world state, never policy output."""
    d = env.d

    def at(k):
        return 1000 * d.body(k).xpos

    def R(k):
        return d.body(k).xmat.reshape(3, 3)

    def angle(k):
        return math.degrees(heading(d.body(k)))

    def tilt(k, col):
        return math.degrees(math.acos(np.clip(R(k)[2, col], -1.0, 1.0)))

    def norm(v):
        return float(np.linalg.norm(v))

    metric = {}
    errors = [env.error] if env.error else []

    def check(key, val, lim):
        metric[key] = round(float(val), 5)
        if not (0 <= val <= lim):
            errors.append(key)

    t = env.task
    if np.any(d.warning.number) or not np.all(np.isfinite(d.qpos)):
        errors.append("solver")
    if any(d.body("hand" + str(i)).xpos[2] < 0.055 for i in range(env.m.nu // 7)):
        errors.append("tool not clear")
    if t in ("jepa", "disturb"):
        check("xy_mm", max(norm((at(k) - at("goal" + k))[:2]) for k in "JEPA"), 4)
        check("yaw_deg", max(abs(angle(k)) for k in "JEPA"), 4)
        check("tilt_deg", max(tilt(k, 2) for k in "JEPA"), 3)
        check("z_error_mm", max(abs(at(k)[2] - 8) for k in "JEPA"), 1)
        if min(env.peaks.values()) < 45:
            errors.append("missing lift")
        if t == "disturb":
            metric["pushes_mm"] = [round(float(x), 2) for x in env.displacements]
            if len(env.displacements) != 2 or min(env.displacements) < 12:
                errors.append("missing perturbation")
    if t == "cube":
        if not env.both:
            errors.append("two-gripper hold")
        check("turn_error_deg", abs(math.degrees(d.joint("twist").qpos[0]) - 90), 3)
        p, a = env.starts["base"]
        check("base_deg", abs(angle("base") - math.degrees(a)), 4)
        check("base_mm", norm(at("base") - p * 1000), 4)
        check("tilt_deg", tilt("base", 2), 3)
    if t == "marker":
        bottom = at("pen") - 72 * R("pen")[:, 1] - at("cup")
        check("tip_mm", norm(bottom[:2]), 11)
        check("bottom_error_mm", abs(bottom[2] - 4), 3)
        check("tilt_deg", tilt("pen", 1), 8)
        if env.peaks["pen"] < 160:
            errors.append("missing lift")
    if t == "pods":
        for k, x in [("L", -15), ("R", 15)]:
            tip = R("case").T @ (at(k) - 30 * R(k)[:, 1] - at("case"))
            check(k + "_tip_mm", norm(tip[:2] - [x, 0]), 3.6)
            check(k + "_depth_error_mm", abs(tip[2] - 4), 1.6)
            check(k + "_tilt_deg", tilt(k, 1), 8)
            if env.peaks[k] < 85:
                errors.append("missing lift")
        check("lid_deg", abs(math.degrees(d.joint("lid_angle").qpos[0])), 3)
    return dict(
        task=t,
        seed=int(env.seed),
        ok=not errors,
        fail=errors,
        metrics=metric,
        sim_s=round(float(d.time), 3),
        moves=env.count,
    )


# CLI
"""Run experiments and replay simulated states. No hardware output."""

import argparse
import json
import random
import hashlib
import platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor


def view_camera(cam, env):
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    if env.task in ("jepa", "disturb"):
        cam.lookat[:] = [0, 0, 0.021]
        cam.azimuth, cam.elevation, cam.distance = 90, -62, 0.663
    elif env.task == "cube":
        cam.lookat[:] = env.starts["base"][0] + [0, 0, 0.025]
        cam.azimuth, cam.elevation, cam.distance = 112, -25, 0.333
    elif env.task == "marker":
        cam.lookat[:] = [0, 0, 0.091]
        cam.azimuth, cam.elevation, cam.distance = 112, -28, 0.515
    else:
        cam.lookat[:] = [0, 0, 0.040]
        cam.azimuth, cam.elevation, cam.distance = 88, -42, 0.35


def replay(env):
    # The display owns a separate MjData. Replay cannot affect the score.
    import mujoco.viewer

    m = env.m
    d = mj.MjData(m)
    times = np.array([f[0] for f in env.frames])
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            view_camera(viewer.cam, env)
            viewer.opt.geomgroup[5] = 1
        start = time.monotonic()
        while viewer.is_running():
            t = time.monotonic() - start
            if t > times[-1] + 1:
                break
            idx = min(np.searchsorted(times, t), len(times) - 1)
            with viewer.lock():
                d.time, d.qpos[:], _ = env.frames[idx]
                mj.mj_forward(m, d)
            viewer.sync()
            time.sleep(0.008)


def trial(params):
    task, seed, noise, optical, view, verbose = params
    env = Table(task, seed, noise, record=view, verbose=verbose, optical=optical).play()
    row = judge(env)
    if optical:
        row["rgbd_frames"] = env.optics.frames
    if view:
        print(task, seed, "PASS" if row["ok"] else row["fail"], flush=True)
        replay(env)
    return row


def seed_list(split, seed, n):
    if split == "demo":
        return list(range(seed, seed + n))
    if split == "dev":
        if seed + n > 100000:
            raise ValueError("dev seeds are restricted to 0..99999")
        return list(range(seed, seed + n))
    lo = {"test": 1000000, "vision": 1000000000, "stress": 2000000000}[split]
    # Separate intervals and a deterministic master seed. Draw a fixed-size
    # pool so that changing n does not alter a previously tested prefix.
    return random.Random(seed).sample(range(lo, lo + 900000000), 10000)[:n]


def fingerprints():
    raw = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    segment = raw.split(b"# --- BEGIN POLICY ---\n", 1)[1].split(b"# --- END POLICY ---", 1)[0]
    return {
        "policy_bytes": len(segment),
        "policy_sha256": hashlib.sha256(segment).hexdigest(),
        "script_sha256": hashlib.sha256(raw).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Five contact tasks in MuJoCo. All distances in mm."
    )
    ap.add_argument("task", nargs="?", default="all", choices=["all", *TASKS])
    ap.add_argument("--seed", type=int, help="demo seed or master seed for a held-out split")
    ap.add_argument(
        "--split", default="demo", choices=["demo", "dev", "test", "vision", "stress"]
    )
    ap.add_argument("--runs", type=int, default=1, help="episodes per task")
    ap.add_argument("--jobs", type=int, default=1, help="separate worker processes")
    ap.add_argument("--noise", type=float, help="multiplier for pose noise and bias")
    ap.add_argument(
        "--rgbd", action="store_true", help="use paired RGB-D cameras with colour tags"
    )
    ap.add_argument("--view", action="store_true", help="open MuJoCo replay on a desktop")
    ap.add_argument("--verbose", action="store_true", help="print setpoints and motion logs")
    ap.add_argument("--out", type=Path, help="save complete JSON report")
    a = ap.parse_args()
    if a.seed is None:
        a.seed = 641927 if a.split in ("test", "vision", "stress") else 4
    if a.jobs < 1 or a.seed < 0 or not 1 <= a.runs <= 10000:
        ap.error("invalid jobs, seed, or runs")
    if a.view and a.jobs != 1:
        ap.error("Use one worker with --view")
    optical = a.rgbd or a.split == "vision"
    if optical and (a.noise is not None or a.split == "stress"):
        ap.error("Noise flags apply only to the pose sensor")
    noise = a.noise if a.noise is not None else (3 if a.split == "stress" else 1)
    if not math.isfinite(noise) or noise < 0:
        ap.error("invalid noise")
    tasks = TASKS if a.task == "all" else (a.task,)
    seeds = seed_list(a.split, a.seed, a.runs)
    jobs = [(t, s, noise, optical, a.view, a.verbose) for s in seeds for t in tasks]
    info = dict(
        **fingerprints(),
        mujoco=mj.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        platform=platform.system(),
        split=a.split,
        seed=a.seed,
        per_task=a.runs,
        sensor="rgbd_markers" if optical else "noisy_pose",
        noise=None if optical else noise,
    )
    print(json.dumps(info), flush=True)
    rows = []

    def collect(iterator):
        for r in iterator:
            rows.append(r)
            if a.runs == 1 or not r["ok"]:
                print(
                    r["task"],
                    r["seed"],
                    "PASS" if r["ok"] else r["fail"],
                    r["metrics"],
                    flush=True,
                )
            if len(rows) % 100 == 0:
                print(f"{len(rows)}/{len(jobs)}", flush=True)

    if a.jobs == 1:
        collect(map(trial, jobs))
    else:
        with ProcessPoolExecutor(a.jobs) as pool:
            collect(pool.map(trial, jobs, chunksize=2))
    counts = {}
    for t in tasks:
        good = sum(r["ok"] for r in rows if r["task"] == t)
        counts[t] = good
        print(f"{t:9s} {good}/{a.runs} ({100 * good / a.runs:.2f}%)")
    if a.out:
        report = dict(info=info, passed=counts, episodes=rows)
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return int(any(not r["ok"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
