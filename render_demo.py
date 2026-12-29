"""Render the five recorded RGB-D trial replays with Chinese captions.
Optional: FFmpeg (drawtext), Noto Sans CJK fonts. See README.md.
"""

import os, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "2")

from five_demos import Table, TASKS, judge, view_camera, np, mj


def record(t, s=4, optical=True):
    e = Table(t, s, optical=optical, record=True).play()
    print(t, judge(e), flush=True)

    return e


def state(e, now, times, d):
    i = min(np.searchsorted(times, now), len(e.frames) - 1)
    d.time, d.qpos[:], _ = e.frames[i]
    mj.mj_forward(e.m, d)


def shoot(e, W, H, ts, stream):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    view_camera(cam, e)
    t = e.task
    if t in ("jepa", "disturb"):
        cam.lookat[:] = [0, -0.018, 0.012]
        cam.elevation, cam.distance = -64, 0.535
    if t == "cube":
        cam.azimuth, cam.elevation, cam.distance = 112, -28, 0.269
    if t == "marker":
        cam.azimuth, cam.elevation, cam.distance = 56, -29, 0.495
        cam.lookat[:] = [-0.018, -0.008, 0.095]
    if t == "pods":
        cam.azimuth, cam.elevation, cam.distance = 138, -43, 0.342
        cam.lookat[:] = [0, 0.013, 0.046]
    d = mj.MjData(e.m)
    times = np.array([f[0] for f in e.frames])
    opts = mj.MjvOption()
    opts.geomgroup[5] = 1
    opts.geomgroup[4] = 0
    with mj.Renderer(e.m, height=H, width=W) as r:
        for now in ts:
            if t == "pods":
                close = np.clip(min((now - 5.87) / 1.25, 1), 0, 1)
                close = close**2 * (3 - 2 * close)
                cam.distance = 0.342 - close * 0.14
                cam.lookat[:] = [0.005 * close, 0.013, 0.046]
            if t in ("jepa", "disturb"):
                zoom = np.clip((now - (times[-1] - 1.94)) / 1.7, 0, 1)
                zoom = zoom * zoom * (3 - 2 * zoom)
                cam.distance = 0.535 - 0.17 * zoom
                cam.lookat[:] = [0, -0.018 - 0.096 * zoom, 0.012]

            state(e, now, times, d)
            r.update_scene(d, camera=cam, scene_option=opts)
            sc = r.scene
            for j in range(sc.ngeom):
                g = sc.geoms[j]
                if g.size[0] > 0.455 and g.size[2] > 0.01:
                    g.size[0:2] = [3.0, 3.0]
                    g.rgba[:3] = (
                        [0.64, 0.71, 0.78] if t != "pods" else [0.40, 0.53, 0.65]
                    )
                if g.size[2] < 0.00002 and g.pos[2] < 0.000016:
                    g.pos[2] = -0.001
                    g.size[:2] = np.minimum(g.size[:2] * 1.2, 0.65)
                    g.rgba[:3] = (
                        [0.595, 0.66, 0.73] if t != "pods" else [0.365, 0.49, 0.61]
                    )
            stream.write(r.render().tobytes())


W, H, FPS = 1152, 648, 24
FONT = os.environ.get(
    "DEMO_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
BOLD = os.environ.get(
    "DEMO_BOLD", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
)
CAPTIONS = {
    "jepa": (
        "排列 JEPA 字母",
        1.5,
        [
            (0, "定位每个字母，选择能夹住的笔画"),
            (3.7, "每放下一个字母，重新检查位置和朝向"),
            (11.8, "逐个检查 J、E、P、A 是否落在目标位置"),
        ],
    ),
    "cube": (
        "双夹爪转魔方",
        1,
        [(0, "侧面的夹爪固定并抬起下两层"), (1.86, "上方夹爪旋转顶层，再校正相对角度")],
    ),
    "marker": (
        "白板笔竖直插杯",
        1,
        [(0, "从靠近笔帽的一端夹起横放的笔"), (2.15, "翻转 90°，对准杯口后下降并松开")],
    ),
    "pods": (
        "耳机入仓与合盖",
        1,
        [
            (0, "夹起左耳机，翻转后插入左槽"),
            (3.74, "将右耳机插入右槽，检查两侧的深度"),
            (7.70, "从后方推动盒盖，再用指尖下压"),
        ],
    ),
    "disturb": (
        "受扰后的重新定位",
        1.5,
        [
            (0, "第一次外力推动 J，夹爪重新定位抓取点"),
            (2.91, "检查 J 的位置，继续摆放 E"),
            (6.5, "第二次外力推开已放好的 E，夹爪返回重抓"),
            (9.2, "重新检查整行字母，补上 P 和 A"),
        ],
    ),
}


def caption(text, xy, size, color="ffffff", bold=False, when=""):
    font = (BOLD if bold else FONT).replace(chr(92), "/").replace(":", chr(92) + ":")
    return (
        f"drawtext=fontfile='{font}':text='{text}':x={xy[0]}:y={xy[1]}:"
        f"fontsize={size}:fontcolor=0x{color}:expansion=none{when}"
    )


def render_one(args):
    name, folder = args
    e = record(name)
    row = judge(e)
    if not row["ok"]:
        raise RuntimeError(str(row))
    m = row["metrics"]
    if name in ("jepa", "disturb"):
        result = f"四个字母最大位置误差  {m['xy_mm']:.2f} mm"
        if name == "disturb":
            result = f"两次位移  {m['pushes_mm'][0]:.1f} / {m['pushes_mm'][1]:.1f} mm     最终最大误差  {m['xy_mm']:.2f} mm"
    elif name == "cube":
        result = f"目标转角  90°     相对转角误差  {m['turn_error_deg']:.2f}°"
    elif name == "marker":
        result = f"松开后，笔下端距杯底中心  {m['tip_mm']:.2f} mm"
    else:
        result = f"左右耳机均已入仓     盒盖角度误差  {m['lid_deg']:.2f}°"
    title, speed, sub = CAPTIONS[name]
    ts = list(np.arange(0, e.d.time, speed / FPS))
    # Final still for reading measured end-state metrics.
    ts += [e.d.time] * 28
    vf = [
        "pad=iw:ih+148:0:76:color=0x0c1a2b",
        "drawbox=x=32:y=22:w=6:h=34:color=0x50d9c2:t=fill",
        caption(title, (55, "38-text_h/2"), 34, bold=True),
        caption(
            f"MuJoCo    /    RGB-D 标记定位    /    Seed 4    /    {speed}×",
            ("w-text_w-32", "38-text_h/2"),
            23,
            "c4d3e2",
        ),
    ]
    sub = sub + [(e.d.time - 0.45, result)]
    for j, (start, line) in enumerate(sub):
        end = sub[j + 1][0] if j + 1 < len(sub) else e.d.time + 9
        when = f":enable='gte(t,{start / speed:.4f})*lt(t,{end / speed:.4f})'"
        vf.append(
            caption(
                line,
                (32, "760-text_h/2"),
                28,
                "60e6c8" if j == len(sub) - 1 else "f8fafc",
                False,
                when,
            )
        )
    filename = Path(folder) / (name + ".mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-vf",
        ",".join(vf),
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-threads",
        "2",
        str(filename),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        shoot(e, W, H, ts, pipe.stdin)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Encoding failed")
    return filename


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        with ProcessPoolExecutor(2) as pool:
            files = list(pool.map(render_one, [(name, folder) for name in TASKS]))
        concat = Path(folder) / "clips.txt"
        concat.write_text("".join("file '" + p.name + "'\n" for p in files))
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-i",
                str(concat),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "five_demos.mp4",
            ],
            check=True,
        )
