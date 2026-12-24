"""Standard pictures of a site: four corners above, straight from the top, any eye-level or cut view."""
from __future__ import annotations
import math, os
import numpy as np
from . import render as R, solid as S
from .world import World


def sub(world, parts):
    w = World(); w.parts = list(parts); return w


def corner(bounds, az, el=32, dist=1.75, fov=32):
    """camera from compass azimuth az (degrees, 0 = sheet north, 90 = east) looking at the middle of the plot"""
    x0, y0, z0, x1, y1, z1 = bounds
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]); r = math.hypot(x1 - x0, y1 - y0) * dist
    a, e = math.radians(az), math.radians(el)
    return tuple(c + r * np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])), tuple(c), fov


def fit(points, az, el, fov=30, ratio=0.62, margin=0.04):
    """a camera from the side `az` (degrees from +x) and height `el` that just holds all the points -> (eye, target)"""
    P = np.asarray(points, float); a, h = np.radians([az, el])
    z = np.array([np.cos(a) * np.cos(h), np.sin(a) * np.cos(h), np.sin(h)]); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    t = np.tan(np.radians(fov) / 2) * (1 - margin); X, Y, Z = P @ x, P @ y, P @ z
    # the four sides of the picture: |X - cx| <= t (d - Z), |Y - cy| <= t ratio (d - Z)
    lx, hx = (-X + t * Z).max(), (X + t * Z).max(); ly, hy = (-Y + t * ratio * Z).max(), (Y + t * ratio * Z).max()
    d = max((lx + hx) / (2 * t), (ly + hy) / (2 * t * ratio)); cx, cy = (hx - lx) / 2, (hy - ly) / 2
    e = x * cx + y * cy + z * d
    return tuple(e), tuple(e - z * 10)


def picture(world, out, eye, target, fov=32, ortho=None, size=(2000, 1300), samples=40, sun=None, up=None, sky=0.85, fill=0):
    """fill: strength of a wide light from the camera, for cuts whose rooms would be black"""
    sc = R.scene(world)
    R.lights(sc, **({"sun": sun} if sun else {}), sky=sky, fill=(np.subtract(eye, target), fill) if fill else None)
    R.camera(sc, eye, target, fov, ortho, up)
    return R.shoot(sc, out, size, samples)


def cut(world, point, normal, skip=()):
    """the model with everything on the side of `normal` taken away (a section or a floor cut)"""
    from dataclasses import replace
    n = np.asarray(normal, float); n = n / np.linalg.norm(n); w = World()
    for p in world.parts:
        if p.kind in skip:
            continue
        m = p.solid.trim_by_plane(tuple(-n), -float(np.dot(n, point)))
        if not m.is_empty():
            w.parts.append(replace(p, solid=m))
    return w


def run(jobs, script, args=(), at_once=2):
    """render pictures in separate processes: jobs = names, each is `python script name args...`"""
    import subprocess, sys, time
    todo, live, t0 = list(jobs), [], time.time(); again = []; bad = []
    free = lambda: next((int(l.split()[1]) / 1e6 for l in open("/proc/meminfo") if l.startswith("MemAvailable")), 99) if os.path.exists("/proc/meminfo") else 99
    while todo or live or again:
        if not todo and not live:                               # what failed (mostly for lack of memory) gets a second try, alone
            todo, again, at_once = again, [], 1
        while todo and len(live) < at_once and (not live or free() > 3.5):
            k = todo.pop(0)
            live.append((k, subprocess.Popen([sys.executable, "-m", script, k, *map(str, args)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)))
        for j in list(live):
            if j[1].poll() is not None:
                live.remove(j); err = j[1].stderr.read()
                good = j[1].returncode == 0
                if not good and j[0] not in bad: again.append(j[0]); bad.append(j[0])
                elif good and j[0] in bad: bad.remove(j[0])
                print(f"  {j[0]}: {'ok' if good else ('failed, once more later ' if j[0] in again else 'FAILED ') + err[-300:]} ({time.time() - t0:.0f} s)", flush=True)
        time.sleep(0.3)
    if bad:
        raise SystemExit(f"pictures missing: {bad}")


def gallery(name, views, world, script, out, width=2400, samples=16, at_once=3, model=None):
    """the picture set of a project. views: {name: (kind, eye, target, fov or ("ortho", width) [, options])}; world(kind) gives the parts;
    name: one picture, "all" or "all:01,05". Options: ratio (height/width), fill (light from the camera into a cut), sun (direction towards the sun), up"""
    import os
    os.makedirs(out, exist_ok=True)
    if name == "all" or name.startswith("all:"):
        ks = [k for k in views if name == "all" or any(k.startswith(q) for q in name[4:].split(","))]
        if model and "CLAY_MODEL" not in os.environ:          # build once; every picture process takes the finished model
            from .world import keep
            keep(model.build(), model.OUT + "/model.pkl"); os.environ["CLAY_MODEL"] = model.OUT + "/model.pkl"
        return run(ks, script, (width, samples), at_once=at_once)
    kind, eye, target, fov, *o = views[name]; o = o[0] if o else {}; width = int(width); flat = isinstance(fov, tuple)
    picture(world(kind), f"{out}/{name}.png", eye, target, 30 if flat else fov, fov[1] if flat else None, (width, int(width * o.get("ratio", 0.62))), int(samples), sun=o.get("sun"), up=o.get("up"), fill=o.get("fill", 0))
