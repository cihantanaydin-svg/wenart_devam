"""Standard pictures of a site: four corners above, straight from the top, any eye-level or cut view."""
from __future__ import annotations
import math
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


def picture(world, out, eye, target, fov=32, ortho=None, size=(2000, 1300), samples=40, sun=None, up=None, sky=0.85):
    sc = R.scene(world)
    R.lights(sc, **({"sun": sun} if sun else {}), sky=sky)
    R.camera(sc, eye, target, fov, ortho, up)
    return R.shoot(sc, out, size, samples)
