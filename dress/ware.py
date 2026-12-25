"""Bathroom ware and built-in cabinets, in real sizes. Frame of each thing: back at y = 0 (the wall), front to -y, x along the wall, z up from the floor."""
from __future__ import annotations
import math
import numpy as np
from .shapes import Group, outline, pebble, ring
from .things import BLACK, WHITE

CER = dict(kind="ceramic")


def dee(w, l, n=48, back=.35):
    """the outline of a toilet bowl: straight at the back, round in front (y from 0 to -l)"""
    t = np.linspace(0, math.pi, n); r = l * (1 - back); a = np.c_[w / 2 * np.cos(t), -l * back - r * np.sin(t) ** .92]; s = np.linspace(0, 1, 8, endpoint=False)[1:]; e = 0.012
    return np.vstack([a, np.c_[np.full(7, -w / 2), -l * back * (1 - s)], [[-w / 2 + e, -e / 3], [w / 2 - e, -e / 3]], np.c_[np.full(7, w / 2), -l * back * s]])


def wc(g, s, plate="chrome"):
    """wall-hung bowl with a slim soft-close seat, flush plate, paper roll with its loose end, brush"""
    w, l = .36, .53; o = dee(w, l); c = lambda k, dy=0.0: np.c_[o[:, 0] * k, o[:, 1] * (k * .5 + .5) + dy]
    R = [ring(c(.42), .115), ring(c(.52), .12), ring(c(.70), .16), ring(c(.86), .22), ring(c(.96), .29), ring(c(1.0), .345), ring(c(1.0), .388), ring(c(.99), .393)]; g.loft(R, CER)
    for z0, z1, k in ((.3955, .409, .995), (.411, .430, 1.0)): q = dee(w * k, l * k * .985); g.loft([ring(q, z0, .985), ring(q, z0 + .003), ring(q, z1 - .006), ring(q, z1 - .002, .985), ring(q, z1, .955)], dict(kind="ceramic", gloss=.86))
    [g.lathe([(.011, -.05), (.011, .05)], CER, at=(x, -.03, .415), n=20) for x in (-.09, .09)]
    g.block((-.123, -.010, .96), (.123, 0, 1.124), s[plate], .003); [g.block((x - .052, -.0135, .985), (x + .052, -.009, 1.10), s[plate], .002) for x in (-.057, .057)]
    x = .36; g.tube([(x, 0, .72), (x, -.05, .72)], .008, s["tap"]); g.tube([(x, -.05, .72), (x - .14, -.05, .72)], .006, s["tap"]); g.lathe([(.022, -.012), (.022, .0)], s["tap"], at=(x, -.001, .72)).rotation_euler = (math.pi / 2, 0, 0)
    pap = dict(kind="cloth", tex="hessian_230", dye="#fbfaf7", sheen=.1, relief=.25); r = g.lathe([(.020, -.05), (.054, -.05), (.055, -.048), (.055, .048), (.054, .05), (.020, .05)], pap, n=48); r.rotation_euler = (0, math.pi / 2, 0); r.location = (x - .075, -.05, .72 - .036); t = np.linspace(0, 1, 14); X = np.array([[(x - .125 + .10 * u, -.05 - .055 - .003 * math.sin(3 * v), .684 - .10 * v + .002 * math.sin(9 * u) * v) for u in np.linspace(0, 1, 8)] for v in t]); g.sheet(X, np.dstack([X[..., 0], X[..., 2]]), pap)
    q = -.33; g.lathe([(.045, 0), (.046, .004), (.046, .20), (.044, .205), (.018, .207)], s["tap"], at=(q, -.09, 0)); g.tube([(q, -.09, .2), (q, -.09, .38)], .006, s["tap"])


def basin(g, at, w=.44, d=.36, h=.115, mat=None, p=3.2, wall=.007):
    """a thin-walled bowl that stands on the top"""
    o = outline(w, d, n=10, p=p); m = mat or CER; k = [(.62, 0), (.70, .003), (.80, .02), (.90, .055), (.97, .092), (1.0, h - .002), (.997, h)]; i = 1 - 2 * wall / w; R = [ring(o, z, a) for a, z in k] + [ring(o, h, i), ring(o, h - .004, i - .004)] + [ring(o, z + wall, a * i) for a, z in k[::-1][2:]] + [ring(o, wall * 1.2, .3)]; g.loft(R, m, at=at, smooth=50); g.lathe([(.0005, .0), (.021, .0), (.022, .002), (.0005, .0035)], g.tapmat if hasattr(g, "tapmat") else CER, at=(at[0], at[1], at[2] + wall * 1.25))


def tap(g, at, s, how="deck", high=.28, reach=.15):
    """mixer: `deck` beside a bowl, `wall` out of the splashback, `low` on a basin"""
    m = s["tap"]; x, y, z = at
    if how == "wall":
        [g.lathe([(.028, 0), (.028, .006), (.024, .008)], m, at=(x + a, y, z), n=40).__setattr__("rotation_euler", (math.pi / 2, 0, 0)) for a in (0, .11)]; g.tube([(x, y, z), (x, y - reach * .92, z), (x, y - reach, z - .003), (x, y - reach, z - .022)], .0105, m, soft=1); g.tube([(x + .11, y, z), (x + .11, y - .05, z)], .015, m, n=28); g.tube([(x + .11, y - .045, z), (x + .11, y - .052, z + .075)], .0045, m)
    else:
        h = high if how == "deck" else .13; g.lathe([(.026, 0), (.026, .004), (.019, .006), (.0185, h - .02), (.017, h - .015)], m, at=at, n=40); g.tube([(x, y, z + h - .035), (x, y - reach * .5, z + h - .03), (x, y - reach, z + h - .035), (x, y - reach, z + h - .052)], .010, m, soft=2); g.lathe([(.0185, 0), (.0185, .03), (.017, .033), (.0005, .033)], m, at=(x, y, z + h - .013), n=40); g.tube([(x + .015, y, z + h + .008), (x + .075, y - .004, z + h + .016)], .0045, m)


def vanity(g, w, d, s, bowls=(0.0,), top=.80, front="front", how="drawers", tap_="deck", bowl_mat=None, thick=.035, fluted=False, open_=0.0, up=.14, back=None):
    """a hanging cabinet with a stone top and bowls on it. open_: width of an open shelf at the right end for towels; up: splashback height"""
    g.tapmat = s["tap"]; z1 = top - thick; z0 = z1 - .42; X = w / 2; g.block((-X, -d, z1), (X, -.001, top), s["stone"], .003); body = s["wood"] if s.get("body") is None else s["body"]
    if up: g.block((-X, -.015, top), (X, -.001, top + up), s["stone"], .002)
    c = X - open_; g.block((-X + .004, -d + .025, z0), (c, -.002, z1 - .001), body, .001)
    if open_: g.block((c, -d + .012, z0), (X - .004, -.002, z0 + .018), body); g.block((X - .022, -d + .012, z0), (X - .004, -.002, z1 - .001), body); g.block((c, -.02, z0), (X - .004, -.002, z1 - .001), body); rolls(g, (c + open_ / 2 - .009, -d / 2, z0 + .018), open_ - .05, s, n=3)
    n = max(1, round((c + X) / .62)); L = (c + X - .004) / n
    for i in range(n):
        a = -X + .004 + i * L
        for k, (p, q) in enumerate(((z0, (z0 + z1) / 2 - .0015), ((z0 + z1) / 2 + .0015, z1 - .012)) if how == "drawers" else ((z0, z1 - .012),)):
            if fluted:
                m = int((L - .003) / .022); [g.lathe([(.0095, 0), (.0095, q - p)], s[front], at=(a + .0015 + (j + .5) * (L - .003) / m, -d + .024, p), n=14) for j in range(m)]; g.block((a + .0015, -d + .018, p), (a + L - .0015, -d + .026, q), s[front], .001)
            else: g.block((a + .0015, -d + .004, p), (a + L - .0015, -d + .024, q), s[front], .0015, grain=0)
    for b in bowls:
        basin(g, (b, -d * .54, top), mat=bowl_mat)
        if tap_ == "wall": tap(g, (b - .055, -.016 if up else 0, top + .235), s, "wall", reach=.19)
        else: tap(g, (b, -.075, top), s, "deck", .27, .15)


def mirror(g, w, h, s, shape="round", frame="wood", at=(0, 0, 1.5), t=.022):
    """at = its middle"""
    x, y, z = at; o = outline(w, h, n=24, p=2) if shape == "round" else _arch(w, h) if shape == "arch" else outline(w, h, .004 if shape == "square" else .07, 8); n = len(o); up = lambda q, yy: np.c_[x + q[:, 0], np.full(n, yy), z + q[:, 1]]; k = 1 - 2 * t / np.array([w, h]); f = s[frame] if frame else None
    if f: g.loft([up(o, -.001), up(o, -.026), up(o * (1 - .004), -.028), up(o * k, -.028), up(o * k, -.014)], f, caps=(False, False), smooth=40)
    q = o * (k if f else 1.0); g.add(up(q, -.015), [list(range(n))[::-1]], dict(kind="mirror"), smooth=0)
    if not f: g.loft([up(q, -.001), up(q, -.0149)], dict(kind="lacquer", colour="#c9cfce", gloss=.8), caps=(False, False))


def _arch(w, h, n=40): t = np.linspace(0, math.pi, n); r = w / 2; return np.vstack([np.c_[r * np.cos(t), h / 2 - r + r * np.sin(t)], [[-r, -h / 2]], [[r, -h / 2]]])


def towel(g, at, w=.42, drop=.62, s=None, back=.42, mat="towel", seed=0, thick=.011):
    """a folded towel over a bar at `at` (the middle of the bar, wall behind): two soft layers, hem, loose folds"""
    r = np.random.default_rng(seed); x, y, z = at; n = 44; U = np.linspace(-w / 2, w / 2, n); ph = r.uniform(0, 6.28, 3)
    path = [(y - .014 - .004, z - drop * (1 - t)) for t in np.linspace(0, 1, 30)] + [(y - .016 * math.cos(a), z + .016 * math.sin(a)) for a in np.linspace(.2, math.pi - .2, 8)] + [(y + .014, z - back * t) for t in np.linspace(0, 1, 20)]; L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(path), axis=0).T))]; X = np.zeros((len(path), n, 3)); T = np.zeros((len(path), n, 2))
    for i, (yy, zz) in enumerate(path):
        f = max(0, (z - zz) / drop); front = -1 if i < 34 else 1; X[i] = np.c_[x + U * (1 - .03 * f) + .004 * np.sin(f * 7 + ph[0]), yy + front * (.006 * f * np.sin(U / w * 9 + ph[1]) + .008 * f), np.full(n, zz) + .003 * f * np.sin(U / w * 5 + ph[2])]; T[i] = np.c_[U, np.full(n, L[i])]
    o = g.sheet(X, T, s[mat]); m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = thick; m.offset = 0; m = o.modifiers.new("b", "BEVEL"); m.width = .0045; m.segments = 3; m.limit_method = "ANGLE"
    for f in (.085, .10): g.sheet(np.array([[(x + u * .985, y - .018 - thick / 2 - .0008 - .006 * (1 - f / drop) * math.sin(u / w * 9 + ph[1]) - .008 * (1 - f / drop), z - drop + f + e) for u in U] for e in (0, .006)]), np.zeros((2, n, 2)), s.get("hem", dict(kind="lacquer", colour="#d6cfc0", gloss=.1)))


def rolls(g, at, w, s, n=3, r=.05, l=.32, mat="towel"):
    """rolled towels lying side by side, the spiral seen from the front"""
    k = max(1, min(n, int(w / (2 * r)))); n = k
    for i in range(n):
        x = at[0] - (n - 1) * r * 1.02 + 2 * r * 1.02 * i; t = np.linspace(0, 2 * math.pi * 3.4, 90); q = .010 + (r - .014) * t / t[-1]; X = np.array([[(x + b * math.cos(a), at[1] + y, at[2] + r + b * math.sin(a)) for a, b in zip(t, q)] for y in np.linspace(-l / 2, l / 2, 6)]); L = np.r_[0, np.cumsum(np.hypot(np.diff(q * np.cos(t)), np.diff(q * np.sin(t))))]; o = g.sheet(X, np.dstack([np.broadcast_to(L, X.shape[:2]), X[..., 1]]), s[mat]); m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = .0095; m.offset = 0; m = o.modifiers.new("b", "BEVEL"); m.width = .004; m.segments = 2


def shower(g, w, d, s, glass=("front",), door=.0, tray=True, h=2.0, head="round", at_wall="back"):
    """w along the back wall, d out of it. glass: which open sides carry a pane: front, left, right"""
    t = s.get("frame", s["tap"]); X = w / 2
    if tray: g.loft(pebble(outline(w - .004, d - .004, .012, 4) + (0, -d / 2), .0, .028, .006), s.get("tray", dict(kind="lacquer", colour="#eceae4", gloss=.35))); g.block((-X + .06, -.075, .0275), (X - .06, -.035, .0295), t, .0008)
    gl = dict(kind="glass", colour="#fafdfb", still=True); edge = dict(kind="tinted", colour="#a9cbbb")
    for k in glass:
        if k == "front": a, b = (-X + door, -d + .010), (X - .012, -d + .018)
        else: x = -X if k == "left" else X - .008; a, b = (x, -d + .010), (x + .008, -.012)
        g.block((a[0], a[1], .03), (b[0], b[1], h), gl, 0); g.block((a[0] - .002, a[1] - .002, .026), (b[0] + .002, b[1] + .002, .042), t, .001); g.block((a[0], a[1], h), (b[0], b[1], h + .002), edge, 0)          # clear pane, green only at its edge, a rail at the foot, clamps at the wall
        if k == "front": g.block((a[0], a[1], .03), (a[0] + .002, b[1], h), edge, 0); [g.block((b[0] - .05, a[1] - .008, z), (b[0] + .012, b[1] + .008, z + .05), t, .002) for z in (.28, h - .30)]
        else: g.block((a[0], a[1], .03), (b[0], a[1] + .002, h), edge, 0); [g.block((a[0] - .008, b[1] - .05, z), (b[0] + .008, b[1] + .012, z + .05), t, .002) for z in (.28, h - .30)]
    m = s["tap"]; x = 0; z = 1.10; g.block((x - .13, -.045, z - .018), (x + .13, -.008, z + .018), m, .008); [g.tube([(x + e * .13, -.027, z), (x + e * .175, -.027, z)], .019, m, n=32) for e in (-1, 1)]; g.tube([(x, -.03, z + .015), (x, -.045, z + .10), (x, -.045, 2.12), (x, -.06, 2.16), (x, -.36, 2.16), (x, -.38, 2.145), (x, -.38, 2.11)], .009, m, soft=2)
    if head == "round": g.lathe([(.012, .012), (.02, .006), (.124, .004), (.125, 0), (.124, -.004), (.0005, -.004)], m, at=(x, -.38, 2.105))
    else: g.block((x - .125, -.505, 2.10), (x + .125, -.255, 2.108), m, .002)
    g.tube([(x + .10, -.05, 1.28), (x + .10, -.05, 1.50)], .012, m); g.lathe([(.010, 0), (.012, .01), (.052, .016), (.054, .022), (.05, .026), (.0005, .026)], m, at=(x + .10, -.055, 1.51)).rotation_euler = (1.15, 0, 0); c = np.linspace(0, 1, 26); g.tube(np.c_[x + .10 - .06 * np.sin(c * math.pi) - .1 * c, -.055 - .035 * np.sin(c * math.pi), 1.28 - .62 * np.sin(c * math.pi) ** .9 * (1 - .28 * c) - .18 * c], .0062, m, n=10)


def tub(g, o, s, h=.56, rim=.035, deep=.42, skirt=None):
    """a bath with any outline (points round its middle): shell with a soft rim, apron down to the floor"""
    o = np.asarray(o); w = np.ptp(o, axis=0); k = lambda a: 1 - 2 * a / w; R = [ring(o, 0, k(.012)), ring(o, h - .03, k(.006)), ring(o, h - .012, 1.0), ring(o, h - .003, k(.002)), ring(o, h, k(.010)), ring(o, h, k(rim - .008)), ring(o, h - .006, k(rim)), ring(o, h - .08, k(rim + .012)), ring(o, h - deep * .6, k(rim + .05)), ring(o, h - deep * .92, k(rim + .10)), ring(o, h - deep, k(rim + .19)), ring(o, h - deep - .002, .15)]; g.loft(R, dict(kind="ceramic", gloss=.88), caps=(False, True), smooth=60); g.lathe([(.0005, 0), (.03, 0), (.031, .003), (.0005, .004)], s["tap"], at=(0, 0, h - deep + .001)); y = o[:, 1].max() * (1 - 2 * (rim + .02) / w[1]); q = g.lathe([(.0005, .0), (.032, .0), (.034, .004), (.0005, .006)], s["tap"], at=(.10, y - .004, h - .13), n=36); q.rotation_euler = (math.radians(82), 0, 0)


def filler(g, x, y, z, s):
    """a bath mixer on the wall with its spout and hand shower"""
    m = s["tap"]; g.block((x - .12, y - .05, z - .02), (x + .12, y - .012, z + .02), m, .008); [g.tube([(x + e * .12, y - .031, z), (x + e * .165, y - .031, z)], .018, m, n=28) for e in (-1, 1)]; g.tube([(x, y - .03, z - .01), (x, y - .10, z - .015), (x, y - .17, z - .03), (x, y - .175, z - .05)], .012, m, soft=2); g.block((x + .20, y - .04, z + .03), (x + .235, y, z + .07), m, .004); g.tube([(x + .217, y - .045, z + .02), (x + .217, y - .055, z + .12), (x + .217, y - .09, z + .20)], .011, m, soft=1); c = np.linspace(0, 1, 22); g.tube(np.c_[x + .217 - .19 * c, y - .045 - .03 * np.sin(c * math.pi), z + .02 - .30 * np.sin(c * math.pi) * (1 - .15 * c) - .03 * c], .006, m, n=10)


def bottles(g, at, s, seed=0, kinds=("pump", "jar", "low")):
    """a small still life for a basin top: a pump bottle, a jar with a lid, a dish with soap"""
    r = np.random.default_rng(seed); x, y, z = at; tones = s.get("bottles", ["#7a4a22", "#e9e4d8", "#2b2b2a"])
    for i, k in enumerate(kinds):
        p = (x + i * (.105 if len(kinds) > 1 else 0), y + (.012, -.018, .015)[i % 3], z)
        if k == "pump": a = .033; m = dict(kind="tinted", colour=tones[0]); g.lathe([(a - .003, 0), (a, .003), (a, .125), (a - .006, .137), (.013, .145), (.013, .155)], m, at=p); g.lathe([(.015, .150), (.015, .168), (.005, .170), (.005, .19)], BLACK, at=p); g.tube([(p[0], p[1], z + .19), (p[0], p[1] - .036, z + .192), (p[0], p[1] - .040, z + .186)], .0048, BLACK); g.block((p[0] - .011, p[1] - .02, z + .186), (p[0] + .011, p[1] + .012, z + .196), BLACK, .003); g.sheet(np.array([[(p[0] + (a + .0004) * math.sin(t), p[1] - (a + .0004) * math.cos(t), z + q) for t in np.linspace(-.9, .9, 14)] for q in (.03, .095)]), np.zeros((2, 14, 2)), dict(kind="lacquer", colour="#f1ede2", gloss=.15))
        elif k == "jar": g.lathe([(.036, 0), (.038, .003), (.038, .07), (.036, .073)], dict(kind="ceramic", colour=tones[1]), at=p); g.lathe([(.039, .073), (.039, .083), (.037, .086), (.0005, .086)], s["wood"], at=p)
        elif k == "low": g.lathe([(.05, 0), (.06, .006), (.064, .014), (.060, .014), (.05, .008), (.0005, .007)], dict(kind="ceramic", colour=tones[1]), at=p); g.loft([ring(q[:, :2] * .5, q[0, 2] * .7 + .008) for q in pebble(outline(.15, .09, .03, 5), 0, .035, .012)], dict(kind="wax", colour="#e7dcc4"), at=p)
        elif k == "tall": g.lathe([(.026, 0), (.028, .003), (.028, .16), (.024, .168), (.012, .172)], dict(kind="lacquer", colour=tones[2], gloss=.3), at=p); g.lathe([(.014, .172), (.014, .198), (.0005, .2)], BLACK, at=p)


def ladder(g, w, h, s, bars=9):
    """a heated towel rail on the wall"""
    m = s["tap"]; [g.tube([(x, -.055, .12), (x, -.055, h)], .014, m) for x in (-w / 2, w / 2)]; [g.tube([(-w / 2, -.055, z), (w / 2, -.055, z)], .009, m) for z in np.r_[np.linspace(.2, h * .55, bars // 2 + 1), np.linspace(h * .66, h - .05, bars // 2)]]; [g.tube([(x, -.055, z), (x, 0, z)], .008, m) for x in (-w / 2, w / 2) for z in (.25, h - .12)]


# ------------------------------------------------------------------ kitchens, wardrobes
def fronts(g, x0, x1, z0, z1, y, s, n=1, how="slab", mat="front", pull="bar", row=1):
    """doors or drawers with 3 mm joints. how: slab, frame (a 6 cm frame round a sunken field), flute"""
    L = (x1 - x0) / n; H = (z1 - z0) / row
    for i in range(n):
        for j in range(row):
            a, b, c, d = x0 + i * L + .0015, x0 + (i + 1) * L - .0015, z0 + j * H + .0015, z0 + (j + 1) * H - .0015; m = s[mat]
            if how == "frame" and b - a > .16 and d - c > .16: f = .058; [g.block(p, q, m, .0012) for p, q in (((a, y - .021, c), (a + f, y, d)), ((b - f, y - .021, c), (b, y, d)), ((a + f, y - .021, c), (b - f, y, c + f)), ((a + f, y - .021, d - f), (b - f, y, d)))]; g.block((a + f - .002, y - .012, c + f - .002), (b - f + .002, y - .001, d - f + .002), m, 0)
            elif how == "flute": k = max(2, int((b - a) / .024)); g.block((a, y - .010, c), (b, y, d), m, .001); [g.lathe([(.0105, 0), (.0105, d - c)], m, at=(a + (q + .5) * (b - a) / k, y - .010, c), n=12) for q in range(k)]
            else: g.block((a, y - .020, c), (b, y, d), m, .0015, grain=2)
            if pull == "bar":
                if row > 1 or d - c < .4: g.tube([((a + b) / 2 - min(.09, (b - a) * .3), y - .052, d - .045), ((a + b) / 2 + min(.09, (b - a) * .3), y - .052, d - .045)], .005, s["metal"], n=12); [g.tube([((a + b) / 2 + e * min(.07, (b - a) * .24), y - .052, d - .045), ((a + b) / 2 + e * min(.07, (b - a) * .24), y - .018, d - .045)], .004, s["metal"], n=10) for e in (-1, 1)]
                else: x = b - .04 if i % 2 == 0 and n > 1 or n == 1 else a + .04; zz = (c + .75, c + .93) if d - c > 1.3 else (d - .22, d - .05) if z0 < .5 else (c + .05, c + .22); g.tube([(x, y - .052, zz[0]), (x, y - .052, zz[1])], .005, s["metal"], n=12); [g.tube([(x, y - .052, q), (x, y - .018, q)], .004, s["metal"], n=10) for q in (zz[0] + .02, zz[1] - .02)]
            elif pull == "knob": x = b - .032 if i % 2 == 0 else a + .032; g.lathe([(.006, 0), (.006, .012), (.013, .016), (.014, .022), (.0005, .027)], s["metal"], at=(x if row == 1 else (a + b) / 2, y - .02, (d - .06 if z0 < .5 else c + .06) if row == 1 else (c + d) / 2), n=24).rotation_euler = (math.pi / 2, 0, 0)


def sconce(g, s, how="tube", kelvin=2800, on=True, watt=5):
    """a wall lamp: a short tube that lights up and down, or a glass globe on an arm. Back at y = 0, its middle at z = 0"""
    from .things import LUX, bulb
    import bpy
    m = s.get("sconce", s["metal"])
    if how == "globe": g.lathe([(.045, 0), (.045, .012), (.02, .016)], m, n=36).rotation_euler = (math.pi / 2, 0, 0); g.tube([(0, -.01, 0), (0, -.09, 0), (0, -.095, .02)], .008, m, soft=1); r = .06; g.lathe([(max(r * math.sin(a), .001), .02 + r - r * math.cos(a)) for a in np.linspace(.3, math.pi - .001, 30)], dict(kind="glow", kelvin=kelvin, strength=.42), at=(0, -.095, 0)).visible_shadow = False; L = ((0, -.095, .08),)
    else: g.block((-.03, -.03, -.05), (.03, 0, .05), m, .003); g.lathe([(.034, -.085), (.036, -.085), (.036, .085), (.034, .085), (.034, -.085)], m, at=(0, -.066, 0), n=36); [g.lathe([(.0005, z), (.033, z)], dict(kind="glow", kelvin=kelvin, strength=2.2), at=(0, -.066, 0)) for z in (-.07, .07)]; L = ((0, -.066, -.09), (0, -.066, .09))
    for k, q in enumerate(L):
        l = bpy.data.lights.new(g.name + " light", "POINT" if how == "globe" else "SPOT"); l.energy = watt * LUX * (1 if how == "globe" else 3); l.shadow_soft_size = .03; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = q; o["lamp"] = watt; g.obs.append(o)
        if how != "globe": l.spot_size = math.radians(80); l.spot_blend = .8; o.rotation_euler = (0 if k == 0 else math.pi, 0, 0)
