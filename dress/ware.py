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


def wc(g, s, plate="chrome", sides=(1, -1)):
    """wall-hung bowl with a slim soft-close seat, flush plate, paper roll with its loose end, brush"""
    w, l = .36, .53; o = dee(w, l); c = lambda k, dy=0.0: np.c_[o[:, 0] * k, o[:, 1] * (k * .5 + .5) + dy]
    R = [ring(c(.42), .115), ring(c(.52), .12), ring(c(.70), .16), ring(c(.86), .22), ring(c(.96), .29), ring(c(1.0), .345), ring(c(1.0), .388), ring(c(.99), .393)]; g.loft(R, CER)
    for z0, z1, k in ((.3955, .409, .995), (.411, .430, 1.0)): q = dee(w * k, l * k * .985); g.loft([ring(q, z0, .985), ring(q, z0 + .003), ring(q, z1 - .006), ring(q, z1 - .002, .985), ring(q, z1, .955)], dict(kind="ceramic", gloss=.86))
    [g.lathe([(.0005, -.021), (.0095, -.020), (.0095, .020), (.0005, .021)], CER, at=(x, -.012, .4185), n=20).__setattr__("rotation_euler", (0, math.pi / 2, 0)) for x in (-.09, .09)]          # two short hinges that lie behind the lid
    g.block((-.123, -.010, .96), (.123, 0, 1.124), s[plate], .003); [g.block((x - .052, -.0135, .985), (x + .052, -.009, 1.10), s[plate], .002) for x in (-.057, .057)]
    if sides:                                                  # paper on the first free side
        x = .36 * sides[0]; e_ = sides[0]; g.tube([(x, 0, .72), (x, -.05, .72)], .008, s["tap"]); g.tube([(x, -.05, .72), (x - .14 * e_, -.05, .72)], .006, s["tap"]); g.lathe([(.022, -.012), (.022, .0)], s["tap"], at=(x, -.001, .72)).rotation_euler = (math.pi / 2, 0, 0)
        pap = dict(kind="cloth", tex="hessian_230", dye="#fbfaf7", sheen=.1, relief=.25); r = g.lathe([(.020, -.05), (.054, -.05), (.055, -.048), (.055, .048), (.054, .05), (.020, .05)], pap, n=48); r.rotation_euler = (0, math.pi / 2, 0); x -= .15 * (e_ < 0) - .30 * (e_ < 0); r.location = (x - .075, -.05, .72 - .036); t = np.linspace(0, 1, 14); X = np.array([[(x - .125 + .10 * u, -.05 - .055 - .003 * math.sin(3 * v), .684 - .10 * v + .002 * math.sin(9 * u) * v) for u in np.linspace(0, 1, 8)] for v in t]); g.sheet(X, np.dstack([X[..., 0], X[..., 2]]), pap)
    if len(sides) > 1: q = -.33 * sides[0]; g.lathe([(.045, 0), (.046, .004), (.046, .20), (.044, .205), (.018, .207)], s["tap"], at=(q, -.09, 0)); g.tube([(q, -.09, .2), (q, -.09, .38)], .006, s["tap"])


def basin(g, at, w=.44, d=.36, h=.115, mat=None, p=3.2, wall=.007):
    """a thin-walled bowl that stands on the top"""
    o = outline(w, d, n=10, p=p); m = mat or CER; k = [(.62, 0), (.70, .003), (.80, .02), (.90, .055), (.97, .092), (1.0, h - .002), (.997, h)]; i = 1 - 2 * wall / w; R = [ring(o, z, a) for a, z in k] + [ring(o, h, i), ring(o, h - .004, i - .004)] + [ring(o, z + wall, a * i) for a, z in k[::-1][2:]] + [ring(o, wall * 1.2, .3)]; g.loft(R, m, at=at, smooth=50); g.lathe([(.0005, .0), (.021, .0), (.022, .002), (.0005, .0035)], g.tapmat if hasattr(g, "tapmat") else CER, at=(at[0], at[1], at[2] + wall * 1.25))


def tap(g, at, s, how="deck", high=.28, reach=.15):
    """mixer: `deck` beside a bowl, `wall` out of the splashback, `low` on a basin, `bridge` the old kind; in a kitchen `arc` (a slim swan neck) or `ell` (a slim post with a level arm): reach = to the middle of the sink"""
    m = s["tap"]; x, y, z = at
    if how in ("arc", "ell"):
        r = .0112; R = min(reach / 2, high * .42) if how == "arc" else .022; t = np.linspace(0, math.pi if how == "arc" else math.pi / 2, 26 if how == "arc" else 8); top = high - R; P = [(x, y, z + .004), (x, y, z + top * .5)] + [(x, y - R + R * math.cos(a), z + top + R * math.sin(a)) for a in t]
        if how == "arc": P = [(px, y + (py - y) * reach / (2 * R), pz) for px, py, pz in P] + [(x, y - reach, z + top - .035)]; end = z + top - .035
        else: P += [(x, y - reach + .016, z + high), (x, y - reach + .006, z + high - .002), (x, y - reach, z + high - .009), (x, y - reach, z + high - .03)]; end = z + high - .03
        g.tube(P, r, m, n=28); g.lathe([(r * .7, -.018), (r + .0012, -.018), (r + .0018, -.016), (r + .0018, .012), (r, .014)], m, at=(x, y - reach, end), n=32, caps=False); g.lathe([(.0005, 0), (r * .78, 0)], dict(kind="lacquer", colour="#2a2b2b", gloss=.3), at=(x, y - reach, end - .0165), n=24)          # the outlet: a ring with its dark sieve
        g.lathe([(.0255, 0), (.0255, .0035), (.0245, .005), (.0175, .0055), (.0175, .082), (.0165, .084), (r, .0845)], m, at=(x, y, z), n=48); g.tube([(x + .012, y, z + .050), (x + .040, y, z + .050)], .0125, m, n=32); g.lathe([(.0125, 0), (.0118, .0015), (.0005, .002)], m, at=(x + .040, y, z + .050), n=32).rotation_euler = (0, math.pi / 2, 0); g.tube([(x + .033, y, z + .055), (x + .037, y - .004, z + .085), (x + .046, y - .010, z + .128)], .0042, m, n=16, soft=1); return
    if how == "bridge":                                        # the old kind: two valves with cross handles, a high arched spout between them
        for e in (-1, 1): q = x + e * .09; g.lathe([(.027, 0), (.027, .005), (.017, .010), (.014, .045), (.018, .052), (.018, .066), (.010, .072), (.008, .088), (.0005, .092)], m, at=(q, y, z), n=36); [g.tube([(q - .034 * c, y - .034 * b, z + .080), (q + .034 * c, y + .034 * b, z + .080)], np.array([.0068, .0042]) if False else .0048, m, n=12) for c, b in ((1, 0), (0, 1))]; [g.lathe([(.0005, -.007), (.006, -.003), (.007, 0), (.006, .003), (.0005, .007)], m, at=(q + .036 * c, y + .036 * b, z + .080), n=16) for c, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        h = min(high, .24); g.tube([(x - .09, y, z + .032), (x + .09, y, z + .032)], .0085, m); g.tube([(x, y, z + .032), (x, y, z + h * .62)] + [(x, y - reach / 2 + reach / 2 * math.cos(a), z + h * .62 + reach / 2 * math.sin(a)) for a in np.linspace(.15, math.pi, 14)] + [(x, y - reach, z + h * .62 - .03)], .0098, m, n=20); g.lathe([(.013, 0), (.013, .014), (.0098, .018)], m, at=(x, y - reach, z + h * .62 - .035), n=24); g.lathe([(.0005, .0175), (.0105, .018), (.0138, .022), (.0142, .042), (.0125, .046), (.0125, .050), (.0098, .052)], m, at=(x, y, z), n=32)          # the spout grows out of a boss on the bridge, there is no third hole
    elif how == "wall":
        [g.lathe([(.028, 0), (.028, .006), (.024, .008)], m, at=(x + a, y, z), n=40).__setattr__("rotation_euler", (math.pi / 2, 0, 0)) for a in (0, .11)]; g.tube([(x, y, z), (x, y - reach * .92, z), (x, y - reach, z - .003), (x, y - reach, z - .022)], .0105, m, soft=1); g.tube([(x + .11, y, z), (x + .11, y - .05, z)], .015, m, n=28); g.tube([(x + .11, y - .045, z), (x + .11, y - .052, z + .075)], .0045, m)
    else:
        h = high if how == "deck" else .13; g.lathe([(.026, 0), (.026, .004), (.019, .006), (.0185, h - .0165), (.0178, h - .0155), (.0155, h - .0155), (.0155, h - .012)], m, at=at, n=40); g.tube([(x, y, z + h - .035), (x, y - reach * .5, z + h - .03), (x, y - reach, z + h - .035), (x, y - reach, z + h - .052)], .010, m, soft=2); g.lathe([(.0185, 0), (.0185, .03), (.017, .033), (.0005, .033)], m, at=(x, y, z + h - .013), n=40); g.tube([(x + .015, y, z + h + .008), (x + .075, y - .004, z + h + .016)], .0045, m)


def vanity(g, w, d, s, bowls=(0.0,), top=.80, front="front", how="drawers", tap_="deck", bowl_mat=None, thick=.035, fluted=False, open_=0.0, up=.14, back=None, style="slab", pull="none", niche=False):
    """a hanging cabinet with a stone top and bowls on it. open_: width of an open shelf at the right end for towels; up: splashback height; niche: it runs from wall to wall, the body as wide as the top"""
    e = .001 if niche else .004; g.tapmat = s["tap"]; z1 = top - thick; z0 = z1 - .42; X = w / 2; g.block((-X, -d, z1), (X, -.001, top), s["stone"], .003); body = s["wood"] if s.get("body") is None else s["body"]
    if up: g.block((-X, -.015, top), (X, -.001, top + up), s["stone"], .002)
    c = X - open_ - (e if niche and not open_ else 0); g.block((-X + e, -d + .025, z0), (c, -.002, z1 - .001), body, .001)
    if open_: g.block((c, -d + .012, z0), (X - .004, -.002, z0 + .018), body); g.block((X - .022, -d + .012, z0), (X - .004, -.002, z1 - .001), body); g.block((c, -.02, z0), (X - .004, -.002, z1 - .001), body); rolls(g, (c + open_ / 2 - .009, -d / 2, z0 + .018), open_ - .05, s, n=3)
    n = max(1, round((c + X) / .62)); L = (c + X - e) / n
    for i in range(n):
        a = -X + e + i * L
        for k, (p, q) in enumerate(((z0, (z0 + z1) / 2 - .0015), ((z0 + z1) / 2 + .0015, z1 - .012)) if how == "drawers" else ((z0, z1 - .012),)):
            if fluted:
                m = int((L - .003) / .022); [g.lathe([(.0095, 0), (.0095, q - p)], s[front], at=(a + .0015 + (j + .5) * (L - .003) / m, -d + .024, p), n=14, along=True) for j in range(m)]; g.block((a + .0015, -d + .018, p), (a + L - .0015, -d + .026, q), s[front], .001)
            elif style != "slab": k == 0 and fronts(g, a, a + L, z0, z1 - .012, -d + .024, s, how=style, mat=front, pull=pull, row=2 if how == "drawers" else 1)          # a drawer has its knob in the middle
            else: g.block((a + .0015, -d + .004, p), (a + L - .0015, -d + .024, q), s[front], .0015, grain=0)
    for b in bowls:                                            # the bowl fits the top: 25 mm clear of the strip behind it, 4 cm at both sides
        bw, bd = min(.44, w - .08), min(.36, d - .05); basin(g, (b, max(-d * .54, -d + .012 + bd / 2) if d < .42 else -d * .54, top), bw, bd, mat=bowl_mat)
        if tap_ == "wall": tap(g, (b - .055, -.016 if up else 0, top + .235), s, "wall", reach=.19)
        else: tap(g, (b, -.075, top), s, tap_, .27, .15)


def mirror(g, w, h, s, shape="round", frame="wood", at=(0, 0, 1.5), t=.022):
    """at = its middle"""
    x, y, z = at; o = outline(w, h, n=24, p=2) if shape == "round" else _arch(w, h) if shape == "arch" else outline(w, h, .004 if shape == "square" else .07, 8); n = len(o); up = lambda q, yy: np.c_[x + q[:, 0], np.full(n, yy), z + q[:, 1]]; k = 1 - 2 * t / np.array([w, h]); f = s[frame] if frame else None
    if f: g.loft([up(o, -.001), up(o, -.026), up(o * (1 - .004), -.028), up(o * k, -.028), up(o * k, -.014)], f, caps=(False, False), smooth=40)
    q = o * (k if f else 1.0); g.add(up(q, -.015), [list(range(n))[::-1]], dict(kind="mirror"), smooth=0)
    if not f: g.loft([up(q, -.001), up(q, -.0149)], dict(kind="lacquer", colour="#c9cfce", gloss=.8), caps=(False, False))


def _arch(w, h, n=40): t = np.linspace(0, math.pi, n); r = w / 2; return np.vstack([np.c_[r * np.cos(t), h / 2 - r + r * np.sin(t)], [[-r, -h / 2]], [[r, -h / 2]]])


def towel(g, at, w=.42, drop=.62, s=None, back=.42, mat="towel", seed=0, thick=.0075, bar=.0085, folds=None):
    """a towel folded lengthwise and hung over a round bar at `at` (its middle, the wall behind): the layers show at both sides and at the lower edge, a woven band before the hem, pile of small loops where it is terry"""
    from . import stuff
    r = np.random.default_rng(seed); p = r.uniform(0, 6.28, 8); k = getattr(g, "bars", None); x, y, z = min(k, key=lambda q: abs(q[2] - at[2])) if k else at; w = min(w, getattr(g, "clear", w)); terry = "terry" in str(s[mat].get("tex")); n = folds or (3 if terry else 2); t = thick * (1.12 if terry else 1.5); th = thick if terry else .0016; b = .5 * t; W = w - 2 * b
    q = []                                                      # across: from the layer on the bar out to the one we see, folded over like a letter
    for i in range(n):
        m = 60 if i == n - 1 else 16; a = np.linspace(-1, 1, m) * (-1) ** (n - 1 - i); a = a * (1 if i else .93); q += [(a_ * W / 2, i * t) for a_ in a]
        if i < n - 1: e = np.sign(a[-1]); q += [(e * (W / 2 + b * math.sin(f)), i * t + b * (1 - math.cos(f))) for f in np.linspace(0, math.pi, 9)[1:-1]]
    q = np.array(q); A = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; way = -1 if r.random() < .5 else 1; q[:, 0] *= way; R = bar + th / 2 + .0006 + q[:, 1]; X, D = [], []; arc = np.linspace(0, math.pi, 13)
    for v in np.r_[-np.linspace(back, 0, 22)[:-1], arc * 1e-3 + 5, np.linspace(0, drop, 60)[1:]]:
        u = q[:, 0]; o = q[:, 1]
        if v < 0: f = -v / drop; X.append(np.c_[x + u, y + R + .002 * f * np.sin(9 * u / w + p[0]), np.full(len(u), z + v) + o * 1.2]); D.append(np.c_[A, np.full(len(u), v)])
        elif v >= 5: a = (v - 5) * 1e3; X.append(np.c_[x + u, y + R * np.cos(a), z + R * np.sin(a)]); D.append(np.c_[A, R * a])
        else:
            f = v / drop; lay = 1 + .7 * o / max(o.max(), 1e-6); X.append(np.c_[x + u * (1 - .035 * math.sin(math.pi * min(1, f * 1.3)) + .012 * f) + .005 * math.sin(4 * f + p[1]) * f, y - R - lay * (.0035 * f + .0065 * f * np.sin(7.5 * u / w + p[2] + 1.2 * f) + .0035 * f * np.sin(15 * u / w + p[3] - f) + .003 * math.sin(math.pi * f)), z - v + o * 1.2 + .0035 * f * np.sin(5 * u / w + p[4])]); D.append(np.c_[A, np.full(len(u), v + R.max() * math.pi)])
    X, D = np.array(X), np.array(D); band = lambda v: (v > drop - .105) & (v < drop - .060)
    o = g.sheet(X, D, s[mat], smooth=80); flat_ = dict(s[mat], tex="rough_linen", relief=.6, depth=.6, scale=.6); o.data.materials.append(stuff.make(s.get("hem", flat_))); c = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", c); F = np.array([list(f.vertices) for f in o.data.polygons]); V = D.reshape(-1, 2)[F].mean(1)[:, 1] - R.max() * math.pi; hem = band(V) | (V > drop - .012) if terry else V > drop - .012; o.data.polygons.foreach_set("material_index", hem.astype(np.int32))
    m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = th; m.offset = 0; m = o.modifiers.new("b", "BEVEL"); m.width = min(.0022, th * .4); m.segments = 2; m.limit_method = "ANGLE"
    if terry: loops(g, X, D, s[mat], lambda uv: band(uv[:, 1] - R.max() * math.pi) | (uv[:, 1] - R.max() * math.pi > drop - .012), th / 2, seed, side=way * (-1) ** (n - 1) * -1)
    return o


def loops(g, X, D, mat, none, off, seed=0, step=.0018, high=.0022, side=1):
    """the pile of terry: some ten thousand small loops on the outer side of a sheet of points, standing off it. none: pattern places without pile"""
    from . import stuff
    from .garden import _raw, scatter
    import bpy
    r = np.random.default_rng(seed); a, b = X[:-1, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, :-1]; N = np.cross(a, b); S = np.linalg.norm(N, axis=-1); N = N / np.maximum(S, 1e-12)[..., None] * side; k = np.floor(S / step ** 2 + r.random(S.shape)).astype(int); i, j = np.nonzero(k > 0); i, j = np.repeat(i, k[i, j]), np.repeat(j, k[i, j]); c = np.arange(len(i)) - np.repeat(np.r_[0, np.cumsum(k[k > 0])[:-1]], k[k > 0]); o_ = r.random((2, *S.shape)); u, v = ((o_[0][i, j] + c * .75487766) % 1)[:, None], ((o_[1][i, j] + c * .56984029) % 1)[:, None]; mix = lambda M: M[i, j] * (1 - u) * (1 - v) + M[i, j + 1] * u * (1 - v) + M[i + 1, j] * (1 - u) * v + M[i + 1, j + 1] * u * v
    P, U, n = mix(X), mix(D), N[i, j]; m = ~none(U); P, n = P[m] + n[m] * off, n[m]; tilt = np.arccos(np.clip(n[:, 2], -1, 1)); turn = np.arctan2(n[:, 0], -n[:, 1]); q = stuff.make(dict(kind="yarn", colour=mat.get("dye", mat.get("colour", "#e8e2d6")))); kinds = []
    for h in range(3):
        V, F = [], []; w = high * .36 * (1 + .2 * h); c = np.linspace(0, math.pi, 6)
        for f in c: d = np.array([math.cos(f) * w, .3 * w * math.sin(f) * (h - 1), high * math.sin(f) ** .8]); V += [d + [0, .00055, 0], d + [math.cos(f) * .00055, 0, .0005 * math.sin(f)], d - [0, .00055, 0], d - [math.cos(f) * .00055, 0, .0005 * math.sin(f)]]
        F = [(e * 4 + l, e * 4 + (l + 1) % 4, e * 4 + 4 + (l + 1) % 4, e * 4 + 4 + l) for e in range(5) for l in range(4)]; R_ = r.uniform(0, 6.28); V = [(v[0] * math.cos(R_) - v[1] * math.sin(R_), v[0] * math.sin(R_) + v[1] * math.cos(R_), v[2]) for v in V]; z = _raw(f"terry {h}", V, F, [q], smooth=True); kinds.append(z.data); bpy.data.objects.remove(z)
    g.take([scatter(f"{g.name} terry {len(bpy.data.objects)}", kinds, np.c_[P, turn, r.uniform(.8, 1.2, len(P)), tilt + r.normal(0, .25, len(P)), r.integers(0, 3, len(P))], g.col)])


def rolls(g, at, w, s, n=3, r=.05, l=.32, mat="towel"):
    """rolled towels lying side by side: folded double and rolled up, the spiral seen from the front, the loose end below, a little flat where they lie"""
    n = max(1, min(n, int(w / (2 * r)))); terry = "terry" in str(s[mat].get("tex"))
    for i in range(n):
        z = np.random.default_rng(31 * i + round(r * 1000)); p = z.uniform(0, 6.28, 6); x = at[0] - (n - 1) * r * 1.02 + 2 * r * 1.02 * i; turns = 2.7 + .4 * z.random(); a = np.linspace(0, 2 * math.pi * turns, 150); th = (r - .006) / turns; Y = np.linspace(-l / 2, l / 2, 26); X, D = [], []; p[2] = -1.75 - a[-1]; b = .0045 + (r - .5 * th - .0035) * a / a[-1]; A = np.r_[0, np.cumsum(np.hypot(np.diff(b * np.cos(a)), np.diff(b * np.sin(a))))]
        for y in Y: e = b * (1 + .025 * np.sin(2 * a + p[0] + 5 * y) + .02 * np.sin(3 * a + 9 * y + p[1])); c, d = e * np.cos(a + p[2]), e * np.sin(a + p[2]); d = np.where(d < 0, d * .93, d); f = .004 * np.sin(a * .5 + p[3]) * (1 if y > 0 else -1); X.append(np.c_[x + c, at[1] + y + f * (abs(y) > l / 2 - .03), at[2] + r * .93 + d]); D.append(np.c_[A, np.full(len(a), y)])
        X, D = np.array(X), np.array(D); o = g.sheet(X, D, s[mat]); m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = th * .92; m.offset = 0; m = o.modifiers.new("b", "BEVEL"); m.width = th * .25; m.segments = 2; m.limit_method = "ANGLE"
        if terry:
            for e in (0, -1): c = X[e] - [x, 0, at[2] + r * .93]; k = 1 + np.array([-.42, .42])[:, None, None] * th / np.maximum(np.linalg.norm(c[:, ::2], axis=1), .004)[None, :, None]; E = np.where([True, False, True], c[None] * k, c[None]) + [x, 0, at[2] + r * .93]; loops(g, E, np.zeros((2, len(a), 2)), s[mat], lambda uv: np.zeros(len(uv), bool), .0005, i + 7, side=1 if e else -1)
            q = X[:, -56:]
            loops(g, q, D[:, -56:], s[mat], lambda uv: np.zeros(len(uv), bool), th * .45, i, side=-1)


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
    g.tube([(x + .10, -.05, 1.28), (x + .10, -.05, 1.50)], .012, m); g.tube([(x, -.045, 1.43), (x + .082, -.0495, 1.43)], .007, m, n=14); g.lathe([(.0125, -.017), (.0185, -.016), (.0185, .016), (.0125, .017)], m, at=(x + .10, -.05, 1.43), n=28); g.lathe([(.0095, -.014), (.0150, -.013), (.0150, .013), (.0095, .014)], m, at=(x, -.045, 1.43), n=24)          # its holder slides on the riser
    g.lathe([(.010, 0), (.012, .01), (.052, .016), (.054, .022), (.05, .026), (.0005, .026)], m, at=(x + .10, -.055, 1.51)).rotation_euler = (1.15, 0, 0); c = np.linspace(0, 1, 26); g.tube(np.c_[x + .10 - .06 * np.sin(c * math.pi) - .1 * c, -.055 - .035 * np.sin(c * math.pi), 1.28 - .62 * np.sin(c * math.pi) ** .9 * (1 - .28 * c) - .18 * c], .0062, m, n=10)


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
    m = s["tap"]; r = .0135; y = -.062; low = .16; dome = [(r * math.cos(a), r * .55 * math.sin(a)) for a in np.linspace(0, math.pi / 2 - .02, 7)]
    for x in (-w / 2, w / 2):
        g.lathe([(max(a, .0005), low - b) for a, b in dome[::-1]] + [(max(a, .0005), h + b) for a, b in dome], m, at=(x, y, 0), n=36, smooth=50)          # closed round ends
        for z in (low + .10, h - .12): g.tube([(x, y, z), (x, -.004, z)], .0075, m, n=20); g.lathe([(.0205, 0), (.0205, .005), (.0185, .0075), (.0085, .0085)], m, at=(x, -.0005, z), n=36).rotation_euler = (math.pi / 2, 0, 0)          # an arm to the wall with its plate
    Z = np.r_[np.linspace(low + .06, h * .55, bars // 2 + 1), np.linspace(h * .66, h - .05, bars // 2)]; [g.tube([(-w / 2 + .002, y, z), (w / 2 - .002, y, z)], .0085, m, n=20) for z in Z]; g.bars = [(0, y, float(z)) for z in Z]; g.clear = w - .13          # towels hang over one of these, free of the uprights
    x = w / 2; g.tube([(x, y, low - .004), (x, y, low - .045), (x, y + .012, low - .058), (x, -.004, low - .058)], .009, m, n=20, soft=1); g.lathe([(.0205, 0), (.0205, .005), (.0185, .0075), (.0095, .0085)], m, at=(x, -.0005, low - .058), n=36).rotation_euler = (math.pi / 2, 0, 0); g.lathe([(.0135, 0), (.0165, .002), (.0165, .030), (.0145, .033), (.0005, .0335)], m, at=(x, y - .006, low - .044), n=36).rotation_euler = (math.pi / 2, 0, 0)          # and the valve below


# ------------------------------------------------------------------ kitchens, wardrobes
def fronts(g, x0, x1, z0, z1, y, s, n=1, how="slab", mat="front", pull="bar", row=1):
    """doors or drawers with 3 mm joints. how: slab, frame (a 6 cm frame round a sunken field), flute"""
    L = (x1 - x0) / n; H = (z1 - z0) / row
    for i in range(n):
        for j in range(row):
            a, b, c, d = x0 + i * L + .0015, x0 + (i + 1) * L - .0015, z0 + j * H + .0015, z0 + (j + 1) * H - .0015; m = s[mat]
            if how == "frame" and b - a > .16 and d - c > .16: f = .058; [g.block(p, q, m, .0012) for p, q in (((a, y - .021, c), (a + f, y, d)), ((b - f, y - .021, c), (b, y, d)), ((a + f, y - .021, c), (b - f, y, c + f)), ((a + f, y - .021, d - f), (b - f, y, d)))]; g.block((a + f - .002, y - .012, c + f - .002), (b - f + .002, y - .001, d - f + .002), m, 0)
            elif how == "flute": k = max(2, int((b - a) / .024)); g.block((a, y - .010, c), (b, y, d), m, .001); [g.lathe([(.0105, 0), (.0105, d - c)], m, at=(a + (q + .5) * (b - a) / k, y - .010, c), n=12, along=True) for q in range(k)]
            else: g.block((a, y - .020, c), (b, y, d), m, .0015, grain=2)
            if pull == "bar":
                if row > 1 or d - c < .4: g.tube([((a + b) / 2 - min(.09, (b - a) * .3), y - .052, d - .045), ((a + b) / 2 + min(.09, (b - a) * .3), y - .052, d - .045)], .005, s["metal"], n=12); [g.tube([((a + b) / 2 + e * min(.07, (b - a) * .24), y - .052, d - .045), ((a + b) / 2 + e * min(.07, (b - a) * .24), y - .018, d - .045)], .004, s["metal"], n=10) for e in (-1, 1)]
                else: x = b - .04 if i % 2 == 0 and n > 1 or n == 1 else a + .04; zz = (c + .75, c + .93) if d - c > 1.3 else (d - .22, d - .05) if z0 < .5 else (c + .05, c + .22); g.tube([(x, y - .052, zz[0]), (x, y - .052, zz[1])], .005, s["metal"], n=12); [g.tube([(x, y - .052, q), (x, y - .018, q)], .004, s["metal"], n=10) for q in (zz[0] + .02, zz[1] - .02)]
            elif pull == "knob": x = b - .032 if i % 2 == 0 else a + .032; g.lathe([(.006, 0), (.006, .012), (.013, .016), (.014, .022), (.0005, .027)], s["metal"], at=(x if row == 1 else (a + b) / 2, y - .02, (d - .06 if z0 < .5 else c + .06) if row == 1 else (c + d) / 2), n=24).rotation_euler = (math.pi / 2, 0, 0)


def sconce(g, s, how="tube", kelvin=2800, on=True, watt=None):
    """a wall lamp: a short tube that lights up and down, or a glass globe on an arm. Back at y = 0, its middle at z = 0"""
    from .things import LUX, opal
    import bpy
    m = s.get("sconce", s["metal"]); watt = watt or (9 if how == "globe" else 5)          # a globe is mostly the only light at a mirror
    if how == "globe": g.lathe([(.045, 0), (.045, .012), (.02, .016)], m, n=36).rotation_euler = (math.pi / 2, 0, 0); g.tube([(0, -.01, 0), (0, -.09, 0), (0, -.095, .02)], .008, m, soft=1); r = .06; g.lathe([(max(r * math.sin(a), .001), .02 + r - r * math.cos(a)) for a in np.linspace(.3, math.pi - .001, 30)], opal(watt, 4 * math.pi * r * r, kelvin), at=(0, -.095, 0)).visible_shadow = False; L = ((0, -.095, .08),)
    elif how == "shade":                                       # an arm with a small fabric shade
        g.lathe([(.045, 0), (.045, .006), (.034, .012), (.012, .018)], m, n=36).rotation_euler = (math.pi / 2, 0, 0); g.tube([(0, -.015, 0), (0, -.06, -.035), (0, -.115, -.02), (0, -.12, .03)], .006, m, soft=3); g.lathe([(.014, 0), (.016, .004), (.010, .008), (.010, .05)], m, at=(0, -.12, .03), n=24); g.lathe([(.075, .045), (.048, .175)], s.get("lampshade", s.get("paper", s["linen"])), at=(0, -.12, 0), n=48).visible_shadow = False; g.lathe([(.0005, .075), (.012, .085), (.017, .105), (.010, .13), (.0005, .135)], dict(kind="glow", kelvin=kelvin, strength=1.5), at=(0, -.12, 0), n=20); L = ((0, -.12, .11),); how = "globe"
    elif how == "lantern":                                     # metal frame, clear panes, a candle bulb: for outside walls
        g.block((-.045, -.012, -.11), (.045, 0, .13), m, .003); g.tube([(0, -.01, .10), (0, -.06, .16), (0, -.10, .15), (0, -.10, .115)], .006, m, soft=2); c, a, b, h = -.10, .055, .075, .19; [g.tube([(x * a, c + y * a, -.09), (x * b, c + y * b, -.09 + h)], .0042, m, n=8) for x in (-1, 1) for y in (-1, 1)]; [g.block((-k, c - k, z), (k, c + k, z + t), m, .002) for k, z, t in ((a + .004, -.098, .010), (b + .006, -.09 + h, .008))]; g.add([(-b - .012, c - b - .012, -.082 + h), (b + .012, c - b - .012, -.082 + h), (b + .012, c + b + .012, -.082 + h), (-b - .012, c + b + .012, -.082 + h), (0, c, -.082 + h + .055)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (3, 2, 1, 0)], m, smooth=0)
        for q in range(4): a0, a1 = math.pi / 4 + q * math.pi / 2, math.pi / 4 + (q + 1) * math.pi / 2; k0, k1 = a * 1.414, b * 1.414; g.add([(k0 * math.cos(a0), c + k0 * math.sin(a0), -.088), (k0 * math.cos(a1), c + k0 * math.sin(a1), -.088), (k1 * math.cos(a1), c + k1 * math.sin(a1), -.09 + h), (k1 * math.cos(a0), c + k1 * math.sin(a0), -.09 + h)], [(0, 1, 2, 3)], dict(kind="glass", still=True), smooth=0)
        g.lathe([(.011, -.088), (.011, -.02), (.0005, -.02)], dict(kind="lacquer", colour="#efe6d2", gloss=.4), at=(0, c, 0), n=20); g.lathe([(.006, -.02), (.014, .0), (.010, .025), (.0005, .045)], dict(kind="glow", kelvin=kelvin, strength=2.0), at=(0, c, 0), n=18); L = ((0, c, .01),); how = "globe"
    elif how == "cage":                                        # a bulkhead lamp: glass behind bars
        o_ = [g.lathe([(.055, 0), (.058, .012), (.050, .020), (.046, .022)], m, n=40)]; r = .042; o_.append(g.lathe([(r, .02), (r, .085), (r * .9, .108), (r * .55, .124), (.0005, .128)], opal(watt, .035, kelvin), n=36)); o_[1].visible_shadow = False
        for q in np.linspace(0, math.pi, 4, endpoint=False): o_.append(g.tube([(math.cos(q) * .05, math.sin(q) * .05, .015), (math.cos(q) * .05, math.sin(q) * .05, .10), (math.cos(q) * .034, math.sin(q) * .034, .130), (-math.cos(q) * .034, -math.sin(q) * .034, .130), (-math.cos(q) * .05, -math.sin(q) * .05, .10), (-math.cos(q) * .05, -math.sin(q) * .05, .015)], .0028, m, n=8, soft=2))
        o_.append(g.lathe([(.050, .058), (.053, .058), (.053, .063), (.050, .063)], m, n=40))
        for o in o_: o.rotation_euler = (math.pi / 2, 0, 0)
        L = ((0, -.075, 0),); how = "globe"
    elif how == "disc":                                        # a flat plate that washes the wall with light
        g.lathe([(.0005, 0), (.10, 0), (.10, .012), (.0005, .012)], m, at=(0, -.05, 0), n=64).rotation_euler = (math.pi / 2, 0, 0); g.lathe([(.035, 0), (.035, .05)], m, n=36).rotation_euler = (math.pi / 2, 0, 0); o = g.lathe([(.055, 0), (.09, 0)], dict(kind="glow", kelvin=kelvin, strength=2.0), at=(0, -.0495, 0), n=64); o.rotation_euler = (math.pi / 2, 0, 0); L = ((0, -.03, .07), (0, -.03, -.07)); how = "globe"
    else: g.block((-.03, -.03, -.05), (.03, 0, .05), m, .003); g.lathe([(.034, -.085), (.036, -.085), (.036, .085), (.034, .085), (.034, -.085)], m, at=(0, -.066, 0), n=36); [g.lathe([(.0005, z), (.033, z)], dict(kind="glow", kelvin=kelvin, strength=2.2), at=(0, -.066, 0)) for z in (-.07, .07)]; L = ((0, -.066, -.09), (0, -.066, .09))
    for k, q in enumerate(L):
        l = bpy.data.lights.new(g.name + " light", "POINT" if how == "globe" else "SPOT"); l.energy = watt * LUX * (1 if how == "globe" else 3); l.shadow_soft_size = .03; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = q; o["lamp"] = watt; g.obs.append(o)
        if how != "globe": l.spot_size = math.radians(80); l.spot_blend = .8; o.rotation_euler = (0 if k == 0 else math.pi, 0, 0)
