"""real14: the plot. The land section writes +0.70 (0.00) under block A and +0.15 (0.00) under block B: each block stands level on its own +-0.00, the yard falls 55 cm between them, the
borders run straight between the surveyed corners (+0.70, +0.66, +0.32, +0.15). Borders, driveway, car park, gates, tanks and plants are the lines of the site plan (metres)."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from projects.real14 import block as B, shelter as H
from projects.real14.model import PLACE

DEEP = -3.6
LIMIT = box(-24, -21, 47, 98)
OUTER = Polygon([(.15, .36), (34.28, 2.94), (25.79, 94.02), (-7.0, 90.01), (-7.65, 89.76), (-8.04, 89.18), (-8.09, 88.71)]); INNER = Polygon([(.33, .57), (34.06, 3.12), (25.61, 93.80), (-6.95, 89.82), (-7.51, 89.59), (-7.84, 89.11), (-7.89, 88.69)])
CORNER = dict(NW=(-7.35, 89.90, .70), NE=(25.79, 94.02, .66), SW=(.15, .36, .15), SE=(34.28, 2.94, .32))
GATES = {"gate of block A": ((-6.69, 74.85), (-6.97, 77.83)), "gate of block B": ((-.93, 13.06), (-1.21, 16.05))}
CAR = Polygon([(-1.45, 50.33), (.554, 50.52), (4.379, 50.855), (10.615, 51.401), (10.376, 54.14), (20.633, 55.038), (20.948, 52.054), (21.34, 47.571), (21.384, 47.073), (21.798, 42.341), (16.751, 41.899), (6.69, 41.019), (1.425, 40.558), (-.456, 40.383)])          # OTOPARK
DRIVE = Polygon([(-6.92, 78.35), (-4.07, 78.60), (-3.81, 75.62), (-1.45, 50.33), (-.456, 40.383), (.94, 25.44), (1.95, 13.83), (2.04, 12.84), (-.79, 12.57)])
TANKS = [[(-3.16, 74.81), (-.03, 75.09), (.09, 73.61), (-3.02, 73.28)], [(2.31, 13.64), (5.43, 13.91), (5.56, 12.44), (2.44, 12.11)]]
PALMS = [(1.42, 29.73), (2.41, 28.84), (3.18, 29.25), (1.47, 27.07), (2.46, 26.17), (3.22, 26.58), (1.44, 31.2), (1.34, 34.3), (2.33, 33.41), (3.09, 33.82), (1.29, 36.7), (2.28, 35.81), (3.04, 36.22), (-1.4, 57.07), (-1.28, 59.68), (-.29, 58.78), (.47, 59.19), (-1.82, 61.48), (-.83, 60.59), (-.07, 61.0), (-1.7, 63.28), (-.71, 62.39), (.05, 62.8)]
prec = B.prec
# ---- levels: u, v = frame of block B (its x and y axis); block A lies 61.85 m further in v
FB = PLACE["B"]; uv = lambda x, y: FB.into([(x, y)])[0]
_c = {k: (*uv(x, y), z) for k, (x, y, z) in CORNER.items()}


def side(a, b, v):
    """border between two surveyed corners at the height v: (u, level)"""
    (u0, v0, z0), (u1, v1, z1) = _c[a], _c[b]; t = (v - v0) / (v1 - v0); return u0 + (u1 - u0) * t, z0 + (z1 - z0) * float(np.clip(t, 0, 1))


pad = lambda v: float(np.interp(v, [21.0, 58.7], [.15, .70]))


def level(x, y):
    """the ground: level round the blocks, straight to the borders, level across them"""
    u, v = uv(x, y); (uw, zw), (ue, ze) = side("SW", "NW", v), side("SE", "NE", v); return float(np.interp(u, [uw, -2.1, 22.5, ue], [zw, pad(v), pad(v), ze]))


def palm(x, y, z, turn):
    out = [S.cylinder((x, y), .07, z - .1, z + .55, 8)]
    for k in range(9):
        a = turn + 2 * np.pi * k / 9; d = np.array([np.cos(a), np.sin(a)]); n = np.array([-d[1], d[0]]); q = [(.0, .55, .03), (.45, .95, .10), (.85, .70, .02)]
        for (r0, h0, b0), (r1, h1, b1) in zip(q[:-1], q[1:]): out.append(S.M.hull_points(np.array([(x + d[0] * r + n[0] * s * b, y + d[1] * r + n[1] * s * b, z + h + e) for r, h, b in ((r0, h0, b0), (r1, h1, b1)) for s in (-1, 1) for e in (0, .02)])))
    return S.union(out)


def build(w):
    add = lambda n, m, kind="ground", why="", st="land": w.add(n, m, storey=st, kind=kind, inferred=why); mine = "level: straight between the surveyed corners"
    foot = {k: PLACE[k].geom(B.LOW) for k in "AB"}; more = {k: PLACE[k].geom(unary_union([B.TERRACE, B.RAMP, box(-1.6, 7.095, 6.22, 7.145)])) for k in "AB"}; zb = dict(A=.70, B=.15); pit = {k: PLACE[k].geom(box(9.105, 11.645, 11.205, 13.742)) for k in "AB"}
    hole = S.union([S.prism(prec((foot[k] | more[k]).buffer(.01, join_style=2).buffer(-.01, join_style=2)), zb[k] - .10, 9) + S.prism(pit[k], zb[k] - 1.20, 9) for k in "AB"] + [S.prism(prec(H.PLACE.geom(g)), z, H.ROOF if i == 0 else 9) for i, (g, z) in enumerate(H.HOLE)] + [S.prism(prec(H.PLACE.geom(H.LOW)), H.ROOF, 9)])
    ways = unary_union([PLACE[k].geom(box(x, 7.145, -1.5, 8.645)) for k, x in (("A", -2.4), ("B", -5.3))] + [PLACE[k].geom(box(-2.4, 8.4, -1.0, y)) for k, y in (("A", 11.44), ("B", 19.898))] + [H.PLACE.geom(box(-6.0, -.10, -4.76, 1.214)), H.PLACE.geom(box(-4.80, -.10, -4.30, .005))]) & INNER             # from the driveway to the foot of each ramp and up to the terrace (the site plan draws no edge between the corners of a block), from the car park to the head of the shelter stair
    pave = prec((unary_union([DRIVE, CAR, ways]) & INNER));
    lids = [prec(Polygon([m + a * d1 + b * d2 for d1, d2 in ((-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25))])) for t in TANKS for q in [np.array(t)] for a in [(q[1] - q[0]) / np.linalg.norm(q[1] - q[0])] for b in [np.array([-a[1], a[0]])] for f in (.28, .72) for m in [q[3] + (q[2] - q[3]) * f + b * .28]]
    edge = prec((pave.boundary.buffer(.05, cap_style=2, join_style=2) & INNER.buffer(-.02)) - unary_union([*foot.values(), *more.values(), H.PLACE.geom(box(-4.8, -.19, 1.7, 1.42)), H.PLACE.geom(box(-4.9, -.19, -4.7, 1.42)), H.PLACE.geom(H.WELL), *[PLACE[k].geom(box(-6, 7.145, -1.4, 7.25)) for k in "AB"]])); lids.append(prec(H.PLACE.geom(H.MANHOLE))); cut = unary_union([edge, *lids]); lawn = prec(S.clean(INNER - pave - cut, .03)); pave = prec(S.clean(INNER - lawn - cut, .008)); base = lambda g, zf, why="", kind="ground", n="", step=3.0: add(n, S.tin(g, zf, DEEP, step=step) - hole, kind, why)
    base(pave, level, "", "paving", "driveway and car park"); base(lawn, level, "", "ground", "garden")
    add("kerbs of the driveway", S.tin(edge, lambda x, y: level(x, y) + .08, DEEP, step=2.5) - hole, "wall", "one line on the site plan; 10 cm wide, 8 cm high", "garden")
    # ---- garden wall 20 cm (double line), 1.00 high, round coping 35 x 15 (detail 1:25)
    gate = unary_union([Polygon([(a[0] - .4, a[1] - .04), (a[0] + .4, a[1] + .04), (b[0] + .4, b[1] + .04), (b[0] - .4, b[1] - .04)]) for a, b in GATES.values()]); wall = prec(OUTER - INNER - gate); mid = OUTER.buffer(-.10, join_style=2).exterior
    cap = lambda d: float(np.interp(d, [0, .08, .13, .175], [1.15, 1.15, 1.11, 1.05])); rings = [mid.buffer(d, join_style=2) for d in (.08, .13, .175)]; rings = [rings[0], rings[1] - rings[0], rings[2] - rings[1]]
    add("garden wall", S.tin(wall, lambda x, y: level(x, y) + .99, DEEP, step=3.0), "wall", "", "garden"); add("coping", S.union([S.tin(prec(g - gate), lambda x, y: level(x, y) + cap(Point(x, y).distance(mid)), -1, step=3.0) for g in rings]) - S.tin(prec(mid.buffer(.3, join_style=2)), lambda x, y: level(x, y) + .99, -2, step=3.0), "wall", "", "garden")
    for n, (a, b) in GATES.items():
        a, b = np.array(a), np.array(b); m = (a + b) / 2; q = (b - a) * .003; z = lambda p: level(*p) + .06
        add(n, S.union([S.balustrade([p, r], [z(p), z(r)], rails=((.0, .05), (.90, .95), (1.05, 1.10)), every=.12) for p, r in ((a + q, m - q), (m + q, b - q))]), "guard", "two leaves of 1.50 m drawn open on the site plan (bina ve otopark girisi); built closed, bars and height are mine", "garden")
    add("threshold of the gates", S.tin(prec(gate & (OUTER - INNER)), level, DEEP, step=2.0), "paving")
    # ---- roads: west and north without a kerb line, the south road between two drawn lines
    s1 = lambda x: np.interp(x, [-29.8, 16.89, 49.83], [-4.33, -.78, 1.58]); s2 = lambda x: np.interp(x, [-23.27, 50.53], [-13.56, -7.76]); road = Polygon([(-24, s1(-24)), (16.89, s1(16.89)), (47, s1(47)), (47, s2(47)), (-24, s2(-24) if False else -13.62)]) & LIMIT
    park = Polygon([(-30.74, 87.11), (-15.15, 89.02), (-6.83, -.17), (-23.56, -1.44), (-30.74, .15)]) & LIMIT; blocks = unary_union([Polygon([(3.05, 98.16), (1.73, 96.12), (-11.53, 94.5), (-12.59, 96.89), (-12.59, 98.16)]), Polygon([(-15.35, 98.16), (-16.06, 93.94), (-30.74, 92.15), (-30.74, 98.2)]), Polygon([(28.0, 99.3), (18.43, 98.16), (7.42, 96.81), (7.06, 98.16), (7.0, 99.3)]), Polygon([(-25.54, -20.65), (-25.69, -19.59), (-21.09, -16.29), (-7.98, -15.3), (-3.76, -20.65), (-3.6, -21.2), (-25, -21.2)]), Polygon([(50.77, -10.86), (-.77, -14.76), (3.88, -20.65), (4.3, -21.2), (50.8, -21.2)])]) & LIMIT
    u_ = lambda x, y: level(x, y); neigh = prec((LIMIT & Polygon([(34.28, 2.94), (25.79, 94.02), (25.4, 99), (60, 99), (60, 4.9)])) - road - blocks); rest = prec(LIMIT - OUTER - road - park - blocks - neigh)
    base(rest, u_, "roads and pavements: " + mine, "paving", "roads"); base(prec(road), lambda x, y: u_(x, y) - .12, "12 cm below the pavement; no level is written", "ground", "south road")
    base(prec(unary_union([park, blocks])), lambda x, y: u_(x, y) + .10, "10 cm over the road; no level is written", "ground", "park and blocks across the roads"); base(neigh, u_, mine, "ground", "neighbour plot")
    add("covers of the septic tanks and the water tank", S.union([S.tin(g, lambda x, y: level(x, y) + .05, DEEP) for g in lids]) - hole, "paving", "FOSEPTIK: buried tanks of 3.14 x 1.50 m; only two covers each show; the third kind is the manhole of the water tank, mine", "garden"); add("palms", S.union([palm(x, y, level(x, y), .37 * i) for i, (x, y) in enumerate(PALMS)]), "plant", "places and width from the site plan; height is mine", "plants")
