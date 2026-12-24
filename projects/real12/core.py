"""real12: stairs, lifts and their railings. Straight stairs in the middle, fire stairs in the towers (25, 19 or 26 risers), escape stairs of the basements in the north corners"""
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from projects.real12.floors import B1, B2, FL, G0, MEZ, ROOF, SLAB, ST, THIN, both

east = lambda g, x0, x1: S.upright(g, (0, 1), x0, x1)                        # an outline in (y, z) between two x (section A-A, seen from the east)
north = lambda g, y0, y1: S.upright(g, (1, 0), -y1, -y0)                     # an outline in (x, z) between two y
RAIL = "one handrail with posts at ends and landings is drawn in section A-A; the two thin rails under it are mine"


def slope_rail(p, h=.92):
    """railing 5 cm wide over the points (x, y, level): handrail, a post at every point, two thin rails"""
    out = [S.bar((*a[:2], a[2]), (*a[:2], a[2] + h), .04) for a in p]
    for a, b in zip(p[:-1], p[1:]):
        out += [S.bar((*a[:2], a[2] + q), (*b[:2], b[2] + q), t) for q, t in ((h - .025, .05), (h * .36, .02), (h * .68, .02))]
    return S.union(out)


def along(ys, z, xs):
    """railings of a straight flight: points (y, level) at the plan lines xs, each (x, from, to)"""
    out = []
    for x, a, b in xs:
        y, l = np.array([p[0] for p in ys]), np.array([p[1] for p in ys]); o = np.argsort(y); f = lambda t: float(np.interp(t, y[o], l[o])); a, b = sorted((a, b)); t = [a] + [float(v) for v in y[o] if a + .05 < v < b - .05] + [b]
        out.append(slope_rail([(x, v, f(v)) for v in t]))
    return S.union(out)


def straight(w, X):
    """the two straight stairs. +-0.00 to +16.30 are the closed shapes of section A-A, pushed through the width of the plan; below, both plans place the stair 98 cm further south than the section"""
    s = X.bl["aa"]; fs = s.faces(s.ents(layer="kolon-b.a_sgh", kind=["line", "poly"]), tol=.006, min_area=.01, say=False)
    for z0, z1, y0, y1, x0 in ((G0, MEZ, 33.004, 39.604, 18.444), (MEZ, FL[0], 31.844, 39.804, 18.444), (FL[0], FL[1], 33.004, 39.604, 18.344), (FL[1], FL[2], 33.004, 39.604, 18.344), (FL[2], ROOF, 33.004, 39.604, 18.344)):
        g = max((q for q in fs if abs(q.bounds[3] - z1) < .02 and q.bounds[1] > z0 - .4 and q.bounds[3] - q.bounds[1] > 1.5), key=lambda q: q.area) & box(y0, z0 - (SLAB if z0 > MEZ else 0), y1, z1 + 1); w.add("stair", both(east(g, x0, 20.744)), "building", ST[z0], "stair")
        n, lo = (19, 10) if z1 - z0 < 4 else (26, 13); r = (z1 - z0) / n; p = [(y0 - .3, z0 + r), (y0, z0 + r), (y0 + .29 * (lo - 1), z0 + lo * r), (y1 - .29 * (n - lo - 1), z0 + (lo + 1) * r), (y1, z1), (y1 + .3, z1)]
        lines = [(18.419, y0 - .125 if z0 == G0 else 31.769, 39.004), (20.769, y0 - .125 if z0 == G0 else 31.769, 39.772)] if z0 < FL[0] else [(18.319, 34.204, 39.004)]; w.add("railing of the stair", both(along(p, z0, lines)), "building", ST[z0], "guard", RAIL)
    r = .16; a = [41.284 - .29 * k for k in range(13)] + [36.894 - .29 * k for k in range(12)]; g = P.folded(a, B2, r, end=33.704) & box(33.704, B2, 41.284, B1); w.add("stair", both(east(g, 16.244, 18.044)), "building", ST[B2], "stair")
    b = [32.024 + .29 * k for k in range(13)] + [36.414 + .29 * k for k in range(12)]; g = P.folded(b, B1, r, end=39.604) & box(32.024, B1 - .15, 39.604, G0); w.add("stair", both(east(g, 18.444, 20.044)), "building", ST[B1], "stair")
    for rs, z, xs in ((a, B2, [(16.219, 33.479, 41.459), (18.069, 33.479, 41.459)]), (b, B1, [(18.419, 31.849, 39.004), (20.069, 31.849, 39.60)])):
        d = 1 if rs[-1] > rs[0] else -1; p = [(rs[0] - d, z + r), (rs[0], z + r), (rs[12], z + 13 * r), (rs[13], z + 14 * r), (rs[-1], z + 25 * r), (rs[-1] + d, z + 25 * r)]; w.add("railing of the stair", both(along(p, z, xs)), "building", ST[z], "guard", RAIL)


def fire(w, X):
    """fire stairs of the towers: folded slabs 15 cm (section B-B); risers from the plans, two extra steps on the landing where a storey has 25 or 26"""
    for z0, z1, n, n1 in ((B2, B1, 25, 11), (B1, G0, 25, 11), (G0, MEZ, 19, 9), (MEZ, FL[0], 26, 12), (FL[0], FL[1], 19, 9), (FL[1], FL[2], 19, 9)):
        big = n > 19; r = (z1 - z0) / n; xl = 10.394 if big else 10.694; x1 = [xl + .30 * k for k in range(n1)][::-1]; k2 = n1 + (3 if big else 1); x2 = [xl + .30 * k for k in range(n - k2 + 1)]; zl = z0 + n1 * r; zu = zl; st = ST[z0]
        a = P.folded(x1, z0, r, end=xl) & box(xl, z0, 20, z1); m = [north(a, 17.204, 18.904), S.prism(box(8.644, 17.204, xl, 18.954 if big else 21.004), zl - THIN, zl)]
        if big:
            m += [S.prism(box(8.644, 18.954, xl, 19.254), zl + r - THIN, zl + r), S.prism(box(8.644, 19.254, xl, 21.004), zl + 2 * r - THIN, zl + 2 * r), S.prism(box(8.644, 18.954, xl, 19.104), zl - THIN, zl + r), S.prism(box(8.644, 19.254, xl, 19.404), zl + r - THIN, zl + 2 * r)]; zu = zl + 2 * r
        b = P.folded(x2, zu, r, end=x2[-1]) & box(xl, z0, x2[-1], z1); m += [north(b, 19.304, 21.004), S.prism(box(xl, 19.304, xl + THIN, 21.004), zu - THIN, zu + r)]; w.add("fire stairs", both(S.union(m)), "building", st, "stair")
        xe = x2[-1]; w.add("floor in the fire stair", both(S.prism(box(xe, 17.204, 15.444, 21.004), z1 - THIN, z1)), "building", ST[z1], "slab")
        xw, xo = xl - .025, xe + .025; p = [(x1[0], 18.929, z0 + r), (xw, 18.929, zl), (xw, 19.279, zu), (xl, 19.279, zu + r), (xe, 19.279, z1), (xo, 19.279, z1), (xo, 18.929, z1)]; w.add("railing of the fire stairs", both(slope_rail(p)), "building", st, "guard", RAIL)
    w.add("guard at the top of the fire stairs", both(S.guard([(13.394, 17.23), (13.394, 18.93)], FL[2], h=.90, every=1.0)), "building", ST[FL[2]], "guard", "the stair ends here; open edge of its last flight")


def small(w, X):
    """the small stair of office 2 to the mezzanine: 9 + 9 risers as drawn (the text says 19)"""
    r = 3.0 / 18; x = [37.224 + .29 * k for k in range(9)]; a = P.folded(x, 0, r, end=39.544) & box(37.224, 0, 39.544, 3); land = box(39.544, 33.604, 40.944, 36.704); b = P.folded(x[::-1], 9 * r, r, end=37.224) & box(37.224, 0, 39.544, 3)
    w.add("small stair", S.union([north(a, 33.604, 35.004), S.prism(land, 9 * r - THIN, 9 * r), north(b, 35.304, 36.704), S.prism(box(39.394, 35.304, 39.544, 36.704), 9 * r - THIN, 10 * r)]), "building", ST[G0], "stair")
    p = [(37.224, 35.029, r), (39.544, 35.029, 9 * r), (39.719, 35.029, 9 * r), (39.719, 35.279, 9 * r), (39.544, 35.279, 10 * r), (37.224, 35.279, 3.0), (37.099, 35.279, 3.0), (37.099, 33.604, 3.0)]
    w.add("railing of the small stair", slope_rail(p) + slope_rail([(37.074, 33.579, r), (37.224, 33.579, r), (39.544, 33.579, 9 * r), (40.494, 33.579, 9 * r)]), "building", ST[G0], "guard", RAIL)


def escape(w, X):
    """escape stairs of the basements in the north corners: twice 12 + 12 risers"""
    for x, y0, side in ((1.75, 50.356, "west"), (46.444, 47.976, "east")):
        e = X.esc[side == "west"]
        for z in (B2, B1):
            r = 4.0 / 24; ys = [y0 + .25 * k for k in range(12)]; a = P.folded(ys[::-1], z, r, end=y0) & box(y0, z, ys[-1], z + 4); b = P.folded(ys, z + 2, r, end=ys[-1]) & box(y0, z, ys[-1], z + 4)
            w.add("escape stair " + side, S.union([east(a, x, x + 1.05), east(b, x + 1.35, x + 2.40), S.prism(e & box(0, 0, 60, y0), z + 2 - THIN, z + 2), S.prism(box(x + 1.35, y0, x + 2.40, y0 + THIN), z + 2 - THIN, z + 2 + r)]), "building", ST[z], "stair")
            w.add("railing of the escape stair " + side, slope_rail([(x + 1.075, ys[-1], z + r), (x + 1.075, y0 + .02, z + 2), (x + 1.325, y0 + .02, z + 2 + r), (x + 1.325, ys[-1], z + 4)]), "building", ST[z], "guard", RAIL)


def guards(w, X):
    """level railings: the double lines of the plans round the openings and beside the stairs"""
    G = lambda z, *paths: w.add("railings at the openings", both(S.union([S.guard(p, z, h=.90, every=1.2) for p in paths])), "building", ST[z], "guard", "double lines on the plans; height as the stairs")
    G(B1, [(18.419, 31.849), (18.069, 31.849), (18.069, 33.004)], [(18.069, 34.204), (18.069, 38.404)], [(20.069, 31.849), (20.27, 31.849)]); G(G0, [(20.769, 32.879), (21.019, 32.879), (21.019, 39.77)], [(20.319, 35.83), (20.319, 39.772), (20.069, 39.772)], [(18.069, 34.204), (18.069, 38.404)])
    G(MEZ, [(20.769, 31.769), (21.019, 31.769), (21.019, 39.772), (20.769, 39.772)], [(18.419, 31.769), (18.069, 31.769), (18.069, 33.004)], [(18.069, 34.204), (18.069, 38.404)])
    for z in FL: G(z, [(18.069, 34.204), (18.069, 39.004)])


def build(w, bl, X):
    straight(w, X); fire(w, X); small(w, X); escape(w, X); guards(w, X); cabins(w, X)


def cabins(w, X):
    """partitions of the toilets and showers (3 cm boards on the plans), and the two pipes of the shelter"""
    for k, F, levels in (("b2", B2, (B2,)), ("mezz", MEZ, (MEZ,)), ("f1", FL[0], FL)):
        s = X.bl[k]; f = unary_union([l.buffer(.0105, cap_style=2) for l in s.lines(s.ents(layer="ahsap-mal_sgh", kind=["line", "poly"]))]).buffer(-.0095, join_style=2); f = [q for q in S.polys(f.buffer(-.004).buffer(.004, join_style=2)) if q.area > .002]          # two lines 2 cm apart are a board
        for z in levels: w.add("toilet partitions", S.prism(unary_union(f), z + .10, z + 2.05), "building", ST[z], "door", "boards drawn on the plan; height is mine")
    y = sorted({round(float(X.bl["b2"].pts(e)[0][1]), 3) for e in X.bl["b2"].ents(layer="MERDIVEN")}); m = [S.cylinder((0, 0), (b - a) / 2, 0, 9.40 - 2.80, 24).rotate((0, 90, 0)).translate((2.994, (a + b) / 2, B1 - SLAB - .20)) for a, b in zip(y[::2], y[1::2])]
    w.add("ventilation pipes of the shelter", S.union(m), "building", ST[B2], "frame", "two pipes of 30 cm on the plan; under the ceiling")
