"""real17: the ground. Every written level stands at a corner of the plot, of the building or on a road; between them the surfaces run straight"""
import numpy as np
import shapely
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union
from clay import solid as S

PATH = 1.20                                   # level strip along the walls (my choice: every door needs a place to stand)
DEEP = -4.2                                   # underside of the modelled earth
# written levels (site plan). At the corner 1/I "160.64" and "+0.54" contradict each other: +0.54 is what facades, section and door levels follow
WALL = dict(A1=-1.04, A6=0.32, I6=0.46, I1=0.54)
BORDER = (-1.31, 0.56, 0.0, -1.77, -1.77)     # neighbour/front, neighbour/back, back/the side street, both ends of the cut corner
ROAD = [((-10.027, -0.453), -1.49), ((-8.41, -17.30), -1.95), ((-2.837, -22.192), -1.95), ((16.52, -22.801), -0.18)]       # Y.K. marks
LIMIT = box(-12.0, -25.0, 20.5, 4.0)


class Lines:
    """levels along drawn lines: a list of ((x, y), z) paths"""
    def __init__(self, *paths):
        self.p = [(LineString([a[:2] for a in q]), [a[2] for a in q]) for q in paths]

    def z(self, p, tol=.02):
        """level of a point on one of the lines, else None"""
        for l, zs in self.p:
            if l.distance(Point(p)) < tol:
                s = l.project(Point(p)); c = [l.project(Point(q)) for q in l.coords]; c[-1] = l.length if np.allclose(l.coords[0], l.coords[-1]) else c[-1]
                return float(np.interp(s, c, zs))
        return None


def surface(area, zf, step=.8):
    """the earth under an area whose edges have the levels zf(point); smooth between them"""
    return S.union([S.tin(g, S.between(g, lambda x, y: zf((x, y))), DEEP, step=step) for g in S.polys(area)])


def drawn(sh):
    s = sh["site"]; P = [e for e in s.ents(layer="DUVAR", kind="poly") if len(e.pts) == 6]; plot = s.pts(P[0])[:5]                   # five corners, clockwise from back/side street
    ring = np.array([plot[3], plot[4], plot[0], plot[1], plot[2]]); foot = max((s.pts(e) for e in s.ents(layer="DUVAR", kind="poly", color=102)), key=len)[:4]
    foot = np.array([foot[1], foot[0], foot[3], foot[2]]); park = [s.pts(e) for e in s.ents(layer="5CELIKTAR", kind="poly") if e.closed]; tank = [s.pts(e) for e in s.ents(layer="A_ÇATI", kind="line")]
    return ring, foot, sorted(park, key=lambda q: q[:, 0].min()), tank


def levels(sh):
    ring, foot, park, _ = drawn(sh); zb = lambda i: BORDER[i]
    # along the neighbour the border runs 6 cm beside the wall: there it has the levels of the wall corners
    border = [(*ring[0], zb(0)), (0.0, ring[0][1], WALL["A1"]), (12.686, ring[1][1], WALL["A6"]), (*ring[1], zb(1)), (*ring[2], zb(2)), (*ring[3], zb(3)), (*ring[4], zb(4)), (*ring[0], zb(0))]
    wall = [(*p, z) for p, z in zip([*foot, foot[0]], (WALL["A1"], WALL["A6"], WALL["I6"], WALL["I1"], WALL["A1"]))]
    return Lines(border), Lines(wall), Polygon(ring), Polygon(foot), [Polygon(p) for p in park]


def build(w, sh, X):
    B, W, plot, foot, park = levels(sh); ring = np.asarray(plot.exterior.coords)
    joint = plot & box(0.0, -.01, 12.686, 1); street = LineString([ring[0], ring[4], ring[3], ring[2]]) ; near = lambda p: B.z(np.asarray(street.interpolate(street.project(Point(p))).coords[0])); wl = foot.exterior
    zw = lambda p: W.z(np.asarray(wl.interpolate(wl.project(Point(p))).coords[0]), .01)                 # level of the wall foot beside a point
    zy = lambda p: near(p) + .02 * street.distance(Point(p))                    # a parking place: level of the road border, rising 2 % towards the house
    pk = [q & plot for q in park]; garden_ = shapely.set_precision(plot - foot - joint.buffer(1e-3), 1e-4); path = shapely.set_precision((foot.buffer(PATH, quad_segs=8) & garden_) - LineString([ring[0], ring[1]]).buffer(1.4), 1e-4); bank = shapely.set_precision(garden_ - path, 1e-4)
    zb_ = lambda p: B.z(p) if B.z(p) is not None else zw(p); bk = [(g, S.between(g, lambda x, y: zb_((x, y)))) for g in S.polys(bank) if g.area > .05]
    def zg(x, y):                                                              # the natural fall: a strip along the walls at the level of the wall foot, then a bank down to the border
        q = Point(x, y); g, f = min(bk, key=lambda t: t[0].distance(q)); return f(x, y) if g.distance(q) < 1e-6 and not path.buffer(1e-4).contains(q) else zw((x, y))
    hole = S.union([S.prism(X.base.buffer(.60, join_style=2) & box(-9, -30, 30, 0), -3.60, -2.80), S.prism(X.base, -2.81, 9)]); wells, pits = light_wells(X, W); under = hole + pits
    # steps from the street up to the two shop doors: the bank is too steep to walk (up to 48 %)
    flights = []
    for y, b in ((-9.93, .75), (-5.625, .62)):                                 # beside parking place 1 the second flight is a little narrower
        xa, xb = ring[0][0], -PATH + .02; za, zb0 = near((xa, y)), zw((xb, y)); n = int(np.ceil((zb0 - za) / .17)); tr = (xb - xa) / n; flights.append((box(xa, y - b, xb, y + b), S.steps([box(xa + tr * i, y - b, xb, y + b) for i in range(n)], za, (zb0 - za) / n, base=DEEP)))
    things = garden(sh, zg); under = under + S.union([m for _, m, _ in things]); pits = S.union([S.prism(q, -5, 9) for q in pk])
    earth = S.union([S.tin(g, lambda x, y: zw((x, y)), DEEP, step=.5) for g in S.polys(path) if g.area > .01] + [S.tin(g, f, DEEP, step=.5) for g, f in bk]); w.add("ground under the building", S.prism(foot, DEEP, -3.60), storey="land", kind="ground")
    for i, q in enumerate(pk):
        w.add(f"parking place {i + 1}", surface(q, zy) - under, storey="land", kind="paving", inferred="place from the site plan; it lies at the level of the border and rises 2 % towards the house, no level is written")
    edge = shapely.set_precision(unary_union([q.buffer(.12, join_style=2) for q in pk]) - unary_union(pk), 1e-4) & (plot - street.buffer(.02) - foot.buffer(.01))      # where the bank stands higher than a parking place
    edge = [g for g in S.polys(edge) if g.area > .02]; w.add("low walls round the parking places", S.union([S.tin(g, lambda x, y: max(zg(x, y), zy((x, y))) + .05, DEEP, step=.4) for g in edge]) - under, storey="garden", kind="wall", inferred="the written levels leave up to 1 m between the bank and a parking place; no sheet draws the edge"); w.add("steps to the shops", S.union([m for _, m in flights]) - under - pits, storey="garden", kind="stair", inferred="no sheet draws how one gets from the street (-1.6) up to the shop doors (-0.35, +0.20)"); w.add("yard", earth - under - pits - S.union([S.prism(g, -5, 9) for g in edge] + [S.prism(q, -5, 9) for q, _ in flights]), storey="land", kind="ground")
    # roads: from the border down to the written road levels about 5 m further out, then level
    rl = [p for p, _ in ROAD]; a, b, c, d = ROAD; H = lambda y: np.interp(y, [b[0][1], a[0][1]], [b[1], a[1]]) if b[0][1] <= y <= a[0][1] else (a[1] if y > a[0][1] else b[1]); K = lambda x: float(np.interp(x, [c[0][0], d[0][0]], [c[1], d[1]]))
    n15 = LIMIT & (box(ring[0][0], ring[0][1], 99, 99) | box(0.0, 0.0, 12.686, 1)); n13 = (LIMIT & Polygon([ring[1], (99, ring[1][1]), (99, ring[2][1]), ring[2]])); road = shapely.set_precision(LIMIT - plot - n15 - n13, 1e-4); n15 = shapely.set_precision(n15, 1e-4)

    def zr(p):
        z = B.z(p)
        if z is not None: return z
        x, y = p
        if y > ring[0][1] - .01 and x > -8.89: return float(np.interp(x, [-8.9, ring[0][0]], [H(y), BORDER[0]]))
        if x > ring[2][0] - .01 and y > -22.29: return float(np.interp(y, [-22.3, ring[2][1]], [K(x), BORDER[2]]))
        t = np.clip((x + 8.9) / 3.9, 0, 1); return float((1 - t) * H(y) + t * K(x)) if y < -17 else float(H(y))
    w.add("roads and pavement", surface(road, zr, 1.0), storey="land", kind="ground")
    ntop = Lines([(*ring[0], BORDER[0]), (0.0, ring[0][1], WALL["A1"]), (12.686, ring[1][1], WALL["A6"]), (*ring[1], BORDER[1]), (99, ring[1][1], BORDER[1])]); side = lambda p: float(np.interp(p[1], [ring[2][1], ring[1][1]], [BORDER[2], BORDER[1]]))
    w.add("neighbour plot, one side", surface(n15, lambda p: ntop.z((p[0], ring[0][1] + (ring[1][1] - ring[0][1]) * 0), .05) if p[0] >= ring[0][0] else BORDER[0], 2.0), storey="land", kind="ground", inferred="level with the border; its building is not drawn")
    w.add("neighbour plot, other side", surface(n13, side, 2.0), storey="land", kind="ground", inferred="level with the border")
    for n, m in wells:
        w.add(n, m, storey="garden", kind="wall", inferred="the plan draws a window below the ground; a light well is needed, no sheet shows it")
    for n, m, why in things:
        w.add(n, m, storey="garden", kind="wall", inferred=why)
    # step at the main entrance: the hall lies 18 cm lower than the garden (plan: +0.38 / +0.20)
    e = foot.exterior; g = (foot.buffer(.001, join_style=2) - foot.buffer(-.12, join_style=2)) & box(12, -6.716, 14, -5.216); w.add("step down at the main entrance", S.tin(g, lambda x, y: .32 + .14 * (-y) / 12.946, GF_), storey="garden", kind="stair")


GF_ = 0.20


def light_wells(X, W):
    """80 x 50 cm inside, 15 cm walls, floor 20 cm under the sill, rim 5 cm over the ground, grating"""
    out = []; pits = []
    for f in X.c["basement"]["holes"]:
        if f.bounds[2] - f.bounds[0] < .2 and f.bounds[3] - f.bounds[1] < .7 and f.area < .1 or f.centroid.x < 12: continue
        c = np.asarray(f.minimum_rotated_rectangle.exterior.coords)[:4]; e = [np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]; k = int(np.argmax(e[:2])); a = (c[k + 1] - c[k]) / e[k]; n = np.array([-a[1], a[0]]); n = n if n[0] > 0 else -n
        m = np.array(f.centroid.coords[0]); o = m + n * .125; q = lambda u, d0, d1: Polygon([o + a * s * u + n * d for s, d in ((-1, d0), (1, d0), (1, d1), (-1, d1))]); top = float(W.z(o, .05)) + .02
        inn, wall = q(.40, .002, .50), q(.55, .002, .65); bars = S.union([S.prism(LineString([o + a * u + n * .0, o + a * u + n * .55]).buffer(.008, cap_style=2), top - .04, top - .01) for u in np.arange(-.36, .37, .06)])
        out.append((f"light well {len(out) + 1}", S.prism(wall, -.95, top) - S.prism(inn, -.80, 9) + bars)); pits.append(S.prism(wall, -.95, 9))
    return out, S.union(pits)


def garden(sh, zg):
    """buried water tank: only its cover shows; pump box (hidrofor)"""
    _, _, _, L = drawn(sh); r = [l for l in L if len(l) == 2]; pts = lambda x0, x1, y0, y1: [l for l in r if x0 <= l[:, 0].min() and l[:, 0].max() <= x1 and y0 <= l[:, 1].min() and l[:, 1].max() <= y1]
    p = np.vstack(pts(14.76, 15.35, -.90, -.29)); t = np.vstack(pts(14.36, 15.47, -3.24, -1.13))
    b = box(*t.min(0), *t.max(0)); q = box(*p.min(0), *p.max(0)); zp = zg(*q.centroid.coords[0]); lid = box(b.centroid.x - .3, b.bounds[1] + .2, b.centroid.x + .3, b.bounds[1] + .8)
    return [("cover of the buried water tank", S.tin(b, lambda x, y: zg(x, y) + .02, -.3, step=.5) + S.tin(lid, lambda x, y: zg(x, y) + .06, 0, step=.5), "the tank is written as buried (1.00 x 2.00 x 1.50 m); cover flush with the ground, the lid is my choice"),
            ("pump box", S.prism(q, zp - .2, zp + .90), "HİDROFOR is drawn on the plan only, height 90 cm is my choice")]
