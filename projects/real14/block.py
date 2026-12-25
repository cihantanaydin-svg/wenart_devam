"""real14: one block of flats in its own frame (axis A / axis 1, +-0.00 = its entrance level). Ground floor and floors 1 to 5 are the same in both blocks; block A has a flat with
an inner stair on floor 6 and an attic under a gable roof, block B one more equal floor and a flat roof. Plans: place and width; sections and facades: heights, sashes; written
levels and dimensions rule the heights (storey 3.00)."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union
from clay import parts as P, solid as S
from clay.sheet import caps, closings, loose, noded, rooms, swings
from clay.world import World
from projects.real14.model import FLOORS

SLAB, HALL, EDGE, H = .30, .15, .90, 3.0                      # flats 30 cm, stair hall 15 cm (written), balcony walls 90 cm
ROOF, TOP, RIDGE = 21.50, 24.00, 25.50
ST = {**{f: f"{k} {'ground floor' if k == 0 else f'floor {k}'}" for k, f in enumerate(FLOORS[:7])}, ROOF: "7 attic", TOP: "8 roof"}
join = lambda *g: unary_union([q.buffer(2e-3, join_style=2) for p in g for q in S.polys(p)]).buffer(-2e-3, join_style=2)
prec = lambda g: shapely.set_precision(g, 1e-4)
up = lambda g, u, d0, d1, o=(0, 0): S.upright(g, u, d0, d1, o=o)

# ---- outlines, corner points of the balcony and wall lines (plan of floor 1; the same on the other floors)
FULL = Polygon([(-2.0, 19.895), (1.1, 19.895), (1.1, 19.695), (19.2, 19.695), (19.2, 19.895), (22.3, 19.895), (22.3, 17.995), (22.1, 17.995), (22.1, 13.592), (22.3, 13.592), (22.3, 8.245), (20.4, 8.245), (20.4, 8.645),
                (18.8, 8.645), (18.8, 5.945), (15.772, 5.945), (15.772, .8), (15.97, .8), (15.97, -2.0), (14.42, -2.0), (14.42, -1.8), (6.72, -1.8), (6.72, -2.0), (4.32, -2.0), (4.32, -.1), (4.52, -.1), (4.52, 8.445),
                (-.1, 8.445), (-.1, 8.245), (-2.0, 8.245), (-2.0, 13.592), (-1.8, 13.592), (-1.8, 17.995), (-2.0, 17.995)])
LOW = Polygon([(-.1, 17.995), (20.4, 17.995), (20.4, 8.645), (18.8, 8.645), (18.8, 5.945), (14.07, 5.945), (14.07, 2.2), (14.42, 2.2), (14.42, -.1), (6.22, -.1), (6.22, 8.645), (-.1, 8.645)])                    # ground floor
BALC = [box(-2.0, 17.995, 1.1, 19.895), box(19.2, 17.995, 22.3, 19.895), box(-2.0, 8.245, -.1, 13.592), box(20.4, 8.245, 22.3, 13.592), box(4.32, -2.0, 6.72, -.1), box(14.42, -2.0, 15.97, .8)]
STAIR, FIRE, LIFT = box(7.65, 8.845, 12.69, 10.245), box(15.65, 6.145, 18.6, 8.645), box(9.305, 11.845, 11.005, 13.542)      # voids
AIR = [box(8.645, 13.142, 9.105, 13.642), box(11.205, 13.142, 11.655, 13.642)]                                                # H.B 50 x 50
HALLS = [box(6.4, 8.845, 13.9, 11.645), box(12.87, 7.245, 15.65, 8.645) | box(14.45, 6.145, 15.65, 7.3)]                     # stair hall, landing of the fire stair: thin slab
# windows: (from, to) left to right as seen from outside, along the middle glass line
def ew(x, ys, w, out):                                        # east or west wall: out = -1 west, +1 east
    return [((x, y + w), (x, y)) if out < 0 else ((x, y), (x, y + w)) for y in ys]
def ns(y, xs, w, out):
    return [((x, y), (x + w, y)) if out < 0 else ((x + w, y), (x, y)) for x in xs]
WIN = ns(8.77, [1.56, 18.80], 1.3, -1) + ns(-1.475, [7.645, 11.495], 1.3, -1) + ew(-1.475, [15.143], 1.3, -1) + ew(.025, [10.095], 1.3, -1) + ew(4.845, [5.295, 1.748], 1.3, -1) + ns(19.37, [2.225, 5.05, 7.875, 11.125, 13.95, 16.775], 1.3, 1)
WIN_E = ew(21.775, [15.143], 1.3, 1) + ew(20.275, [10.345], 1.3, 1) + ew(15.445, [4.503, 2.075], 1.3, 1)
SMALL = ew(4.845, [7.295], .5, -1) + ew(12.82, [7.695], .5, 1)
WIN0 = ns(8.77, [1.56, 18.845], 1.3, -1) + ns(.025, [7.645, 11.495], 1.3, -1) + ew(.025, [14.893, 10.095], 1.3, -1) + ew(6.345, [5.295, 1.748], 1.3, -1) + ns(17.87, [2.225, 4.938, 7.763, 11.125, 13.95, 16.775], 1.3, 1)
WIN0_E = ew(20.275, [15.393, 10.095], 1.3, 1) + ew(13.945, [4.60], 1.3, 1) + ew(13.945, [2.20], 1.175, 1)
SMALL0 = ew(13.945, [7.295], .5, 1)
AIRWIN = [((8.65, 13.092), (9.10, 13.092)), ((8.65, 13.692), (9.10, 13.692)), ((11.21, 13.092), (11.65, 13.092)), ((11.21, 13.692), (11.65, 13.692))]
NICHE = [box(1.56, 8.44, 2.86, 8.645), box(7.645, -1.81, 8.945, -1.6), box(11.495, -1.81, 12.795, -1.6), box(-1.81, 15.143, -1.6, 16.443), box(21.9, 15.143, 22.11, 16.443)] + [box(4.51, a, 4.72, b) for a, b in ((7.295, 7.795), (5.295, 6.595), (1.748, 3.048))] + [box(x, 19.495, x + 1.3, 19.705) for x in (2.225, 5.05, 7.875, 11.125, 13.95, 16.775)] + [box(15.57, 2.075, 15.78, 3.375), box(15.57, 4.503, 15.78, 5.803)]
FLUES = [box(-1.35, 17.495, -.85, 17.745), box(21.15, 17.495, 21.65, 17.745), box(5.90, 8.895, 6.205, 9.145), box(14.095, 8.895, 14.40, 9.145), box(9.37, 4.745, 9.87, 4.995), box(9.97, -1.35, 10.22, -.85)]
FLUES0 = [box(.15, 17.495, .40, 17.745), box(19.90, 17.495, 20.15, 17.745), box(5.90, 8.895, 6.205, 9.145), box(14.095, 8.895, 14.40, 9.145), box(9.52, 4.745, 10.02, 4.995), box(10.12, .145, 10.37, .395)]
PIPES0 = [(.10, 18.09), (20.06, 18.13), (-.23, 8.79), (20.49, 8.82), (6.37, -.22), (14.53, .14)]                           # the same pipes on the ground floor plan
PIPES = [(.02, 18.10), (20.32, 18.10), (-.17, 8.44), (20.50, 8.90), (6.39, -.22), (14.54, .38)]                                # drains in the balcony floors


# ---- walls and doors of a plan
def signs(s):
    """sign boxes of water heaters (ELEK.ŞOH., H.KOMBİ) on the wall layer"""
    T = [s.pts(e)[0] for e in s.ents(kind="text") if "ELEK" in e.text or "KOMB" in e.text]; out = set()
    for e in s.ents(layer="duvar", kind=["line", "poly"]):
        p = s.pts(e)
        if s.line(e).length < 1.3 and np.ptp(p[:, 0]) + np.ptp(p[:, 1]) > .004 and any(np.abs(p.mean(0) - t).max() < .5 for t in T) and min(np.ptp(p[:, 0]), np.ptp(p[:, 1])) > .0004: out.add(e.handle)
    return out


class Plan:
    """the walls of a floor plan as closed faces and its doors from their swings"""
    def __init__(self, s, extra=(), drop=(), reach=.16, layer="duvar|kolon|emsal&kolon", region=(-2.6, -2.6, 22.9, 20.6)):
        bad = signs(s) | set(drop); es = [e for e in s.ents(layer=layer, kind=["line", "poly"], box=region) if s.line(e).length > .004 and e.handle not in bad]
        es = [e for e in es if e.kind == "poly" or min(np.ptp(s.pts(e)[:, 0]), np.ptp(s.pts(e)[:, 1])) < .004]; L = s.lines(es); V = np.array([c for l in L for c in l.coords])
        snap = lambda p: V[np.linalg.norm(V - p, axis=1).argmin()]                                     # closing lines run between drawn points
        ls = noded(L + [LineString([snap(a), snap(b)]) for a, b in extra], .006); ls = noded(ls + caps(ls, .30, .006), .006); add = closings(ls, reach, .006); ls = noded(ls + add, .006)
        self.s, self.add = s, add; self.faces = [f for f in polygonize(unary_union(ls)) if 2 * f.area / f.length < .36 and 1e-4 < f.area < 8]
        self.W = join(*self.faces); lay = "kapı|SıVA"; self.swing = swings(s, s.ents(layer=lay, kind="arc", box=region), s.ents(layer=lay, kind=["line", "poly"], box=region), es)
        self.doors = {h: (g, w) for h, g, w in self.swing if g is not None}; self.odd = [(h, w) for h, g, w in self.swing if g is None]


PLASTER = [hex(i)[2:].upper() for i in range(0x16BFB3, 0x16BFC5)] + ["C3512"]                          # second lines 2 cm beside the walls of the south flat
wide = lambda g: max(np.ptp(np.asarray(g.exterior.coords), axis=0))


# ---- windows and doors
def sash(w, z0, z1, right=False):
    """window of the facades: frame 5 cm, on one half a sash with a 5 cm frame, a fixed pane beside it, the upright of 5 + 5 cm between them. Same result as parts.fields, in (s, z)"""
    R = box(0, z0, w, z1); m = w / 2; f = .05; a = box(f, z0 + f, m - .001, z1 - f); g = box(.11, z0 + .10, m - .05, z1 - .10); b = box(m + .05, z0 + f, w - f, z1 - f); fl = (lambda q: shapely.affinity.scale(q, -1, 1, origin=(m, 0))) if right else (lambda q: q)
    a, g, b = map(fl, (a, g, b)); return [(R - a - b, 0.0), (a - g, .012)], unary_union([g, b])


def single(w, z0, z1):
    R = box(0, z0, w, z1); a = box(.05, z0 + .05, w - .05, z1 - .05); g = a.buffer(-.03, join_style=2); return [(R - a, 0.0), (a - g, .012)], g


def balcony_leaf(w, z0, z1):
    """balcony and terrace door of the facades: three rectangles, 80, 50 and 20 cm wide -> frame and stile, recessed field, glass"""
    R = box(0, z0, w, z1); a = box(.15, z0 + .15, w - .15, z1 - .15); g = box(.30, z0 + .30, w - .30, z1 - .30); return [(R - a, 0.0), (a - g, .02)], g


def glazing(items, sill=True):
    """[((p, q), z0, z1, style)] -> frames, glass, sills"""
    fr, gl, si = [], [], []
    for (p, q), z0, z1, st in items:
        w = float(np.linalg.norm(np.subtract(q, p))); f, g = {"left": sash, "right": lambda *a: sash(*a, right=True), "one": single, "door": balcony_leaf}[st](w, z0, z1); a, b = P.set_in(p, q, f, g, depth=.05 if st == "door" else .03); fr.append(a); gl.append(b)
        if st in ("left", "right", "one") and sill:
            u = np.subtract(q, p) / w; si.append(up(box(0, z0 - .03, w, z0), u, -.125, .15, o=p))
    return S.union(fr), S.union(gl), S.union(si)


def across(p, q, t0, t1):
    """the opening outline of a window line p-q (left to right from outside): t0 inside, t1 outside of the line"""
    p, q = np.asarray(p, float), np.asarray(q, float); u = (q - p) / np.linalg.norm(q - p); n = np.array([u[1], -u[0]]); return Polygon([p - n * t0, q - n * t0, q + n * t1, p + n * t1])


def openings_of(wins, z):
    """windows of 1.50 height over a sill of 90 cm, small ones 50 x 50 below the same head"""
    it, ho = [], []
    for pq, st in wins:
        w = float(np.linalg.norm(np.subtract(*pq))); z0 = z + (.90 if w > .9 else 1.90); it.append((pq, z0, z + 2.40, st)); t = .05 if any(np.allclose(pq[0], q) for a in AIRWIN + SMALL[1:] for q in a) else .125; ho.append((across(*pq, t, t), z0 - .03, z + 2.40))
    return it, ho


def leafs(items, F, h, fields=()):
    """inner doors as the sections draw them: a frame of 5 cm and a plain leaf"""
    return P.doors([(g, wide(g), "") for g in items], F, h, fields=fields)


def lift_door(F):
    """front of the lift in the shaft opening: frame lines and leaf of the plan, 2.20 high (section B-B)"""
    return S.prism(box(9.305, 11.695, 11.005, 11.745), F, F + 2.20) - S.prism(box(9.655, 11.68, 10.655, 11.715), F + .02, F + 2.10) + S.prism(box(10.15, 11.690, 10.16, 11.72), F + .02, F + 2.10)


# ---- stairs
def main_stair(F, first=7.65, n=19):
    """straight flight of the stair hall: n risers of the plan (19, on the ground floor 18), treads 28 cm, its sloping rail with three posts (section A-A)"""
    r = H / n; T = [box(first + .28 * k, 8.845, first + .28 * (k + 1), 10.045) for k in range(n - 1)]; m = P.flight(T, F, r, waist=.12, above=HALL)
    z = lambda x: F + r + (x - first) / .28 * r; x0, x1 = first, 12.69; y0, y1 = 9.965, 10.045; band = Polygon([(x0 - .14, z(x0) + .92), (x0, z(x0) + .92), (x1, z(x1) + .92), (x1 + .16, z(x1) + .92), (x1 + .16, z(x1) + 1.15), (x1, z(x1) + 1.15), (x0, z(x0) + 1.15), (x0 - .14, z(x0) + 1.15)])
    rail = up(band, (1, 0), -y1, -y0); xm = first + .28 * 8; posts = [S.prism(box(a, 9.98, a + .05, 10.03), z0 - .02, z1) for a, z0, z1 in ((x0, F + r, z(x0) + .95), (xm, F + 9 * r, z(xm) + .95), (x1, F + H, z(x1) + .95))]
    return m, rail + S.union(posts), T


def landing_guard(F):
    """solid guard over the lower flight: outline of the plan with its narrow middle, 90 cm high (section B-B), closing the gap of 20 cm between landing and flight"""
    g = Polygon([(7.65, 10.045), (12.69, 10.045), (12.69, 10.245), (11.355, 10.245), (11.235, 10.125), (9.065, 10.125), (8.945, 10.245), (7.65, 10.245)]); gap = box(9.065, 10.12, 11.235, 10.245)
    return S.prism(g, F - HALL, F + .90) + S.prism(gap | box(8.9, 10.12, 11.4, 10.245), F - HALL, F)


def fire_stair(F):
    """two flights of eight risers (16 x 18.75), landing at half height"""
    r = H / 16; A = [box(15.65 + .25 * k, 7.445, 15.90 + .25 * k, 8.645) for k in range(7)]; B = [box(17.15 - .25 * k, 6.145, 17.40 - .25 * k, 7.345) for k in range(7)]; land = box(17.40, 6.145, 18.60, 8.645); m = P.flight(A + [land] + B, F, r, waist=.12, above=HALL, landing=HALL)
    z = [F + r + .02, F + 1.5, F + 1.5 + r, F + 3.0]; path = [(15.68, 7.415), (17.37, 7.415), (17.37, 7.375), (15.68, 7.375)]; return m, S.balustrade(path, z, ((.45, .48), (.84, .90)), bar=.02, every=.5, wide=.04, ends=.04), A + [land] + B


LIGHT = box(17.60, 5.945, 18.40, 6.145)                       # opening of the fire stair, floors 1 to 6: place of the plans, height of the south facade (+0.90 to +2.40 over the floor)


def light_guard(F):
    """the half landing passes behind the opening 60 cm over its lower edge: railing on the edge of the landing"""
    return S.balustrade([(17.46, 6.175), (18.54, 6.175)], F + H / 2, ((.45, .48), (.94, 1.00)), bar=.02, every=.12, wide=.04, ends=.04)


def storey(sh, w, F, first=False, attic=False, group="block", name="floor1", gap_door=None):
    """a flats floor of three flats. first: its slab closes the niches below; attic: floor 6 of block A with the inner stair"""
    st = ST[F]; add = lambda n, m, kind, why="": w.add(n, m, group, st, kind, why); key = (name,)
    if key not in _P: _P[key] = Plan(sh["A_" + name], extra=[((20.15, 9.2), (20.4, 9.2))], drop=PLASTER)
    X = _P[key]; it, ho = openings_of([(q, "left") for q in WIN] + [(q, "right") for q in WIN_E] + [(q, "one") for q in SMALL + AIRWIN], F)
    D = {k: v for k, v in X.doors.items()}; own = [box(5.70, 15.145, 6.60, 15.245), box(20.45, 13.592, 21.25, 13.842), box(12.87, 8.645, 13.85, 8.845)]              # three swings without jamb lines; their openings lie between the drawn wall ends
    out = [g for g, wd in D.values() if any(b.distance(g) < .02 for b in BALC)] + [own[1]]; inn = [g for g, wd in D.values() if not any(b.distance(g) < .02 for b in BALC)] + [own[0], own[2]]
    entry = [g for g in inn if g.distance(Point(6.95, 11.75)) < .1 or g.distance(Point(13.35, 11.75)) < .1 or g.distance(Point(6.95, 8.75)) < .1]; inn = [g for g in inn if g not in entry]
    if attic: inn = [g for g in inn if g.distance(Point(4.65, 13.79)) > .1] + [box(3.30, 13.742, 4.20, 13.842)]           # living room door: section A-A draws it free beside the stair, the plan behind its upper steps
    lift = box(9.305, 11.645, 11.005, 11.845); holes = ho + [(g, F, F + 2.40) for g in out + entry] + [(g, F, F + 2.10) for g in inn] + [(lift, F, F + 2.20), (LIGHT, F + .90, F + 2.40)]
    W = join(X.W, box(1.1, 18.845, 1.35, 19.495), box(1.1, 19.245, 2.225, 19.495), box(6.22, -.1, 6.97, .145), box(6.72, -1.6, 6.97, .145), box(20.15, 8.645, 20.4, 9.195), box(13.85, 8.645, 13.95, 8.845), box(15.50, 5.803, 15.772, 5.95), box(11.17, 4.35, 11.27, 6.195), box(11.17, 4.40, 13.60, 4.50), box(6.72, -1.6, 7.645, -1.35), box(9.105, 11.645, 11.205, 13.742) - box(9.305, 11.80, 11.005, 13.542)); W = W - unary_union([a.buffer(-1e-3) for a in AIR])
    if attic: W = join(W, box(4.15, 13.742, 5.25, 13.842), box(6.15, 12.795, 6.25, 13.80)) - box(6.15, 11.845, 6.4, 12.795)             # beside the inner stair the wall is 5 cm thicker (line at x = 6.15)
    [print(f"  ? {st}: door without wall at both ends", np.round(g.bounds, 2).tolist(), e) for g, e in loose(W, out + inn + entry)]
    add("walls and columns", P.openings(W, F, F + H - SLAB, holes) + S.prism(box(6.15, 11.845, 6.4, 12.795), F + 2.40, F + H - SLAB) if attic else P.openings(W, F, F + H - SLAB, holes), "wall")
    fr, gl, si = glazing(it); a, b, _ = glazing([(_line(g), F, F + 2.40, "door") for g in out]); add("balcony doors", a, "door"); add("panes of the balcony doors", b, "door"); add("window frames", fr, "frame"); add("glass", gl, "glass"); add("window sills", si, "frame")
    add("doors", leafs(inn, F, 2.10) + leafs(entry, F, 2.40) + lift_door(F), "door"); fl = FLUES; add("flues", S.prism(prec(unary_union(fl) - W), F, F + H - SLAB), "wall")
    void = unary_union([STAIR, FIRE, LIFT, *AIR]); halls = unary_union(HALLS); full = FULL if first else FULL - unary_union(NICHE)
    add("floor slab", S.prism(prec(full - halls - void), F - SLAB, F) + S.prism(prec(halls - void), F - HALL, F), "slab"); add("balcony walls", balcony_walls(F), "wall")
    add("hung ceilings", ceilings(X, F, SPOTS), "slab"); add("guard of the landing", landing_guard(F), "wall"); return X


_P = {}
SPOTS = [(9.5, 15.8), (10.8, 15.8), (9.5, 14.5), (10.8, 14.5), (8.3, 12.3), (12.0, 12.3), (5.6, 7.7), (12.1, 7.9)]           # shower rooms, baths and WCs
SPOTS0 = [(9.5, 15.8), (10.8, 15.8), (9.5, 14.5), (10.8, 14.5), (8.3, 12.3), (12.0, 12.3), (12.6, 7.9)]


def _line(g):
    """the middle line of a door opening in an outer wall, left to right from outside"""
    x0, y0, x1, y1 = g.bounds; c = g.centroid; e = [b for b in BALC if b.distance(g) < .02]
    if x1 - x0 < y1 - y0:
        o = 1 if any(b.contains(Point(x1 + .3, c.y)) for b in (e or [box(x1, -9, 99, 99)])) else -1; return ((c.x, y0), (c.x, y1)) if o > 0 else ((c.x, y1), (c.x, y0))
    o = 1 if any(b.contains(Point(c.x, y1 + .3)) for b in e) else -1; return ((x1, c.y), (x0, c.y)) if o > 0 else ((x0, c.y), (x1, c.y))


def ceilings(X, F, spots):
    """hung ceilings of the wet rooms at 2.20 (section B-B)"""
    shut = join(*[g.buffer(.01, join_style=2) for g, _ in X.doors.values()], box(4.72, 7.295, 4.97, 7.795), box(12.77, 7.695, 12.87, 8.195), box(13.82, 7.295, 14.07, 7.795), *[across(p, q, .05, .05) for p, q in AIRWIN]); R = rooms(FULL.buffer(.5), S.polys(X.W), S.polys(shut)); out = []
    for p in spots:
        r = [q for q in R if q.contains(Point(p)) and q.area < 8]
        if r: out.append(S.prism(prec(min(r, key=lambda q: q.area).buffer(-1e-3)), F + 2.20, F + 2.25))
        else: print("  ? no closed room for a hung ceiling at", p)
    return S.union(out)


def balcony_walls(F):
    ring = unary_union([(FULL - FULL.buffer(-.10, join_style=2)) & b for b in BALC]); return S.prism(prec(ring), F, F + EDGE)


def ground(sh, w, group="block"):
    F = FLOORS[0]; st = ST[F]; add = lambda n, m, kind, why="": w.add(n, m, group, st, kind, why)
    X = Plan(sh["A_ground"], extra=[((6.22, 7.15), (6.22, 7.3)), ((6.4, 7.3), (6.4, 7.25)), ((9.97, .15), (9.97, -.1)), ((14.1, 9.15), (14.1, 8.9)), ((-.1, 8.95), (-.1, 8.9)), ((7.85, 8.85), (7.85, 8.65))])
    it, ho = openings_of([(q, "left") for q in WIN0] + [(q, "right") for q in WIN0_E] + [(q, "one") for q in SMALL0 + AIRWIN], F); D = [g for g, _ in X.doors.values()]
    far = lambda g, x, y: g.distance(Point(x, y)) < .15; house = [g for g in D if far(g, 6.31, 7.8) or far(g, 6.31, 8.35)]; terr = [g for g in D if far(g, .03, 9.35) or far(g, 20.28, 9.6) or far(g, 14.3, 1.5)] + [box(9.17, -.1, 9.97, .145)]
    fire = [g for g in D if far(g, 14.9, 6.05)]; inn = [g for g in D if not any(g is q for q in house + terr + fire)] + [box(7.90, 7.60, 8.15, 8.60)]; entry = box(6.22, 7.30, 6.40, 8.60)
    lift = box(9.305, 11.645, 11.005, 11.845); holes = ho + [(g, F, F + 2.40) for g in terr + [entry]] + [(g, F, F + 2.10) for g in inn] + [(lift, F, F + 2.20)]
    W = join(X.W, box(6.22, 8.60, 6.40, 8.65), box(9.105, 11.645, 11.205, 13.742) - box(9.305, 11.80, 11.005, 13.542), box(18.8, 8.645, 18.845, 8.895), box(18.18, 17.745, 18.95, 17.995), box(13.9, 8.645, 18.8, 8.895)) - unary_union([a.buffer(-1e-3) for a in AIR]) - box(18.845, 8.6, 20.145, 8.9)
    [print(f"  ? {st}: door without wall at both ends", np.round(g.bounds, 2).tolist(), e) for g, e in loose(W, terr + [entry] + inn + fire)]
    add("walls and columns", P.openings(W, F, F + H - SLAB, holes) - S.prism(unary_union(fire).buffer(.02, join_style=2), 0, 2.10), "wall"); fr, gl, si = glazing(it); a, b, _ = glazing([(_line0(g), F, F + 2.40, "door") for g in terr]); add("terrace doors", a, "door"); add("panes of the terrace doors", b, "door"); add("window frames", fr, "frame"); add("glass", gl, "glass"); add("window sills", si, "frame")
    lv = [box(.06, F + .02, .45, F + 2.34), box(.52, F + .02, 1.24, F + 2.34)]; gls = unary_union([q.buffer(-.10, join_style=2) for q in lv]); f = [(box(0, F, 1.30, F + 2.40) - unary_union(lv), 0.0), (unary_union(lv) - gls, .03)]; a, b = P.set_in((6.31, 8.60), (6.31, 7.30), f, gls, depth=.05)
    add("house door", a + b, "door"); add("doors", leafs(inn, F, 2.10) + leafs(fire, 0, 2.10) + lift_door(F), "door"); add("flues", S.prism(prec(unary_union(FLUES0) - W), F, F + H - SLAB), "wall"); add("hung ceilings", ceilings(X, F, SPOTS0), "slab")
    low = join(FOOT, *fire); body = LOW - LIFT - low; ring = LOW - LOW.buffer(-.25, join_style=2); pit = box(9.105, 11.645, 11.205, 13.742)
    add("fill under the ground slab", S.prism(prec(LOW.buffer(-.25, join_style=2) - pit - low), -.10, F - .10), "ground"); add("ground slab", S.prism(prec(body), F - .10, F) + S.prism(prec(ring - low), -.10, F - .10) + S.prism(prec(low), -.10, 0), "slab"); add("lift pit", S.prism(pit - LIFT, -1.10, F - .10) + S.prism(pit, -1.20, -1.10), "wall")
    add("terraces", S.prism(TERRACE, -.10, F - .02), "slab", "outline of the ground floor plan (TERAS); level 2 cm below the floor, no sheet writes one, sections and facades leave the terraces out")
    zr_ = lambda x, y: float(np.interp(x, [-1.6, 6.22], [0.0, F])); add("ramp to the house door", S.tin(RAMP, zr_, -.10, step=1.3), "slab"); add("kerb of the ramp", S.tin(box(-1.6, 7.095, 6.22, 7.145), lambda x, y: zr_(x, y) + .08, -.10, step=1.3), "wall", "double line on the plan; 8 cm high like the other kerbs")
    add("steps in the fire stair hall", S.steps([box(14.07, y, 15.65, y + .25) for y in (6.945, 7.195)], 0, F / 3, base=0), "stair", "the plan of block B writes +-0.00 behind the fire door, the flight needs +0.50 for its 16 risers: three risers between them, no sheet draws them")
    return X


TERRACE = unary_union([box(-1.6, 8.645, 4.5, 19.495), box(15.8, 8.645, 21.9, 19.495), box(4.72, -1.6, 6.22, 4.745), box(6.0, -1.6, 14.6, .2), box(14.0, -1.6, 15.57, 4.5)]) - LOW
RAMP = box(-1.6, 7.145, 6.22, 8.645)
FOOT = box(14.07, 6.145, 18.60, 7.445) - box(14.0, 6.0, 14.42, 6.345)          # low part of the fire stair hall, +-0.00


def _line0(g):
    x0, y0, x1, y1 = g.bounds; c = g.centroid
    if x1 - x0 < y1 - y0: return ((c.x, y0), (c.x, y1)) if c.x > 10 else ((c.x, y1), (c.x, y0))
    return ((x0, c.y), (x1, c.y))


# ---- roof storeys
SLOPE = (3.10 / 10.76, 3.10 / 10.46)                          # section A-A and four facades: ridge +25.50 at x = 10.15, +22.40 at x = -.61 and 20.61
PW, PE = S.Plane(RIDGE - 10.15 * SLOPE[0], SLOPE[0]), S.Plane(RIDGE + 10.15 * SLOPE[1], -SLOPE[1])
THICK = .10
zr = lambda x: min(PW(x, 0), PE(x, 0))
TOPF = unary_union([FULL, box(18.8, 8.445, 20.4, 8.645)]) - box(6.22, -2.1, 6.72, -1.8)                                             # roof storey: also the south edge at x 18.8 to 20.4 stands 20 cm out
under = lambda g, z0: S.under_roof(prec(g), z0, [PW.shift(-THICK), PE.shift(-THICK)])                    # up to the underside of the gable roof


OUT_ = TOPF.buffer(.02, join_style=2)                         # the band of slab edge and parapet stands 2 cm out of the wall: all facades draw its lower edge +21.20 as a line round the house


def parapet(sh, b, cut=None):
    """10 cm wall round the roof storey, +21.50 to +22.40 with the thin cap of the system details, and the grooves to cut out of wall and slab edge: upright ones where the facades of this block draw
    lines on the band (south, west, east; the north facade has none)"""
    at = lambda k: [u for u in sorted({round(float(q[0, 0]), 3) for e in sh[f"{b}_{k}"].ents(kind="line") for q in [sh[f"{b}_{k}"].pts(e)] if abs(np.ptp(q[:, 0])) < .003 and abs(q[:, 1].min() - 21.2) < .02 and abs(q[:, 1].max() - 22.4) < .02})]
    lines = [box(u - .015, -2.1, u + .015, -1.7) for u in at("south") if 4.5 < u < 15.8] + [box(-2.1, -u - .015, -1.7, -u + .015) for u in at("west") if 8.4 < -u < 19.8] + [box(22.0, u - .015, 22.4, u + .015) for u in at("east") if 8.4 < u < 19.8]
    cut = box(0, 0, 0, 0) if cut is None else cut; skin = OUT_.buffer(.01) - OUT_.buffer(-.025, join_style=2); g = OUT_ - TOPF.buffer(-.10, join_style=2)
    return S.prism(prec(g - cut), ROOF, ROOF + EDGE - CAP), S.prism(prec(unary_union(lines) & skin), ROOF - SLAB - .1, ROOF + EDGE - CAP), S.prism(prec(cap_of(g) - cut), ROOF + EDGE - CAP, ROOF + EDGE)


CAP = .03
CAPS = "both system details draw it; sections and facades show one line at +22.40"
cap_of = lambda g: g.buffer(.025, join_style=2)                # both system details: cap 3 cm high, 1 to 3 cm wider than the wall on both sides


def chimney(g, z0, z1, cap=.05):
    return S.prism(g, z0, z1 - cap) + S.prism(g.buffer(cap, join_style=2), z1 - cap, z1)


def ladder(y0, y1, x, wall, F, axis="x"):
    """iron ladder to the hatch as both roof plans draw it: 3 cm bars, 50 cm wide, held 25 cm off the wall by brackets; a rung every 30 cm. x: its front line, wall: face of the wall behind it"""
    pt = (lambda a, b, *z: (a, b, *z)) if axis == "x" else (lambda a, b, *z: (b, a, *z)); ys = (y0 + .015, y1 - .015); t = .03; x += t / 2
    post = lambda y: S.prism(Point(pt(x, y)).buffer(t / 2, cap_style=3), F, TOP - .02)
    return S.union([post(y) for y in ys] + [S.bar(pt(x, ys[0], z), pt(x, ys[1], z), .025) for z in np.arange(F + .30, TOP - .1, .30)] + [S.bar(pt(x, y, z), pt(wall, y, z), t) for y in ys for z in (F + .45, F + 1.35)])


def panels(x0, y0, zf, lift=.06):
    """solar collectors: four panels of 1.00 x 2.00 side by side on a surface zf(x, y)"""
    return S.union([S.M.hull_points(np.array([(x, y, zf(x, y) + d) for x in (a + .02, a + .98) for y in (y0, y0 + 2.0) for d in (lift, lift + .07)])) for a in (x0, x0 + 1, x0 + 2, x0 + 3)] + [S.M.hull_points(np.array([(x, y, zf(x, y) + d) for x in (x0 + .1, x0 + 3.9) for y in (b, b + .05) for d in (-.02, lift)])) for b in (y0 + .4, y0 + 1.5)])


def machine(add, steps, air3=None):
    """lift machine: platform +22.50 on the shaft walls, steps, air shafts"""
    hb = [box(8.545, 13.042, 9.245, 13.742), box(11.055, 13.042, 11.755, 13.742)]; e = steps + .75 if steps < 8.52 else steps + .60; pf = box(e, 11.845, 11.205, 13.742) - unary_union(hb)
    add("lift head", S.prism(prec(pf - LIFT), ROOF, 22.35) + S.prism(prec(pf), 22.35, 22.50), "slab"); d = (e - steps) / 3
    add("steps to the lift machine", S.steps([box(steps + d * k, 11.845, steps + d * (k + 1), 13.042) for k in range(3)], ROOF, .25, base=ROOF) - S.prism(LIFT, ROOF, 22), "stair"); return hb


def attic(sh, w, group="block"):
    """+21.50 of block A: upper room of the flat with the inner stair, a flat of 46 m2, stair hall and lift machine, two small terraces, all under the gable roof; common terrace on the south wing"""
    F = ROOF; st = ST[F]; add = lambda n, m, kind, why="": w.add(n, m, group, st, kind, why); fire = box(12.49, 5.945, 18.8, 8.645); inner = box(4.2, 11.342, 5.25, 13.742) | box(4.2, 11.845, 6.15, 13.742)
    void = unary_union([STAIR, FIRE, LIFT, *AIR, inner]); halls = unary_union(HALLS); par, groove, cap = parapet(sh, "A", fire)
    add("floor slab", S.prism(prec(OUT_ - halls - void), F - SLAB, F) + S.prism(prec(halls - void), F - HALL, F) - groove, "slab");     # ---- walls: lines of the attic plan; outer walls 25 cm, stair hall 20, inner walls 10
    hall = [box(6.2, 8.645, 6.4, 11.845), box(6.15, 8.645, 6.4, 9.145), box(6.15, 11.345, 6.4, 11.845), box(6.4, 11.645, 13.9, 11.845), box(6.4, 8.645, 13.9, 8.845), box(13.9, 8.645, 14.1, 11.645), box(13.9, 11.345, 14.15, 11.845), box(13.9, 8.645, 14.4, 8.895), box(6.15, 12.795, 6.4, 15.242), box(6.2, 13.342, 6.475, 13.842), box(6.15, 14.992, 12.855, 15.242), box(12.605, 11.845, 12.855, 15.242)]
    outer = [box(2.3, 8.645, 6.2, 8.895), box(2.3, 8.645, 2.55, 11.645), box(2.3, 11.395, 4.2, 11.645), box(3.95, 11.395, 4.2, 13.992), box(3.95, 13.742, 6.2, 13.992), box(12.605, 15.2, 12.855, 19.595), box(14.1, 8.645, 18.8, 8.895), box(17.75, 8.645, 18.0, 19.595), box(12.8, 17.845, 17.8, 18.095)]
    thin = [box(15.05, 11.545, 15.15, 17.9), box(15.1, 13.045, 17.8, 13.145), box(14.1, 11.545, 17.8, 11.645), box(12.8, 15.142, 15.1, 15.242)]; gable = [box(18.7, 8.645, 21.97, 8.895), box(-1.67, 10.145, 2.35, 10.345)]
    W = join(*hall, *outer, *thin, *gable, box(6.15, 11.8, 6.4, 12.85)); H_ = F + 2.10; low = round(zr(2.3) - THICK - .04, 2)
    ow = [(((4.8, 8.77), (6.1, 8.77)), F + .60, F + 2.10, "left"), (((14.2, 8.77), (15.5, 8.77)), F + .60, F + 2.10, "right"), (((14.2, 17.97), (13.5, 17.97)), F + .60, F + 2.10, "one"), (((17.1, 17.97), (15.8, 17.97)), round(zr(17.1) - THICK - .06, 2) - 1.50, round(zr(17.1) - THICK - .06, 2), "left")]           # the last one stands lower, so that its 1.50 m fit under the roof
    od = [(box(14.2, 17.845, 15.0, 18.095), ((15.0, 17.97), (14.2, 17.97)), H_), (box(2.3, 9.095, 2.55, 9.895), ((2.425, 9.895), (2.425, 9.095)), low)]
    inn = [box(6.45, 11.645, 7.45, 11.845), box(12.905, 11.645, 13.85, 11.845), box(12.74, 8.645, 13.74, 8.845), box(15.05, 12.195, 15.15, 12.995), box(15.05, 13.195, 15.15, 14.095), box(14.15, 11.545, 15.05, 11.645), box(14.1, 15.142, 15.0, 15.242)]; ter = box(6.45, 8.645, 7.45, 8.845)
    holes = [(across(*pq, .125, .125), z0 - .03, z1) for pq, z0, z1, _ in ow] + [(g, F, z) for g, _, z in od] + [(g, F, H_) for g in inn] + [(ter, F, F + 2.20)]; body = P.openings(W, F, 26.0, holes) ^ under(box(-3, -3, 23, 21), F)
    add("walls", body, "wall"); fr, gl, si = glazing([(pq, z0, z1, k) for pq, z0, z1, k in ow]); a, b, _ = glazing([(pq, F, z, "door") for _, pq, z in od]); add("terrace doors", a, "door"); add("panes of the terrace doors", b, "door"); add("window frames", fr, "frame"); add("glass", gl, "glass"); add("window sills", si, "frame")
    # the roof ends 23 cm before the inner face of the parapet (gutter of the system detail), over a low wall of 20 cm; it follows the bays of the parapet
    R0 = box(-1.67, 8.645, 21.97, 19.595) - box(-9, 13.262, -1.47, 18.325) - box(21.77, 13.262, 30, 18.325); eaves = R0 - shapely.affinity.translate(R0, .20) & box(-9, 10.345, 0, 19.395) | R0 - shapely.affinity.translate(R0, -.20) & box(20, 8.895, 30, 19.395)
    add("north gable", under(R0 & (box(-9, 19.395, 12.605, 19.595) | box(18.0, 19.395, 30, 19.595)), F), "wall", "the facades show a closed gable behind the parapet, no thickness"); add("low walls under the eaves", under(eaves - unary_union(low_flues()), F), "wall", "system detail: the eaves rest on a low wall behind the gutter")
    terrace_door(add, F); add("doors", leafs(inn, F, 2.10), "door"); hb = machine(add, 8.495)
    # ---- the stair hall has its own slab +24.00 under the gable roof
    slab = Polygon([(5.95, 8.445), (14.3, 8.445), (14.3, 11.845), (13.305, 11.845), (13.305, 15.292), (5.95, 15.292)]); hatch = box(13.5, 9.427, 13.9, 10.224); sky = box(8.98, 10.625, 10.735, 11.405); SHO, SHI = box(13.645, 8.745, 13.95, 9.428), box(13.745, 8.845, 13.90, 9.328)
    db = KB; fl = [box(6.55, 15.242, 7.0, 15.592), box(13.4, 15.242, 13.65, 15.492)]
    add("slab over the stair hall", S.prism(prec(slab - hatch - sky - SHO - unary_union(hb) - W.buffer(.004, join_style=2)), 23.90, TOP), "roof"); add("skylight", S.prism(sky, 23.94, 23.97), "glass"); add("ladder to the hatch", ladder(9.574, 10.074, 13.65, 13.90, F), "guard")
    # ---- what the roof plan draws on the slab and the sections close under the tiles goes on through the slope: roof window, hatch, smoke flue
    lie = lambda g, a, b: S.M.hull_points(np.array([(x, y, zr(x) + d) for x, y in list(g.exterior.coords)[:4] for d in (a, b)])); edge = lambda g, t=.07: lie(g.buffer(t, join_style=2), -THICK, .08) - lie(g, -1, 1); light_, lid = box(8.28, 10.625, 10.035, 11.405), box(13.5, 9.62, 13.9, 10.42)
    add("roof window", edge(light_), "frame", "same size as the skylight in the slab, in the western slope beside the ridge; no sheet draws it"); add("pane of the roof window", lie(light_, .03, .05), "glass", "as the roof window")
    add("hatch in the roof", edge(lid) + lie(lid.buffer(.08, join_style=2), .08, .12), "door", "40 x 80 like the hatch in the slab under it, but 20 cm further north: there its lid clears the cap of the smoke flue; no sheet draws it")
    top = round(zr(13.645) + .48, 2); add("smoke flue", S.prism(SHO & box(0, 8.845, 30, 30), F, top - .05) - S.prism(box(12.7, 8.6, 13.76, 8.857), F, F + 2.11) + S.prism(SHO, zr(13.95) - THICK, top - .05) - S.prism(SHI, F + .1, top - .05) + S.prism(SHO.buffer(.05, join_style=2), top - .05, top) - body, "wall", "D.B: partition of the attic plan, closed on the fourth side and carried through the tiles with a cap; no sheet draws its upper end")
    # ---- gable roof with the holes of the two terraces, chimneys through it
    R = R0 - box(-9, -9, 1.97, 10.145) - box(12.855, 18.095, 17.75, 19.7); ch = unary_union([*hb, *db, *fl, SHO, light_.buffer(.07, join_style=2), lid.buffer(.07, join_style=2), box(-1.45, 17.395, -.75, 17.845), box(21.05, 17.395, 21.75, 17.845)])
    add("gable roof", S.roof_shell([(prec((R - ch) & box(-9, -9, 10.15, 99)), PW), (prec((R - ch) & box(10.15, -9, 99, 99)), PE)], THICK), "roof")
    add("air shafts", S.union([chimney(g, F, 25.78) for g in hb]) - S.prism(unary_union([box(8.645, 13.142, 9.145, 13.642), box(11.155, 13.142, 11.655, 13.642)]), F - 1, 25.6), "wall"); add("chimneys", S.union([chimney(g, F, 24.97) - S.prism(slab, 23.90, TOP) for g in db] + [chimney(g, F, 25.10) for g in fl] + [chimney(g, F, 22.70) for g in low_flues()]) - body, "wall")
    add("solar collectors", panels(-.898, 12.155, lambda x, y: zr(x)) + panels(18.08, 11.328, lambda x, y: zr(x)), "garden", "outline on the roof plan, they lie on the slope"); add("aerial", aerial(zr(7.35)), "garden", "circle with the word ANTEN on the roof plan, which draws it on the slab +24.00; here it stands on the gable roof above")
    # ---- head of the fire stair: open to the sky. The attic plan draws its 20 cm walls; the bedroom window beside it looks over them (south facade), nothing stands above +22.40 on any facade
    g = join(box(12.49, 7.045, 12.69, 8.645), box(12.49, 7.045, 14.45, 7.245), box(14.25, 6.3, 14.45, 7.245), box(14.07, 5.945, 14.42, 6.345), box(14.4, 5.945, 18.8, 6.145), box(18.6, 5.945, 18.8, 8.645))
    g = join(g, (OUT_ - TOPF.buffer(-.05, join_style=2)) & box(15.7, 5.8, 18.9, 8.645)); add("cap of the parapet", (cap + S.prism(prec(cap_of(g) - box(0, 8.645, 30, 9)), F + EDGE - CAP, F + EDGE)) - S.prism(prec(R0), F, 26), "slab", CAPS)
    tower = S.prism(prec(g), F, F + EDGE - CAP); add("parapet", par - groove - tower, "wall"); add("walls of the fire stair", tower, "wall", "height as the parapet: all four facades end at +22.40 here, the attic plan writes +24.50 at the landing")
    add("guard of the landing", landing_guard(F) + end_guard(F), "wall"); add("guard of the inner stair", S.prism(box(5.25, 11.815, 6.15, 11.845) | box(5.10, 11.342, 5.25, 12.842), F, F + 1.0) + S.prism(box(5.15, 11.342, 5.25, 12.842), F - SLAB, F), "guard"); add("guard of the fire stair", S.balustrade([(15.63, 7.40), (15.63, 8.62)], F, ((.45, .48), (.84, .90)), bar=.02, every=.12, wide=.04, ends=.04), "guard", "open edge over the last flight")


def terrace_door(add, F):
    """house door to the common terrace: 1.00 x 2.20 with a pane in its upper half (south facade)"""
    f = [(box(0, F, 1.0, F + 2.20) - box(.05, F + .02, .95, F + 2.15), 0.0), (box(.05, F + .02, .95, F + 2.15) - box(.15, F + 1.16, .87, F + 2.07), .012)]; a, b = P.set_in((6.45, 8.745), (7.45, 8.745), f, box(.15, F + 1.16, .87, F + 2.07)); add("door to the common terrace", a, "door"); add("pane of the terrace door", b, "glass")


SMOKE = Polygon([(13.396, 8.845), (13.896, 8.845), (13.896, 9.292)])          # D.B on the roof plans: smoke flue of the stair hall


KB = [box(5.796, 8.795, 6.205, 9.245), box(14.095, 8.795, 14.50, 9.245)]          # K.B +24.50: outside the stair hall on both roof plans


def end_guard(F):
    """the well of the main stair is open at its west end on the last storey, where no flight goes on: wall like the guard beside it"""
    return S.prism(box(7.55, 8.845, 7.65, 10.245), F, F + .90)


def aerial(z, c=(7.35, 10.49)):
    return S.cylinder(c, .03, z - .1, z + .75, 12) + S.cylinder((0, 0), .47, 0, .03, 28).rotate((40, 0, 0)).translate((c[0], c[1], z + .85))


def low_flues():
    """chimneys +22.70; the third one stands over its flue as on both roof plans (the attic plan of A has it 33 cm further south)"""
    return [box(-1.45, 17.395, -.75, 17.845), box(21.05, 17.395, 21.75, 17.845), box(9.416, 4.623, 10.116, 5.073), box(10.016, -1.45, 10.466, -.75)]


def inner_stair():
    """winding stair of the flat with two floors: the 19 riser lines of the attic plan (15.8 cm; section A-A 18)"""
    a, b = (6.15, 12.81), (5.18, 12.842); T = [box(6.15, 11.845, 6.4, 12.795), Polygon([(6.15, 11.845), a, (5.70, 11.845)]), Polygon([(5.70, 11.845), a, (5.25, 11.845)]), Polygon([(5.25, 11.845), a, (5.25, 12.40)]), Polygon([(5.25, 12.40), a, (6.15, 12.842), (5.25, 12.842)]),
         Polygon([(5.20, 12.842), (6.15, 12.842), (6.15, 13.238)]), Polygon([b, (6.15, 13.238), (6.15, 13.742)]), Polygon([b, (6.15, 13.742), (5.396, 13.742)]), Polygon([b, (5.396, 13.742), (4.836, 13.742)]), Polygon([b, (4.836, 13.742), (4.2, 13.742)]), Polygon([b, (4.2, 13.742), (4.2, 13.252)]), Polygon([b, (4.2, 13.252), (4.2, 12.842)])]
    return T + [box(4.2, 12.592 - .25 * k, 5.15, 12.842 - .25 * k) for k in range(6)]


def flat_roof(sh, w, group="block"):
    """+21.50 of block B: one terrace, stair hall with the lift machine under a slab at +24.00"""
    F = ROOF; st = ST[F]; add = lambda n, m, kind, why="": w.add(n, m, group, st, kind, why); void = unary_union([STAIR, LIFT, *AIR]); halls = HALLS[0]; par, groove, cap = parapet(sh, "B")
    add("roof slab", S.prism(prec(OUT_ - halls - void), F - SLAB, F) + S.prism(prec(halls - void), F - HALL, F) - groove, "slab"); add("parapet", par - groove, "wall"); add("cap of the parapet", cap, "slab", CAPS)
    O = Polygon([(6.146, 8.645), (14.096, 8.645), (14.096, 11.845), (13.101, 11.845), (13.101, 15.092), (6.146, 15.092)]); I = [box(6.396, 8.845, 13.896, 11.645), box(6.396, 11.845, 12.851, 14.842)]; hb = [box(8.541, 13.042, 9.241, 13.742), box(11.051, 13.042, 11.751, 13.742)]; hb3 = box(13.796, 11.545, 14.496, 12.245); flue = Polygon([(13.246, 8.845), (13.396, 8.845), (13.896, 9.292), (13.896, 9.426)])
    W = join(O - unary_union(I) - box(6.0, 8.6, 6.196, 11.145), box(6.146, 8.645, 6.396, 9.145)); doors = [box(6.446, 11.645, 7.446, 11.845)]; ter = box(6.45, 8.645, 7.45, 8.845)
    add("walls of the stair hall", P.openings(W - hb3, F, 23.90, [(g, F, F + 2.10) for g in doors] + [(ter, F, F + 2.20)]) + S.prism(flue, F, 23.90), "wall"); terrace_door(add, F); add("doors", leafs(doors, F, 2.10), "door"); hb = machine(add, 8.541)
    slab = Polygon([(5.946, 8.445), (14.296, 8.445), (14.296, 11.845), (13.301, 11.845), (13.301, 15.292), (5.946, 15.292)]); hatch = box(12.919, 11.045, 13.716, 11.445); sky = box(9.561, 10.625, 10.731, 11.145); al = unary_union([*hb, hb3])
    smoke = SMOKE; add("slab over the stair hall", S.prism(prec(slab - sky - hatch - al - SMOKE - unary_union(KB)), 23.90, TOP) + S.prism(sky.buffer(.10, join_style=2) - sky, TOP, TOP + .15), "roof"); add("rim of the smoke flue", S.prism(prec(smoke.buffer(.10, join_style=2) - smoke), TOP, TOP + .15), "roof", "D.B (duman bacasi): triangle on both roof plans; rim as at the skylight"); add("skylight", S.prism(sky, TOP + .10, TOP + .13), "glass"); add("hatch", S.prism(hatch, 23.95, TOP + .05), "door"); add("ladder to the hatch", ladder(13.069, 13.569, 11.195, 11.445, F, "y"), "guard")
    inn = unary_union([box(8.641, 13.142, 9.141, 13.642), box(11.151, 13.142, 11.651, 13.642), box(13.896, 11.645, 14.396, 12.145)]); add("air shafts", S.union([chimney(g, F, 24.50) for g in [*hb, hb3]]) - S.prism(inn, F - 1, 24.40), "wall")
    add("chimneys", S.union([chimney(g, F, 24.50) for g in KB] + [chimney(g, F, 22.70) for g in low_flues() + [box(6.546, 15.142, 6.996, 15.842), box(13.296, 15.142, 13.746, 15.842)]]) - S.prism(W, F, 23.90), "wall"); add("guard of the landing", landing_guard(F) + end_guard(F), "wall")
    tilt = lambda y0: (lambda x, y: F + .10 + (y - y0) * .30); add("solar collectors", panels(.025, 11.15, tilt(11.15), .02) + panels(16.571, 12.015, tilt(12.015), .02) + S.union([S.prism(box(x, y + 1.80, x + .05, y + 1.85), F, F + .62) for x0, y in ((.025, 11.15), (16.571, 12.015)) for x in (x0 + .1, x0 + 1.95, x0 + 3.85)]), "garden", "outline on the roof plan; tilt 17 degrees is mine: they stay behind the parapet, the facades do not show them")
    add("aerial", aerial(TOP + .0), "garden", "circle with the word ANTEN on the roof plan")


def both(sh):
    """block A and block B, each in its own frame"""
    C = World(); ground(sh, C); out = {}
    for F in FLOORS[1:6]: storey(sh, C, F, first=F == FLOORS[1])
    for k, F in enumerate(FLOORS[:6]):
        m, r, _ = main_stair(F, *((7.93, 18) if k == 0 else ())); C.add("main stair", m, "block", ST[F], "stair"); C.add("railing of the main stair", r, "block", ST[F], "guard"); m, r, _ = fire_stair(F); C.add("fire stair", m, "block", ST[F], "stair"); C.add("railing of the fire stair", r, "block", ST[F], "guard")
    WHY = "no sheet draws it: the landing passes behind the opening of the facade, which goes on to 90 cm over the landing"
    for F in FLOORS[1:6]: C.add("railing at the opening of the fire stair", light_guard(F), "block", ST[F], "guard", WHY)
    C.add("downpipes", S.union([S.cylinder(c, .05, FLOORS[1] - SLAB - .02, ROOF - SLAB, 16) for c in PIPES] + [S.cylinder(c, .05, 0.02, FLOORS[1] - SLAB - .22, 16) for c in PIPES0] + [S.bar((*a, FLOORS[1] - SLAB - .24), (*b, FLOORS[1] - SLAB), .08) for a, b in zip(PIPES0, PIPES)]), "block", ST[FLOORS[0]], "pipe", "the facades draw them on the ground floor, all plans mark them: on the ground floor 5 to 36 cm beside the upper ones, with a bend below the first floor")
    wc, wall_, z = (5.11, 7.80), (6.11, 4.58), FLOORS[1] - SLAB - .09; C.add("drain of the WC over the ramp", S.cylinder(wall_, .05, FLOORS[0] - .02, z, 16) + S.bar((*wc, z), (wall_[0], wc[1], z), .09) + S.bar((wall_[0], wc[1] + .045, z), (*wall_, z), .09) + S.cylinder(wc, .045, z, FLOORS[1] - SLAB, 16), "block", ST[FLOORS[0]], "pipe",
          "the ground floor plan has as many drain signs as the floors above: the one of the WC, which hangs over the ramp, stands here at the wall of the terrace; its way under the ceiling is mine")
    A, B = World(), World(); A.parts, B.parts = list(C.parts), list(C.parts); F = FLOORS[6]
    for w, up_ in ((A, True), (B, False)):
        storey(sh, w, F, attic=up_, name="floor6" if up_ else "floor1"); m, r, _ = main_stair(F); w.add("main stair", m, "block", ST[F], "stair"); w.add("railing of the main stair", r, "block", ST[F], "guard")
    A.add("railing at the opening of the fire stair", light_guard(F), "block", ST[F], "guard", WHY); m, r, _ = fire_stair(F); A.add("fire stair", m, "block", ST[F], "stair"); A.add("railing of the fire stair", r, "block", ST[F], "guard"); T = inner_stair(); m = P.flight(T, F, H / 19, waist=.12, above=SLAB, screw=False); A.add("inner stair", m, "block", ST[F], "stair"); r = H / 19
    A.add("wall beside the inner stair", (S.prism(box(5.15, 11.845, 5.25, 12.842), F, ROOF - SLAB) + S.prism(box(5.15, 12.842, 5.25, 13.742), F, F + 8 * r)) - m - S.union([S.prism(T[k], F + (k + 1) * r, F + H) for k in (5, 6)]), "block", ST[F], "wall", "double line of 10 cm on the floor plan")
    path, z = P.climb([(6.13, 11.86), (5.27, 11.86), (5.27, 12.83)], T, F, H / 19, F + H); A.add("railing of the inner stair", S.balustrade(path, z, ((.45, .48), (.84, .90)), bar=.02, every=.25, wide=.04, ends=.04), "block", ST[F], "guard"); attic(sh, A)
    B.add("guard of the fire stair", S.balustrade([(15.63, 7.40), (15.63, 8.62)], F, ((.45, .48), (.84, .90)), bar=.02, every=.12, wide=.04, ends=.04), "block", ST[F], "guard", "the fire stair ends here; open edge of its last flight"); flat_roof(sh, B)
    return {"A": A, "B": B}
