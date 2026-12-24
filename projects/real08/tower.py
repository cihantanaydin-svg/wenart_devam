"""real08: one tower in the frame of tower A. Floors 1 to 7 are the same: one storey is built once and stacked. Tower B is its mirror image, block C the same tower
turned by 90 degrees. Plan: place and width; facades: heights, sashes, railings; sections: slabs, stairs, roof."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from clay.sheet import gaps, opening
from clay.world import World

FLOORS = [7.30 + 3 * k for k in range(7)]; ROOF, TOP = 28.30, 31.30                  # written levels
SLAB, HALL, EDGE = 0.32, 0.15, 0.40                                                  # sections; edge of slab and balcony: 40 cm below the floor, 10 cm above it (facades)
ST = {**{f: f"{k + 4} floor {k + 1}" for k, f in enumerate(FLOORS)}, ROOF: "11 roof terrace"}
MID = 17.30                                                                          # axis H; the west flat is the east flat mirrored about y = 8.65
flip = lambda m: m.mirror((0, 1, 0)).translate((0, MID, 0)); fg = lambda g: shapely.transform(g, lambda p: np.c_[p[:, 0], MID - p[:, 1]])
both = lambda ms: S.union([*ms, *map(flip, ms)])
join = lambda *g: unary_union([q.buffer(2e-3, join_style=2) for p in g for q in S.polys(p)]).buffer(-2e-3, join_style=2)
RAIL = ((.06, .10), (.65, .69), (.79, .85))                                          # stair railing: level bars over the edge of the steps (section A-A)
SASH, WIDE = .675, .50                                                               # widths of the fields (facades)
W270, W180, W130, W160, W90 = [("s", 1), ("f", 1), ("f", 1), ("s", 1)], [("s", SASH), ("f", WIDE), ("s", SASH)], [("f", .625), ("s", SASH)], [("f", .825), ("s", SASH)], [("s", 1)]


class Shape:
    def __init__(self, sh):
        self.sh = sh; s = sh["floorA"]; q = lambda h: s.pts(h); b = (-2.2, -2.2, 12.6, 19.6)
        x0, y1 = q("221F5D")[0][0], q("221F63")[0][1]; x1 = q("221FC8")[0][0]; r = abs(q("221F60")[0][0] - x0)              # outer line of the balconies, radius of the corners
        self.lift = box(-.10, 7.75, 1.75, 9.55); self.notch = box(x0 - .1, 7.70, -.10, 9.60)
        self.full = box(x0 + r, MID - y1 + r, x1 - r, y1 - r).buffer(r, quad_segs=10); self.out = self.full - self.notch; self.inner = self.full.buffer(-.20, quad_segs=10) - self.notch.buffer(.20, join_style=2)
        fs = s.faces(s.ents(layer="DUVAR|KOLON", kind=["line", "poly"], box=b), tol=.006, cap=.32); self.W = [f for f in fs if 2 * f.area / f.length < .36]
        self.flues = [Point(x, y) for y in (10.25, MID - 10.25) for x in (3.93, 4.13)]; self.air = [box(4.33, 10.15, 5.63, 10.65), box(4.33, MID - 10.65, 5.63, MID - 10.15)]
        self.stair = box(3.825, 7.35, 7.53, 9.95); self.esc = box(8.825, 7.60, 12.30, 9.70); self.hall = box(2.0, 7.35, 3.825, 9.95)
        self.G = gaps(self.W, lo=.45, hi=2.9, tmax=.56); self.frames = s.lines(s.ents(layer="KAPI|PENCERE", kind="line", box=b))
        self.main = P.stair(s, (3.55, 7.3, 7.6, 10.0), 18); self.escape = P.stair(s, (8.7, 7.5, 11.9, 9.8), 18)
        # balconies: narrow one at the living room, wide one at the bedroom
        self.narrow, self.wide = box(x0 - .1, 15.85, .20, y1 + .1), box(7.825, 17.40, x1 + .1, y1 + .1); self.balc = [self.full & z for z in (self.narrow, self.wide)]
        self.x0, self.x1, self.y1 = x0, x1, y1

    def gap(self, x, y):
        """the opening between two drawn wall ends that holds this point"""
        for g in PLAIN:
            if g.contains(Point(x, y)): return g
        f = [g for g, w, t in self.G if t > .07 and g.buffer(.01).contains(Point(x, y))]
        return min(f, key=lambda g: g.area) if f else opening(self.W, self.frames, (x, y))


# (left end, right end of the glass line seen from outside, sill, head, division); east flat, from the window blocks of the plan
WINDOWS = [((3.662, 18.80), (.962, 18.80), W270), ((6.875, 18.80), (5.075, 18.80), W180), ((-1.50, 15.50), (-1.50, 12.80), W270), ((.30, 18.70), (.30, 17.40), W130), ((10.025, 17.30), (8.425, 17.30), W160),
           ((11.925, 16.30), (11.925, 17.20), W90), ((11.925, 13.60), (11.925, 14.50), W90), ((11.925, 10.75), (11.925, 12.55), W180)]
BALCONY_DOORS = [((-.098, 15.75), (-.898, 15.75)), ((11.83, 17.30), (11.03, 17.30)), ((7.725, 17.40), (7.725, 18.20))]
# inner doors of the east flat by a point in the opening, with their written height
DOORS = [((3.13, 10.05), 2.20), ((3.48, 13.55), 2.10), ((7.08, 13.55), 2.10), ((8.28, 13.55), 2.10), ((8.88, 12.95), 2.10), ((5.23, 12.35), 2.10), ((6.13, 12.35), 2.10), ((8.18, 12.35), 2.10), ((8.28, 10.62), 2.40)]
# openings that start at a cross wall and have no frame lines: outlines from the window lines 4232EA-F1, 423343-48, 4232C6-C8 and the pocket of the kitchen door
PLAIN = [box(.20, 17.40, .40, 18.70), box(11.825, 13.60, 12.225, 14.50), box(5.625, 10.15, 5.725, 10.65), box(2.42, 11.35, 2.62, 12.20)]
KITCHEN = ((-1.50, 12.275), (-1.50, 10.475))


def wall_of(X, a, b):
    """the opening in the wall round a window block: from the drawn wall ends"""
    return X.gap(*((np.array(a) + b) / 2))


def balcony_door(w=.80, h=2.40):
    """top light, leaf with two by four small panes, closed below (facades)"""
    R = box(0, 0, w, h); g = [box(.037, 2.14, w - .037, 2.35)]; pan = [box(x0, z, x1, z + .223) for x0, x1 in ((.129, .382), (.418, .672)) for z in (1.037, 1.288, 1.538, 1.789)]
    leaf = box(.037, .03, w - .037, 2.103); inn = leaf.buffer(-.03, join_style=2); low = box(.129, .16, .672, .96)
    return [(R - g[0] - leaf, 0.0), (leaf - inn, .012), (inn - unary_union(pan) - low, .008), (low, .014)], unary_union(g + pan)


def windows(X):
    """east flat: (holes for the walls, frames, glass, sills)"""
    holes, fr, gl, sill = [], [], [], []
    for a, b, cols in WINDOWS:
        a, b = np.array(a), np.array(b); w = np.linalg.norm(b - a); u = (b - a) / w; n = np.array([u[1], -u[0]]); g = wall_of(X, a, b); holes.append((g, .85, 2.40)); f, t = P.casement(w, .90, 2.40, cols); f, t = P.set_in(a, b, f, t); fr.append(f); gl.append(t)
        q = np.asarray(g.exterior.coords); d0, d1 = ((q - a) @ n).min(), ((q - a) @ n).max(); o = .05 if cols is W180 else .015; i = .05 if cols is W180 else .025; up = lambda s0, s1, e0, e1: S.upright(box(s0, .85, s1, .90), u, e0, e1, o=a)
        sill += [up(0, w, d0, d1), up(-.025, w + .025, d0 - i, d0)] + ([up(-.025, w + .025, d1, d1 + o)] if o else [])
    f, t = balcony_door()
    for a, b in BALCONY_DOORS:
        holes.append((wall_of(X, a, b), 0.0, 2.40)); f_, t_ = P.set_in(a, b, f, t); fr.append(f_); gl.append(t_)
    a, b = map(np.array, KITCHEN); w = 1.80; holes.append((wall_of(X, a, b), 0.0, 2.40)); u = (b - a) / w; up = lambda q, d0, d1: S.upright(q, u, d0, d1, o=a); R = box(0, 0, w, 2.40)            # two sliding leaves from the floor
    f, t = P.casement(w, 0, 2.40, [("o", .95), ("o", .85)], sash=.02); f, t = P.set_in(a, b, f, t, depth=.045); fr.append(f); gl.append(t)
    for a, b, z in (((5.525, 10.70), (5.025, 10.70), 1.60), ((5.70, 10.15), (5.70, 10.65), 1.60)):                                                     # WC and bath to the air shaft (section B-B)
        g = wall_of(X, a, b); holes.append((g, z, z + .50)); f, t = P.casement(.50, z, z + .50, [("o", 1)]); f, t = P.set_in(a, b, f, t, depth=.025); fr.append(f); gl.append(t)
    return holes, fr, gl, sill


def bars_of(s, lay, x0, x1, z0, z1):
    """middles of the upright bars that a facade draws (three lines each)"""
    v = sorted({round(float(s.pts(e)[0][0]), 3) for e in s.ents(layer=lay, kind="line", box=(x0, z0, x1, z1)) if abs(np.ptp(s.pts(e)[:, 0])) < 1e-3 and np.ptp(s.pts(e)[:, 1]) > .3}); return [b for a, b, c in zip(v[:-2], v[1:-1], v[2:]) if abs(b - a - .0155) < .003 and abs(c - b - .0155) < .003]


def balconies(X):
    """slab edge with upstand and railing with upright bars, east flat -> (edges, railings), level 0 = floor"""
    ring = X.full.buffer(-.025, quad_segs=10).exterior; west, north = X.sh["west"], X.sh["north"]; edge, rail = [], []
    for k, z in enumerate((X.narrow, X.wide)):
        edge.append(S.prism(((X.full - X.full.buffer(-.20, quad_segs=10)) & z), -EDGE, .10)); l = ring & z; l = shapely.line_merge(l) if l.geom_type != "LineString" else l; c = np.asarray(l.coords); c = c if abs(c[0][1] - X.y1) < .1 else c[::-1]; l = LineString(c)      # from the wall along the east face, round the corner
        at = [l.project(Point(x, X.y1)) for x in bars_of(west, "BALKON", *((-1.2, .19) if k == 0 else (7.9, 11.6)), 7.5, 8.03)]; end = [l.project(Point(X.x0, -u)) for u in bars_of(north, "BALKON", -18.45, -15.9, 7.5, 8.03)] if k == 0 else []
        t = max(at) + .127
        while t < (min(end) - .08 if end else l.length - .10): at.append(t); t += .127
        rail.append(S.balustrade(c, .10, at=sorted(at + end)))
    return edge, rail


def ornament(X):
    """railing with rings and scrolls in front of the kitchen (north facade: pattern and heights; plan: place, length 2.60, 15 cm out)"""
    s = X.sh["north"]; bx = (-12.75, 7.25, -9.8, 8.32); ls = [LineString(s.curve(e, 20 if e.kind == "circle" else 24)) for e in s.ents(layer="B.TK.", kind=["line", "arc", "circle"], box=bx)]; ls = [l for l in ls if l.length > 1e-3]
    g = P.traced(ls); x0, _, x1, _ = g.bounds; a, b = -12.675, -10.075; k = (b - a) / (x1 - x0); X.orn = ((x0, x1), (a, b)); g = shapely.transform(g, lambda p: np.c_[a + (p[:, 0] - x0) * k, p[:, 1] - 7.30]).simplify(1.2e-3); g = g - box(a - 1, -1, b + 1, .004)
    up = lambda q, d0, d1: S.upright(q, (0, -1), d0, d1); w = .04
    return S.union([up(g, 1.914, 1.938), *[up(box(p, 0, p + w, .84), 1.901, 1.951) for p in (a, a + (b - a - w) / 3, a + 2 * (b - a - w) / 3, b - w)]] + [S.prism(box(-1.92, y0, -1.80, y0 + .03), z, z + .04) for y0 in (-b, -a - .03) for z in (.08, .76)])


def storey(X):
    """one floor of the tower, level 0 = floor. Slab, walls to the slab above, windows, doors, stairs, railings"""
    w = World(); add = lambda n, m, kind, why="": w.add(n, m, "tower", "x", kind, why); holes, fr, gl, sill = windows(X); D = [((X.gap(*p),) + (0,), h) for p, h in DOORS]
    ho = holes + [(g[0], 0.0, h) for g, h in D] + [(X.gap(2.52, 11.77), 0.0, 2.10)]; ho = ho + [(fg(h[0]), *h[1:]) for h in ho]; lift = X.gap(1.87, 8.65); ho.append((lift, 0.0, 2.10))
    W = join(*X.W) - unary_union([p.buffer(.07) for p in X.flues]); add("walls and columns", P.openings(W, 0, 3 - SLAB, ho) + S.prism(unary_union(X.W) & box(6.9, 7.36, 7.53, 9.94), 0, 3), "wall")          # the slanted walls of the stair hall run through the floors
    wid = lambda g: max(np.ptp(np.asarray(g.exterior.coords), axis=0)); slide = X.gap(2.52, 11.77); it = lambda h: [(g[0], wid(g[0]), "") for g, k in D if k == h]
    leaf = [P.doors(it(h), 0, h, fields=((.10, .85), (.98, h - .22))) for h in (2.10, 2.20, 2.40)] + [P.doors([(slide, wid(slide), "")], 0, 2.10)]; add("doors", both(leaf), "door")
    f, t = P.casement(1.30, 0, 2.10, [("o", 1), ("o", 1)], sash=.012); f, t = P.set_in((1.88, 8.0), (1.88, 9.30), f, t, depth=.05, pane=.02); add("lift door", f + t, "door")
    add("window frames", both(fr), "frame"); add("glass", both(gl), "glass"); add("window sills", both(sill), "frame")
    void = unary_union([X.stair, X.esc, *X.air, *[p.buffer(.07) for p in X.flues]]); full = X.out - X.lift.buffer(.001) - void; hall = X.hall
    edge, rail = balconies(X); band = unary_union([g & (X.full - X.full.buffer(-.20, quad_segs=10)) for g in X.balc]); band = band | fg(band); add("floor slab", S.prism(full - hall - band, -SLAB, 0) + S.prism(full & hall.buffer(.01), -HALL, 0), "slab")
    add("balcony edges", both(edge), "slab"); add("balcony railings", both(rail), "guard"); add("kitchen railings", both([ornament(X)]), "guard")
    add("floor of the kitchen railings", both([S.prism(box(-1.951, 10.075, -1.80, 12.675), -.10, 0)]), "slab", "the tiles run on to the railing on the plan; its thickness is not drawn")
    return w


def stairs(X, w, F, up=True, escape=True):
    """main stair and escape stair from this floor to the next"""
    r = 3.0 / 18; st = ST[F]; y0, y1 = 8.525, 8.775
    if up:
        w.add("main stair", P.flight(X.main, F, r, waist=.185, above=HALL), "tower", st, "stair"); p = [(3.86, y0), (6.25, y0), (6.25, y1), (3.86, y1)]; z = [F + .153, F + 1.514, F + 1.66, F + 3.0]
        w.add("railing of the main stair", S.balustrade(p, z, RAIL, ends=.04, wide=.04), "tower", st, "guard")
    if escape:
        w.add("escape stair", P.flight(X.escape, F, r, waist=.18, above=SLAB), "tower", st, "stair"); w.add("railing of the escape stair", S.balustrade([(8.86, 8.575), (10.85, 8.575), (10.85, 8.725), (8.86, 8.725)], [F + .15, F + 1.516, F + 1.65, F + 3.0], RAIL, ends=.04, wide=.04), "tower", st, "guard")
        w.add("parapet of the escape stair", S.prism(box(11.825, 7.60, 12.025, 9.70), F + 1.5 - HALL, F + 2.40), "tower", st, "wall", "two lines on the plan; height 90 cm over the landing as at the technical storey")


def top(X, w):
    """roof terrace +28.30: parapet, corner railings, stair tower with lift machine room, chimneys, roof plate"""
    sh = X.sh; s = sh["terraceA"]; st = ST[ROOF]; add = lambda n, m, kind, why="": w.add(n, m, "tower", st, kind, why); flues = [p.buffer(.07) for p in X.flues]; Z = TOP - .10
    room = box(-.10, 5.50, 2.83, 9.80); core = box(2.0, 7.15, 7.775, 10.15); lobby = box(2.63, 6.45, 4.23, 7.35); block = unary_union([room, core, lobby, box(1.75, 9.75, 2.05, 10.15)])
    full = X.out - X.lift.buffer(.001) - unary_union([X.stair, *X.air, *flues]); ring = X.full - X.full.buffer(-.20, quad_segs=10); band = unary_union([g & ring for g in X.balc]); band = band | fg(band)
    add("roof slab", S.prism(full - X.hall - band, ROOF - SLAB, ROOF) + S.prism(full & X.hall.buffer(.01), ROOF - HALL, ROOF), "slab")
    edge, rail = balconies(X); add("corner edges", both([m.translate((0, 0, ROOF)) for m in edge]), "slab"); add("corner railings", both([m.translate((0, 0, ROOF)) for m in rail]), "guard"); add("ornament railings", both([(ornament(X) + S.prism(box(-1.951, 10.075, -1.80, 12.675), -.10, 0)).translate((0, 0, ROOF))]), "guard", "the north and south facades draw them once more in front of the parapet")
    par = (X.out - X.inner) - band - block; par = unary_union([q for q in S.polys(par) if q.area > .05]); add("parapet", S.prism(par, ROOF, ROOF + .85) + S.prism(par.buffer(.015, join_style=2) - band.buffer(.02) - block, ROOF + .85, ROOF + .90), "wall")
    fs = [f for f in s.faces(s.ents(layer="DUVAR|KOLON", kind=["line", "poly"], box=(-1, 5.3, 8, 10.95)), tol=.006, cap=.32) if 2 * f.area / f.length < .32]
    W = (join(*fs) & (block | box(1.75, 9.80, 4.3, 10.16))) - box(4.231, 5, 6.2, 7.149) - box(-1, 9.5, -.1, 9.9) | box(-.10, 5.50, .10, 9.80) | box(4.13, 6.45, 4.23, 7.20); door, mdoor, win = box(2.825, 9.95, 3.825, 10.15), box(2.63, 6.85, 2.83, 7.65), box(.86, 5.50, 1.86, 5.70)
    lift = box(1.75, 7.99, 2.0, 9.31)
    add("walls of the stair tower", P.openings(join(W - unary_union(flues)), ROOF, Z, [(door, ROOF, ROOF + 2.20), (mdoor, ROOF, ROOF + 2.20), (win, 30.0, 30.70)]) + S.prism(box(-.10, 7.5, .15, 9.8), ROOF, ROOF + 1.08) + S.prism(lift, ROOF, ROOF + 1.08), "wall")
    add("platform of the lift machine", S.prism(box(.10, 7.70, 2.0, 9.60), ROOF + 1.08, ROOF + 1.20), "slab"); add("steps to the platform", S.steps([box(.10, 6.45 + .25 * k, 1.05, 6.70 + .25 * k) for k in range(5)], ROOF, .20, base=ROOF), "stair")
    add("roof plate", S.prism(block.buffer(.30, join_style=2), Z, TOP), "roof")
    add("doors", P.doors([(door, 1.0, ""), (mdoor, .80, "")], ROOF, 2.20, fields=((.10, .85), (.98, 1.98))), "door"); f, t = P.casement(1.0, 30.0, 30.70, [("f", 1), ("f", 1)]); f, t = P.set_in((.86, 5.60), (1.86, 5.60), f, t); add("window frames", f, "frame"); add("glass", t, "glass")
    ch = []
    for y0, y1 in ((10.15, 10.75), (6.55, 7.15)):                                      # chimneys over the air shafts: 60 cm deep, slot of 10 cm under the cap (facades, section B-B); written 50 + 10
        o = box(4.23, y0, 5.83, y1); i = o.buffer(-.10, join_style=2); slot = unary_union([box(4.33, y0 - 1, 5.73, y1 + 1), box(4, y0 + .10, 6, y1 - .10)]); cap = box(4.18, y0 - (.05 if y0 < 8 else 0), 5.88, y1 + (.05 if y0 > 8 else 0)); ch.append(S.prism(o - i, ROOF, 30.75) - S.prism(slot, 30.65, 30.75) + S.prism(cap, 30.75, 30.80))
    add("chimneys", S.union(ch), "wall"); fl = unary_union([box(3.83, 10.15, 4.23, 10.35), box(4.03, 6.95, 4.23, 7.15)]); add("flues", S.prism(box(3.83, 10.15, 4.23, 10.35) - unary_union(flues), ROOF, 30.80), "wall", "drawn on the terrace plan; height as the chimneys")
    add("guard at the stair head", S.balustrade([(3.80, 7.40), (3.80, 8.50)], ROOF, RAIL, ends=.04, wide=.04), "guard", "open edge of the landing over the last flight")


def lift_glass(X, w):
    """glass front of the lift shaft in the notch: four fields, cross bars as on the facades; from +0.60 (facades) to +28.30 (section A-A)"""
    s = X.sh["north"]; y0, y1, z0, z1 = 7.75, 9.55, .60, ROOF; z = [.60 + 0, *[v for F in (0, *[f - 3 for f in FLOORS[1:]], FLOORS[-1]) for v in ()]]
    hz = sorted({round(float(s.pts(e)[0][1]), 2) for e in s.ents(layer="PENCERE", kind="line", box=(-9.56, .3, -7.74, 28.35)) if abs(np.ptp(s.pts(e)[:, 1])) < 1e-3 and np.ptp(s.pts(e)[:, 0]) > .3}); pairs = [(a, b) for a, b in zip(hz[:-1], hz[1:]) if .02 < b - a < .04]
    R = box(-y1, z0, -y0, z1); bars = [box(-y1, a, -y0, b) for a, b in pairs] + [box(u - h, z0, u + h, z1) for u, h in ((-9.112, .015), (-8.652, .02), (-8.192, .015))]; f = (R - R.buffer(-.05, join_style=2)) | unary_union(bars) & R
    up = lambda g, d0, d1: S.upright(g, (0, -1), d0, d1); w.add("lift glass bars", up(f, .02, .085), "tower", "12 lift front", "frame"); w.add("lift glass", up(R - f, .05, .065), "tower", "12 lift front", "glass")


def build(sh):
    X = Shape(sh); w = World(); f = storey(X)
    for k, F in enumerate(FLOORS):
        for p in f.parts:
            w.add(p.name, p.solid.translate((0, 0, F)), "tower", ST[F], p.kind, p.inferred)
        stairs(X, w, F, True, k < 6)
    ring = (X.out - X.inner) - unary_union([X.narrow, X.wide, fg(X.narrow), fg(X.wide), box(11.9, 7.6, 12.4, 9.7), box(-.2, 7.70, .4, 9.60)]); w.add("lower edge of the tower", S.prism(ring, FLOORS[0] - EDGE, FLOORS[0] - SLAB), "tower", ST[FLOORS[0]], "slab")          # +6.90 on all facades
    w.add("guard at the escape stair", S.balustrade([(8.80, 7.62), (8.80, 8.55)], FLOORS[-1], RAIL, ends=.04, wide=.04), "tower", ST[FLOORS[-1]], "guard", "the escape stair ends here; open edge of its last flight")
    top(X, w); lift_glass(X, w)
    return w, X
