"""real08: everything below the towers A and B: basement with wedding hall -4.50, shops +-0.00 with mezzanine +3.00, technical storeys +5.50 and the terrace between them.
Tower B's half is the mirror image about axis 0A (x = 19.275); walls are taken from the full plans, parts that repeat are built for A and mirrored."""
import re
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union, polygonize
from clay import parts as P, solid as S
from clay.sheet import gaps, noded, opening
from projects.real08.tower import SLAB, HALL, RAIL, join

BAS, G, MZ, SV, F1, MID = -4.50, 0.0, 3.00, 5.50, 7.30, 19.275                       # written levels; mirror axis
ST = {BAS: "0 basement", G: "1 ground floor", MZ: "2 mezzanine", SV: "3 technical storey and terrace"}
SHOP, SHOPM, DOOR = 2.60, 5.10, 2.10                                                 # heads of the glass fronts and doors (facades)
mx = lambda m: m.mirror((1, 0, 0)).translate((2 * MID, 0, 0)); mg = lambda g: shapely.transform(g, lambda p: np.c_[2 * MID - p[:, 0], p[:, 1]])
two = lambda ms: S.union([*ms, *map(mx, ms)]); twog = lambda gs: [*gs, *map(mg, gs)]
FULL = box(-.10, -.10, 38.65, 20.40); MAIN = box(-.10, -.10, 38.65, 17.40); WING = box(7.475, 17.40, 31.075, 20.40); SERV = box(-.10, -.10, 10.53, 17.40)


class Shape:
    def __init__(self, sh):
        self.sh = sh; self.W, self.frames = {}, {}; big = (-.6, -.6, 39.2, 20.9)
        for k, b in (("basement", big), ("ground", big), ("mezzanine", big), ("serviceA", (-.6, -.6, 12.6, 17.8))):
            s = sh[k]; self.W[k] = [f for f in s.faces(s.ents(layer="DUVAR|KOLON", kind=["line", "poly"], box=b), tol=.006, cap=.32) if 2 * f.area / f.length < .32]; self.frames[k] = s.lines(s.ents(layer="KAPI|PENCERE", kind="line", box=b))
        self.lift = box(-.10, 7.75, 1.75, 9.55); self.flues = [Point(x, 10.25) for x in (3.93, 4.13)]; self.shaft = box(.15, 15.95, 1.35, 17.15); self.well = box(.10, 17.40, 1.40, 20.20); self.stair = box(3.825, 7.35, 7.53, 9.95); self.hall = box(2.0, 7.35, 3.825, 9.95)
        cap = LineString([(17.55, 13.75), (17.55, 15.65)]); self.eye = cap.buffer(.325, quad_segs=10); g = sh["ground"]
        # treads: main stairs by their numbers; shop stairs and hall stairs by their riser lines
        self.t_ground = P.stair(g, (3.55, 7.3, 7.6, 10.0), 18); self.t_mezz = P.stair(sh["mezzanine"], (3.55, 7.3, 7.6, 10.0), 25, extra=[[p, (7.53, p[1])] for p in (sh["mezzanine"].pts(h)[-1] for h in ("1C936D", "1C9377"))])
        self.u_area = box(15.925, 14.75, 19.175, 17.20) | box(17.55, 13.85, 19.175, 14.76); hs = [f"1C92{i:02X}" for i in range(0xD8, 0xE9)] + ["1C9262"]
        c = [(17.55 - .925 * np.cos(t), 16.04 + .55 * np.sin(t)) for t in np.linspace(0, np.pi, 24)]; self.t_u = P.treads(self.u_area - self.eye, [g.line(h) for h in hs], [(16.625, 14.6), *c, (18.475, 13.8)])
        self.w_area = box(8.20, 15.28, 10.30, 17.12); hs = "4112FB 4112FE 411301 411304 411307 41130A 41130D 411310 411313 411316 411319 41131C 41131E 411325 411328".split(); nose = [g.line(h) for h in hs]
        a, b = np.array(nose[12].coords), np.array(nose[13].coords); a, b = (q[np.argsort(-q[:, 0])] for q in (a, b)); nose.insert(13, LineString((a + b) / 2))                                 # the break line hides riser 15
        c = [(9.25 + .55 * np.cos(t), 16.12 + .55 * np.sin(t)) for t in np.linspace(0, np.pi, 24)]; self.t_w = P.treads(self.w_area - LineString([(9.25, 15), (9.25, 16.12)]).buffer(.05), nose, [(9.80, 15.0), *c, (8.70, 15.0)])
        s = sh["basement"]; lo, hi = box(7.725, 17.0, 9.28, 20.20), box(9.27, 18.60, 15.73, 20.20); up = [LineString([(7.725, y), (9.28, y)]) for y in 17.0 + .30 * np.arange(6)] + [LineString([(x, 18.60), (x, 20.20)]) for x in 9.43 + .30 * np.arange(22)]
        have = sorted({round(float(s.pts(e)[0][0]), 2) for e in s.ents(layer="MERD.*", kind="line", box=(9.3, 18.5, 15.5, 20.2)) if abs(np.ptp(s.pts(e)[:, 0])) < .003 and np.ptp(s.pts(e)[:, 1]) > 1}); assert all(min(abs(h - x) for x in 9.43 + .30 * np.arange(22)) < .02 for h in have), have
        self.t_long = P.treads(lo | hi, up, [(8.53, 16.8), (8.53, 19.375), (15.9, 19.375)]); self.long_void = box(7.675, 17.40, 15.73, 20.20)
        self.t_esc = P.treads(box(10.86, 8.65, 11.825, 9.70) | box(8.825, 8.75, 10.87, 9.70), [LineString([(10.88, 8.65), (11.83, 8.65)]), sh["serviceA"].line("22C411")] + [LineString([(x, 8.75), (x, 9.70)]) for x in 10.83 - .25 * np.arange(8)], [(11.43, 8.4), (11.43, 9.125), (8.6, 9.125)])
        self.corner = {k: unary_union(self.W[k]) & box(6.9, 7.36, 7.53, 9.94) for k in self.W if k != "basement"}                                   # slanted walls of the stair hall: they run through the floors
        assert [len(t) for t in (self.t_ground, self.t_mezz, self.t_u, self.t_w, self.t_long, self.t_esc)] == [17, 24, 17, 17, 27, 10], [len(t) for t in (self.t_ground, self.t_mezz, self.t_u, self.t_w, self.t_long, self.t_esc)]


# ------------------------------------------------------------------ glass fronts
def leaf(x0, x1, stile=.03, mid=(.77, .87), top=2.07, low=.03):
    """panes of a glazed door leaf between x0 and x1"""
    return [box(x0 + stile, low, x1 - stile, mid[0]), box(x0 + stile, mid[1], x1 - stile, top)]


def front(w, h, posts=(), door=None, light=True):
    """a glass front from the floor: fields between posts 5 cm wide, a door of two leaves 2.10 high with a light above it (west facade) -> (frame parts, glass)"""
    B = [0, *posts, w]; R = box(0, 0, w, h); gl, sash, doorleaf = [], [], []
    for k, (a, b) in enumerate(zip(B[:-1], B[1:])):
        a, b = a + (.05 if k == 0 else .025), b - (.05 if k == len(B) - 2 else .025)
        if k == door:
            m = (a + b) / 2; p = [leaf(a, m), leaf(m, b)]; gl += p[0] + p[1]; doorleaf = [(box(a, 0, m, 2.10) - unary_union(p[0]), .010), (box(m, 0, b, 2.10) - unary_union(p[1]), .020)]
            if light: q = box(a, 2.15, b, h - .05); gl.append(q.buffer(-.02, join_style=2)); sash.append(q - q.buffer(-.02, join_style=2))
        else:
            q = box(a, .05, b, h - .05); gl.append(q.buffer(-.02, join_style=2)); sash.append(q - q.buffer(-.02, join_style=2))
    g = unary_union(gl); s = unary_union(sash); return [(R - g - s - unary_union([q for q, _ in doorleaf]), 0.0), (s, .012)] + doorleaf, g


def low_leaf(x0, x1):
    """a closed door leaf with two glass fields (entrance doors on the north, south and east facade)"""
    return [box(x0 + .08, .08, x1 - .08, .74), box(x0 + .08, .82, x1 - .08, 2.02)]


def fronts(X, F):
    """all glass fronts of a shop storey in half A: (openings in the walls [(outline, head)], frames, glass)"""
    h = SHOP if F == G else SHOPM - MZ; g = F == G; op, fr, gl = [], [], []
    def one(a, b, wall, posts=(), door=None, height=h):
        """a, b: ends of the opening on the outer wall face, left to right from outside; the glass stands 5 cm behind it"""
        a, b = np.array(a, float), np.array(b, float); w = np.linalg.norm(b - a); u = (b - a) / w; n = np.array([u[1], -u[0]]); f, t = front(w, height, posts, door) if height == h else wedding(w); f, t = P.set_in(a - n * .05, b - n * .05, f, t, depth=.045)
        op.append((box(*np.r_[np.minimum(a, b) - np.abs(n) * wall[0], np.maximum(a, b) + np.abs(n) * wall[1]]), height)); fr.append(f.translate((0, 0, F))); gl.append(t.translate((0, 0, F)))
    west, north, east = (0, .20), (0, .20), (.20, 0)
    one((.40, -.10), (4.225, -.10), west, [1.91]); one((4.475, -.10), (10.03, -.10), west, [1.76, 3.79] if g else [1.81, 3.71], 1 if g else None)
    one((11.08, -.10), (19.15, -.10), west, [2.016, 3.01, 5.06, 6.053] if g else [2.016, 4.035, 6.053], 2 if g else None)
    one((-.10, 7.50), (-.10, .15), north, [1.825, 3.675, 5.525])
    one((4.225, 17.40), (1.60, 17.40), east); one((7.225, 17.40), (4.475, 17.40), east)
    if g:
        one((19.025, 20.40), (15.925, 20.40), east, height=DOOR); fr[-1], gl[-1] = (m.translate((0, -.12, 0)) for m in (fr[-1], gl[-1]))        # the wedding hall doors stand 13 cm deeper than the wall face (ground floor plan)
        a, b = np.array((-.10, 11.55)), np.array((-.10, 9.80)); R = box(0, 0, 1.75, DOOR); q = unary_union(low_leaf(0, 1.0) + low_leaf(1.0, 1.75)); gap = box(.995, 0, 1.005, DOOR); f, t = P.set_in(a + [.10, 0], b + [.10, 0], [(R - q - gap, 0.0), (gap, .02)], q, depth=.04); fr.append(f); gl.append(t); op.append((box(-.10, 9.80, .10, 11.55), DOOR))
    else:
        one((10.025, 20.40), (7.725, 20.40), east); one((19.025, 20.40), (11.075, 20.40), east, [1.987, 3.975, 5.962])
    return op, fr, gl


def wedding(w):
    """entrance of the wedding hall: fixed glass 55, two leaves of 80, fixed glass 95 (seen from outside, half A)"""
    R = box(0, 0, w, DOOR); x = [0, .55, 1.35, 2.15, w]; g = [box(.05, .05, .50, 2.05), box(2.20, .05, w - .05, 2.05)]; i = [q.buffer(-.02, join_style=2) for q in g]; p = low_leaf(.55, 1.35) + low_leaf(1.35, 2.15); cut = unary_union([box(v - .004, 0, v + .004, DOOR) for v in x[1:4]])
    a = unary_union(i + p); return [(R - unary_union(g) - unary_union(p) - cut, 0.0), (unary_union(g) - unary_union(i), .012), (cut, .02)], a


# ------------------------------------------------------------------ storeys
def build(w, sh, X=None):
    X = X or Shape(sh); add = lambda n, m, z, kind, why="": w.add(n, m, "base A-B", ST[z], kind, why); flues = unary_union(twog([p.buffer(.07) for p in X.flues])); col = Point(19.275, 8.65).buffer(.30, quad_segs=12); lift = unary_union(twog([X.lift])); D = lambda k, *pts: [opening(X.W[k], X.frames[k], p) for p in pts]
    wid = lambda g: float(max(np.ptp(np.asarray(g.exterior.coords), axis=0))); it = lambda gs: [(g, wid(g), "") for g in gs]; stair, hall = (unary_union(twog([g])) for g in (X.stair, X.hall)); shafts = unary_union(twog([X.shaft]))
    # ---- basement: raft with ground beams and lift pits, walls, wells
    pit = unary_union(twog([box(-.10, 7.50, 2.0, 9.80)])); beams = [box(x0, -.10, x1, 20.40) for x0, x1 in ((7.53, 7.78), (10.28, 10.53), (10.58, 10.83), (19.13, 19.43), (27.73, 27.98), (28.03, 28.28), (30.78, 31.03))] + [box(-.10, y0, 38.65, y1) for y0, y1 in ((-.10, .10), (7.15, 7.35), (9.95, 10.15), (17.20, 17.40), (20.20, 20.40))]
    pin = unary_union(twog([box(.10, 7.75, 1.75, 9.55)])); add("raft", S.prism(FULL - pin, BAS - SLAB, BAS) + S.prism(unary_union(beams) - pit, BAS - 1.32, BAS - SLAB) + S.prism(pit - pin, BAS - 1.82, BAS - SLAB) + S.prism(pin, BAS - 1.82, BAS - 1.50), BAS, "slab", "the beams are cut in both sections; that they run through is my reading")
    k = "basement"; d80 = [(2.83, 19.8), (4.28, 15.4), (4.75, 13.25), (20.05, 19.65), (.68, 14.73), (1.53, 14.73), (2.53, 14.73), (.68, 11.68), (1.53, 11.68), (2.68, 11.68), (3.53, 11.68), (6.92, 18.35), (6.85, 15.95), (15.78, 17.7), (22.78, 17.7), (6.23, 14.2), (7.0, 13.25)]; dd = D(k, *d80); double = [box(28.725, 14.50, 30.725, 14.70), box(28.725, 11.50, 30.725, 11.70), box(11.03, 14.60, 13.03, 14.70), box(23.53, 14.60, 25.53, 14.70)]
    holes = [(g, BAS, BAS + 2.10) for g in dd + double[:2]] + [(box(10.525, 14.6, 13.525, 14.7), BAS, BAS + 2.60), (box(23.025, 14.6, 26.025, 14.7), BAS, BAS + 2.60), (box(7.525, 14.70, 7.725, 15.80), BAS, BAS + 2.10)] + [(g, BAS, BAS + 2.10) for g in twog([box(1.75, 8.0, 2.0, 9.30)])]
    small = [((1.50, 18.70), (1.50, 18.20), box(1.40, 18.20, 1.60, 18.70)), ((37.05, 17.70), (37.05, 19.20), box(36.95, 17.70, 37.15, 19.20)), ((.50, 15.80), (1.0, 15.80), box(.50, 15.70, 1.0, 15.95)), ((37.55, 15.80), (38.05, 15.80), box(37.55, 15.70, 38.05, 15.95))]; q = sh[k].pts("1C9217")[:, 1]; hatch = ((7.575, min(q)), (7.575, max(q)), box(7.475, min(q), 7.575, max(q))); fr, gl = [], []
    for a, b, g in small + [hatch]:
        l = np.hypot(b[0] - a[0], b[1] - a[1]); z0, z1 = BAS + (1.0 if g is hatch[2] else 1.60), BAS + 2.10; holes.append((g, z0, z1)); f, t = P.casement(l, z0, z1, [("o", 1)] * (3 if l > 1 else 1), sash=.02); f, t = P.set_in(a, b, f, t); fr.append(f); gl.append(t)
    W = join(*X.W[k]) - flues - shafts - mg(box(.40, 17.14, 1.40, 17.41)); add("walls and columns", P.openings(W, BAS, -SLAB, holes) + S.prism(col, BAS, -SLAB), BAS, "wall"); add("small windows", S.union(fr), BAS, "frame", "place and width from the plan; sill 1.60 as at the other WC windows, 1.00 at the hatch of the cloakroom"); add("glass of the small windows", S.union(gl), BAS, "glass")
    pair = lambda g: (lambda b: [box(b[0], b[1], (b[0] + b[2]) / 2, b[3]), box((b[0] + b[2]) / 2, b[1], b[2], b[3])])(g.bounds); add("doors", P.doors(it(dd + [q for g in double[:2] for q in pair(g)]), BAS), BAS, "door")
    f_, g_ = [], []
    for x in (10.525, 23.025):                                                      # hall doors: two leaves between narrow side lights, light above up to 2.60 (section A-A)
        R = box(0, 0, 3.0, 2.60); p = leaf(.50, 1.50, .05, (.80, .92), 2.05) + leaf(1.50, 2.50, .05, (.80, .92), 2.05) + [box(.05, .05, .45, 2.05), box(2.55, .05, 2.95, 2.05), box(.05, 2.18, .45, 2.55), box(.55, 2.18, 2.45, 2.55), box(2.55, 2.18, 2.95, 2.55)]; q = unary_union(p); f, t = P.set_in((x, 14.65), (x + 3.0, 14.65), [(R - q, 0.0)], q, depth=.04); f_.append(f.translate((0, 0, BAS))); g_.append(t.translate((0, 0, BAS)))
    add("hall doors", S.union(f_), BAS, "frame"); add("glass of the hall doors", S.union(g_), BAS, "glass"); lf = P.casement(1.30, 0, DOOR, [("o", 1), ("o", 1)], sash=.012); lf = P.set_in((1.88, 8.0), (1.88, 9.30), *lf, depth=.05, pane=.02); lf = two([lf[0] + lf[1]]); add("lift doors", lf.translate((0, 0, BAS)), BAS, "door")
    s = sh[k]; st = unary_union(noded([LineString(s.curve(h)) for h in ("1C8862", "1C88A5", "1C88D1", "1C890E", "1C88A3", "1C8864")] + [LineString([(13.225, .10), (25.325, .10)]), LineString([(13.225, .05), (13.225, .2)]), LineString([(25.325, .05), (25.325, .2)])], .012)); stage = max(polygonize(st), key=lambda q: q.area) - unary_union(join(*X.W[k])); X.stage = stage; add("stage", S.prism(stage, BAS, BAS + .45), BAS, "slab", "the height is not written: 45 cm")
    rl = 4.50 / 28; add("hall stairs", two([P.flight(X.t_long, BAS, rl, waist=.18, base=BAS)]), BAS, "stair"); p, z = P.climb([(9.305, 16.95), (9.305, 18.575), (15.70, 18.575)], X.t_long, BAS, rl, z1=0.0); add("railings of the hall stairs", two([S.balustrade(p, z, RAIL, ends=0, wide=.05)]), BAS, "guard")
    # ---- slab +-0.00 over the whole basement; the wells stay open under a grating
    well = unary_union(twog([X.well])); void = unary_union([pin, shafts, flues, well, *twog([X.long_void])]); add("floor slab", S.prism(FULL - void, -SLAB, 0), G, "slab")
    grate = []
    for x0, y0, x1, y1 in [q.bounds for q in twog([X.well])]: grate += [S.prism(box(x, y0, x + .025, y1), -.06, -.005) for x in np.arange(x0 + .05, x1 - .02, .10)] + [S.prism(box(x0, y, x1, y + .04), -.05, -.01) for y in (y0 + .9, y0 + 1.85)]
    add("gratings of the light wells", S.union(grate), G, "equipment", "the basement plan draws the wells, no sheet draws their cover; the yard is level with +-0.00"); add("guards at the hall stairs", two([S.balustrade([(15.755, 17.42), (15.755, 18.55)], 0, ends=.05)]), G, "guard", "open edge of the entrance hall; as the stair railing")
    # ---- shops and mezzanine
    party = [box(10.53, -.1, 10.58, 17.4)]
    for F, k, up in ((G, "ground", MZ), (MZ, "mezzanine", SV)):
        op, fr, gl = fronts(X, F); W = join(*X.W[k]) - flues - shafts - col.buffer(-.01); H = [(q, F, F + h) for g, h in op for q in (g, mg(g))]
        ends = D(k, (1.55, 15.3)) + ([mg(g) for g in D(k, (1.55, 15.3))]); inner = ends + (D(k, (15.35, 15.75), (23.2, 15.75), (3.88, 10.8), (34.67, 10.8)) if F == G else []); H += [(g, F, F + 2.10) for g in inner] + [(g, F + 1.60, F + 2.10) for g in twog([box(.50, 15.70, 1.0, 15.95)])] + ([(g, F, F + DOOR) for g in twog([box(1.75, 8.0, 2.0, 9.30)])] if F == G else [])
        sill = S.prism(unary_union(twog([box(-.10, 7.75, .10, 9.55)])), 0, .60) if F == G else S.EMPTY; closed = S.EMPTY if F == G else S.prism(unary_union(twog([box(1.75, 7.99, 2.0, 9.31)])), F, up - SLAB)
        add("walls and columns", P.openings(W, F, up - SLAB, H) + S.prism(col, F, up - SLAB) + sill + closed + two([S.prism(X.corner[k], F, up)]), F, "wall"); add("glass front frames", two(fr), F, "frame"); add("glass fronts", two(gl), F, "glass"); add("doors", P.doors(it(inner), F), F, "door")
        f, t = P.casement(.50, F + 1.60, F + 2.10, [("o", 1)], sash=.02); f, t = P.set_in((.50, 15.80), (1.0, 15.80), f, t); add("shaft windows", two([f]), F, "frame"); add("glass of the shaft windows", two([t]), F, "glass")
        if F == G: add("lift doors", lf, F, "door")
    void = unary_union([stair, lift, shafts, flues, *twog([X.u_area | X.eye, X.w_area.buffer(.03, join_style=2)])]); O = MAIN | WING
    add("floor slab", S.prism(O - void - hall, MZ - SLAB, MZ) + S.prism(hall.buffer(.01) - stair - lift, MZ - HALL, MZ), MZ, "slab")
    r = 3.0 / 18; add("main stairs", two([P.flight(X.t_ground, 0, r, waist=.185, base=0, above=HALL)]), G, "stair"); rail = lambda z: S.balustrade([(3.86, 8.525), (6.25, 8.525), (6.25, 8.775), (3.86, 8.775)], z, RAIL, ends=.04, wide=.04); add("railings of the main stairs", two([rail([.153, 1.514, 1.66, 3.0])]), G, "guard")
    u = P.flight(X.t_u, 0, r, waist=.14, base=0); c = [(17.55 - .30 * np.cos(t), 15.65 + .30 * np.sin(t)) for t in np.linspace(0, np.pi, 9)]; p, z = P.climb([(17.255, 14.72), *c, (17.845, 13.80)], X.t_u, 0, r, z1=MZ); v = P.flight(X.t_w, 0, r, waist=.12, base=0); q, y = P.climb([(9.275, 15.32), (9.29, 16.12), (9.25, 16.16), (9.21, 16.12), (9.225, 15.32)], X.t_w, 0, r, z1=MZ)
    add("shop stairs beside axis 0A", two([u]), G, "stair"); add("railings of the shop stairs", two([S.balustrade(p, z, RAIL, ends=0, wide=.04), S.balustrade(q, y, RAIL, ends=0, wide=.03, every=.15)]), G, "guard"); add("winding shop stairs", two([v]), G, "stair")
    add("guards at the stair openings", two([S.balustrade([(15.95, 14.725), (17.20, 14.725), (17.20, 13.75), *[(17.55 - .35 * np.cos(t), 13.75 - .35 * np.sin(t)) for t in np.linspace(.3, np.pi, 8)]], MZ), S.balustrade([(9.27, 15.25), (10.30, 15.25)], MZ)]), MZ, "guard", "open edges of the mezzanine; as the stair railings")
    # ---- technical storeys, terrace
    k = "serviceA"; W = [q - flues for q in X.W[k]]; Gs = gaps(W, lo=.5, hi=2.6, tmax=.3); win = [box(10.33, .55, 10.53, 2.95), box(10.33, 14.35, 10.53, 16.75)]; dr = [box(10.33, 3.35, 10.53, 4.15), box(10.33, 13.15, 10.53, 13.95)]; low = box(6.284, 9.95, 7.034, 10.15); fill = box(10.33, 2.90, 10.53, 14.40) & box(10.33, 4.10, 10.53, 13.20)
    H = [(g, SV + .80, SV + 1.40) for g in win] + [(g, SV, SV + 1.40) for g in dr] + [(low, 5.73, 6.98)]; add("walls and columns", two([P.openings(join(*W), SV, F1 - SLAB, H) + S.prism(X.corner[k], SV, F1)]), SV, "wall"); fr, gl = [], []
    for g in win: y0, y1 = g.bounds[1], g.bounds[3]; f, t = P.casement(y1 - y0, SV + .80, SV + 1.40, [("o", 1)] * 3, sash=.02); f, t = P.set_in((10.425, y0), (10.425, y1), f, t); fr.append(f); gl.append(t)
    add("strip windows", two(fr), SV, "frame", "240/60 on the plan; sill +6.30, so that the head is level with the doors"); add("glass of the strip windows", two(gl), SV, "glass"); add("doors", two([P.doors(it(dr), SV, 1.40, fields=((.10, .60), (.72, 1.28))), P.doors(it([low]), 5.73, 1.25, fields=((.10, .55), (.65, 1.15)))]), SV, "door")
    add("step at the stair door", two([S.prism(box(6.284, 10.15, 7.034, 10.55), SV, 5.73)]), SV, "stair", "the door sill lies at +5.73 (section A-A)")
    void = unary_union([stair, lift, flues, hall]); add("floor slab", S.prism(O - void, SV - SLAB, SV), SV, "slab")                    # in front of the lift the hall runs up from +3.00 to +7.30 (section A-A)
    rm = 4.30 / 25; add("main stairs", two([P.flight(X.t_mezz, MZ, rm, waist=.185, above=HALL)]), MZ, "stair"); add("railings of the main stairs", two([rail([MZ + .155, 4.56, 5.90, F1])]), MZ, "guard")
    re = 1.80 / 11; lw = box(11.825, 7.60, 12.025, 9.90) | box(10.53, 9.70, 12.025, 9.90); add("lowest flight of the escape stair", two([P.flight(X.t_esc, SV, re, waist=.18, base=SV, above=SLAB)]), SV, "stair"); add("wall at the escape stair", two([S.prism(lw, SV, 6.40)]), SV, "wall")
    p, z = P.climb([(10.80, 8.725), (8.83, 8.725)], X.t_esc[2:], SV + 2 * re, re, z1=F1); add("railing of the escape stair", two([S.balustrade(p, z, RAIL, ends=.04, wide=.04)]), SV, "guard")
    par = [box(10.58, -.10, MID, .10), box(7.475, 20.20, MID, 20.40), box(7.475, 17.40, 7.675, 20.40)]; add("parapet of the terrace", S.prism(unary_union(twog(par)), SV, 6.40), SV, "wall")
    # ---- movement joint 5 cm wide between the towers' halves and the middle: open on the facades, filled 2 cm behind the faces
    j = twog([box(10.53, -1, 10.58, 21)]); cut = S.prism(unary_union(j), BAS - 2, F1 - .33); strip = unary_union(twog([box(10.53, -.08, 10.58, 20.38)])); fill = [S.prism(strip & q, a, b) for q, a, b in ((FULL, BAS - SLAB, BAS), (FULL - unary_union(twog([X.long_void])), -SLAB, 0), (O, MZ - SLAB, MZ), (O, SV - SLAB, SV - .02))]
    for k, a, b in (("basement", BAS, -SLAB), ("ground", 0, MZ - SLAB), ("mezzanine", MZ, SV - SLAB)): fill.append(S.prism(join(*X.W[k]).buffer(.03, join_style=2).buffer(-.03, join_style=2) & strip, a, b))        # only where a wall or a slab runs over the joint
    for p in w.parts:
        if p.group == "base A-B" and p.kind in ("wall", "slab"): p.solid = p.solid - cut
    add("joint filler", S.union(fill), G, "wall", "the joint is drawn on the facades and plans; its filling is mine")
    return X
