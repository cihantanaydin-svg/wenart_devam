"""real08: block C and the underground car park. The basement sheet (1:100) lies in the site frame, so its shapes are used as they are. Of block C the file draws only the
basement, the building line of the low storeys and the outline of the tower (site plan): the tower is tower A turned by 90 degrees, the low storeys are my design."""
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from clay.sheet import opening
from clay.solid import Frame
from clay.world import World
from projects.real08 import base as B, tower as T
from projects.real08.tower import SLAB, HALL, RAIL, join

PLACE = Frame((57.783, 37.043), np.pi / 2)                                          # axes H / 5 of the basement plan of C = axes A / 5A of tower A, turned
LOW, YARD = -3.25, -.25                                                             # written levels
C0, P0 = "0 basement", "car park"
WHY = "no sheet shows the storeys of block C between basement and first floor: levels, core and windows as at tower A"


def low(w, sh):
    """basement of block C, link and car park, all at -3.25"""
    s = sh["low"]; add = lambda n, m, g, st, kind, why="": w.add(n, m, g, st, kind, why); b = (26, -.6, 60, 48)
    es = [e for e in s.ents(layer="DUVAR|KOLON", kind=["line", "poly"], box=b) if s.pts(e)[:, 0].min() > 38.7]; fs = s.faces(es, extra=[[(50.433, 39.768), (50.633, 39.768)], [(50.533, 35.10), (50.533, 35.36)], [(51.533, 35.10), (51.533, 35.36)]], tol=.006, cap=.32); fs = [f for f in fs if 2 * f.area / f.length < .34 and f.area > .004]
    fr = s.lines(s.ents(layer="KAPI|PENCERE", kind="line", box=b)); W = join(*fs); D = lambda x, y: opening([W], fr, (x, y)); park = box(41.90, -.10, 53.40, 35.40); own = box(40.383, 36.943, 57.883, 47.573)
    wid = lambda g: float(max(np.ptp(np.asarray(g.exterior.coords), axis=0))); it = lambda gs: [(g, wid(g), "") for g in gs]
    Wc = (W - park.buffer(.002, join_style=2)) & box(30, 35.2, 70, 60); Wp = W & park.buffer(.002, join_style=2)
    # ---- block C
    d21, d24 = [box(43.53, 46.32, 43.73, 47.12), box(44.83, 38.79, 45.63, 38.89)], [box(47.63, 39.24, 47.83, 40.24), box(50.433, 39.768, 50.633, 40.668), box(56.38, 41.29, 57.38, 41.54)]
    stairs = PLACE.geom(box(3.825, 7.35, 7.53, 9.95)); lift = PLACE.geom(box(.10, 7.75, 1.75, 9.55)); esc = box(56.383, 37.193, 58.933, 41.39); out = own | box(56.133, 36.943, 59.183, 41.39); hb = lambda *h: box(*unary_union([LineString(s.pts(q)) for q in h]).bounds); wells = [hb("399349", "39934F", "399353"), hb("39935E", "39935C", "399357"), hb("39956A", "39956E", "399570")]; link = box(50.283, 35.40, 51.883, 36.943)
    wd = [((g.bounds[2], 37.07), (g.bounds[0], 37.07), g, h, n) for g, h, n in ((hb("399339", "39933A"), .50, 1), (hb("399327", "399328"), .67, 2))]; g = hb("399556", "399557"); wd.append(((57.755, g.bounds[1]), (57.755, g.bounds[3]), g, .67, 2))      # vent of the WC, two windows to the wells
    H = [(g, LOW, LOW + 2.10) for g in d21] + [(g, LOW, LOW + 2.40) for g in d24] + [(g, LOW + 2.67 - h, LOW + 2.67) for _, _, g, h, _ in wd] + [(link & box(50, 36.9, 52, 37.3) | box(50.283, 36.943, 51.783, 37.193), LOW, -SLAB)]
    foot = unary_union([out, link.buffer(.25, join_style=2), *[g.buffer(.20, join_style=2) for g in wells]]) - park; pit = PLACE.geom(box(-.10, 7.50, 2.0, 9.80)); a = lambda n, m, k, y="": add(n, m, "block C", C0, k, y)
    a("raft", S.prism(foot - lift, LOW - SLAB, LOW) + S.prism(pit - lift, LOW - 1.82, LOW - SLAB) + S.prism(lift, LOW - 1.82, LOW - 1.50), "slab", "thickness as in the section of the car park"); inside = Wc & own.buffer(.002); outer = Wc - own.buffer(.002, join_style=2)
    a("walls and columns", P.openings(inside, LOW, -SLAB, H), "wall"); a("walls of wells, link and escape stair", S.prism(outer - box(50.1, 35.3, 52.2, 37), LOW, YARD) + S.prism(outer & box(50.0, 35.3, 52.3, 36.95), LOW, YARD - .30) + S.prism(outer & wells[0].buffer(.21, join_style=2), YARD, 0), "wall", "the first well lies in the landing before the house door, so its rim and cover are level with it")
    a("doors", P.doors(it(d21), LOW) + P.doors(it(d24), LOW, 2.40, fields=((.10, .85), (.98, 2.15))), "door"); f_, g_ = [], []
    for p, q, g, h, n in wd: l = np.hypot(q[0] - p[0], q[1] - p[1]); f, t = P.casement(l, LOW + 2.67 - h, LOW + 2.67, [("o", 1)] * n, sash=.02); f, t = P.set_in(p, q, f, t); f_.append(f); g_.append(t)
    a("light well windows", S.union(f_), "frame"); a("light well glass", S.union(g_), "glass"); a("floors of the light wells", S.prism(unary_union(wells), LOW, -1.75), "slab", "depth as at the wells of the car park")
    gr = []
    for g in wells:
        x0, y0, x1, y1 = g.bounds; zt = 0.0 if g is wells[0] else YARD; gr += [S.prism(box(x, y0, x + .025, y1) if x1 - x0 > y1 - y0 else box(x0, x, x1, x + .025), zt - .05, zt - .005) for x in np.arange((x0 if x1 - x0 > y1 - y0 else y0) + .06, (x1 if x1 - x0 > y1 - y0 else y1) - .03, .10)]
    a("gratings of the light wells", S.union(gr), "equipment", "no sheet draws the cover"); a("ceiling of the link", S.prism(link.buffer(.26, join_style=2) - own - park, YARD - .30, YARD - .02), "slab", "the link lies under the yard")
    tm = P.stair(s, (47.6, 38.9, 50.6, 44.7), 18); te = P.stair(s, (56.3, 37.1, 59.1, 41.5), 18, labels=[((58.39, 39.15), 9)]); r = -LOW / 18; a("main stair", P.flight(tm, LOW, r, base=LOW, above=HALL), "stair", "18 risers up to +-0.00 (18 cm); the text 16.66 would end at -0.25")
    p, z = P.climb([(49.258, 40.85), (49.258, 43.28), (49.008, 43.28), (49.008, 40.85)], tm, LOW, r, z1=0); a("railing of the main stair", S.balustrade(p, z, RAIL, ends=.04, wide=.04), "guard"); r = 3.0 / 18; a("escape stair", P.flight(te, LOW, r, base=LOW), "stair")
    p, z = P.climb([(57.43, 40.05), (57.43, 38.55), (57.86, 38.55), (57.86, 41.30)], te, LOW, r, z1=YARD); a("railing of the escape stair", S.balustrade(p, z, RAIL, ends=0, wide=.04), "guard")
    hole = box(57.883, 37.193, 58.933, 41.39); rim = [(57.95, 37.07), (59.06, 37.07), (59.06, 41.30)]; a("guard at the escape stair", S.balustrade(rim, YARD, ends=.05), "guard", "3 m drop beside the yard")
    # ---- car park
    a = lambda n, m, k, y="": add(n, m, P0, C0, k, y); po = [box(53.40, q[:, 1].min(), q[0, 0], q[:, 1].max()) for q in map(s.pts, ("3994F6", "39951A", "399541"))]; wl = [box(53.40, g.bounds[1] + .20, g.bounds[2] - .20, g.bounds[3] - .20) for g in po]; gate = box(41.90, 22.40, 42.15, 24.90); ld = box(50.533, 35.15, 51.533, 35.40)
    ww = [box(53.15, g.bounds[3] - 1.80, 53.40, g.bounds[3] - .80) for g in po]; H = [(g, -1.25, -.58) for g in ww] + [(gate, LOW, -.75), (ld, LOW, LOW + 2.10)]; pocket = box(41.95, 20.40, 42.10, 22.41); inn = park.buffer(-.25, join_style=2)
    Wp2 = join(Wp, park - inn) - unary_union([*ww, gate, ld]); a("raft", S.prism(park, LOW - SLAB, LOW) + S.prism(park - park.buffer(-.20, join_style=2), LOW - 1.32, LOW - SLAB), "slab"); a("walls and columns", P.openings(Wp2, LOW, -SLAB, H), "wall")
    a("roof slab", S.prism(park, -SLAB, 0), "slab"); a("light wells", S.union([S.prism(o, -1.75, 0) - S.prism(g, -1.48, 1) for o, g in zip(po, wl)]), "wall"); f_, g_, gr = [], [], []
    for g in ww: f, t = P.casement(1.0, -1.25, -.58, [("o", 1), ("o", 1)], sash=.02); f, t = P.set_in((53.28, g.bounds[1]), (53.28, g.bounds[3]), f, t); f_.append(f); g_.append(t)
    for g in wl: gr += [S.prism(box(53.40, y, g.bounds[2], y + .025), -.06, -.005) for y in np.arange(g.bounds[1] + .06, g.bounds[3] - .03, .10)]
    a("light well windows", S.union(f_), "frame"); a("light well glass", S.union(g_), "glass"); a("gratings of the light wells", S.union(gr), "equipment", "section A-A draws a thin cover level with the ground")
    a("sliding gate", S.prism(box(41.985, 22.40, 42.015, 23.70), LOW + .02, -.75) + S.prism(box(42.03, 23.60, 42.06, 24.90), LOW + .02, -.75) + S.union([S.prism(box(41.97, y, 42.07, y + .06), LOW + .02, -.75) for y in (22.40, 23.62, 24.84)]), "door", "two iron leaves; the height 2.50 is not written"); a("door to block C", P.doors(it([ld]), LOW), "door")
    ducts = [box(47.93, 34.90, 48.43, 35.15), box(47.93, .15, 48.43, .40)]; a("two ducts at the end walls", S.prism(unary_union(ducts), LOW, -SLAB), "wall", "two small boxes on the plan without a text")
    X.update(own=own, out=out, wells=wells, link=link, park=park, pwells=po, hole=hole)


X = {}


def storeys(TX, BX):
    """ground floor, mezzanine and technical storey of block C in the frame of tower A"""
    w = World(); add = lambda n, m, st, kind, why=WHY: w.add(n, m, "block C", st, kind, why); G, MZ, SV, F1 = 0.0, 3.00, 5.50, 7.30; sh = TX.sh; s = sh["site"]; st = ("1 ground floor", "2 mezzanine", "3 technical storey")
    P_ = lambda h: PLACE.into(s.pts(h)); L = [P_(h) for h in ("4122D8", "4122D9", "4122DA", "4122DB", "4122DC", "4122DF", "4122E0", "4122E1", "4122E2", "4122E3", "4122E4", "4122E5", "4122E8", "4122E9", "4122EA", "4122EB")]
    from clay.sheet import noded
    from shapely.ops import polygonize
    fs = list(polygonize(unary_union(noded([LineString(q) for q in L] + [LineString([(-.10, -.05), (.20, -.10)]), LineString([(-.10, 17.35), (.20, 17.40)])], .012)))); line = max(fs, key=lambda q: q.area).simplify(.02); X["line"] = line
    foot = B.SERV; core = box(1.70, 7.0, 7.80, 10.40); shaft = box(7.575, 7.40, 12.03, 9.90); esc = box(8.825, 7.60, 12.40, 9.70); turn = box(7.775, 7.60, 8.86, 9.70); void = unary_union([TX.stair, TX.lift, esc, turn, *[p.buffer(.07) for p in BX.flues]]); ring = lambda g: g - g.buffer(-.20, join_style=2)
    col = unary_union([q for q in BX.W["ground"] if q.within(box(-.2, -.2, 10.6, 17.5)) and q.area < .13 and q.area > .11]); legs = unary_union([box(-.10, 7.50, 2.0, 7.75), box(-.10, 9.55, 2.0, 9.80)]); inner = lambda k: (join(*[q for q in BX.W[k]]) & core) - unary_union([p.buffer(.07) for p in BX.flues]); cor = lambda k, a, b: S.prism(BX.corner[k], a, b)
    top = T.EDGE; bay = lambda z0, z1, g: S.prism(g, z0, z1); y = lambda q: [(a, b, c) for a, b, c in q]
    # windows as on the typical floor, on the building line of each storey: (left end, right end, division), sill 0.90
    def win(F, out, sill=.90, head=2.40):
        """out: how far this storey's wall face stands from the axes: x0, x1, y1"""
        x0, x1, y1 = out; W_ = [((3.662, y1), (.962, y1), T.W270), ((6.875, y1), (5.075, y1), T.W180), ((x0, 15.50), (x0, 12.80), T.W270), ((x1, 13.60), (x1, 14.50), T.W90), ((x1, 10.75), (x1, 12.55), T.W180)]; f_, g_, H = [], [], []
        for a, b, cols in W_ + [((a[0], T.MID - a[1]), (b[0], T.MID - b[1]), c) for b, a, c in W_]:
            a, b = np.array(a), np.array(b); l = np.linalg.norm(b - a); u = (b - a) / l; n = np.array([u[1], -u[0]]); H.append((box(*np.r_[np.minimum(np.minimum(a, b), np.minimum(a, b) - n * .20), np.maximum(np.maximum(a, b), np.maximum(a, b) - n * .20)]), F + sill, F + head)); f, t = P.casement(l, F + sill, F + head, cols); f, t = P.set_in(a - n * .10, b - n * .10, f, t); f_.append(f); g_.append(t)
        return H, f_, g_
    door = box(-.10, 9.80, .10, 11.55); lo = box(1.75, 8.0, 2.0, 9.30)
    # ground floor on the basement walls
    H, f_, g_ = win(G, (-.10, 10.53, 17.40)); walls = join(ring(foot) - box(-.2, 7.75, .1, 9.55) - box(10.3, 7.6, 10.6, 9.7), col, legs, inner("ground"), ring(shaft) & box(7.5, 7, 10.53, 10))
    hd = [box(2.45, 7.15, 3.35, 7.35), box(2.45, 9.95, 3.35, 10.15)]; ed = [box(10.88, 7.40, 11.78, 7.60), box(10.88, 9.70, 11.78, 9.90)]; add("door from the stair hall", P.doors([(hd[0], .90, "")], G), st[0], "door")
    add("walls and columns", P.openings(walls, G, MZ - SLAB, H + [(door, G, 2.10), (lo, G, 2.10), (hd[0], G, 2.10)]) + S.prism(box(-.10, 7.75, .10, 9.55), G, .60) + cor("ground", G, MZ), st[0], "wall"); q = unary_union(B.low_leaf(0, 1.0) + B.low_leaf(1.0, 1.75)); gap = box(.995, 0, 1.005, 2.10); f, t = P.set_in((0, 11.55), (0, 9.80), [(box(0, 0, 1.75, 2.10) - q - gap, 0.0), (gap, .02)], q, depth=.04)
    add("window frames and entrance door", S.union([*f_, f]), st[0], "frame"); add("glass", S.union([*g_, t]), st[0], "glass"); lf = P.casement(1.30, 0, 2.10, [("o", 1), ("o", 1)], sash=.012); lf = P.set_in((1.88, 8.0), (1.88, 9.30), *lf, depth=.05, pane=.02); add("lift door", lf[0] + lf[1], st[0], "door")
    add("floor slab", S.prism(foot - unary_union([TX.stair, box(.10, 7.75, 1.75, 9.55), *[p.buffer(.07) for p in BX.flues]]), -SLAB, 0) + S.prism(foot & esc, YARD - SLAB, YARD + .001) - S.prism(esc, YARD, 1), st[0], "slab"); r = 3 / 18; rail = lambda z: S.balustrade([(3.86, 8.525), (6.25, 8.525), (6.25, 8.775), (3.86, 8.775)], z, RAIL, ends=.04, wide=.04)
    add("main stair", P.flight(BX.t_ground, 0, r, waist=.185, base=0, above=HALL), st[0], "stair"); add("railing of the main stair", rail([.153, 1.514, 1.66, 3.0]), st[0], "guard"); add("main stair", P.flight(BX.t_mezz, MZ, 4.30 / 25, waist=.185, above=HALL), st[1], "stair"); add("railing of the main stair", rail([MZ + .155, 4.56, 5.90, F1]), st[1], "guard")
    # mezzanine and technical storey on the building line of the site plan
    H, f_, g_ = win(MZ, (line.bounds[0], line.bounds[2], line.bounds[3]), .60, 2.10); body = line - box(-.11, 7.75, .1, 9.55) - box(11.8, 7.6, 12.1, 9.7); H = [(q & line, *h) for q, *h in H]; W = join(ring(line) - box(-.2, 7.75, .1, 9.55) - box(11.8, 7.6, 12.1, 9.7), (col - box(-.2, 7, .2, 10)) & line, legs, ring(shaft) - box(11.8, 7.6, 12.1, 9.7))
    add("doors from the stair hall and to the escape stair", P.doors([(g, .90, "") for g in hd + ed], MZ), st[1], "door")          # mine: without them nobody gets in or out (clay.walk)
    add("walls and columns", P.openings(join(W, inner("mezzanine")), MZ, SV - SLAB, H + [(g, MZ, MZ + 2.10) for g in hd] + [(g, MZ - r, MZ + 2.10) for g in ed]) + S.prism(lo.buffer(.004), MZ, SV - SLAB) + cor("mezzanine", MZ, SV), st[1], "wall"); add("window frames", S.union(f_), st[1], "frame"); add("glass", S.union(g_), st[1], "glass"); full = body - void
    add("floor slab", S.prism(full - TX.hall, MZ - SLAB, MZ) + S.prism(full & TX.hall.buffer(.01), MZ - HALL, MZ) + S.prism((ring(line) - foot) & body, MZ - .40, MZ - SLAB), st[1], "slab"); low = box(6.284, 9.95, 7.034, 10.15)
    add("walls and columns", P.openings(join(W, inner("serviceA")), SV, F1 - SLAB, [(low, 5.73, 6.98), (ed[0], F1 - 1.5, F1 - SLAB - .05)]) + cor("serviceA", SV, F1), st[2], "wall"); add("floor slab", S.prism(full - TX.hall, SV - SLAB, SV), st[2], "slab"); add("small stair door", P.doors([(low, .75, "")], 5.73, 1.25, fields=((.10, .55), (.65, 1.15))) + P.doors([(ed[0], .90, "")], F1 - 1.5, 1.45 - SLAB, fields=((.10, .50), (.60, 1.0))), st[2], "door")
    # escape stair on down to the yard: two more storeys of the same stair, the last flight starts in the yard at -0.25
    for k, z in enumerate((F1 - 3, F1 - 6)):
        n = st[1] if k == 0 else st[0]; add("escape stair", P.flight(TX.escape, z, r, waist=.18, above=SLAB), n, "stair"); add("railing of the escape stair", S.balustrade([(8.86, 8.575), (10.85, 8.575), (10.85, 8.725), (8.86, 8.725)], [z + .15, z + 1.516, z + 1.65, z + 3.0], RAIL, ends=.04, wide=.04), n, "guard"); add("parapet of the escape stair", S.prism(box(11.825, 7.60, 12.025, 9.70), z + 1.35, z + 2.40), n, "wall")
        add("landing of the escape stair", S.prism(turn, F1 - 3 * k - 3 - .18, F1 - 3 * k - 3), n, "slab")          # in the tower one turns in the corridor behind the door; here the shaft is closed
    z = F1 - 9; add("last flight of the escape stair", P.flight(TX.escape[9:], z + 9 * r, r, waist=.13, base=YARD), st[0], "stair")
    return w


def build(w, sh, TX, BX):
    low(w, sh); c = storeys(TX, BX); w.place(c, PLACE, "block C"); return X
