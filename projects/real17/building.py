"""real17: the building, from the raft to the lift tower. Plans give x and y, sections and facades give z; numbers in this file are written levels
and dimensions, everything else is taken from drawn lines (handles)."""
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
from clay import solid as S, parts as P
from clay.sheet import noded
from clay.solid import Plane
from clay.world import World
from projects.real17 import model as M, openings as O

BASE, GF, FL, AT = -2.80, 0.20, (3.50, 6.50, 9.50), 12.50                 # floors (level marks)
SLAB = 0.30                                                              # sections: 30 everywhere, flat underside
HEAD = 2.20                                                              # door openings (sections A-A and B-B)
RIDGE, TOWER, PARAPET, HIGH, DORMER = 15.72, 16.00, 13.00, 13.50, 14.70    # level marks; HIGH and DORMER: front and side facade
COVER = 0.107                                                            # roof covering, measured vertically (section A-A: 15.717 - 15.610)
ST = {"base": "0 foundation", "basement": "1 basement", "ground": "2 ground floor", FL[0]: "3 first floor", FL[1]: "4 second floor", FL[2]: "5 third floor", "attic": "6 attic", "roof": "7 roof"}
guard = lambda *a, **k: S.guard(*a, **{"mids": 2, **k})                     # handrail and two bars (sections A-A and B-B)
join = lambda *g: unary_union([q.buffer(2e-3, join_style=2) for p in g for q in S.polys(p)]).buffer(-2e-3, join_style=2)
UX = {k: np.array(v, float) for k, v in O.SIDE.items()}


class Shape:
    """outlines used by several parts"""
    def __init__(self, sh):
        r = sh["roof"]; self.sh = sh; self.c = {k: O.cells(sh[k]) for k in ("basement", "ground", "typical", "attic")}
        self.eave = r.poly("217DC"); self.inner = r.poly("217DD")          # outer and inner face of the parapet
        a = [r.pts(h) for h in ("21738", "2172F", "21722")]; self.line = Polygon([a[0][1], a[0][0], a[1][0], a[2][0]]) if False else Polygon(np.vstack([a[2][0], a[1][0], a[0][0], a[0][1]]))
        hip = r.pts("217DE") if False else None
        self.apex = max((r.pts(e)[0] for e in r.ents(layer="Y-IMAR", color=6)), key=lambda p: -abs(p[1] + 6.4)); g = self.c["ground"]
        self.base = join(*[f for f in g["walls"] + g["columns"] + g["holes"] + g["rooms"]]); self.base = Polygon(max(S.polys(self.base), key=lambda p: p.area).exterior)
        self.porch = Polygon([(12.857, -5.216), (11.88, -5.216), (11.88, -6.716), (12.906, -6.716)])      # recess of the main entrance: floor +0.20 on the plan
        self.base = self.base | box(-.001, -6.3, 1.2, -4.9) & box(.011, -7, 2, -4); self.base = Polygon((self.base | self.porch.buffer(.002)).exterior)
        t = self.c["typical"]; w = join(*t["walls"], *t["columns"], *t["holes"], *t["rooms"]); w = Polygon(max(S.polys(w), key=lambda p: p.area).exterior)
        self.cheeks = [f for f in t["walls"] if abs(f.area - .04) < .002 and f.bounds[0] < -1.15]; self.floor = w - join(*[c.buffer(.003, join_style=2) for c in self.cheeks])
        self.parapets = [f for f in t["walls"] if 2 * f.area / f.length < .055 and f.length > 5]
        c = r.pts("217DC"); W, SW, SE, E = c[3], c[0], c[1], c[2]; A = np.array([*self.apex, RIDGE]); N = np.array([self.apex[0], 0, RIDGE]); z = lambda p: np.array([*p, AT])
        # west and south face through their eaves and the ridge end; the east eaves is slanted, the ridge level: that face is very slightly twisted (two triangles)
        self.faces = [(Polygon([W, SW, self.apex, N[:2]]), Plane.through(z(W), z(SW), A)), (Polygon([SW, SE, self.apex]), Plane.through(z(SW), z(SE), A)),
                      (Polygon([SE, E, self.apex]), Plane.through(z(SE), z(E), A)), (Polygon([E, N[:2], self.apex]), Plane.through(z(E), N, A))]

    def under(self, g, z0, drop=0.0):
        """an outline raised from z0 to the roof surface lowered by drop"""
        return S.union([S.under_roof(g & f.buffer(1e-4), z0, [p.shift(-drop)]) for f, p in self.faces if g.intersects(f)])

    def z(self, x, y):
        q = Point(x, y); f, p = min(self.faces, key=lambda t: t[0].distance(q)); return p(x, y)


def walls_of(c, keep=lambda f: True):
    return [f for f in c["walls"] + c["columns"] if keep(f)]


# ------------------------------------------------------------------ openings
def openings(w, X, k, F, storey, h_wall):
    """doors, windows, their frames, bands and sills of one floor -> [(outline, sill, head)] to cut into its walls"""
    sh = X.sh; s = sh[k]; R = X.rects; cut = []; doors = []; fr = []; gl = []; bands = []; sills = []; low = []
    foot = {"basement": X.base, "ground": X.base, "typical": X.floor}[k]
    for f in X.c[k]["holes"]:
        h = O.Hole(f, s); side = "front" if k == "ground" and h.w < 1.1 and .9 < h.mid[0] < 1.3 else O.facade_of(h, foot)      # the door of shop 8 stands back in its recess
        if h.n1 - h.n0 < .05:                                              # glass screen beside the steps of shop 8
            continue
        if h.kind == "gap":                                              # sliding door of the shower room, leaf drawn beside the wall
            cut.append((f, F, F + HEAD)); e = max(s.ents(layer="kapi", box=(9.1, -13.7, 9.3, -12.5)), key=lambda e: len(e.pts)); g = s.pts(e); doors.append(S.prism(box(*g.min(0), *g.max(0)), F + .01, F + HEAD - .03)); continue
        dz = F - FL[0] if k == "typical" else 0.0
        near = [] if side is None else sorted(((abs((r[0] + r[2]) / 2 - float(h.mid @ UX[side])), r) for r in R[side] if (abs(r[2] - r[0] - h.w) < .03 or h.w == 0) and r[1] + dz >= F - .02 and r[3] + dz <= F + h_wall + .02), key=lambda t: (round(t[0], 1), -(t[1][3] - t[1][1])))
        rect = near[0][1] if near and near[0][0] < .3 else None
        if h.kind == "door":
            z0, z1 = F, F + HEAD
            if k == "ground" and side == "front": z1 = 2.60               # front facade: one head line with the shop windows
            if k == "ground" and side == "back": z0, z1 = (.35, 2.55) if h.mid[1] > -4 else (.40, 2.60)      # emergency exits stand on the ground line (back facade)
            if k == "ground" and h.w > 1.4: z0, z1 = GF, 2.50             # main entrance: back facade
            if k == "typical" and side == "back": z1 = F + 2.10           # balcony door: back facade +5.60
            cut.append((f, z0, z1))
            if k == "ground" and h.w > 1.4: doors.append(main_door(h, sh)); continue
            if side == "front": glazed_door(h, z0, z1, fr, gl, doors); continue
            doors.append(h.door(z0, z1)); continue
        # windows
        if k == "basement": z0, z1 = -.60, -.10                           # 50/50 under the slab: no sheet gives the height
        else: z0, z1 = (GF if k == "ground" and (h.w > 1.2 or side == "front") else rect[1] + dz), rect[3] + dz
        m = h.glass_n(); u = h.a if side is None else UX[side]; o = float(h.mid @ u); a, b = o - h.w / 2, o + h.w / 2; n = np.array([u[1], -u[0]])
        d = float((h.a * (h.u0 + h.u1) / 2 + h.n * m) @ n); depth = float((h.n0 + h.n1) / 2 * (h.n @ n)); cut.append((f, z0, z1))
        # the block on the plan stands square in its wall: everything is built in the wall's own axes
        q = lambda g, d0, d1, h=h, m=m, u=u: S.upright(g, h.a * np.sign(h.a @ u), d0, d1, o=tuple(h.n * m)) if (h.a @ u) > 0 else S.upright(g, -h.a, d0, d1, o=tuple(h.n * m))
        sg = np.sign(h.a @ u); c = sg * (h.u0 + h.u1) / 2; a, b = c - h.w / 2, c + h.w / 2
        if rect is not None and k != "basement" and h.w < 1.6:             # bars as the facade draws them, moved to the place of the plan
            fs = sh[side]; shift = c - (rect[0] + rect[2]) / 2; ls = [LineString(np.asarray(LineString(fs.pts(e)).coords) + [shift, dz]) for e in fs.ents(layer="pencere|kapı", kind=["line", "poly"], box=(rect[0] - .01, rect[1] - .01, rect[2] + .01, rect[3] + .01))]
            ls = [l for l in ls if abs(np.diff(np.asarray(l.coords), axis=0)).min(1).max() < 2e-3]; g, t = P.joinery(ls, (a, z0, b, z1), bar=.052)
            if t.is_empty: g, t = O.pane(a, b, z0, z1)
        else:
            g, t = O.pane(a, b, z0, z1)
        g = g | (box(a - .012, z0 - .012, b + .012, z1 + .012) - box(a, z0, b, z1))                    # the frame sits a little inside the wall: no double edge
        fr.append(q(g, -.035, .035)); gl.append(q(t, -.01, .01))
        if k == "ground" and (h.w > 1.2 or side == "front"):               # shop windows: a low wall inside where the pavement stands higher than the floor
            low.append((h, z0)); fr.append(h.casing(z0, z1))
        else:
            out = 1 if foot.contains(Point(h.mid - h.n * .3)) else -1; e0, e1 = (h.n0 - .04, h.n1 + .10) if out > 0 else (h.n0 - .10, h.n1 + .04)
            sills.append(S.prism(h.quad(h.u0, h.u1, e0, e1), z0 - .04, z0 + .005))       # sill plate: plans and section A-A
            fr.append(h.casing(z0, z1) if k != "basement" else None)
            if k == "typical" and h.w > 1:                                 # band 15 cm (söve) on side and back facade
                face = h.n1 if out > 0 else h.n0; bandg = P.surround((a, z0, b, z1), .15); bands.append(q(bandg, abs(face - m), abs(face - m) + .03))
    w.add("doors", S.union(doors), storey=storey, kind="door"); up = []
    for h, z0 in low:                                                    # ground line of the facades: -1.04 to +0.54 along the front, +0.54 to +0.46 along the side
        zg = (lambda x, y: -1.04 + 1.58 * (-y) / 12.783) if h.mid[0] < .5 else (lambda x, y: .54 - .08 * x / 13.1); q = [p for p in np.asarray(h.f.exterior.coords)[:-1]]
        if max(zg(*p) for p in q) > z0 + .03:
            g = h.quad(h.u0 - .001, h.u1 + .001, h.n0, h.n1); up.append(S.tin(g & box(-1, -14, 9, -10.03) if h.mid[0] < .5 else g, zg, z0))
    if up: w.add("low wall in the shop windows", S.union(up), storey=storey, kind="wall", inferred="the pavement stands up to 34 cm higher than the shop floor; the facades let the glass run below the ground line")
    w.add("window frames", S.union([x for x in fr if x is not None]) - S.union(up) - S.union(doors), storey=storey, kind="frame"); w.add("glass", S.union(gl) - S.union(up), storey=storey, kind="glass")
    X.sills = S.union(sills)
    if sills: w.add("window sills", X.sills, storey=storey, kind="wall")
    if bands: w.add("window bands", S.union(bands), storey=storey, kind="wall", inferred="band drawn 15 cm wide on two facades; that it stands out 3 cm is my choice")
    return cut


def glazed_door(h, z0, z1, fr, gl, doors):
    """shop doors and balcony doors at the front: frame with one pane per leaf (front facade), at the leaf of the plan"""
    L = [h.un(e) for e in h.ents if e.kind == "line" and e.layer == "kapi" and e.color != 8]; long = [q for q in L if np.ptp(q[:, 1]) < 2e-3 and np.ptp(q[:, 0]) > .25 * h.w]
    n = float(np.mean([q[0, 1] for q in long])); mids = sorted({round(float(q[:, 0].min()), 2) for q in long}); cuts = [(h.w > 1.2) and mids[-1]] if h.w > 1.2 else []
    g, t = O.pane(h.u0, h.u1, z0, z1, cuts=[c for c in cuts if c]); q = lambda g, a, b: S.upright(g, h.a, a, b, o=tuple(h.n * n))
    doors.append(q(g, -.03, .03)); gl.append(q(t, -.01, .01)); doors.append(h.casing(z0, z1))
    if z1 - z0 > 2.3: doors.append(q(box(h.u1 - .262, z0 + .466, h.u1 - .18, z0 + 1.394), -.07, .07))      # upright handle of the shop doors (front facade: left side as seen from the street)


def main_door(h, sh):
    """two uneven leaves in one frame: heights and pattern of the back facade, width 1.50 of the plan"""
    s = sh["back"]; L = [s.line(e) for e in s.ents(layer="KP", kind=["line", "poly", "arc"]) if len(e.pts) > 1]; b = np.array([l.bounds for l in L]); x0, x1, z0, z1 = b[:, 0].min(), b[:, 2].max(), b[:, 1].min(), b[:, 3].max()
    k = h.w / (x1 - x0); u0 = float(h.mid @ UX["back"]) - h.w / 2; mv = lambda l: LineString([(u0 + (p[0] - x0) * k, p[1]) for p in l.coords]); ls = [mv(l) for l in L]
    st = [l for l in ls if len(l.coords) < 6]; fs = [f for f in polygonize(unary_union(noded(st, .004))) if f.area > 1e-5]; field = [f for f in fs if .02 < f.area < .6 and not any(g is not f and f.contains(g.representative_point()) for g in fs)]
    n = h.glass_n(); q = lambda g, a, b: S.upright(g, (0, 1), a, b, o=(float(h.mid[0]), 0)); m = float(h.mid[0]); R = box(u0, z0, u0 + h.w, z1)
    arc = [l for l in ls if len(l.coords) >= 6]; out = [q(R, -.035, .035), q(R - R.buffer(-.05, join_style=2), .035, .065), q(unary_union([f.buffer(-.004, join_style=2) for f in field]), .035, .058), h.casing(z0, z1)]
    if arc: out.append(q(unary_union([a.buffer(.012) for a in arc]), .035, .09))
    return S.union(out)


# ------------------------------------------------------------------ storeys
def low_storeys(w, X):
    sh = X.sh; b = X.base
    # raft 60 cm wider than the walls on three sides (sections), flush at the neighbour
    raft = b.buffer(.60, join_style=2) & box(-9, -30, 30, 0); w.add("raft", S.prism(raft, -3.40, BASE), storey=ST["base"], kind="slab"); w.add("lean concrete and stone fill", S.prism(raft, -3.60, -3.40), storey=ST["base"], kind="slab")
    cut = openings(w, X, "basement", BASE, ST["basement"], 2.7)
    w.add("walls and columns", P.openings(join(*walls_of(X.c["basement"])), BASE, GF - SLAB, cut) - X.sills - S.prism(box(-.10, -6.016, 1.02, -5.016), -.75, 0), storey=ST["basement"], kind="wall")
    cut = openings(w, X, "ground", GF, ST["ground"], 3.0); c = X.c["ground"]
    wall = P.openings(join(*walls_of(c, lambda f: 2 * f.area / f.length > .03)) - X.saft, GF, FL[0] - SLAB, cut)
    wall = wall - lift_hole(GF) - X.sills
    # recess of shop 8: wall over the opening and flat ceiling at the head line of the shop front; glass screen on its side
    r = box(-.10, -6.016, 1.05, -5.016); wall = wall + S.prism(r & b, 2.60, FL[0] - SLAB)
    w.add("walls and columns", wall, storey=ST["ground"], kind="wall")
    w.add("glass screen beside the steps of shop 8", S.prism(box(.14, -5.012, 1.21, -4.972), GF, 2.60), storey=ST["ground"], kind="glass", inferred="drawn on the plan only; as high as the shop window")
    rise = (GF + .35) / 3; w.add("steps of shop 8", S.steps([box(.01 + .27 * i, -6.016, 1.055, -5.016) for i in range(3)], -.35, rise, base=-.75), storey=ST["ground"], kind="stair")
    hole = [X.shaft]; g = b - unary_union(hole + X.shop_holes) - r
    slab = S.prism(g, GF - SLAB, GF) + S.prism(box(.262, -6.216, 1.21, -4.816), -.75, GF - SLAB) - S.prism(r, -.75, 5)
    w.add("ground floor slab", slab, storey=ST["ground"], kind="slab")


def lift_hole(F):
    """lift door 140/230 in a frame 180/250 (section B-B), in the masonry front of the shaft (plan)"""
    return S.prism(box(7.74, -6.366, 8.01, -4.566), F, F + 2.50)


def lift(w, X):
    """doors on the four landings, shaft walls closed; the cabin and machinery are furniture"""
    for F, st in ((GF, ST["ground"]), *((f, ST[f]) for f in FL)):
        y0, y1 = -6.172, -4.772; fr = S.prism(box(7.76, -6.364, 8.016, y0) | box(7.76, y1, 8.016, -4.568), F, F + 2.498) + S.prism(box(7.76, -6.364, 8.016, -4.568), F + 2.3, F + 2.498)
        w.add("lift door", fr + S.prism(box(7.748, y0, 7.784, -5.472) | box(7.788, -5.486, 7.822, y1), F, F + 2.3), storey=st, kind="door")


def floor(w, X, F):
    """one of the three equal floors"""
    st = ST[F]; c = X.c["typical"]; cut = openings(w, X, "typical", F, st, 2.7) + [(box(-1.02, y0, -.77, y1) & X.floor, F, F + 2.40) for y0, y1 in X.french]; special = X.cheeks + X.parapets
    body = join(*walls_of(c, lambda f: not any(f is q for q in special))) - X.saft
    w.add("walls and columns", P.openings(body, F, F + 3 - SLAB, cut) - lift_hole(F) - X.sills, storey=st, kind="wall")
    hole = [X.shaft, X.stair] + ([] if F == FL[0] else X.air)
    w.add("shaft wall in the stair corner", S.prism(X.saft_wall - join(*c["columns"]), F - SLAB, F), storey=st, kind="wall")
    edge = join(*[p.buffer(.15, join_style=2) for p in X.parapets]) & X.floor; w.add("floor slab", S.prism(X.floor - unary_union(hole) - edge, F - SLAB, F) + S.prism(edge.buffer(.002, join_style=2) & X.floor, F - .03, F), storey=st, kind="slab")
    # parapets 5 cm thick, 110 high, 20 cm in front of the slab edge (front and side facade; the back facade draws one face down to the slab underside)
    w.add("balcony parapets", S.prism(join(*X.parapets), F, F + 1.10), storey=st, kind="wall")
    for a, b in ((X.cheeks[i], X.cheeks[i + 1]) for i in (0, 2)):         # French windows: frame 20 x 20 round the opening, railing between
        hull = (a | b).envelope if False else unary_union([a, b]).convex_hull; x0, y0, x1, y1 = hull.bounds; x1 = min(a.bounds[2], b.bounds[2]) + .004
        w.add("French window surround", S.union([S.prism(q.buffer(.0005, join_style=2), F - .05, F + 2.60) for q in (a, b)]) + S.prism(hull, F + 2.40, F + 2.60) + S.prism(hull, F - .05, F), storey=st, kind="wall",
              inferred="sides from the plan, top from the front facade; that the top is as deep as the sides and the 5 cm floor plate are my choice")
        y0, y1 = sorted((a.bounds[1], b.bounds[1]))[1] if False else (min(a.bounds[3], b.bounds[3]), max(a.bounds[1], b.bounds[1])); fr = box(-y1, F, -y0, F + .90); inn = fr.buffer(-.02, join_style=2)
        q = lambda g, d0, d1: S.upright(g, (0, -1), d0, d1, o=(x0, 0)); w.add("French window railing", q(fr - inn, -.05, 0) + S.prism(box(x0, y0, x0 + .05, y1), F + .95, F + 1.0), storey=st, kind="guard"); w.add("railing glass", q(inn, -.035, -.015), storey=st, kind="glass")
    french_doors(w, X, F, st)


def french_doors(w, X, F, st):
    """the two French windows 180/240: two leaves with a middle post (front facade), at the block of the plan"""
    s = X.sh["front"]; dz = F - FL[0]; fr = []; gl = []
    for y0, y1 in X.french:
        ls = [LineString(s.pts(e) + [0, dz]) for e in s.ents(layer="pencere", kind=["line", "poly"], box=(-y1 - .01, FL[0] - .01, -y0 + .01, FL[0] + 2.41)) if len(e.pts) > 1 and e.color == 7]
        ls = [l for l in ls if abs(np.diff(np.asarray(l.coords), axis=0)).min(1).max() < 2e-3]; g, t = P.joinery(ls, (-y1, F, -y0, F + 2.40), bar=.052)
        x = -.87; q = lambda g, a, b: S.upright(g, (0, -1), a, b, o=(x, 0)); fr.append(q(g, -.035, .035)); gl.append(q(t, -.01, .01)); fr.append(S.prism(box(-.99, y0, -.79, y0 + .05) | box(-.99, y1 - .05, -.79, y1) | box(-.99, (y0 + y1) / 2 - .025, -.84, (y0 + y1) / 2 + .025), F, F + 2.40)); fr.append(S.prism(box(-.99, y0, -.79, y1), F + 2.35, F + 2.40))
    w.add("French windows", S.union(fr), storey=st, kind="frame"); w.add("French window glass", S.union(gl), storey=st, kind="glass")


# ------------------------------------------------------------------ attic and roof
def attic(w, X):
    sh = X.sh; s = sh["attic"]; c = X.c["attic"]; st = ST["attic"]; rf = ST["roof"]; line = X.line; tower = X.tower
    w.add("attic slab", S.prism((X.line | X.floor & X.line) - unary_union([X.shaft, X.stair, *X.air_attic, *X.flat_holes]), AT - SLAB, AT), storey=st, kind="slab")
    outlet = [(p := s_.pts(e)).mean(0) for s_ in (sh["roof"],) for e in s_.ents(layer="MERDIVEN", kind="circle")]      # four outlets in the gutter (roof plan)
    w.add("shaft wall in the stair corner", S.prism(X.saft_wall - join(*c["columns"]), AT - SLAB, AT), storey=st, kind="wall"); w.add("eaves plate", S.prism(X.eave - line, AT - .12, AT) - S.union([S.cylinder(c_, .05, 12, 13, 20) for c_ in outlet]), storey=st, kind="slab")
    gable = box(-3, -.2, 20, .001) & X.eave; ring = X.eave - X.inner - gable
    t6, t5 = X.t6, X.t5; hi = unary_union([box(-3, t6[1] - .2, 0, t6[3] + .2), box(-3, -20, 4.426, -11.098)])
    w.add("parapet", S.prism(ring - hi, AT, PARAPET) + S.prism(ring & hi, AT, HIGH) + S.prism(gable - line, AT, PARAPET), storey=st, kind="wall")
    lip = gable & line; w.add("gable wall", X.under(lip, AT) + S.prism(lip & box(-3, -1, 1, 1), AT, PARAPET) + S.prism(lip & box(12, -1, 20, 1), AT, PARAPET), storey=st, kind="wall")
    # walls of the rooms up to the covering, walls of the tower through the roof
    W = (join(*walls_of(c)) - X.saft) & (X.inner - gable); g5 = box(-1.3, -14.2, 4.23, -11.09) | box(-1.3, t6[1] - .21, 1.6, t6[3] + .21); W = unary_union([W & line, W & g5]); T = W & tower.buffer(.002, join_style=2); W = W - tower.buffer(.002, join_style=2)
    up = lambda m, d=0.0: S.union([S.above(m ^ S.prism(f.buffer(1e-4), 0, 30), p.shift(-d)) for f, p in X.faces if S.polys(f)]); b5, v5 = corner_roof(X, up); X.body5 = b5
    terr = [f for f in S.polys(W & unary_union([box(-1.4, t6[1] - .21, 1.72, t6[3] + .21) - box(*t6), X.u5]))]
    holes = []; doors = []
    for f in c["holes"]:
        h = O.Hole(f, s)
        if h.w > 2 or (h.w > .95 and h.mid[1] < -11):
            continue
        hatch = abs(h.w - .7) < .02; z0, z1 = (AT + .45, AT + 1.85) if hatch else (AT, AT + HEAD); holes.append((f, z0, z1)); d = h.door(z0, z1); doors.append(d if tower.buffer(.05).contains(f) else d ^ X.under(line, AT, COVER + .01))
    room = P.openings(W, AT, 17, [q for q in holes if not tower.buffer(.05).contains(q[0])]) ^ X.under(line, AT, COVER)
    room = room + S.union([S.under_roof(q & f.buffer(1e-4), AT, [p]) for q in terr for f, p in X.faces if q.intersects(f)]) + S.prism(unary_union(terr) & (box(-1.4, -20, 0.97, 1) | box(3.7, -14.2, 4.45, -12.05)), AT, HIGH)
    front6 = box(1.511, t6[1] - .2, 1.711, t6[3] + .2)                     # door wall of terrace 6: belongs to the flat box above it
    w.add("walls", room - S.prism(front6, AT, 20) - X.door5 - X.body5, storey=st, kind="wall"); w.add("lift tower walls", P.openings(T, AT, TOWER - .10, [q for q in holes if tower.buffer(.05).contains(q[0])]), storey=st, kind="wall")
    w.add("doors", S.union(doors), storey=st, kind="door")
    sky = box(6.78, -8.016, 7.59, -7.816); w.add("lift tower roof", S.prism(tower - sky, TOWER - .10, TOWER), storey=rf, kind="slab"); w.add("skylight", S.prism(sky, TOWER - .06, TOWER - .03), storey=rf, kind="glass")
    # platform of the machine room over the lift shaft (+13.50)
    pf = box(5.70, -6.40, 8.001, -4.316) - T; w.add("machine room platform", S.prism(pf, HIGH - .25, HIGH) + S.prism(box(5.70, -4.566, 8.001, -4.316) - T, AT, HIGH - .25) + S.prism(box(7.80, -6.40, 8.001, -4.36) - T, AT, HIGH - .25), storey=st, kind="slab",
                                                                                              inferred="level +13.50 written; its thickness and the closing walls below it are my choice")
    # covering, from the wall line up; closed edge towards the gutter
    out = S.union([S.prism(tower, 0, 30), S.prism(gable, 0, 30), *[S.prism(q, 0, 30) for q in X.stacks], S.prism(box(-3, t6[1] - .2, 1.711, t6[3] + .2) | X.u5 | X.t5 | X.box5w, 0, 30)])
    skin = S.union([S.above(S.under_roof(line & f, AT, [p]), p.shift(-COVER)) for f, p in X.faces]); kerb = X.under(line - line.buffer(-.10, join_style=2), AT, COVER - .001)
    skin = skin + kerb; extra = []; cutout = []
    # flat box over the door of terrace 6: front, two cheeks, flat roof, open to the room behind
    y0, y1 = t6[1] - .2, t6[3] + .2; x0, x1 = 1.511, 4.6; O6 = S.prism(box(x0, y0, x1, y1), AT, DORMER); I6 = S.prism(box(x0 + .2, y0 + .2, x1 + 1, y1 - .2), AT - 1, DORMER - .10)
    b6 = up(O6 - I6, COVER * .5) + S.prism(box(x0, y0, x0 + .2, y1), AT, DORMER) - S.prism(X.door6, AT, AT + 2.10); cutout.append(I6); extra.append(("flat box over the door of terrace 6", b6, ""))
    # five triangular dormers
    for k, (o, u, d1) in enumerate(X.dormers):
        d1 = 2.36 if o[0] < 3 else 2.08 if abs(o[1] + 9.28) < .3 else d1      # the front one ends where its ridge meets the hip, the one at the tower corner beside the tower
        body, void, frame, glass = triangle(X, o, u, d1); own = S.prism(min(X.faces, key=lambda t: t[0].distance(Point(o)))[0].buffer(-.004), 0, 30); void = void ^ own; cutout.append(void)      # it opens its own roof face only; past the hip it stays closed
        extra.append((f"triangular dormer {k + 1}", up(body, COVER * .5) - S.prism(tower, 0, 30), "")); w.add(f"dormer window {k + 1}", frame, storey=rf, kind="frame"); w.add(f"dormer glass {k + 1}", glass, storey=rf, kind="glass")
    cutout.append(v5); extra.append(("small roof at the door of terrace 5", b5, "side and front facade draw its outline only; the run into the roof behind it is my choice"))
    skin = skin - out - S.union(cutout) - S.union([S.prism(q.buffer(-.10, join_style=2), 0, 30) for q in X.stacks]); w.add("tiled roof", skin, storey=rf, kind="roof")
    for n, m, why in extra:
        w.add(n, m - skin, storey=rf, kind="roof", inferred=why)
    for n, q, top, band in (("north air shaft", X.stacks[0], TOWER, .10), ("south air shaft", X.stacks[1], 14.76, .137)):   # facades: height and the band at the top
        inn = q.buffer(-.10, join_style=2); w.add(n, X_above(X, q, top - band) + S.prism(q.buffer(.012, join_style=2), top - band, top) - S.prism(inn, 0, 30), storey=rf, kind="wall")
    terrace_doors(w, X, st)


def X_above(X, q, z1):
    return S.union([S.above(S.prism(q & f.buffer(1e-4), AT, z1), p.shift(-COVER)) for f, p in X.faces if q.intersects(f)])


def triangle(X, o, u, depth):
    """a dormer with a triangular front: 1.20 wide at +13.70, tip at +14.70 (three facades), a level ridge running back into the roof (section A-A)"""
    T = Polygon([(-.6, 13.70), (.6, 13.70), (-.012, 14.70)]) if False else Polygon([(-.6, 13.70), (.6, 13.70), (0, 14.70)]); body = T | box(-.6, 12.9, .6, 13.70)
    inn = Polygon([(-.538, 13.73), (.538, 13.73), (0, 14.632)]); fr = inn - Polygon([(-.505, 13.75), (.505, 13.75), (0, 14.588)]); q = lambda g, a, b: S.upright(g, u, a, b, o=tuple(o))
    return q(body, -depth, 0) - q(inn, -depth + .10, 1), q(inn | box(-.538, 12.9, .538, 13.73), -depth - .5, -.12) + q(inn, -.13, .30), q(fr, -.08, -.02), q(inn, -.055, -.04)


def corner_roof(X, up):
    """over the door of terrace 5 a pointed roof (door outline of the side facade + 10 cm), beside it a raised roof: eaves +14.10, slope up to +14.70, then level
    back to the lift tower (front facade: level line; side facade: ridge and eaves run on from the point into the main roof). One room below, open to each other"""
    d = X.pointed; y1, y0 = -11.098, -12.34; x0, x1 = 1.722, 3.96; back = -10.12; g = d.buffer(.10, join_style=2, mitre_limit=3) & box(0, AT, x0 + .002, DORMER + .08); g = unary_union([g, box(g.bounds[0], AT, g.bounds[2], 13.6)])
    gate = S.upright(g, (1, 0), 10.12, 11.298); inside = S.upright(d | box(d.bounds[0], AT - 1, d.bounds[2], 13.6), (1, 0), 10.22, 11.098)
    prof = Polygon([(-back, AT), (-back, 14.70), (11.298, 14.70), (-y0, 14.10), (-y0, AT)]); hol = Polygon([(-back + .1, AT - 1), (-back + .1, 14.60), (11.268, 14.60), (-y0 - .2, 14.12), (-y0 - .2, AT - 1)])
    lean = profile_y(prof, x0, x1); hollow = profile_y(hol, x0 + .20, x1 - .06)
    keep = S.prism(Polygon([(1.722, -12.303), (4.424, -12.336), (4.424, -9), (1.722, -9)]), 0, 30); lean = lean ^ keep
    link = S.prism(box(d.bounds[0], -11.05, x0 + .3, -10.27), AT - 1, 14.0)                                        # the hood is open to the room beside it
    body = up(gate, COVER * .5) + up(lean, COVER * .5) + S.prism(X.u5 & box(x0, -12.303, 1.924, y1), AT, 13.4)
    return body - inside - hollow - link - X.door5, inside + hollow + link


def profile_y(g, x0, x1):
    """an outline in (-y, z) raised along x"""
    m = S.prism(g, x0, x1); return m.transform(np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, 1, 0, 0]], float))


def terrace_doors(w, X, st):
    """300/210 in three panes (front facade); 100/210 with the pointed head of the side facade"""
    s = X.sh["attic"]; fr = []; gl = []; y0, y1 = X.door6.bounds[1], X.door6.bounds[3]; cuts = np.linspace(-y1, -y0, 4)
    for a, b in zip(cuts[:-1], cuts[1:]):
        g, t = O.pane(a, b, AT, AT + 2.10); fr.append(S.upright(g, (0, -1), -1.64, -1.58)); gl.append(S.upright(t, (0, -1), -1.62, -1.60))
    d = X.pointed; i = d.buffer(-.05, join_style=2); fr.append(S.upright(d - i, (1, 0), 11.17, 11.23)); gl.append(S.upright(i, (1, 0), 11.19, 11.21))
    w.add("terrace doors", S.union(fr), storey=st, kind="frame"); w.add("terrace door glass", S.union(gl), storey=st, kind="glass")


# ------------------------------------------------------------------ stairs
def numbers(s, bx):
    return [(s.pts(e)[0], int(e.text)) for e in s.ents(layer="MERDIVEN", kind="text", box=bx) if e.text.strip().isdigit()]


def stair_faces(s, bx, drop, extra=()):
    es = [e for e in s.ents(layer="MERDIVEN", kind=["line", "poly", "arc"], box=bx) if e.handle not in drop and not (e.kind == "poly" and (len(e.pts) in (3, 4) or len(e.pts) > 20 and not e.closed))]
    wl = [s.line(e) for e in s.ents(layer="DUVAR|kolon", kind=["line", "poly"], box=(bx[0] - 1.5, bx[1] - 1.5, bx[2] + 1.5, bx[3] + 1.5))]
    return [f for f in polygonize(unary_union(noded([s.line(e) for e in es] + wl + [LineString(l) for l in extra], .012))) if f.area > 1e-4]


def stairs(w, X):
    sh = X.sh; WELL = [(8.026, -8.041), (6.921, -8.041), (6.84, -8.01), (6.796, -7.916), (6.84, -7.822), (6.921, -7.791), (8.026, -7.791)]                 # middle of the handrail band (plans: 5 cm round the well)
    bx = (5.4, -9.6, 9.5, -6.4)
    g = P.numbered(stair_faces(sh["ground"], bx, {"E5A0"}, extra=[[(9.201, -8.066), (9.201, -9.02)]]), numbers(sh["ground"], bx), last=19)
    g = [max(S.polys(q - box(7.95, -8.015, 9.6, -7.0)), key=lambda f: f.area) for q in g]
    rise = (FL[0] - GF) / 19; w.add("main stair", P.flight(g, GF, rise, base=GF), storey=ST["ground"], kind="stair"); w.add("stair railing", P.stair_rail([(8.066, -8.041)] + WELL[1:], g[2:], GF + 2 * rise, rise, z1=FL[0]), storey=ST["ground"], kind="guard")
    t = P.numbered(stair_faces(sh["typical"], bx, ()), numbers(sh["typical"], bx), last=17); r17 = 3.0 / 17
    for F in FL:
        w.add("main stair", P.flight(t, F, r17), storey=ST[F], kind="stair"); w.add("stair railing", P.stair_rail(WELL, t, F, r17, z1=F + 3) + guard([(8.026, -8.041), (8.026, -7.791)], F, h=.90, rail=.05, infill=None), storey=ST[F], kind="guard")
    bx = (9.2, -5.1, 13.2, -2.8); s = sh["basement"]; wall = lambda y0, y1: [(12.44, y0), (12.60, y1)]
    a = P.numbered(stair_faces(s, bx, {"EAE7", "EAE8", "EAE9"}), numbers(s, bx), last=17); bx2 = (9.2, -8.6, 13.2, -6.8); b = P.numbered(stair_faces(s, bx2, {"EB25", "EB26", "EB27"}), numbers(s, bx2), last=17)
    r = 3.0 / 17
    for n, q, sg, y in (("stair of shop 8 to the basement", a, 1, -3.916), ("stair of shop 7 to the basement", b, -1, -7.816)):
        w.add(n, P.flight(q, BASE, r, waist=.12, base=BASE), storey=ST["basement"], kind="stair")
        yy = y + sg * .02; path = [(11.70, y + sg * (.5 if sg > 0 else .25)), (11.70, yy), (10.32, yy), (10.32, y + sg * .5)]
        w.add("railing of the " + n, P.stair_rail(path, q, BASE, r, z1=GF), storey=ST["basement"], kind="guard", inferred="section A-A draws the guard on the shop floor only")
        x9 = 12.62 if sg > 0 else 12.70; end = y + sg * .5
        w.add("guard round the " + n.replace(" to the basement", ""), guard([(x9, y + sg * .03), (10.43, y + sg * .03), (10.32, y + sg * .03), (10.32, end)], GF, h=.90, every=1.1), storey=ST["ground"], kind="guard", inferred="" if sg < 0 else "same as at shop 7 (section A-A)")
    # inner stairs of flats 5 and 6: 15 x 20, open side to the living room
    s = sh["third"]
    for n, bx, sg, y in (("6", (3.4, -7.05, 5.6, -4.2), 1, -6.066), ("5", (3.4, -9.9, 5.6, -7.1), -1, -8.066)):
        q = P.numbered(stair_faces(s, bx, (), extra=[[(4.601, y + sg * 1.65), (5.501, y + sg * 1.65)]]), numbers(s, bx) + [((5.2, y + sg * 1.5), 1)], last=15); w.add(f"inner stair of flat {n}", P.flight(q, FL[2], .20, waist=.12), storey=ST[FL[2]], kind="stair")
        w.add(f"railing of the inner stair of flat {n}", P.stair_rail([(4.60, y + sg * 1.63), (4.60, y), (4.55, y - sg * .04), (3.62, y - sg * .43)], q, FL[2], .20, z1=AT), storey=ST[FL[2]], kind="guard", inferred="no sheet draws a rail on this stair")
        w.add(f"guard at the stair opening of flat {n}", guard([(5.48, y + sg * .67), (4.53, y + sg * .67), (4.53, y - sg * .02)], AT, h=.90), storey=ST["attic"], kind="guard", inferred="the attic plan draws its first side as a double line")
    w.add("guard at the stair", guard([(8.02, -9.19), (8.02, -7.80)], AT, h=.90), storey=ST["attic"], kind="guard")


# ------------------------------------------------------------------ everything
def build(sh, more=False):
    X = Shape(sh); w = World(); X.rects = O.facade_rects(sh); s = sh["typical"]; a = sh["attic"]
    X.saft = Polygon([(5.701, -9.116), (5.701, -8.658), (6.073, -9.116)]); X.saft_wall = Polygon([(5.701, -8.658), (5.701, -8.587), (6.224, -9.216), (6.154, -9.216), (6.073, -9.116)])
    X.shaft = box(5.751, -6.366, 7.751, -4.566); X.stair = box(5.701, -9.216, 8.001, -6.616) - unary_union([q.buffer(.002, join_style=2) for q in X.c["typical"]["columns"]])
    X.air = [f for f in X.c["typical"]["rooms"] if f.area < .6 and 7.4 < f.centroid.x < 9.1]; X.air_attic = [box(7.551, -1.916, 8.051, -1.416), box(8.551, -12.19, 9.051, -11.616)]
    X.shop_holes = [unary_union([box(9.401, -4.816, 12.40, -3.916), box(9.401, -4.0, 10.301, -3.416), Polygon([(11.72, -3.916), (12.57, -3.916), (12.60, -4.60), (12.246, -4.60), (12.246, -4.816), (11.72, -4.816)])]),
                    unary_union([box(9.401, -7.816, 12.0, -6.916), box(9.401, -8.316, 10.301, -7.8), Polygon([(11.72, -7.816), (12.742, -7.816), (12.70, -6.916), (11.72, -6.916)])])]
    flat = lambda q, sg, y: Polygon([(4.551, y + sg * .65), (5.501, y + sg * .65), (5.501, y - sg * .90), (3.601, y - sg * .90), (3.601, y - sg * .42), (4.505, y - sg * .02), (4.551, y)])
    X.flat_holes = [flat(0, 1, -6.066), flat(0, -1, -8.066)]
    r = sh["roof"]; X.tower = r.poly("21E91"); X.t6 = (-1.29, -6.796, 1.511, -2.2); t = [f for f in X.c["attic"]["rooms"]]; X.t5 = max((f for f in t if f.centroid.y < -12 and f.centroid.x < 3), key=lambda f: f.area)
    X.u5 = box(-1.29, -11.298, 1.922, -11.098) | box(1.722, -12.303, 1.924, -11.098) | Polygon([(1.722, -12.303), (4.224, -12.334), (4.424, -12.137), (1.924, -12.105)]) | Polygon([(4.224, -12.137), (4.424, -12.137), (4.427, -14.137), (4.227, -14.134)])
    X.box5w = Polygon(); X.stacks = [box(7.451, -2.016, 8.151, -1.316), Polygon([(8.451, -11.516), (9.151, -11.516), (9.151, -12.296), (8.451, -12.287)])]
    hs = X.c["attic"]["holes"]; X.door6 = max(hs, key=lambda f: f.area).buffer(.002, join_style=2); q = [f for f in hs if f.centroid.y < -11][0]
    X.pointed = Polygon(np.vstack([[(q.bounds[2], AT)], [(q.bounds[2], 14.109), (1.163, 14.60), (q.bounds[0], 14.046), (q.bounds[0], AT)]])); X.door5 = S.upright(X.pointed, (1, 0), 11.0, 11.4)
    X.french = sorted((min(a.bounds[3], b.bounds[3]), max(a.bounds[1], b.bounds[1])) for a, b in ((lambda c: ((c[0], c[1]), (c[2], c[3])))(sorted(X.cheeks, key=lambda f: f.bounds[1]))))
    X.cheeks = sorted(X.cheeks, key=lambda f: f.bounds[1]); X.dormers = dormer_places(sh)
    low_storeys(w, X)
    for F in FL:
        floor(w, X, F)
    lift(w, X); attic(w, X); stairs(w, X)
    return (w, X) if more else w


def dormer_places(sh):
    """the five dormer symbols of the roof plan: middle of the outer window line, direction along the front (right hand as seen from outside), depth"""
    s = sh["roof"]; out = []
    for h in sorted({e.handle for e in s.ents(layer="duvar-kesim", block="güvercinli")}):
        es = [e for e in s.ents(layer="duvar-kesim", block="güvercinli") if e.handle == h]; p = np.vstack([s.pts(e) for e in es]); long = [s.pts(e) for e in es if e.kind in ("line", "poly") and len(e.pts) == 2 and abs(np.linalg.norm(np.ptp(s.pts(e), axis=0)) - 1.2) < .01]
        c = p.mean(0); tip = max(p, key=lambda q: np.linalg.norm(q - np.mean([l.mean(0) for l in long], axis=0))); l = max(long, key=lambda l: np.linalg.norm(l.mean(0) - tip)); m = l.mean(0); u = (l[1] - l[0]) / np.linalg.norm(l[1] - l[0]); n = np.array([u[1], -u[0]])
        if n @ (m - tip) < 0: u = -u
        out.append((m, u, 3.4))
    return out
