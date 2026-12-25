"""real12: walls, slabs, glass and doors from the ground floor to the third floor. Plans give place and width, facades heights and divisions, sections the slabs.
x east, y north. The west half is built from the drawn lines; where the plan is its own mirror image the east half is the mirrored solid"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from clay.sheet import framed, gaps

MX = 25.094                                                              # mirror axis: middle of the plan lines x = 8.394 and 41.794
B2, B1, G0, MEZ, TEC, FL, ROOF = -8.0, -4.0, 0.0, 3.0, 5.5, (7.3, 10.3, 13.3), 16.3
SLAB, THIN, DECK = .32, .15, .15                                         # sections: 32 cm; 15 cm in the lift halls, landings and the corridor of the 1st basement; steel deck 15 cm
ST = {B2: "0 second basement", B1: "1 first basement", G0: "2 ground floor", MEZ: "3 mezzanine", TEC: "4 technical floor", FL[0]: "5 first floor", FL[1]: "6 second floor", FL[2]: "7 third floor", ROOF: "8 roof"}
SIDE = dict(south=(1, 0), east=(0, 1), north=(-1, 0), west=(0, -1)); OUT = {k: (u[1], -u[0]) for k, u in SIDE.items()}        # right hand of the sheet, direction towards the viewer
mg = lambda g: shapely.transform(g, lambda p: np.c_[2 * MX - p[:, 0], p[:, 1]])
mm = lambda m: m.mirror((1, 0, 0)).translate((2 * MX, 0, 0))
both = lambda m: m + mm(m); twog = lambda g: unary_union([g, mg(g)])
join = lambda *g: unary_union([q.buffer(2e-3, join_style=2) for p in g for q in S.polys(p)]).buffer(-2e-3, join_style=2)
fine = lambda g: shapely.set_precision(g.buffer(.013, join_style=2).buffer(-.013, join_style=2).simplify(.003), .004)          # the same grid as parts.openings, so that walls of two pieces have no hairline step
up = lambda side, g, d0, d1: S.upright(g, SIDE[side], d0, d1)            # outline on a facade (u, z), d = distance outward from the origin

TOWER = box(8.394, 16.954, 20.244, 21.254); CORE = box(8.644, 17.204, 15.444, 21.004); HALL = box(15.644, 17.204, 17.844, 21.004); SHAFT = box(18.094, 17.204, 19.994, 21.004)
LIFTS = [box(17.844, 17.704, 18.094, 18.704), box(17.844, 19.604, 18.094, 20.604)]; HWIN = box(15.644, 16.954, 17.844, 17.204)      # doors of the lifts; window of the lift hall between the drawn wall ends
PASS = unary_union([HALL, box(15.444, 17.504, 15.644, 18.504), box(15.644, 21.004, 17.844, 21.254)])          # floor of the lift hall with its stair door and the way into the offices
STAIR_WALL = box(8.394, 17.204, 8.644, 21.004)                           # short side of the fire stair: sections and facades draw a wall
BODY = box(8.994, 21.254, 41.194, 52.604)                                # ground floor
MBODY = box(8.794, 21.254, 41.394, 49.604)                               # mezzanine: 20 cm out over the ground floor
_c = [(8.194, 21.254), (8.194, 51.404), (8.994, 51.404), (8.994, 54.304)]
FOUT = Polygon(_c + [(2 * MX - x, y) for x, y in _c[::-1]])              # outer face of the office floors
_b = [(7.994, 20.854), (7.994, 51.604), (8.794, 51.604), (8.794, 54.504)]
BAND = Polygon(_b + [(2 * MX - x, y) for x, y in _b[::-1]])              # sun breaker round every slab
BREAK = (BAND - FOUT - twog(TOWER)) - box(8.394, 20.0, 41.794, 21.254)
COURT = box(18.344, 21.254, 31.844, 48.804) - twog(box(18.0, 30.454, 20.994, 42.204))      # outer line of the curtain wall; the slabs end 5 cm behind it
COURT5 = COURT.buffer(.05, join_style=2); GATE = box(20.244, 21.004, 29.944, 21.254)        # strip between the towers under glass and parapet
VOID0, VOID2, VOID3 = box(18.444, 33.299, 20.044, 39.604), box(18.444, 33.004, 20.744, 39.604), box(18.344, 33.004, 20.744, 39.604)      # openings of the straight stairs in the slabs: section A-A and plans
VOID1 = box(18.444, 33.004, 20.744, 39.804)                              # at +7.30: the stair of 26 risers ends 20 cm later


class Shape:
    def __init__(self, bl):
        self.bl = bl; self.W, self.G = {}, {}
        for k in ("b2", "b1", "ground", "mezz", "tech", "f1"):
            s = bl[k]; es = [e for e in s.ents(layer="duv_sgh|kolon-b.a_sgh", kind=["line", "poly"]) if np.linalg.norm(np.ptp(s.pts(e), axis=0)) > .02]
            ex = [[(18.144, 33.704), (18.144, 42.144), (18.344, 42.144)], [(18.144, 43.144), (18.344, 43.144)]] if k == "b2" else []          # the outer line of the store wall is interrupted beside the stair
            fs = s.faces(es, extra=ex, tol=.006, cap=.5, min_area=.004); self.W[k] = [f for f in fs if 2 * f.area / f.length < .36]; self.G[k] = gaps(self.W[k], lo=.3, hi=5.3, tmax=.6)
        a, b = bl["mezz"].pts("4C75A"), bl["mezz"].pts("4C75B"); c = bl["mezz"].pts("4C758"); self.W["mezz"].append(box(a[0, 0], b[0, 1], 41.394, a[:, 1].max()) | box(c[0, 0], c[:, 1].min(), 41.394, b[0, 1]))          # wall 80 cm thick between column D7 and the first WC window, then a pier of 10 cm: their lines stay open at the column
        sh = twog(box(9.244, 52.604, 10.344, 53.854)); self.W["f1"] = [q for f in self.W["f1"] for q in S.polys(f - sh)]          # pipe shafts in the north corners

    def doors(self, k, area=None, hi=1.6):
        """door openings of a plan: the cuts in the walls that hold a door frame, and the door blocks that stand on a wall that was never cut"""
        s = self.bl[k]; fr = unary_union([Point((s.pts(e).min(0) + s.pts(e).max(0)) / 2) for e in s.ents(layer="dograma_sgh", kind=["line", "poly", "arc"])]).buffer(.03); W = unary_union(self.W[k])
        out = [(g, w) for g, w, t in self.G[k] if .88 <= w <= 1.02 and t < .27 and g.buffer(.02).intersects(fr)]
        for g, w, h in framed(s, "dograma_sgh"):
            c = g.buffer(.06, join_style=2) & box(g.bounds[0] if g.bounds[2] - g.bounds[0] > .5 else 0, g.bounds[1] if g.bounds[3] - g.bounds[1] > .5 else 0, g.bounds[2] if g.bounds[2] - g.bounds[0] > .5 else 99, g.bounds[3] if g.bounds[3] - g.bounds[1] > .5 else 99) & W
            if w >= hi or any(q.buffer(.05).intersects(g) for q, _ in out): continue
            if c.area > .5 * w * .08: out.append((box(*c.bounds), w)); continue
            x0, y0, x1, y1 = g.bounds; flat = x1 - x0 > y1 - y0          # no wall under the block: a door between two wall ends or a wall end and a column; as thick as the thinner of the two
            ends = [W & (box(a, y0 - .1, a + .055, y1 + .1) if flat else box(x0 - .1, a, x1 + .1, a + .055)) for a in ((x0 - .06, x1 + .005) if flat else (y0 - .06, y1 + .005))]
            if min(e.area for e in ends) < 1e-4: continue
            r = min(((e.bounds[1], e.bounds[3]) if flat else (e.bounds[0], e.bounds[2]) for e in ends), key=lambda t: t[1] - t[0]); out.append((box(x0, r[0], x1, r[1]) if flat else box(r[0], y0, r[1], y1), w))
        return [q for q in out if area is None or area.intersects(q[0])]


def band(W, F0, F1):
    """walls of the towers between the ceiling of a storey and the next floor: they run through the slab; over the lift doors and the stair door lies a beam"""
    d = box(15.444, 17.504, 15.644, 18.504); return S.prism(fine(twog(TOWER) & join(W, twog(unary_union(LIFTS))) - twog(PASS)), F0 - .001, F1) + S.prism(twog(PASS - HALL), F0 - .001, F1 - THIN)


def lifted(w, name, W, F, under, top, floor, st, holes=(), kind="wall", why=""):
    """walls from F to the slab above; where no slab lies over them (galleries) they run on to its top"""
    m = P.openings(W, F, under, holes) + band(W, under, top); free = fine(join(W)) - floor.buffer(.003) - twog(TOWER); free = unary_union([q for q in S.polys(free) if q.area > 2e-3])
    w.add(name, m + S.prism(free, under - .001, top) if not free.is_empty else m, "building", st, kind, why)


# ------------------------------------------------------------------ windows and glass
def facade(bl, side, r, tol=.012):
    """the joinery lines a facade draws inside the rectangle r = (u0, z0, u1, z1), without the arrows and glass strokes"""
    s = bl[side]; out = []
    for e in s.ents(layer="dograma_sgh", kind=["line", "poly"]):
        q = s.pts(e)
        if q[:, 0].min() < r[0] - tol or q[:, 0].max() > r[2] + tol or q[:, 1].min() < r[1] - tol or q[:, 1].max() > r[3] + tol: continue
        if len(q) == 4 and abs(q[0, 0] - q[3, 0]) < 1e-3 and np.linalg.norm(q[0] - q[3]) > .3 and np.linalg.norm(q[0] - q[1]) > .3: q = np.vstack([q, q[:1]])          # three sides of a sash; the fourth is its upright on the other side of the glass
        for a, b in zip(q[:-1], q[1:]):
            if min(abs(a - b)) < 1e-3 and np.linalg.norm(a - b) > .02 and len(q) != 3: out.append(LineString([a, b]))          # level and upright strokes; an arrow is a line of three points
    return out


def window(X, side, r, d, at=None, depth=.05, like=None):
    """one window as the facade draws it in r, its middle plane at distance d outward; at: (u0, u1) its place on the plan. like: (side, r) another window of the same size whose lines it takes"""
    s_, r_ = like or (side, r); ls = facade(X.bl, s_, r_); R = box(*r_); f, t = P.fields(R, ls, bar=.075)
    a, b = at or (r[0], r[2]); k = (b - a) / (r_[2] - r_[0]); flip = like is not None and like[0] != side; dz = r[1] - r_[1]
    mv = lambda g: shapely.transform(g, lambda p: np.c_[(b - (p[:, 0] - r_[0]) * k) if flip else a + (p[:, 0] - r_[0]) * k, p[:, 1] + dz])
    return S.union([up(side, mv(g), d - depth + q, d + depth - q) for g, q in f]), up(side, mv(t), d - .012, d + .012)


def curtain(bars_u, bars_z, r, side, d, bar=.05, deep=.25):
    """curtain wall: glass 5 cm, the bars reach 20 cm into the room (inner line of the plan); d: outer face"""
    u0, z0, u1, z1 = r; R = box(*r); g = [box(u0, z0, u0 + bar, z1), box(u1 - bar, z0, u1, z1), box(u0, z0, u1, z0 + bar), box(u0, z1 - bar, u1, z1)] + [box(u - bar / 2, z0, u + bar / 2, z1) for u in bars_u if u0 + .1 < u < u1 - .1] + [box(u0, z - bar / 2, u1, z + bar / 2) for z in bars_z if z0 + .1 < z < z1 - .1]
    f = unary_union(g) & R; back = unary_union([q for q in g if q.bounds[3] - q.bounds[1] > .1] + [box(u0, z - bar / 2, u1, z + bar / 2) & R for z in bars_z if z in FL] + g[2:4]) & R; return up(side, f, d - .05, d) + up(side, back, d - deep, d - .049), up(side, R - f, d - .035, d - .015)


def doors2(p, q, z0, h=2.40, mid=True):
    """glazed door of two leaves on the plan line p-q -> (frame, glass)"""
    w = float(np.linalg.norm(np.subtract(q, p))); f, t = P.leaves(0, w, z0, z0 + h, 2, frame=.06, sash=.06, sill=False); return P.set_in(p, q, f, t, depth=.04)


def screen(b, z0, z1, every=1.2, bar=.05):
    """inner glass wall over a plan strip: the plan draws two lines, posts and rails are mine -> (frame, glass)"""
    x0, y0, x1, y1 = b.bounds; lx = x1 - x0 > y1 - y0; L = max(x1 - x0, y1 - y0); t = min(x1 - x0, y1 - y0) / 2; o, u = ((x0, y0 + t), (1, 0)) if lx else ((x0 + t, y0), (0, 1)); R = box(0, z0, L, z1)
    f = unary_union([box(c - bar / 2, z0, c + bar / 2, z1) for c in np.linspace(0, L, max(1, round(L / every)) + 1)] + [box(-1, z0, L + 1, z0 + bar), box(-1, z1 - bar, L + 1, z1)]) & R
    return S.upright(f, u, -t, t, o=o), S.upright(R - f, u, -.01, .01, o=o)


POSTS = "drawn on the plan as two lines of glass; posts every 1.2 m and rails are mine"


# ------------------------------------------------------------------ storeys
def build(w, bl, X):
    ground(w, X); mezzanine(w, X); technical(w, X); offices(w, X)


def tower_holes(k, F, win=None):
    """openings of both towers on one floor: stair doors, lift doors, window of the lift hall"""
    d = box(15.444, 17.504, 15.644, 18.504); h = [(g, F, F + (2.15 if k == "mezz" and g is d else 2.20)) for g in [d, *LIFTS]] + ([(HWIN, *win)] if win else []); return h + [(mg(g), a, b) for g, a, b in h]


def tower_fill(win): return twog(unary_union([STAIR_WALL, HWIN] if win else [STAIR_WALL]))


def tower_parts(w, X, F, win, st):
    """lift doors, window of the hall"""
    a, b = 17.704, 18.704; L = []
    for y0 in (17.704, 19.604):
        f, t = P.casement(1.0, 0, 2.20, [("o", 1), ("o", 1)], frame=.06, sash=.01, sill=False); f, t = P.set_in((17.90, y0 + 1.0), (17.90, y0), f, t, depth=.03, pane=.02); L.append((f + t).translate((0, 0, F)))
    w.add("lift doors", both(S.union(L)), "building", st, "door")
    if win:
        f, t = window(X, "south", (15.644, win[0], 18.044, win[1]), -17.044, at=(15.644, 17.844)); w.add("window frames of the lift halls", both(f), "building", st, "frame"); w.add("glass of the lift halls", both(t), "building", st, "glass")


def span(s, h, ax):
    """from where to where a drawn double door reaches along the wall (leaves and 3 cm frame), by its handle"""
    q = np.vstack([s.pts(e) for e in s.d.ents if e.handle == h and e.kind in ("line", "poly") and len(e.pts) == 2 and np.ptp(s.pts(e)[:, ax]) < 1e-3]); return round(float(q[:, ax].min()) - .03, 3), round(float(q[:, ax].max()) + .03, 3)


def ground(w, X):
    st = ST[G0]; bl = X.bl; add = lambda n, m, k, why="": w.add(n, m, "building", st, k, why); win = (.68, 2.08); area = box(8, 16.5, 42, 53)
    WG = [f for f in X.W["ground"] if area.contains(f.centroid)]; X.houses = [f for f in X.W["ground"] if not area.contains(f.centroid)]; W = join(*WG, tower_fill(win)); X.floor3 = mezz_floor()
    D = X.doors("ground", area); lifted(w, "walls and columns", W, G0, MEZ - SLAB, MEZ, X.floor3, st, tower_holes("ground", 0, win)); tower_parts(w, X, 0, win, st)
    stairs = [(g, q) for g, q in D if g.centroid.y < 19]; add("doors", P.doors(stairs, 0, 2.20, fields=((.10, .95), (1.08, 2.02))), "door")
    # north glass, 5.18 high behind the gallery: frame 7 cm (facade), doors at their place on the plan
    s = bl["ground"]; fr, gl = [], []; NG = [(9.694, 17.744), (18.994, 31.194), (32.444, 40.494)]
    X.ndoors = [span(s, h, 0) for h in ("3BFBA", "3BE3D")]; e0, e1 = span(s, "3BDD3", 1)          # leaf blocks of the plan
    for x0, x1 in NG:
        R = box(-x1, 0, -x0, 5.18); q = R.buffer(-.07, join_style=2); D_ = [box(-b, 0, -a, 2.40) for a, b in X.ndoors if x0 < a < x1]; Q = unary_union(D_)
        bars = unary_union([box(d.bounds[0] - .06, 0, d.bounds[2] + .06, 2.46) for d in D_]) & R if D_ else Polygon()          # the facade draws a frame round each door and no other bar
        f = ((R - q) | bars) - Q; fr.append(up("north", f, 52.504, 52.604)); gl.append(up("north", R - f - Q, 52.545, 52.565))
    leaf, pane = map(list, zip(*[doors2((b, 52.554), (a, 52.554), 0) for a, b in X.ndoors]))
    add("north glass bars", S.union(fr), "frame"); add("north glass", S.union(gl), "glass", "" )
    # corner glass of the gallery, west and east (facades), y 49.604 to 51.904
    f, t = window(X, "west", (-52.004, 0, -49.604, 5.18), -(8.994 + .05), at=(-51.904, -49.604), depth=.05); add("glass bars of the north corners", both(f), "frame"); add("glass of the north corners", both(t), "glass")
    # south glass between the towers: bars and doors from the south facade
    r = (20.244, 0, 29.944, 5.18); ls = facade(bl, "south", r); f, t = P.joinery(ls, r, bar=.07, single=.05); sd = unary_union([box(a, 0, b, 2.42) for a, b in (span(s, h, 0) for h in ("3BC8E", "3BD6A"))]); add("south glass bars", up("south", f, -21.254, -21.004), "frame"); add("south glass", up("south", t - sd, -21.039, -21.019), "glass"); pane.append(up("south", t & sd, -21.039, -21.019))
    # east front of office 2: only on the plan (the facade repeats the west side)
    R = box(27.704, 0, 33.004, MEZ - SLAB); door = box(e0, 0, e1, 2.20); f = ((R - R.buffer(-.07, join_style=2)) | box(27.704, 2.20, 33.004, 2.27) | box(e0 - .07, 0, e0, 2.68) | box(e1, 0, e1 + .07, 2.68)) - door
    fr = [up("east", f, 41.094, 41.194)]; gl = [up("east", R - f - door, 41.134, 41.154)]; a, b = doors2((41.144, e0), (41.144, e1), 0, 2.20); leaf.append(a); pane.append(b); add("east glass bars", S.union(fr), "frame", "drawn on the plan only; the east facade is a copy of the west one"); add("east glass", S.union(gl), "glass", "drawn on the plan only"); add("glass doors", S.union(leaf), "door"); add("glass in the doors", S.union(pane), "glass")


def mezz_floor():
    """outline of the slab +3.00: mezzanine and towers without gallery, stairs, shafts"""
    g = unary_union([MBODY, twog(PASS)]) - box(22.944, 31.854, 29.144, 39.747) - twog(VOID2) - twog(unary_union([CORE, SHAFT])) - box(37.224, 33.604, 40.944, 36.704)
    return g


def mezzanine(w, X):
    st = ST[MEZ]; bl = X.bl; add = lambda n, m, k, why="": w.add(n, m, "building", st, k, why); fl = mezz_floor(); hall = twog(PASS); win = (3.68, 5.08)
    add("floor slab", S.prism(fl - hall, MEZ - SLAB, MEZ) + S.prism(fl & hall.buffer(.001), MEZ - THIN, MEZ), "slab"); X.court = COURT; s = bl["mezz"]; V = twog(CORE | SHAFT)
    W = join(*X.W["mezz"], tower_fill(win)); holes = tower_holes("mezz", MEZ, win); fr, gl = [], []; D = X.doors("mezz")
    # windows: west as on the facade; the east facade repeats the west one, so the east windows take their place from the plan and their lines from the west windows of the same width
    wl = {2.4: (-48.604, 3.68, -46.204, 5.08), 3.6: (-32.554, 3.68, -28.954, 5.08)}
    for g, x, t in X.G["mezz"]:
        if t < .44 or t > .46 or x < .5 or 9.1 < g.centroid.x < 41.1: continue
        y0, y1 = g.bounds[1], g.bounds[3]; holes.append((g, *win)); west = g.centroid.x < MX; r = (-y1, 3.68, -y0, 5.08) if west else (y0, 3.68, y1, 5.08)
        f, t = window(X, "west", r, -9.094) if west else window(X, "east", r, 41.094, like=("west", wl[round(x, 1)])); fr.append(f); gl.append(t)
    ws = [box(40.944, s.pts(e)[:, 1].min(), 41.394, s.pts(e)[:, 1].max()) for e in s.ents(layer="gor-3_sgh", kind="line", box=(41.38, 30, 41.41, 32))]; holes += [(q, *win) for q in ws]                  # three narrow windows of the WC, by their outer sill lines
    for q in ws:
        f, t = P.casement(q.bounds[3] - q.bounds[1], 3.68, 5.08, [("o", 1)], frame=.045, sash=.02); f, t = P.set_in((41.12, q.bounds[1]), (41.12, q.bounds[3]), f, t, depth=.04); fr.append(f); gl.append(t)
    sol = unary_union([W, *ws]); under = lambda g: S.prism(g, TEC - DECK, TEC)
    holes += [(g, MEZ, MEZ + 2.15) for g, _ in D if g.centroid.y > 21.2]; sh = COURT | GATE                         # walls under the court terrace end 5.18, under the steel deck 5.35
    m = P.openings(sol, MEZ, TEC - SLAB, holes); hi = fine(join(sol, *[g for g, _ in D])) - sh.buffer(-.001) - twog(TOWER.buffer(.001)); ring = edge_beam(); hi = hi - ring
    add("walls and columns", m + S.prism(hi, TEC - SLAB - .001, TEC - DECK) + band(sol, TEC - SLAB, TEC), "wall")
    add("doors", P.doors([(g, q) for g, q in D], MEZ, 2.15, fields=((.10, .95), (1.08, 1.98))), "door"); add("window frames", S.union(fr), "frame"); add("glass", S.union(gl), "glass"); tower_parts(w, X, MEZ, win, st)
    # glass walls of the offices on the north gallery and beside the hall of office 2; glass guards of the gallery (drawn as glass, layer cam)
    e0, e1 = span(s, "4C0AF", 1); pan = [box(18.494, 49.504, 22.694, 49.604), box(22.944, 49.504, 31.694, 49.604), box(34.544, 29.454, 34.644, e0), box(34.544, e1, 34.644, 42.304)]; sc = [screen(q, MEZ, TEC - DECK) for q in pan]; add("posts of the glass walls inside", S.union([a for a, _ in sc]), "frame", POSTS); add("glass walls inside", S.union([b for _, b in sc]), "glass")
    f, t = doors2((34.594, e0), (34.594, e1), MEZ, 2.15); add("glass door inside", f, "door"); add("glass in the door inside", t, "glass"); f, t = screen(box(34.544, e0, 34.644, e1), MEZ + 2.15, TEC - DECK, 9); add("light over the inner door", f + t, "frame")
    add("glass guards of the gallery", S.prism(unary_union([box(22.944, 31.804, 29.144, 31.854), box(22.944, 39.747, 29.144, 39.797)]), MEZ - .10, MEZ + 1.0), "guard", "height is mine")


def edge_beam():
    """the band under +5.50 that runs round the building 20 cm in front of the walls (facades), down to the inner face of the wall"""
    return box(8.594, 21.254, 41.594, 52.804) - box(9.244, 21.254, 40.944, 52.354)


def technical(w, X):
    st = ST[TEC]; bl = X.bl; add = lambda n, m, k, why="": w.add(n, m, "building", st, k, why); hall = twog(HALL); s = bl["tech"]; shaft = box(*s.poly("58BFA").bounds); aa = bl["aa"]; y0, y1 = aa.pts("57F48")[0, 0], aa.pts("57F46")[:, 0].min()          # section A-A: the steel floor ends at the foot of the middle stair and begins again under its upper flight
    inner = box(9.244, 21.254, 40.944, 52.354) - COURT.buffer(1e-3) - twog(box(18.444, y0, 20.744, y1)) - shaft; T = twog(TOWER)
    add("edge beam", S.prism(edge_beam(), TEC - SLAB, TEC), "slab"); g = [LineString(s.pts(e)) for e in s.ents(layer="metal-mal.*|gor-4_sgh", kind="line", box=(9.2, 21.2, 41, 52.4)) if s.pts(e)[:, 0].min() > 9.2]
    lines = unary_union([l.buffer(.006, cap_style=2) for l in g if l.length > .4]) & inner; add("steel deck", S.prism(inner, TEC - DECK, TEC) - S.prism(lines, TEC - .012, TEC + 1), "slab")          # panels 60 x 60 cm, joints as drawn
    e = s.pts("58B29"); e = float(e[(e[:, 1] < 17.1) & (e[:, 0] < MX), 0].min()); add("steel deck of the towers", S.prism(twog(box(e, 17.204, 17.844, 21.004)), TEC - DECK, TEC), "slab", "as far as the technical floor plan fills it; section B-B draws it on over landing and first flight"); add("guard at the steel deck of the towers", both(S.guard([(e + .03, 17.23), (e + .03, 20.98)], TEC, h=.90, every=1.25)), "guard", "open edge 2.35 m over the stair landing; not drawn")
    pa = np.vstack([aa.pts(h) for h in ("586F6", "586F7")])[:, 0]; add("panels at the middle stairs", S.prism(twog(box(18.394, pa.min(), 20.744, pa.max())), TEC, FL[0] - SLAB), "wall", "section A-A; the plan does not draw it")
    add("court terrace", S.prism(COURT | GATE, TEC - SLAB, TEC), "slab"); add("parapet of the court terrace", S.prism(box(20.244, 21.054, 29.944, 21.254), TEC, 6.50), "wall")
    W = join(*X.W["tech"], twog(STAIR_WALL)); low = twog(box(8.7, 21.254, 8.994, 49.604)); F0 = FL[0] - SLAB; W = fine(W - low); add("walls and columns", S.prism(W, TEC, F0) + band(W, F0, FL[0]), "wall")
    # ship's ladders from the first floor to the terrace: only on the first floor plan (GEMİCİ MERD.)
    L = [S.bar((x, 30.304, TEC), (x, 30.304, FL[0] + .9), .05) for x in (18.969, 20.519)] + [S.bar((18.969, 30.304, z), (20.519, 30.304, z), .08, .025) for z in np.arange(TEC + .3, FL[0] + .05, .30)]; add("ship's ladders", both(S.union(L)), "guard", "place and width from the first floor plan; steps every 30 cm are mine")


def floor_plate(F):
    """outline of an office floor inside the sun breaker"""
    pipes = box(9.244, 52.604, 10.344, 53.854) if F in FL[1:] else Polygon()          # shafts of the WC: closed at +7.30 (open air below) and at the roof
    return unary_union([FOUT - COURT5, twog(PASS)]) - twog(unary_union([CORE, SHAFT, pipes, VOID1 if F == FL[0] else VOID3]))


def offices(w, X):
    bl = X.bl; s = bl["f1"]; W0 = join(*X.W["f1"]); hall = twog(PASS); F0 = FL[0]; ring = BREAK
    H, fr, gl, D = [], [], [], X.doors("f1")
    for g, x, t in X.G["f1"]:                                            # outer windows: facade and plan agree to the millimetre
        if t < .44: continue
        x0, y0, x1, y1 = g.bounds; side = "north" if y0 > 53 else "west" if x1 < 9 else "east"; r = dict(north=(-x1, 8.30, -x0, 9.70), west=(-y1, 8.30, -y0, 9.70), east=(y0, 8.30, y1, 9.70))[side]
        H.append((g, F0 + 1.0, F0 + 2.40)); m = dict(north=53.99, west=-8.47, east=41.718)[side]; f, q = window(X, side, r, m); fr.append(f); gl.append(q)
    ss = box(8.994, 51.404, 9.444, 51.904); H += [(q, F0 + 1.0, F0 + 2.40) for q in (ss, mg(ss))]; f, q = P.casement(.50, F0 + 1.0, F0 + 2.40, [("o", 1)]); f, q = P.set_in((9.30, 51.904), (9.30, 51.404), f, q, depth=.04); fr.append(both(f)); gl.append(both(q))      # small WC windows: 50/140 on the plan
    fill = tower_fill((1, 2)); W = join(W0, fill, ss, mg(ss)); win = (F0 + 1.18, F0 + 2.58); H += tower_holes("f1", F0, win) + [(g, F0, F0 + 2.20) for g, _ in D if g.centroid.y > 21.2]
    m = P.openings(W, F0, F0 + 3 - SLAB, H); m = m + band(W, F0 + 3 - SLAB, F0 + 3)
    # joints 3 cm high between the windows (they run on to the end of the wall beside the tower), at sill and head, and at every floor on the towers (facades: double lines)
    run = FOUT | box(FOUT.bounds[0], 19.0, FOUT.bounds[2], 21.5); skin = run.buffer(.01, join_style=2) - run.buffer(-.02, join_style=2) - box(0, 0, 60, 20.5); court_side = box(18.0, 0, 32.2, 50); m = m - S.prism(skin, F0 + 1.0, F0 + 1.03) - S.prism(skin, F0 + 2.37, F0 + 2.40)
    dr = P.doors([(g, q) for g, q in D], F0, 2.20, fields=((.10, .95), (1.08, 2.02))); part = [box(18.294, 48.854, 18.344, 49.294), box(18.294, 50.194, 18.344, 50.954)]; part = twog(unary_union(part)); gdoor = [box(18.294, 49.294, 18.344, 50.194)]; gdoor.append(mg(gdoor[0]))
    for k, F in enumerate(FL):
        st = ST[F]; dz = F - F0; add = lambda n, q, kind, why="": w.add(n, q, "building", st, kind, why); mv = lambda q: q.translate((0, 0, dz)); fl = floor_plate(F)
        add("floor slab", S.prism(fl - hall, F - SLAB, F) + S.prism(fl & hall.buffer(.001), F - THIN, F), "slab"); add("sun breaker", S.prism(ring, F - SLAB, F), "slab"); add("walls and columns", mv(m), "wall"); add("window frames", mv(S.union(fr)), "frame"); add("glass", mv(S.union(gl)), "glass"); add("doors", mv(dr), "door")
        sc = [screen(b, F, F + 3 - SLAB) for b in S.polys(part)]; add("posts of the glass walls inside", S.union([a for a, _ in sc]), "frame", POSTS); add("glass walls inside", S.union([b for _, b in sc]), "glass"); q = P.doors([(g, .90) for g in gdoor], F, 2.20, fields=()); add("glass doors inside", q + S.prism(unary_union(gdoor), F + 2.2, F + 3 - SLAB), "door"); tower_parts(w, X, F, (F + 1.18, F + 2.58), st)
    court_walls(w, X)


def tower_front(w, X):
    """south front of the towers: a band 20 cm wide round the strip of windows, joints 3 cm high at every floor (south, east and west facade)"""
    u0, u1 = HWIN.bounds[0], HWIN.bounds[2]; g = box(u0 - .20, -1.30, u1 + .20, 16.58) - box(u0, -1.30, u1, 15.88); w.add("band round the windows of the towers", both(up("south", g, -16.955, -16.905)), "building", "5 first floor", "wall", "how far it stands out is not drawn: 5 cm")
    ring = TOWER.buffer(.01, join_style=2) - TOWER.buffer(-.04, join_style=2) - box(8.45, 21.0, 20.0, 22) - box(u0 - .20, 16, u1 + .20, 17.1); cut = both(S.union([S.prism(ring, z - .03, z) for z in (MEZ, TEC, *FL, ROOF)]))
    for p in w.parts:
        if p.kind in ("wall", "slab") and p.group == "building" and "band" not in p.name: p.solid = p.solid - cut


def court_walls(w, X):
    """curtain wall round the court from the terrace parapet of the technical floor to the roof slab, 5 cm in front of the slabs (plan); bars from the south facade"""
    s = X.bl["south"]; v = sorted({round(float(s.pts(e)[0][0]), 3) for e in s.ents(layer="gor-4_sgh", kind="line", box=(20.8, 6, 29.5, 16)) if np.ptp(s.pts(e)[:, 0]) < 1e-3 and np.ptp(s.pts(e)[:, 1]) > 5}); X.bars = v
    z0, z1 = FL[0] - SLAB, ROOF - SLAB; hz = [z for F in FL for z in (F, F + 1.20, F + 3 - SLAB)]; cols = [(26.99, 28.21), (44.99, 46.21), (48.39, 49.11)]; fr, gl = [], []
    zb = float(s.pts("53A91")[0, 1]); hp = [z for F in FL for z in (F, F + 1.20, F + 2.40)]          # stair projections (strips beside the towers on the south facade): wall down to +15.70, head bars 60 cm under every floor
    def put(side, u0, u1, d, at=None, skip=(), hz=hz, z1=z1):
        n = max(1, round((u1 - u0) / .90)); bu = at if at is not None else [u0 + (u1 - u0) * k / n for k in range(1, n)]; cuts = [u0, *[c for a in skip for c in a], u1]
        for a, b in zip(cuts[::2], cuts[1::2]):
            if b - a > .08: f, t = curtain([u for u in bu], hz, (a, z0, b, z1), side, d); fr.append(f); gl.append(t)
    step = float(np.median(np.diff(v))); v = [v[0] - step * k for k in (3, 2, 1)] + v + [v[-1] + step * k for k in (1, 2, 3)]          # behind the towers the grid runs on
    put("south", 18.344, 31.844, -48.804, at=[u for u in v if 18.5 < u < 31.7])                                             # north side of the court
    put("east", 21.254, 30.454, 18.344, skip=[(27.0, 28.2)]); [put(*q, hz=hp, z1=zb) for q in (("south", 18.344, 20.994, -30.466), ("east", 30.504, 42.154, 20.982), ("north", -20.994, -18.344, 42.192))]; put("east", 42.204, 48.804, 18.344, skip=[(45.0, 46.2), (48.404, 48.804)])
    # the slabs end 5 cm behind the glass: there the columns run through, and over the glass the roof slab comes forward to the wall above it
    strip = (COURT5 - COURT) - box(0, 0, 60, 21.254); col = twog(unary_union([f for f in X.W["f1"] if min(f.bounds[2] - f.bounds[0], f.bounds[3] - f.bounds[1]) > .30])) & strip
    w.add("columns at the glass of the court", S.union([S.prism(col, F - SLAB, F) for F in (*FL, ROOF)]), "building", "5 court", "wall"); w.add("edge of the roof slab over the glass", S.prism(strip - COURT.buffer(.012, join_style=2) - col, ROOF - SLAB, ROOF), "building", "5 court", "slab")          # 12 mm back: the facade draws its lower edge
    # the ladder of the first floor sheet ends in front of this pane: a leaf
    a, b = (18.344 + 2.65 / 3 * k for k in (1, 2)); cut = S.prism(box(a + .02, 30.40, b - .02, 30.80), FL[0] + .001, FL[0] + 2.375); f, g = P.leaves(0, b - a - .05, FL[0], FL[0] + 2.375, 1, frame=.05, sash=.05, sill=False); f, g = P.set_in((a + .025, 30.491), (b - .025, 30.491), f, g, depth=.025)
    w.add("glass in the doors to the ladders", both(g), "building", ST[FL[0]], "glass", "leaf in the glass wall"); w.add("doors to the ladders", both(f), "building", ST[FL[0]], "door", "the ladder (GEMICI MERD.) is drawn on the first floor sheet, how one gets out to it is not: a leaf in the glass wall")
    fas = box(18.344, 30.454, 20.994, 42.204) - box(18.0, 30.704, 20.744, 41.954); X.fascia = S.prism(twog(fas), zb, ROOF + .01)          # one wall with the roof storey above it (top.py); south facade for the front, the two other sides alike
    q, t = S.union(fr[1:]) - cut, S.union(gl[1:]) - cut; add = lambda n, m, k: w.add(n, m, "building", "5 court", k); add("curtain wall bars", fr[0] + both(q), "frame"); add("curtain wall glass", gl[0] + both(t), "glass")
