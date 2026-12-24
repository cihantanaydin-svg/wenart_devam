"""real13: the building from the raft to the ridge. Plans give x and y, facades and sections give z; the numbers here are written levels and dimensions,
everything else is taken from drawn lines (handles)."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union, polygonize
from clay import parts as P, solid as S
from clay.sheet import at, gaps, noded
from clay.world import World
from projects.real13 import openings as O

B3, B2, B1, FL, AT = -5.50, -3.00, -0.50, (2.50, 5.20, 7.90, 10.60), 13.30      # floors. 2nd basement: drawn 2.50 above the 3rd (sections), written -2.50 / -3.00 / -3.50
SLAB, THIN = 0.30, 0.15                                                       # sections: 30 everywhere, 15 in the stair hall
ST = {B3: "0 third basement", B2: "1 second basement", B1: "2 shop floor", FL[0]: "3 ground floor", FL[1]: "4 first floor", FL[2]: "5 second floor", FL[3]: "6 third floor", AT: "7 attic", "roof": "8 roof"}
join = lambda *g: unary_union([q.buffer(2e-3, join_style=2) for p in g for q in S.polys(p)]).buffer(-2e-3, join_style=2)
filled = lambda g: unary_union([Polygon(p.exterior) for p in S.polys(g)])
up = O.up


class Shape:
    """outlines used by several parts"""
    def __init__(self, sh):
        self.sh = sh; a = sh["attic"]; g = lambda h: a.pts(h)
        # closing lines: the outer line is left out behind the light well (b2), the south wall of the car lift is drawn in plaster only, the north wall of the shop misses its column by a hair
        ex = dict(b2=[[(-5.595, -.47), (-5.345, -.47)], [(-5.595, -3.80), (-1.30, -3.80)], [(-5.595, -4.05), (-1.30, -4.05)], [(-1.30, -3.70), (-1.30, -4.15)], [(-5.595, -3.75), (-5.595, -4.05)], [(15.34, 0), (16.30, 0), (16.30, -3.46)], [(14.70, -.25), (14.75, -.25)]], b1=[[(14.735, 0), (14.735, -.25)]],
                  attic=[[g("9657B5")[0], (g("9CF38B")[1])], [(4.35, -8.8), (4.35, -8.6)], [(4.10, -8.6), (4.35, -8.6)]])
        self.W, self.C, self.G = {}, {}, {}
        for k in ("b3", "b2", "b1", "ground", "third", "attic"):
            self.W[k], self.C[k] = O.walls(sh[k], ex.get(k, ())); self.G[k] = gaps(self.W[k] + self.C[k], lo=.4, hi=5.2, tmax=.5)
        self.W["attic"] += [box(g("99B80A")[0][0], g("957DC5")[:, 1].min(), g("957DDA")[0][0], -.25), box(*g("9519AC").min(0), *g("9519B3").max(0)), box(4.35, g("957DDC")[0][1], *g("951925").max(0))]      # west wall of flat 8: its lines run past the cross walls and do not close
        full = lambda k: filled(join(*self.W[k], *self.C[k], *[q[0] for q in self.G[k]])); body = lambda q, d=.105: max(S.polys(q.buffer(-d, join_style=2).buffer(d, join_style=2)), key=lambda f: f.area)
        band = box(-9, -9.2, 20, 0); self.b3 = body(full("b3") & band); self.b2 = body(full("b2") & band); s = sh["b1"]
        # shop floor: closed walls and the glass line between the posts (KAPI-GOR), outer edge
        gl = [s.pts(e) for e in s.ents(layer="KAPI-GOR", kind=["line", "poly"])]; self.b1 = Polygon([(-1.35, 0), (16.30, 0), (16.30, -6.698), (14.643, -9.2), (2.1, -9.2), (-1.35, -8.73)])
        c = [(.30, 0), (16.30, 0), (16.30, -8.15), (12.30, -8.15), (12.30, -9.20), (2.10, -9.20), (2.10, -8.15), (-1.90, -8.15), (-1.90, -3.20), (.30, -3.20)]      # outer wall faces of the flats, without the 20 cm frames
        V = np.vstack([np.asarray(f.exterior.coords) for f in self.W["ground"] + self.C["ground"]]); far = max(np.abs(V - p).min(0).max() for p in c); assert far < .012, far; self.floor = Polygon(c)


# ------------------------------------------------------------------ openings of the flats
def place(X, g, side):
    """an opening of the plan on its facade: from, to (u) and the outer and inner face of the wall (distance outward)"""
    n = np.array(O.OUT[side], float); u = np.array(O.SIDE[side], float); q = np.vstack([np.asarray(p.exterior.coords) for p in S.polys(g & X.floor.buffer(1e-3))])
    return (q @ u).min(), (q @ u).max(), round(float((q @ n).max()), 3), round(float((q @ n).min()), 3)


def glass_line(s, g, side, d):
    """middle of the drawn window block across the wall (distance outward)"""
    n = np.array(O.OUT[side], float); v = []
    for e in s.ents(layer="KAPI-GOR", kind=["line", "poly"]):
        q = s.pts(e)
        if len(q) > 1 and g.buffer(.01).contains(LineString(q)) and np.ptp(q @ n) < .12:
            v += [float(x) for x in q @ n]
    v = [x for x in v if d - .235 < x < d - .015]; return (min(v) + max(v)) / 2 if v else d - .125


def windows(X, k, F):
    """all openings of one floor in the outer walls -> (holes for the walls, frames, glass, bands, sills)"""
    sh = X.sh; s = sh[k]; holes, fr, gl, bands = [], [], [], []; G = [q for q in X.G[k]]
    def one(g, side, kind, z0, z1, pier=.20, out=.20, reach=.30):
        a, b, d, i = place(X, g, side); o, ring, blue = O.shape(sh[side], (a + b) / 2, z0, z1, b - a, reach)
        if kind == "strip": o = o.buffer(.05, join_style=2)
        fro = (o.bounds[0], o.bounds[2]); mv = lambda q: O.moved(q, fro, (a, b)); f, t = P.fields(o, blue); op = mv(o); m = glass_line(s, g, side, d)
        holes.append((g & X.floor, up(side, op, i - .02, d + .02))); fr.append(O.framed(side, f, m, op, move=mv)); gl.append(up(side, mv(t), m - .01, m + .01))
        O.note(side, o, fro, (a, b)) if ring is None else (O.note(side, o, fro, (a, b)), O.note(side, ring, (ring.bounds[0], ring.bounds[2]), (a - pier, b + pier)))
        if kind == "strip": O.note(side, box(o.bounds[0] - .25, F - .35, o.bounds[2] + .25, F + 2.75), (o.bounds[0] - .20, o.bounds[2] + .20), (a - .20, b + .20))
        if kind == "strip": bands.append(up(side, box(a, F + .85, b, F + .90), d, d + .04))      # sill board (facade)
        if ring is not None: bands.append(up(side, O.moved(ring, (ring.bounds[0], ring.bounds[2]), (a - pier, b + pier)) - op, d, d + out))
        return op
    X.arch = {}
    for g, w, t in G:
        c = g.centroid; x0, y0, x1, y1 = g.bounds
        if t > .44 and y1 > -3.1 and x1 - x0 > .6 and y0 > -3.5:
            side = "north"
            if abs(w - 1.2) < .01 and not 8.8 < x0 < 9: one(g, side, "arch", F + .6, F + 2.65)
            elif abs(w - 1.2) < .01: one(g, side, "plain", F + 2.1, F + 3.3) if False else None
        elif abs(w - 1.5) < .01 and y1 < -8.5: one(g, "south", "square", F + .6, F + 2.55)
        elif abs(w - 1.2) < .01 and x0 > 16: X.arch["east", F] = one(g, "east", "strip", F + .7, F + 2.47, reach=.15)
        elif abs(w - 1.15) < .01 and x0 < .2: X.arch["west", F] = one(g, "west", "strip", F + .7, F + 2.47, reach=.18)
        elif abs(w - 1.2) < .01 and y1 < -8.5: french(X, s, g, F, holes, fr, gl)
        elif (abs(w - 1.6) < .01 or abs(w - 1.8) < .01) and -8.3 < y0 and y1 < -7.7: sliding(X, g, F, holes, fr, gl)
    g = next(q[0] for q in G if abs(q[1] - .5) < .01 and 4.4 < q[0].bounds[0] < 4.6); one(g, "north", "round", F + (1.5 if F < 10 else 1.3), F + (2.7 if F < 10 else 2.4), pier=.10, out=.10)
    # kitchen doors to the balconies: the block stands between the corner of the bay and the kitchen front
    for side, x0 in (("west", 2.10), ("east", 12.05)):
        q = box(x0, -8.95, x0 + .25, -8.15); holes.append((q, F, F + 2.40)); u0, u1 = sorted((8.95 * (1 if side == "west" else -1), 8.15 * (1 if side == "west" else -1))); f, t = P.leaves(u0, u1, F, F + 2.40, 1); m = -(x0 + .06) if side == "west" else x0 + .19
        fr.append(O.framed(side, f, m)); gl.append(up(side, t, m - .01, m + .01))
    return holes, fr, gl, bands


def french(X, s, g, F, holes, fr, gl):
    """south: two leaves from floor to ceiling (south facade), at the window of the plan"""
    a, b, d, i = place(X, g, "south"); m = glass_line(s, g, "south", d); holes.append((g & X.floor, F, F + 2.40)); f, t = P.leaves(a, b, F + .05, F + 2.40, 2)
    fr += [O.framed("south", f, m, box(a, F + .05, b, F + 2.40)), up("south", box(a, F, b, F + .05), i, d + .02)]; gl.append(up("south", t, m - .01, m + .01))


def sliding(X, g, F, holes, fr, gl):
    """two leaves one behind the other in a frame as deep as the wall (plan block: jambs 5 cm, leaves 5 cm thick, the outer one towards the middle of the house)"""
    a, b, d, i = place(X, g, "south"); holes.append((g, F, F + 2.40)); c = (a + b) / 2; b0 = (-1.50, .30) if a < 5 else (12.938, 14.738); O.note("south", box(b0[0], F + 1.2, b0[1], F + 2.42), b0, (a, b))
    f, _ = P.leaves(a, b, F, F + 2.40, 1, sash=.001); fr.append(up("south", f[0][0], 7.875, 8.175)); outer = (c, b) if a < 5 else (a, c)
    for u0, u1 in ((a + .05, c + .025), (c - .025, b - .05)):
        m = 8.025 if (u0 < c - .1) == (outer[0] == a) else 7.975; q = box(u0, F + .05, u1, F + 2.35); n = q.buffer(-.045, join_style=2); fr.append(up("south", q - n, m - .024, m + .024)); gl.append(up("south", n, m - .008, m + .008))


# ------------------------------------------------------------------ storeys
def low_storeys(w, X):
    sh = X.sh; T = X.stairs; lift = X.lift; st3, st2, st1 = ST[B3], ST[B2], ST[B1]
    w.add("raft", S.prism(X.b3, -6.50, B3) - S.prism(lift, -6.00, B3 + 1), storey=st3, kind="slab")
    # light wells: 20 cm walls, floors -4.00 and -1.50, windows 50 cm high under the slab
    out3 = [f - X.b3.buffer(.002, join_style=2) for f in X.W["b3"]]; w3 = [g for g, x, t in X.G["b3"] if t < .26 and (abs(x - 2.5) < .01 or abs(x - 1.5) < .01)]
    w.add("walls and columns", P.openings(join(*X.W["b3"], *X.C["b3"]) & X.b3 - lift.buffer(.01) - X.shaft, B3, B2 - SLAB, [(g, B2 - SLAB - .50, B2 - SLAB) for g in w3]), storey=st3, kind="wall")
    X.wells = []
    for f in S.polys(join(*out3)):
        if f.area > .1: X.wells.append((f.convex_hull, f, -4.00))
    wc = max(S.polys(join(*[f - X.b2.buffer(.002, join_style=2) for f in X.W["b2"]]) & box(12, 0, 16, 1)), key=lambda q: q.area); X.wells.append((wc.convex_hull, wc, -1.50))
    fr, gl = [], []
    for g in w3 + [box(14.20, -.25, 14.75, 0)]:
        x0, y0, x1, y1 = g.bounds; z1 = (B2 if x1 - x0 > .6 else B1) - SLAB; f, t = P.pane(x0, x1, z1 - .50, z1, cuts={6: [7.025, 7.86], 10: [11.34, 12.17], 1: [1.97]}.get(int(x0 + .01), [])); m = (y0 + y1) / 2
        fr.append(S.upright(f, (1, 0), -m - .03, -m + .03)); gl.append(S.upright(t, (1, 0), -m - .01, -m + .01)); (st3 if x1 - x0 > .6 else st2)
    w.add("light well windows", S.union(fr[:3]), storey=st3, kind="frame"); w.add("light well glass", S.union(gl[:3]), storey=st3, kind="glass"); w.add("WC window", fr[3], storey=st2, kind="frame"); w.add("WC window glass", gl[3], storey=st2, kind="glass")
    # second basement
    d2 = O.doors(sh["b2"], X.G["b2"]) + [(box(15.18, -1.55, 15.98, -1.45), .80, "K3"), (box(11.35, -3.10, 11.55, -2.15), .95, "K2")]; gate = box(-5.60, -3.80, -5.345, -.47); w2 = join(*X.W["b2"], *X.C["b2"]) & X.b2
    w.add("walls and columns", S.prism(box(-1.35, -8.735, -1.299, -4.05), B2, B1 - SLAB) + P.openings(w2, B2, B1 - SLAB, [(g, B2, B2 + 2.10) for g, _, _ in d2] + [(box(14.20, -.25, 14.75, 0), B1 - SLAB - .50, B1 - SLAB)]), storey=st2, kind="wall")
    w.add("doors", P.doors(d2, B2), storey=st2, kind="door")
    w.add("gate of the car lift", S.union([S.prism(box(-5.52, -3.80, -5.42, -.47), z, z + .13) for z in np.arange(B2, B1 - SLAB - .02, .1375)] + [S.prism(box(-5.49, -3.80, -5.45, -.47), B2, B1 - SLAB)]), storey=st2, kind="door", inferred="the plan draws it as a shutter; its height is the clear height of the storey")
    p = max((sh["b3"].poly(e) for e in sh["b3"].ents(layer="MERDIVEN|KAPI-GOR|TEFRIS", kind="poly", box=(-6, -4.2, 0, 0)) if e.closed), key=lambda q: q.area, default=None); X.platform = p
    lb = lift.buffer(-.05, join_style=2); x0, y0, x1, y1 = lb.bounds
    w.add("car lift platform", S.prism(box(x0, y0 + .12, x1, y1 - .12), B2 - .055, B2) + S.union([S.prism(box(x, y, x + .10, y + .10), -6.0, B2 - .05) for x in (x0 + .3, x1 - .4) for y in (y0 + .02, y1 - .12)]), storey=st2, kind="equipment", inferred="platform and guides as in section A-A; the four posts are my choice")
    # floor slabs of the basements
    hall = box(7.65, -3.25, 11.35, -.25); well_store = X.store; s2 = X.b3 - lift - X.shaft - well_store
    w.add("floor slab", S.prism(s2 - hall, B2 - SLAB, B2) + S.prism(s2 & hall.buffer(.01), B2 - THIN, B2), storey=st2, kind="slab")
    deck = box(-5.595, -4.05, -1.30, 0); s1 = unary_union([X.b1, deck]) - X.shaft - well_store - X.hole1
    w.add("floor slab", S.prism(s1 - hall, B1 - SLAB, B1) + S.prism(s1 & hall.buffer(.01), B1 - THIN, B1), storey=st1, kind="slab")
    # lift pit: floor -4.00, 15 cm slab
    w.add("lift pit floor", S.prism(X.shaft, -4.15, -4.00), storey=st3, kind="slab")
    shop(w, X)


def shop(w, X):
    """1st basement: closed walls north, west and round the stair, posts and arched shop windows on the other sides"""
    sh = X.sh; s = sh["b1"]; st = ST[B1]; top = FL[0] - SLAB
    d1 = O.doors(s, X.G["b1"]); d1 = [q for q in d1 if q[0].centroid.x < 8]; W = join(*X.W["b1"], *X.C["b1"]) & X.b1.buffer(.002)
    entry = box(9.75, -.25, 11.25, 0); w.add("walls and columns", P.openings(W, B1, top, [(entry, B1, B1 + 2.20)] + [(g, 0.0, 2.10) for g, _, _ in d1]), storey=st, kind="wall")
    w.add("lift door", P.doors(d1, 0.0), storey=st, kind="door")
    # entrance door: 100 + 50 (plan), height and fields of the north facade
    n = sh["north"]; o, _, blue = O.shape(n, -10.4, -.6, 1.8, 1.5); z0, z1 = B1, B1 + 2.20; bx = unary_union(blue).bounds; mv = lambda g: O.moved(g, (bx[0], bx[2]), (-11.25, -9.75)); f, t = P.fields(box(*bx), [l for l in blue if abs(np.diff(np.asarray(l.coords), axis=0)).min(1).max() < 2e-3], bar=.17)
    O.note("north", box(*bx), (bx[0], bx[2]), (-11.25, -9.75)); w.add("entrance door", O.framed("north", f, -.17, mv(box(*bx)), move=mv) + up("north", mv(t), -.195, -.145) + up("north", box(-11.25, z0, -9.75, z0 + .06), -.20, -.14), storey=st, kind="door")
    w.add("hanging flues", S.union([S.prism(box(x - .20, y - .10, x + .20, y + .10) - Point(x - .10, y).buffer(.07) - Point(x + .10, y).buffer(.07), top - .50, top) for x, y in ((2.66, -3.55), (10.06, -5.65))]), storey=st, kind="wall", inferred="ASMA BACA on the plan; how far they hang down (50 cm) is not written")
    # arched shop windows. Facade outlines (blue), carried to the place of the plan
    fr, gl, wall, free = [], [], [], []
    def front(o, blue_in, a, b, p, q, lo=B1, hi=top, ends=(0, 0), out=0.0):
        """one stretch of shop front between two plan points: a wall 20 cm thick with the arched opening, glass set back"""
        p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); u = (q - p) / L; m = [O.moved(g, (a, b), (0, L)) for g in o]
        up1 = lambda g, d0, d1: S.upright(g, u, d0, d1, o=tuple(p)); wall.append(up1(box(ends[0], lo, L - ends[1], hi) - unary_union([q.buffer(1e-3) for q in m] if ends[0] < 0 else m), -.20, 0))
        for g in m:
            i = g.buffer(-.05, join_style=2); j = g.buffer(-.08, join_style=2); fr.extend([up1(g.buffer(.012, join_style=2) - i, -.12 + out, -.06 + out), up1(i - j, -.114 + out, -.066 + out)]); gl.append(up1(j, -.10 + out, -.08 + out)); free.append(up1(g, -.12 + out, .3)) if out else None
    S_ = sh["south"]; E = sh["east"]
    arc = lambda s, u0, u1: opening_outline(s, u0, u1)
    front([arc(S_, 2.3, 4.7)], None, 2.40, 4.55, (2.40, -9.2), (4.55, -9.2)); front([arc(S_, 4.7, 9.7)], None, 4.85, 9.55, (4.85, -9.2), (9.55, -9.2)); front([arc(S_, 9.7, 14.6)], None, 9.85, 14.345, (9.85, -9.2), (14.345, -9.2))
    g = arc(S_, -1.8, 2.15); O.note("south", g, g.bounds[::2], (-1.04, 2.10)); front([g], None, *g.bounds[::2], (-1.04, -8.773), (2.10, -9.2), ends=(-.05, 0))
    g = arc(E, -9.3, -6.6); front([g], None, *g.bounds[::2], (14.643, -9.2), (16.30, -6.698), out=.045)          # the glass runs past the column, whose corner touches it
    ea = [arc(E, -6.55, -4.5), arc(E, -2.2, -.1)]; front(ea, None, -6.40, -.30, (16.30, -6.40), (16.30, -.30), ends=(0, 0))
    door = S.prism(box(16.0, -4.35, 16.4, -2.35), B1, top); wall = [m - door if k == len(wall) - 1 else m for k, m in enumerate(wall)]
    p = next(p for p in w.parts if p.storey == st and p.name == "walls and columns"); p.solid = p.solid - S.union(free)
    w.add("shop front", S.union(wall) - S.prism(W, B1 - 1, top + 1), storey=st, kind="wall", inferred="the facades draw arched openings from +-0.00 to +2.00; the 50 cm plinth below them and the 20 cm depth (posts of the plan) follow from the floor at -0.50")
    f, t = P.leaves(-4.35, -2.35, B1, top, 2); fr.append(O.framed("east", f, 16.21, box(-4.35, B1, -2.35, top))); gl.append(up("east", t, 16.20, 16.22))
    w.add("shop window frames", S.union(fr), storey=st, kind="frame"); w.add("shop glass", S.union(gl), storey=st, kind="glass")


def opening_outline(s, u0, u1):
    """the arched outline of a shop window: the blue lines (KOLON) and the ground line close it"""
    es = [e for e in s.ents(layer="KOLON", kind=["line", "poly", "arc"], box=(u0, -.1, u1, 2.15))]; ls = [LineString(s.curve(e)) for e in es]; ls = [l for l in ls if l.bounds[0] > u0 - .02 and l.bounds[2] < u1 + .02 and l.bounds[3] < 2.15]
    b = unary_union(ls).bounds; ls.append(LineString([(b[0], 0), (b[2], 0)])); ls += [LineString([(x, 0), (x, 1.7)]) for x in (b[0], b[2])]
    fs = [f for f in polygonize(unary_union(noded(ls, .012))) if f.area > .5]; return max((Polygon(f.exterior) for f in fs), key=lambda f: f.area)


def flats(w, X, F):
    """one floor of flats"""
    sh = X.sh; k = "third" if F == FL[3] else "ground"; st = ST[F]; s = sh[k]; holes, fr, gl, bands = windows(X, k, F); D = O.doors(s, X.G[k]); D = [q for q in D if X.floor.buffer(-.2).contains(q[0].centroid)]
    body = (join(*X.W[k], *X.C[k]) & X.floor) - X.inner_piers; top = AT - SLAB if F == FL[3] else F + 2.70 - SLAB
    for side, o in X.pointed.items():                                   # the big glass arches cut through every floor
        a, b = o["in"].bounds[0], o["in"].bounds[2]; d = o["d"]; holes.append((o["gap"], up(side, o["in"], d - .30, d + .02)))
    sw = box(8.905, -.25, 10.105, 0)                                    # stair window at half height: goes through two storeys
    holes += [(sw, m) for m in X.stairwin["holes"]]
    walls = P.openings(body, F, top, holes + [(g, F, F + 2.10) for g, _, _ in D] + [(box(7.75, -5.70, 7.85, -5.30), F + 1.60, F + 2.10)])
    if F == FL[3]: walls = walls - X.under_i8                           # the wall under the inner stair ends below its steps
    f, t = P.casement(.40, F + 1.60, F + 2.10, [("o", 1)]); f, t = P.set_in((7.80, -5.70), (7.80, -5.30), f, t); fr.append(f); gl.append(t)          # bath window to the air shaft
    w.add("walls and columns", walls + S.prism(body & X.hall_hole, F - SLAB, F), storey=st, kind="wall")
    w.add("doors", P.doors(D, F), storey=st, kind="door"); w.add("window frames", S.union(fr), storey=st, kind="frame"); w.add("glass", S.union(gl), storey=st, kind="glass"); w.add("window bands", S.union(bands), storey=st, kind="wall")
    # slab with balconies; behind the big arches it stops 10 cm short of the glass
    ho = [X.shaft, X.hall_hole if F > FL[0] else X.hall_entry] + ([] if F == FL[0] else X.air); back = [box(16.235, -7.35, 17, -3.50), box(-3, -7.35, -1.835, -4.0)]; ext = [X.balcony[0], X.balcony[1]] + ([X.nw] if F == FL[0] else [])
    full = unary_union([X.floor, *ext]) - unary_union(ho + back); hall = box(7.65, -3.25, 11.35, -.25)
    slab = S.prism(full - hall, F - SLAB, F) + S.prism(full & hall.buffer(.01), F - THIN, F)
    if F > FL[0]: slab = slab - X.stairwin["holes"][FL.index(F) - 1]            # the stair windows stand half a storey higher and cross the slab line
    w.add("floor slab", slab, storey=st, kind="slab")
    balconies(w, X, F, st)


def balconies(w, X, F, st):
    """upstand 20 cm wide to +15, lip 5 cm; on it a glass railing to +1.20 (south, east and west facade)"""
    up_, rail, gls = [], [], []
    for g, x0, x1, wall_x in ((X.balcony[0], -1.90, 2.30, 2.10), (X.balcony[1], 12.10, 16.30, 12.30)):
        path = [(x0, -8.15), (x0, -9.85), (x1, -9.85), (x1, -9.20)] if x0 < 0 else [(x1, -8.15), (x1, -9.85), (x0, -9.85), (x0, -9.20)]; o = Polygon([(x0, -8.15), (x0, -9.85), (x1, -9.85), (x1, -8.15)]) - X.floor; inn = Polygon(X.balc_in[0 if x0 < 0 else 1]) - X.floor
        ring = o - inn; up_ += [S.prism(ring, F, F + .15), S.prism((o.buffer(.05, join_style=2) - inn) - X.floor, F + .15, F + .20)]
        c = LineString(path).parallel_offset(.075, "left" if x0 < 0 else "right", join_style=2); band = c.buffer(.025, cap_style=2, join_style=2) - X.floor
        thin = c.buffer(.017, cap_style=2, join_style=2) - X.floor; rail += [S.prism(band, F + .25, F + .28), S.prism(thin, F + .28, F + .31), S.prism(thin, F + 1.12, F + 1.15), S.prism(band, F + 1.15, F + 1.20)]; gls.append(S.prism(c.buffer(.008, cap_style=2, join_style=2) - X.floor, F + .31, F + 1.12)); pts = np.asarray(c.coords); L = c.length
        rail += [S.prism(Point(p).buffer(.025, cap_style=3) if False else box(p[0] - .025, p[1] - .025, p[0] + .025, p[1] + .025), F + .20, F + 1.13) for p in pts]
    w.add("balcony upstands", S.union(up_), storey=st, kind="wall"); w.add("balcony railings", S.union(rail), storey=st, kind="guard"); w.add("balcony railing glass", S.union(gls), storey=st, kind="glass")
    # railing of the two French windows between the legs of the tall frames
    r, g = [], []
    for a, b in X.tall:
        i = box(a + .03, F + .13, b - .03, F + .82); r += [up("south", box(a, F + .10, b, F + .85) - i, 9.325, 9.355), up("south", box(a, F + .85, b, F + .90), 9.315, 9.365)]; g.append(up("south", i, 9.335, 9.345))
    w.add("French window railings", S.union(r), storey=st, kind="guard", inferred="drawn on the south facade only; that it stands between the legs of the frame is my choice"); w.add("French window railing glass", S.union(g), storey=st, kind="glass")


def facade_frames(w, X):
    """frames (söve) that run over several storeys: 20 cm out, as on the plans"""
    sh = X.sh; st = "9 facade"
    for side, o in X.pointed.items():
        d = o["d"]; w.add(f"pointed arch frame {side}", up(side, o["out"] - o["in"], d, d + .20), storey=st, kind="wall")
        a, b = o["in"].bounds[0], o["in"].bounds[2]; g = o["in"].buffer(-.05, join_style=2); ups = unary_union([box(a + (b - a) * k / 4 - .035, 2, a + (b - a) * k / 4 + .035, 13) for k in (1, 2, 3)]); w.add(f"pointed arch window {side}", up(side, (o["in"] - g) | (g & ups), d - .06, d), storey=st, kind="frame"); w.add(f"pointed arch glass {side}", up(side, g - ups, d - .035, d - .015), storey=st, kind="glass")
    for side, d, top in (("east", 16.30, 13.00), ("west", -.30, 13.30)):
        ops = [X.arch[side, F] for F in FL] if ("east", FL[0]) in X.arch else X.arches[side]; a, b = ops[0].bounds[0], ops[0].bounds[2]; lo = 2.20 if side == "east" else 2.50; body = box(a - .20, lo, b + .20, top)      # west: they stand on the terrace
        for F, op in zip(FL, ops):
            body = body - unary_union([op, box(a, lo, b, op.bounds[1] + .3)]); lo = F + 2.70
        w.add(f"window strip {side}", up(side, body, d, d + .20), storey=st, kind="wall")
    [O.note("south", g, *r) for g, r in X.tallring]; t = [O.moved(g, *r) for g, r in X.tallring]; w.add("tall round arched frames", S.union([up("south", g, 9.20, 9.40) for g in t]) + S.union([up("south", box(a, AT, b, AT + .05), 9.20, 9.25) for a, b in X.tall]), storey=st, kind="wall")
    w.add("arch band of the stair tower", up("north", X.stairband, 0, .20) - S.prism(box(7.30, -1, 11.65, 2), 2, 2.70), storey=st, kind="wall", inferred="drawn on the north facade only; that it stands out 20 cm like the other frames is my choice")
    w.add("stair windows", S.union(X.stairwin["frames"]), storey=st, kind="frame"); w.add("stair window glass", S.union(X.stairwin["glass"]), storey=st, kind="glass")
    # canopy over the entrance, terrace that is not walked on: slab +2.20 to +2.50, upstand to +2.65, lip to +2.70
    r = sh["roof"]; c, ci = r.poly("9A373F"), r.poly("9A373E"); c = box(*c.bounds) | box(c.bounds[0], -.001, c.bounds[2], .1); ci = box(ci.bounds[0], -.01, *ci.bounds[2:])
    rim = lambda o, i, wall: S.prism(o - i, 2.50, 2.65) + S.prism((o.buffer(.05, join_style=2) - i.buffer(-.05, join_style=2)) - wall, 2.65, 2.70)
    b = X.stairband.bounds; c, ci = c | box(c.bounds[0], c.bounds[1], -b[0], c.bounds[3]), ci | box(ci.bounds[0], ci.bounds[1], ci.bounds[2] - c.bounds[2] - b[0], ci.bounds[3])       # as wide as the arch band that stands on it (north facade)
    w.add("entrance canopy", S.prism(c, 2.20, 2.50) + rim(c, ci, box(-9, -20, 30, 0)), storey=st, kind="slab"); w.add("upstand of the north-west terrace", rim(X.nw, X.nw_in, X.floor), storey=st, kind="wall")
    pipes = []
    for x, y in X.pipes:
        if x < 5: pipes.append(S.cylinder((x, y), .045, -1.55, AT - SLAB, 16)); continue
        q = (14.463, -9.247) if x < 15.9 else (14.553, -9.247); z = 2.12 if x < 15.9 else 2.02                        # shop level: on the pier beside the last window (south facade)
        pipes += [S.cylinder((x, y), .045, z - .045, AT - SLAB, 16), S.cylinder(q, .045, -1.35, z + .045, 16), S.bar((x, y, z), (*q, z), .09)]
    w.add("rain and drain pipes", S.union(pipes), storey=st, kind="equipment", inferred="places from the plans, 9 cm thick as on the facades; they run down to the ground")


# ------------------------------------------------------------------ stairs and lift
def stairs(w, X):
    T = X.stairs; r15 = 2.50 / 15
    for F in (B3, B2):
        w.add("store stair", P.flight(T["store"], F, r15, waist=.13, base=F), storey=ST[F], kind="stair"); w.add("railing of the store stair", P.stair_rail([(4.67, -2.55), (4.67, -1.27), (4.43, -1.27), (4.43, -2.55)], T["store"], F, r15, z1=F + 2.50) + (P.stair_rail([(5.675, -2.55), (5.675, -2.05)], T["store"], F, r15) if F == B3 else S.EMPTY), storey=ST[F], kind="guard")
        if F == B2: w.add("guard at the store stair", S.guard([(3.475, -.27), (3.475, -2.55)], F, h=.90), storey=ST[F], kind="guard")
    w.add("guard at the entrance stair", S.guard([(9.375, -1.425), (9.375, -2.075)], B1, h=.90), storey=ST[B1], kind="guard")
    w.add("guard at the store stair", S.guard([(3.475, -.27), (3.475, -2.57)], B1, h=.90) + S.guard([(4.45, -2.58), (5.64, -2.58)], B1, h=.90), storey=ST[B1], kind="guard")
    rl = 2.50 / 14; w.add("main stair", P.flight(T["low"], B2, rl, base=B2), storey=ST[B2], kind="stair"); rail = [(9.10, -2.075), (8.825, -2.075), (8.825, -1.425), (9.35, -1.425)]
    w.add("stair railing", P.stair_rail(rail, T["low"], B2, rl, z1=B1), storey=ST[B2], kind="guard")
    re = 3.00 / 18; t = T["entry"]; land = t[2]; w.add("main stair", P.flight(t[:2], B1, re, base=B1) + S.prism(land, -THIN, 0.0) + P.flight(t[3:], 0.0, re), storey=ST[B1], kind="stair")
    w.add("stair railing", P.stair_rail([(9.35, -2.075), (8.825, -2.075), (8.825, -1.425), (10.175, -1.425), (10.175, -1.50)], t, B1, re, z1=FL[0]), storey=ST[B1], kind="guard")
    rt = 2.70 / 16; ring = [(8.825, -2.05), (8.825, -1.425), (10.175, -1.425), (10.175, -2.05)]
    for F in FL:
        w.add("main stair", P.flight(T["typ"], F, rt), storey=ST[F], kind="stair"); w.add("stair railing", P.stair_rail(ring, T["typ"], F, rt, z1=F + 2.70) + S.guard([(8.825, -2.075), (10.175, -2.075)], F, h=.90, rail=.05, mids=2) + (S.guard([(10.175, -2.05), (10.175, -1.47)], F, h=.90, mids=2) if F == FL[0] else S.EMPTY), storey=ST[F], kind="guard")
    w.add("guard at the stair", S.guard([(7.67, -2.075), (10.175, -2.075)], AT, h=.90), storey=ST[AT], kind="guard", inferred="open edge of the landing over the last flight")
    # inner stairs of flats 8 and 7: 15 risers over 2.70 m (18 cm; the text 20 x 25 does not fit the storey)
    F = FL[3]; ri = 2.70 / 15; a = T["i8"]; w.add("inner stair of flat 8", P.flight(a, F, ri, waist=.12, base=F), storey=ST[F], kind="stair"); w.add("railing of the inner stair of flat 8", P.stair_rail([(5.65, -4.325), (6.225, -4.325), (6.225, -4.575), (5.65, -4.575)], a, F, ri, z1=AT), storey=ST[F], kind="guard")
    b = T["i7"]; w.add("inner stair of flat 7", P.flight(b, F, ri, waist=.12, base=F), storey=ST[F], kind="stair"); w.add("railing of the inner stair of flat 7", P.stair_rail([(11.88, -4.375), (9.725, -4.375)], b, F, ri, z1=AT), storey=ST[F], kind="guard")
    w.add("guard at the inner stairs", S.guard([(9.725, -4.525), (11.33, -4.525)], AT, h=.90) + S.guard([(5.625, -3.47), (5.625, -4.575)], AT, h=.90), storey=ST[AT], kind="guard")


# ------------------------------------------------------------------ everything
def prepare(X):
    """shapes that several parts need"""
    sh = X.sh; g = sh["ground"]; X.lift = box(-5.345, -3.80, -1.30, -.25); X.shaft = box(5.85, -1.85, 7.45, -.25); X.store = box(3.45, -2.55, 5.65, -.25); X.hall_hole = box(7.65, -2.05, 11.35, -.25)
    X.hole1 = box(5.85, -3.25, 9.35, -2.05) | X.hall_hole & box(0, -9, 9.35, 1) | box(9.30, -2.05, 9.351, -.25)
    L = lambda s, *h: [s.pts(x)[[0, -1]].tolist() for x in h]; a, m = (3.4, -2.75, 5.75, -.1), (7.6, -3.3, 11.4, -.1); t = sh["third"]; T = X.stairs = {}
    T["store"] = P.stair(sh["b1"], a, 15, drop=("94E4A2", "9A6C13"), reach=.05)
    T["low"] = P.stair(sh["b2"], m, 14, drop=("9A32C6", "9B082A"), reach=.08, extra=[[(9.1, -2.1), (9.1, -3.25)]])
    T["entry"] = P.stair(sh["b1"], m, 18, layer="MERD.*|KAPI-ACILIM1", drop=("9A957C", "9A9589", "9A95C1", "9A95C2", "9A95C3", "9A95C4", "9A95C5", "9A3617", "9A3618", "9A3581", "9A359C", "9729BC", "9729BD", "9A95BF"), reach=.08,
                         extra=[[(5.85, -2.05), (8.85, -2.05)], [(9.4, -1.45), (9.4, -1.4)], [(9.75, -.25), (11.25, -.25)], [(8.8, -1.4), (10.2, -1.4)], [(8.85, -2.05), (8.85, -3.25)], [(5.85, -3.25), (5.85, -2.05)]])
    T["typ"] = P.stair(g, m, 16, drop=("9866EF", "980F20", "980F25", "94E421", "94E476", "94E477", "94E478", "94E479"), reach=.08, extra=[[(8.905, -.25), (10.105, -.25)]])
    T["i8"] = P.stair(sh["attic"], (5.4, -5.6, 7.2, -3.3), 15, drop=("9D1B30",), reach=.05, extra=[[(7.1, -3.45), (7.1, -5.45)]])
    T["i7"] = P.stair(sh["attic"], (8.6, -5.6, 13.1, -3.3), 15, drop=("951FF7", "952041", "951FFB", "9D1A83", "9D1AC1", "9D1AC3", "9D1AD0"), labels=[((11.8, -3.7), 1), ((11.6, -3.7), 2), ((11.4, -3.7), 3)],
                      extra=L(t, "9513FD", "9513FE", "95140F") + [[(11.5, -3.45), (11.5, -3.48)], [(11.7, -3.45), (11.7, -3.48)], [(11.9, -3.45), (11.9, -4.35)], [(9.7, -3.45), (11.9, -3.45)]])
    up_ = lambda t, z0, r: S.union([S.prism(g.buffer(.004), z0 + k * r - .10, AT + .01) for k, g in enumerate(t)]); X.under_i8 = up_(T["i8"], FL[3], 2.70 / 15)
    past = unary_union([*T["entry"][3:], box(8.80, -2.10, 10.20, -1.40)]).buffer(.012, join_style=2); rest = [q for q in S.polys(X.hall_hole - past) if q.contains(Point(11.0, -1.7))]; X.hall_entry = X.hall_hole - unary_union(rest)       # the first flight ends at a slanted riser
    X.nw = box(-1.90, -3.20, .30, 0); X.nw_in = box(-1.70, -3.21, .31, -.20); X.balcony = [box(-1.90, -9.85, 2.30, -8.15) - X.floor, box(12.10, -9.85, 16.30, -8.15) - X.floor]
    X.balc_in = [[(-1.70, -8.0), (-1.70, -9.65), (2.10, -9.65), (2.10, -8.0)], [(12.30, -8.0), (12.30, -9.65), (16.10, -9.65), (16.10, -8.0)]]
    X.inner_piers = Polygon(); X.air = [box(7.30, -5.70, 7.75, -5.30)]; X.air_attic = box(7.30, -5.80, 8.65, -5.40)
    X.flues = [sh["roof"].poly(h) for h in ("99FF38", "99FF35", "9A2D13")]
    X.pipes = [((p := g.pts(e)).min(0) + p.max(0)) / 2 for e in g.ents(layer="tar", kind="circle") if .05 < np.ptp(g.pts(e)[:, 0]) < .2]; X.pipes = [p for p in {(round(float(p[0]), 3), round(float(p[1]), 3)) for p in X.pipes} if -8.35 < p[1] < -8.0 and (p[0] < -1 or p[0] > 15.5)]          # the third circle is the floor drain (SÜZGEÇ)
    # pointed arches: yellow lines of the east and west facade
    X.pointed = {}
    for side, d, bx, gap in (("east", 16.30, (-7.7, 2.1, -3.2, 13.0), box(16.05, -7.35, 16.30, -3.50)), ("west", 1.90, (3.7, 2.1, 7.7, 13.0), box(-1.90, -7.35, -1.65, -4.0))):
        ls = O.lines(sh[side], "1-UYGULAMA", bx); b = unary_union(ls).bounds; fs = sorted((Polygon(f.exterior) for f in polygonize(unary_union(noded(ls + [LineString([(b[0] - .01, 2.20), (b[2] + .01, 2.20)])], .006))) if f.area > .5), key=lambda f: f.area)
        o = unary_union([f.buffer(1e-3) for f in fs]).buffer(-1e-3); o = Polygon(max(S.polys(o), key=lambda f: f.area).exterior); i = max((f for f in fs if f.representative_point().distance(Point((b[0] + b[2]) / 2, 7)) < 4 and f.bounds[2] - f.bounds[0] > 3 and f.area < o.area - 1), key=lambda f: f.area); X.pointed[side] = {"in": i, "out": o, "d": d, "gap": gap}
    # tall frames south, band round the stair windows north
    s = sh["south"]; X.tall = [(2.70, 3.90), (10.50, 11.70)]; X.tallring = []
    for a, b in X.tall:
        c = (a + b) / 2; ls = O.lines(s, "DUVAR", (c - .85, 2.1, c + .85, 15.6)); fs = [f for f in polygonize(unary_union(noded(ls, .006)))]; o = filled(unary_union([f.buffer(1e-3) for f in fs]).buffer(-1e-3)); o = max(S.polys(o), key=lambda q: q.area); ring = max(fs, key=lambda f: (f.bounds[3], f.area)); X.tallring.append((ring, ((ring.bounds[0], ring.bounds[2]), (a - .20, b + .20))))
    n = sh["north"]; ls = O.lines(n, "DUVAR", (-11.6, 2.6, -7.4, 14.8)); keep = [l for l in ls if l.length > 3]; b = unary_union(keep).bounds; keep.append(LineString([(b[0], b[1]), (b[2], b[1])])); ring = max(polygonize(unary_union(noded(keep, .006))), key=lambda f: f.bounds[2] - f.bounds[0] if f.area < 12 else 0)
    fs = sorted((Polygon(f.exterior) for f in polygonize(unary_union(noded(keep, .006)))), key=lambda f: f.area); outl = Polygon(unary_union([f.buffer(1e-3) for f in fs]).buffer(-1e-3).exterior); inn = max((f for f in fs if abs(f.bounds[2] - f.bounds[0] - 3.7) < .02), key=lambda f: f.area)
    X.stairband = (outl - inn) | (unary_union([box(outl.bounds[0], 2.20, outl.bounds[0] + .20, outl.bounds[1] + .02), box(outl.bounds[2] - .20, 2.20, outl.bounds[2], outl.bounds[1] + .02)]))
    X.stairwin = dict(holes=[], frames=[], glass=[])
    for F in FL:
        o, _, blue = O.shape(n, -9.5, F + 2.1, F + 3.3, 1.2); f, t = P.fields(o, blue); r = ((o.bounds[0], o.bounds[2]), (-10.105, -8.905)); O.note("north", o, *r); mv = lambda q: O.moved(q, *r); X.stairwin["holes"].append(up("north", mv(o), -.27, .02)); X.stairwin["frames"].append(O.framed("north", f, -.125, mv(o), move=mv)); X.stairwin["glass"].append(up("north", mv(t), -.135, -.115))


def build(sh, more=False):
    X = Shape(sh); prepare(X); w = World(); low_storeys(w, X); X.arches = {"east": [], "west": []}
    for F in FL:
        flats(w, X, F); X.arches["east"].append(X.arch["east", F]); X.arches["west"].append(X.arch["west", F])
    facade_frames(w, X); stairs(w, X)
    from projects.real13 import roof; roof.build(w, X)
    return (w, X) if more else w
