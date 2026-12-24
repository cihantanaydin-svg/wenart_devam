"""real07: the site. The plot is flat: every mark on the site plan says +-0.00. So the ground is one level, with the garden wall on
the plot line, open where the drive and the path of each villa come in, and the roads around it. Metres on the site plan."""
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
from clay import solid as S
from clay.sheet import noded
from clay.solid import Plane
from projects.real07 import model as M, villa as V

BASE = M.BASE
WALL, HIGH = 0.20, 1.00                       # garden wall: two lines 20 cm apart; "bahçe duvarı yüksekliği 1.00 m olacaktır"
COPING, EDGE, RISE = 0.35, 0.13, 0.07         # coping (harpusta) in the wall detail: 35 wide, upright edge 13, pointed 7 cm
DRIVE = {"A block": ("734AA", "734AB"), "B block": ("7349D", "7349E")}        # yellow lines from the plot line to the house
PATH = {"A block": ("734AC", "734AE"), "B block": ("7349F", "734A0")}
ROADS = ("72E0F", "72E12", "72E34", "72E35", "72E18", "72E1B", "72E1F", "72E1E", "72E0C")      # far kerbs of the three roads, and the neighbour's boundary


def plot_of(s):
    return Polygon(M.plot_ring(s))


def strip(s, pair, f, y1):
    """the drawn strip between two side lines, in the villa's frame: from the plot line (y = -5.00) to y1"""
    x = sorted(float(np.mean(f.into(s.pts(h))[:, 0])) for h in pair)
    return box(x[0], -5.0, x[1], y1)


def garden_wall(w, plot, gaps):
    """20 cm wall inside the plot line; its coping goes over it like a small roof, mitred at the corners"""
    ring = lambda d: plot.buffer(d, join_style=2, mitre_limit=5) if d else plot
    keep = lambda g: g - gaps
    m = [S.prism(keep(plot - ring(-WALL)), 0, HIGH - EDGE - RISE)]
    c, o, i = (np.asarray(ring(d).exterior.coords)[:-1] for d in (-WALL / 2, COPING / 2 - WALL / 2, -WALL / 2 - COPING / 2))
    near = lambda q, p: q[np.linalg.norm(q - p, axis=1).argmin()]
    for k in range(len(c)):
        a, b = c[k], c[(k + 1) % len(c)]
        for side in (o, i):
            p, q = near(side, a), near(side, b); pl = Plane.through((*a, HIGH), (*b, HIGH), (*p, HIGH - RISE))
            m.append(S.under_roof(keep(Polygon([a, b, q, p]).buffer(1e-4, join_style=2)), HIGH - EDGE - RISE, [pl]))
    w.add("garden wall", S.union(m), storey="garden wall", kind="wall")


# ------------------------------------------------------------------ plants
def plants(s):
    """places and sizes from the exploded symbols: every symbol is the same run of entities in the file"""
    es = sorted(s.ents(layer="AĞAÇ"), key=lambda e: e.i); mid = lambda P: (P.min(0) + P.max(0)) / 2; out = dict(tree=[], palm=[], star=[], ball=[])
    sp = [e for e in es if e.kind == "spline"]
    for k in range(0, len(sp), 14):                                 # broad tree: 14 splines, they reach from its left edge over the full height
        P = np.vstack([s.pts(e) for e in sp[k:k + 14]]); r = (P[:, 1].max() - P[:, 1].min()) / 2 + .05; out["tree"].append((P[:, 0].min() + r - .03, float(mid(P)[1]), r))
    so = [e for e in es if e.kind == "solid"]
    for k in range(0, len(so), 8):
        P = np.vstack([s.pts(e) for e in so[k:k + 8]]); out["star"].append((*mid(P), 1.0))
    run = []; ln = []
    for e in es:
        run = run + [e] if run and e.i - run[-1].i <= 1 and np.linalg.norm(mid(s.pts(e)) - mid(s.pts(run[-1]))) < 4 else [e]
        if len(run) == 333 and sum(q.kind == "arc" for q in run) == 8 and sum(q.kind == "line" for q in run) == 325:
            out["palm"].append((*mid(np.vstack([s.pts(q) for q in run])), 1.45)); ln = ln[:-324]; run = []; continue
        if e.kind == "line" and e.color == 9:
            ln.append(e)
    k = 0
    while k + 91 <= len(ln):                                        # round shrub: 91 short strokes on a circle
        P = np.vstack([s.pts(e) for e in ln[k:k + 91]]); d = P.max(0) - P.min(0)
        if ln[k + 90].i - ln[k].i == 90 and 1.5 < d.min() and d.max() < 1.8:
            out["ball"].append((*mid(P), float(d.max() / 2))); k += 91
        else:
            k += 1
    out["ball"] += [(*mid(s.pts(e)), float(np.ptp(s.pts(e)[:, 0]) / 2)) for e in es if e.kind == "circle" and np.ptp(s.pts(e)[:, 0]) > 1.2]
    return out


def bed_plants(s):
    """the shrubs of the long flower bed on the ground floor plan, in the villa's frame: [(x, y, radius, height)]"""
    es = sorted(s.ents(layer="AĞAÇ", color=9, box=(-1.4, 8.8, 3.4, 19.0)), key=lambda e: e.i); out = []
    def add(run, h):
        P = np.vstack([s.pts(e) for e in run]); d = P.max(0) - P.min(0); out.append((*((P.min(0) + P.max(0)) / 2), float(d.mean() / 2), h))
    ln = [e for e in es if e.kind == "line"]; so = [e for e in es if e.kind == "solid"]; ar = [e for e in es if e.kind == "arc"]; pt = {e.i for e in es if e.kind == "point"}
    k = 0
    while k + 91 <= len(ln):                                        # round shrub: 91 strokes
        if ln[k + 90].i - ln[k].i == 90 and np.ptp(np.vstack([s.pts(e) for e in ln[k:k + 91]]), axis=0).max() < 1:
            add(ln[k:k + 91], .50); k += 91
        else:
            k += 1
    for k in range(0, len(so), 8):                                  # dark one: 8 filled leaves
        P = np.vstack([s.pts(e) for e in so[k:k + 8]]); out.append((*((P.min(0) + P.max(0)) / 2), .26, .42))
    leaf = [e for e in ar if any(j in pt for j in range(e.i - 30, e.i + 30))]; small = [e for e in ar if e not in leaf]
    for k in range(0, len(leaf), 10):                               # leafy one: 10 arcs among many dots
        P = np.vstack([s.pts(e) for e in leaf[k:k + 10]]); out.append((*((P.min(0) + P.max(0)) / 2), .33, .60))
    for k in range(0, len(small), 32):
        add(small[k:k + 32], .28)
    return out


def palm(x, y, turn=0.0):
    """the palm of the facades: trunk 4.40, crown up to 5.20, leaves hanging to 3.40"""
    m = [S.M.cylinder(4.45, .15, .11, 14)]
    for k in range(9):
        a = turn + k * 2 * np.pi / 9; u = np.array([np.cos(a), np.sin(a)]); n = np.array([-u[1], u[0]]); t = np.linspace(0, 1, 6); r = 1.45 * t; z = 4.42 + 1.9 * t * (1 - t) * 1.6 - (.75 + .25 * (k % 2)) * t ** 2; b = .02 + .20 * np.sin(np.pi * np.clip(t * .95 + .05, 0, 1))
        for i in range(5):
            q = [(*(u * r[j] + n * s * b[j]), z[j] - .12 * (abs(s) > 0) * b[j] / .2 + dz) for j in (i, i + 1) for s in (-1, 0, 1) for dz in (0, -.025)]
            m.append(S.M.hull_points(np.array(q)))
    return S.union(m).translate((x, y, 0))


def crown(x, y, r):
    h = 1.9 * r + 1.2; m = S.M.sphere(r, 40).scale((1, 1, .85)).translate((0, 0, h - .85 * r))
    return (m + S.M.cylinder(h - r, .14, .10, 12)).translate((x, y, 0))


def build(w, sh, frames):
    s = sh["site"]; plot = plot_of(s); region = plot.buffer(14, join_style=2, mitre_limit=2)
    drive = {n: f.geom(strip(s, DRIVE[n], f, 0)) for n, f in frames.items()}; path = {n: f.geom(strip(s, PATH[n], f, -2.0)) for n, f in frames.items()}
    lift = lambda g, f: f.geom(g)
    house = unary_union([lift(box(0, 0, 11.75, 6.7) | box(5.5, 1.7, 16, 14.7) | box(8.6, -3.1, 12.2, 1.7) | box(0, -2.8, 3.7, 0), f) for f in frames.values()])
    walk = unary_union([lift(Polygon([(-.8, -.8), (16.8, -.8), (16.8, 22.7), (4.2, 22.7), (4.2, 7.5), (-.8, 7.5)]) - box(12.2, -1, 17, .9) | box(-.8, 20.1, 4.2, 25.1), f) for f in frames.values()])
    built = house | walk
    paving = unary_union(list(drive.values()) + list(path.values())) & plot
    # what lies outside: the far kerbs cut the surroundings into road, land across the road and the neighbour's plot
    def on(l, n=60):
        p, q = np.asarray(l.coords)[0], np.asarray(l.coords)[-1]; u = (q - p) / np.linalg.norm(q - p); return p, q, u, n
    free = lambda p: min(Point(p).distance(s.line(h)) for h in ROADS + M.PLOT if min(np.linalg.norm(s.pts(h) - p, axis=1)) > .01 or True)
    kerbs = []
    for h in ROADS:                                                 # a kerb that ends in the open runs on to the edge of the model
        p, q, u, n = on(s.line(h)); others = [s.line(o) for o in ROADS if o != h]
        a = p if any(Point(p).distance(o) < .02 for o in others) else p - u * n; b = q if any(Point(q).distance(o) < .02 for o in others) else q + u * n
        if h in ("72E1E", "72E0C"):                                 # the neighbour's boundary starts at the plot corner
            c = min((p, q), key=lambda v: plot.exterior.distance(Point(v))); e = q if c is p else p; g = plot.exterior.interpolate(plot.exterior.project(Point(c))); a, b = np.array([g.x, g.y]), e + (e - c) / np.linalg.norm(e - c) * n
        kerbs.append(LineString([a, b]))
    cells = [c for c in polygonize(unary_union(noded([LineString((region).exterior.coords), LineString(plot.exterior.coords)] + [k.intersection(region) for k in kerbs if k.intersects(region)], .003))) if c.area > .5 and not plot.buffer(.01).contains(c)]
    road = [c for c in cells if c.distance(plot) < .01 and not c.buffer(.01).contains(Point(*(np.asarray(s.pts("72E20")).mean(0) + _out(s, plot))))]; land = [c for c in cells if c not in road]
    w.add("roads", S.prism(unary_union(road), BASE, 0), storey="land", kind="paving", inferred="no level is given for the roads: level with the plot")
    w.add("land around", S.prism(unary_union(land), BASE, 0), storey="land", kind="ground", inferred="flat like the plot")
    hole = unary_union([lift(V.POOL.buffer(.60, join_style=2), f) for f in frames.values()])
    w.add("garden", S.prism(plot - built - paving - hole, BASE, 0), storey="land", kind="ground")
    deep = S.prism(built | hole | paving, BASE, 0) - S.union([f.solid(S.union([p.solid for p in _villa_low(sh)])) for f in frames.values()])
    w.add("earth under the houses", deep - S.prism(unary_union([lift(V.POOL.buffer(.20, join_style=2), f) for f in frames.values()]), -1.75, 1) - S.prism(paving - built, -.10, 1), storey="land", kind="ground")
    w.add("drives and paths", S.prism(paving - built, -.10, 0), storey="paving", kind="paving")
    garden_wall(w, plot, unary_union([strip_gap(s, g, f) for g, f in [(DRIVE[n], frames[n]) for n in frames] + [(PATH[n], frames[n]) for n in frames]]))
    P = plants(s); print("  plants:", {k: len(v) for k, v in P.items()})
    w.add("broad trees", S.union([crown(*q) for q in P["tree"]]), storey="plants", kind="plant", inferred="places and crowns from the site plan; heights are mine")
    w.add("palms", S.union([palm(x, y, .4 * i) for i, (x, y, r) in enumerate(P["palm"])]), storey="plants", kind="plant", inferred="places from the site plan, shape and height from the facades")
    beds = [q for n, f in frames.items() for x, y, r, h in bed_plants(sh["ground"]) for q in [S.dome(f.out([(x, y)])[0], r, .02, h, 20)]]
    w.add("plants of the flower beds", S.union(beds), storey="plants", kind="plant", inferred="places and widths from the ground floor plan; heights are mine")
    w.add("shrubs", S.union([S.dome((x, y), r * .92, .05, .75 if r < .95 else .95, 24) for x, y, r in P["ball"] + P["star"]]), storey="plants", kind="plant", inferred="places and widths from the site plan; heights are mine")


def _out(s, plot):
    p = s.pts("72E20"); u = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0]); n = np.array([-u[1], u[0]]); m = p.mean(0)
    return n * 3 if not plot.contains(Point(m + n * 3)) else -n * 3


def strip_gap(s, pair, f):
    q = strip(s, pair, f, -4.0); x0, _, x1, _ = q.bounds
    return f.geom(box(x0, -6.0, x1, -4.0))


def _villa_low(sh):
    """the villa's parts that stand in the ground"""
    return [p for p in M.villa(sh).parts if p.solid.bounding_box()[2] < 0]
