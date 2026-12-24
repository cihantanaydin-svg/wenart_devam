"""real12: the two basements under nearly the whole plot. Raft 90 cm, lift pits, walls from the plans; the roof beside the building follows the ground (section A-A)"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from projects.real12 import floors as F
from projects.real12.floors import B1, B2, BODY, CORE, G0, GATE, HALL, MX, SHAFT, SLAB, ST, THIN, TOWER, VOID0, join, mg, twog
from projects.real12.ground import roof_top

RAFT, PIT, DEEP = .90, -9.50, -12.0
STORE = Polygon([(18.344, 27.204), (31.844, 27.204), (31.844, 49.904), (18.344, 49.904)])          # the store that is two storeys high: inner faces of its walls
LAND = box(18.344, 30.174, 20.344, 32.024)                                                          # landing of the stairs -4.00 to 0.00 inside it
STAIR = box(16.244, 33.704, 18.044, 40.204)                                                         # opening for the stairs -8.00 to -4.00: up to the wall of the first basement; the four lowest steps lie under its floor
LIFT = box(42.303, 6.356, 46.503, 12.456)                                                           # car lift: double green line round 4 x 6 m
filled = lambda g: unary_union([Polygon(p.exterior) for p in S.polys(g)])


def outline(faces):
    """outer edge of a basement: everything inside its concrete walls"""
    return max(S.polys(filled(join(*faces).buffer(.35, join_style=2)).buffer(-.35, join_style=2)), key=lambda g: g.area)


def build(w, bl, X):
    b2 = X.W["b2"]; b1 = X.W["b1"] + [f for f in b2 if f.centroid.y < 6.8]          # the south wall of the first basement is interrupted by its texts: same wall as below
    add = lambda n, m, z, k, why="": w.add(n, m, "building", ST[z], k, why)
    tank = lambda f: 2 * f.area / f.length < .36; X.out2 = outline(b2); wells = [q for q in wells_of(bl["b1"], bl["ground"])]; X.wells = wells; well = unary_union([o for o, _ in wells])
    X.out1 = X.out2; X.esc = {True: box(1.75, 49.14, 4.15, 54.63), False: box(46.444, 46.754, 48.844, 52.36)}; esc = unary_union(list(X.esc.values())) & X.out2; shaft = twog(SHAFT); pits = twog(box(17.844, 16.954, 20.244, 21.254))
    # ---- raft and pits
    add("raft", S.prism(X.out2 | pits, B2 - RAFT, B2) + S.prism(pits, PIT - RAFT, B2) - S.prism(shaft, PIT, B2 + 1), B2, "slab")
    # ---- slab +0.00 and the roof of the basement
    ins = X.out2.buffer(-.001); core = twog(CORE); hall = twog(F.PASS); t = lambda x, y: roof_top(x, y); u = lambda x, y: roof_top(x, y) - SLAB
    g0 = unary_union([BODY, twog(F.PASS), GATE, box(20.244, 16.954, 29.944, 21.254)]) - twog(unary_union([CORE, SHAFT, VOID0])); ramp = box(28.644, 16.954, 29.944, 19.804); g0 = g0 - ramp
    add("floor slab", S.prism(g0 - hall, G0 - SLAB, G0) + S.prism(g0 & hall.buffer(.001), G0 - THIN, G0), G0, "slab")
    rest = X.out2 - unary_union([BODY, twog(TOWER), box(20.244, 16.954, 29.944, 21.254)]) - esc - LIFT - unary_union([f.buffer(.012, join_style=2) for f in X.houses]); rest = unary_union([q for q in S.polys(S.clean(rest, .03)) if q.area > .05])
    slope = S.tin(rest, t, DEEP, step=1.6) - S.tin(rest.buffer(.3), u, DEEP - 1, step=1.6); add("roof of the basement", slope, G0, "roof")
    edge = twog(box(8.994, 21.254, 9.346, 52.604)); add("beams at the edge of the building", S.prism(edge, -2.5, G0 - SLAB) - S.tin(edge.buffer(.5), lambda x, y: roof_top(x, y) - SLAB, DEEP, step=1.6), G0, "wall", "the ground floor slab lies up to 90 cm above the roof of the basement beside it; no sheet shows what closes this step: a beam 35 cm wide, up to the basement wall")
    add("slab under the ramp", S.prism(ramp, G0 - 1.25 - SLAB, G0 - 1.25) + S.prism(box(28.494, 16.954, 28.644, 19.954) | box(28.494, 19.804, 29.944, 19.954), G0 - 1.25 - SLAB, G0 - SLAB), G0, "roof", "the drawn ramp cuts 3 m into the ground floor slab; how the basement roof steps down there is not drawn")
    X.ramp = ramp; cap = S.tin((X.out2 | well).buffer(1.0), u, DEEP - 2, step=1.6); flat = S.prism(unary_union([BODY, twog(TOWER), box(20.244, 16.954, 29.944, 21.254)]), DEEP, G0 - SLAB); X.cap = cap
    # ---- first basement
    v1 = unary_union([STORE - LAND, twog(STAIR), core, shaft, esc, LIFT]); v1 = unary_union([v1 - mg(LAND)]); fl = X.out2 - v1 - (twog(TOWER) - twog(F.PASS)); thin = unary_union([hall, twog(LAND), STORE.buffer(3) & box(16.4, 49.904, 33.9, 52.36) & box(18.344, 40, 31.844, 60)])
    add("floor slab", S.prism(fl - thin, B1 - SLAB, B1) + S.prism(fl & thin.buffer(.001), B1 - THIN, B1), B1, "slab")
    for k, (z, top, faces) in {"b2": (B2, B1, b2), "b1": (B1, G0, b1)}.items():
        base = [f for f in faces if X.out2.buffer(.01).contains(f.representative_point())]; W = join(*base, twog(F.STAIR_WALL), *([window_of(o)[0] for o, _ in wells] if k == "b1" else [])) & X.out2;          # the plan breaks the wall at a light well: under the window it runs on
        D = X.doors(k); gl = [(box(47.0, 27.3, 47.3, 33.4), 0)]
        holes = [(box(15.444, 17.504, 15.644, 18.504), z, z + 2.20)] + [(g, z, z + 2.20) for g in F.LIFTS]; holes = holes + [(mg(g), a, b) for g, a, b in holes]; X.D = {**getattr(X, "D", {}), k: D}
        extra = [(g, z, z + 2.20) for g, _ in D if not any(g.intersects(h[0]) for h in holes)]; under = top - SLAB; full = join(W, *[g for g, _ in D if twog(TOWER).buffer(.01).contains(g)])          # over the doors of the towers the wall runs on
        if k == "b2": m = P.openings(W, z, under, holes + extra); free = [q for q in S.polys(W - fl.buffer(.003) - twog(TOWER)) if q.area > 2e-3]; m = m + S.prism(unary_union(free), under - .001, top) + F.band(full, under, top)
        else:                                                                                       # walls end under the sloping roof, light well windows are cut out
            bands = [(g, B1, B1 + 2.68) for g in ()]; m = P.openings(W, z, under, holes + extra); body = unary_union([BODY, twog(TOWER), box(20.244, 16.954, 29.944, 21.254)]); inn = m ^ S.prism(body, z - 1, 1); out = (m - S.prism(body, z - 1, 1)) ^ cap; m = inn + out
            wn = [window_of(o) for o, _ in wells]; m = m - S.union([S.prism(o.buffer(.006, join_style=2), -1.50 if o.centroid.y > 20 else -2.60, 1) for o, *_ in wn])
            m = m + F.band(full, under, G0)
        add("walls and columns", m, z, "wall"); kinds = [(g, q) for g, q in D]; add("doors", P.doors(kinds, z, 2.20, fields=((.10, .95), (1.08, 2.02))), z, "door"); F.tower_parts(w, X, z, None, ST[z])
    # ---- glass of the first basement: hall to the store (drawn as glass on the plan), stair halls to the store
    zs = [32.024 + .29 * k for k in range(13)] + [36.414 + .29 * k for k in range(12)]; low = [(30.174, B1), (32.024, B1)] + [p for i, y in enumerate(zs) for p in ((y, B1 + .16 * i), (y, B1 + .16 * (i + 1)))]; low = [p for p in low if p[1] < -.45]
    side = Polygon([(low[-1][0], -SLAB), (30.174, -SLAB)] + low); add("glass walls to the store", F.both(S.upright(side, (0, 1), 20.294, 20.344) + S.prism(box(18.594, 30.174, 20.344, 30.224), B1, -SLAB)) + S.prism(box(18.694, 27.004, 31.544, 27.104), B1, -SLAB), B1, "glass")
    # ---- light wells: floor -1.50, concrete 25 cm, rim 20 cm at the garden, grating
    from projects.real12.ground import Z
    for i, (o, r) in enumerate(wells):
        deep = -1.50 if o.centroid.y > 20 else -2.60; zt = max(Z(*p) for p in np.asarray(o.exterior.coords)) + .10; c, inn = window_of(o); ow = unary_union([f for f in b1 if o.buffer(.12).contains(f) and not X.out2.buffer(.01).contains(f.representative_point())]); hole = o - X.out2 - ow
        m = S.prism(o - X.out2, deep - THIN, deep) + S.prism(ow, deep - THIN, zt - .35) + S.prism(o - r, zt - .36, zt); rr = r - X.out2.buffer(.02); x0, y0, x1, y1 = rr.bounds
        bars = S.union([S.prism(LineString([(x0 - .3, y), (x1 + .3, y)]).buffer(.012, cap_style=2) & rr, zt - .04, zt - .005) for y in np.arange(y0 + .10, y1, .12)]); w.add(f"light well {i + 1}", m + bars, storey="garden", kind="wall", inferred=("floor -1.50 is written; " if deep == -1.5 else "written floor -1.50 lies above the ceiling of the basement here, taken: -2.60; ") + "rim 10 cm over the garden and the grating are mine")
        n = 4 if y1 - y0 < 8 else 8; L = c.bounds[3] - c.bounds[1]; west = o.centroid.x < MX; xm = 3.15 if west else None; f, t = P.casement(L, deep, H0(c) + .30, [("o", 1)] * n, frame=.05, sash=.03)
        p, q = ((3.15, c.bounds[3]), (3.15, c.bounds[1])) if west else slant(c); f, t = P.set_in(p, q, f, t, depth=.05); add("window frames", f ^ S.prism(c.buffer(.05), -5, 5) ^ cap, B1, "frame"); add("glass", t ^ cap, B1, "glass")
    # ---- car lift: posts and beams along the drawn double line, platform at the drive
    e = LIFT - box(42.403, 6.456, 46.403, 12.356); posts = [box(a, b, a + .15, b + .15) for a in (LIFT.bounds[0] - .05, LIFT.bounds[2] - .10) for b in (LIFT.bounds[1] - .05, LIFT.bounds[3] - .10)]
    add("frame of the car lift", S.prism(unary_union(posts), B2, -1.75) + S.prism(e & X.out2.buffer(-.26), B1 - SLAB - .15, B1 - SLAB) + S.prism(e & X.out2.buffer(-.26), B2, B2 + .05), B2, "frame", "the plans draw only a double line and the size 400 x 600; posts, beams and platform are mine")
    # ---- cabins and basins are furniture; parking bays carry no lines


def H0(c):
    """underside of the roof beside a light well (lowest place along the window)"""
    return min(roof_top(x, y) for x, y in np.asarray(c.exterior.coords)) - SLAB


def slant(c):
    q = np.asarray(c.minimum_rotated_rectangle.exterior.coords)[:4]; e = [np.linalg.norm(q[(k + 1) % 4] - q[k]) for k in range(4)]; k = int(np.argmin(e[:2])); a, b = (q[k] + q[k + 1]) / 2, (q[(k + 2) % 4] + q[(k + 3) % 4]) / 2
    return (a, b) if a[1] < b[1] else (b, a)


def wells_of(b1, g):
    """light wells: outer and inner rim from the ground plan"""
    o = [g.poly(h) for h in ("3CC10", "3CC11", "3CC12", "3CC13", "3CC14")]; i = [g.poly(h) for h in ("3CC0D", "3CC0E", "3CC0F", "3CC0B", "3CC0C")]
    return list(zip(o, i))


def window_of(o):
    """the opening in the basement wall behind a light well, between the drawn columns -> (outline, None)"""
    x0, y0, x1, y1 = o.bounds; key = round((y0 + y1) / 2)
    if x1 < 10: a, b = {42: (39.604, 45.004), 30: (27.704, 33.004), 11: (5.579, 16.404)}[min((42, 30, 11), key=lambda k: abs(k - key))]; return box(2.994, a, 3.254, b), None
    l = [[(46.989, 27.708), (47.097, 33.007)], [(47.189, 27.704), (47.297, 33.003)]] if key < 36 else [[(47.233, 39.608), (47.339, 44.958)], [(47.432, 39.604), (47.539, 44.954)]]          # lines 44D37, 46231, 46232 of the plan
    n = np.array([.03, -.0006]); return Polygon([np.array(l[0][0]) - n, np.array(l[1][0]) + n, np.array(l[1][1]) + n, np.array(l[0][1]) - n]), None
