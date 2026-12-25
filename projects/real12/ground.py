"""real12: the plot. Finished levels are written: north +-0.00, foot of the steps -0.90, south edge -1.40; side gardens fall 3 %, the drive 5 %. Kerbs, paths, beds and light wells are the lines
of the ground floor plan (which is the site plan); outside the plot the ground is the survey (block *_plankote)"""
import re
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, split, unary_union
from clay import parts as P, solid as S
from clay.sheet import caps, noded

DEEP, KERB, PAVE, LAWN = -12.0, .12, .12, -.015                                           # paving 12 cm thick, the lawn 1.5 cm lower than the paving beside it
LIMIT = box(-14, -15, 65, 81)
MX = 25.094
prec = lambda g: shapely.set_precision(g, 1e-4)
front = lambda y: float(np.interp(y, [5.60, 15.454], [-1.40, -.90]))                       # written: -1.40 at the drive, -0.90 at the foot of the steps
side = lambda y: float(np.interp(y, [5.10, 52.604], [-1.40, 0.0]))                         # both ends of the slope sign on the plan, 3 % (facades)

EDGE = 8.394                                                                               # outer face of the towers: from here inwards the level goes over from the side gardens to the front


def lay(g, f, base=None):
    """the solid under a height f(x, y); all surfaces of the plot are cut along the same lines, where its slope changes, so two areas side by side meet at one height"""
    xs = [EDGE + .5 * k for k in range(7)]; xs = [-1e3, *xs, *[2 * MX - x for x in xs[::-1]], 1e3]; ys = [-1e3, 5.10, 5.463, 5.60, 10.404, 15.454, 16.913, 16.96, 52.4, 52.604, 1e3]
    return S.union([S.tin(c, f, DEEP if base is None else base) for q in S.polys(prec(g)) for a, b in zip(xs[:-1], xs[1:]) if b > q.bounds[0] and a < q.bounds[2] for c_, d_ in zip(ys[:-1], ys[1:]) if d_ > q.bounds[1] and c_ < q.bounds[3] for c in S.polys(q & box(a, c_, b, d_)) if c.area > 1e-7])


def Z(x, y):
    """finished level of the plot (the south face of the towers, y = 16.954, still belongs to the front)"""
    d = min(x, 2 * MX - x); t = float(np.clip((d - EDGE) / 3.0, 0, 1)) if y < 16.96 else 0.0; t = t * t * (3 - 2 * t); return side(y) * (1 - t) + front(y) * t


def roof_top(x, y):
    """top of the basement roof under garden, drive and forecourt: in front of the towers the line of section A-A, elsewhere 10 cm under the garden"""
    d = min(x, 2 * MX - x); z = Z(x, y)
    if y > 52.4: return z - .05
    t = float(np.clip((d - EDGE) / 3.0, 0, 1)) if y < 16.96 else 0.0; aa = float(np.interp(y, [5.463, 16.913], [-1.40, -.90])); return min((z - .10) * (1 - t) + aa * t, z - .03)


def survey(bl):
    """existing ground from the survey marks: a smooth level by y, tilted by x"""
    s = bl["survey"]; q = [(*s.pts(e)[0], float(e.text.replace(",", "."))) for e in s.ents(kind="text") if re.fullmatch(r"-?\d[.,]\d\d", e.text.strip()) and e.text.strip() != "-0.70" and abs(float(e.text.replace(",", "."))) < .8 or e.kind == "text" and re.fullmatch(r"-[01][.,]\d\d", e.text.strip()) and e.text.strip() != "-0.70"]
    q = np.array([p for p in q if p[2] < .5]); ys = np.arange(-15, 82, 4.0); w = lambda y: np.exp(-((q[:, 1] - y) / 4.0) ** 2) + 1e-12; z = [float((q[:, 2] * w(np.clip(y, 0, 72))).sum() / w(np.clip(y, 0, 72)).sum()) for y in ys]; return lambda x, y: float(np.interp(y, ys, z))


def build(w, bl, X):
    s = bl["ground"]; q = lambda h: s.pts(h); add = lambda n, m, kind="ground", why="", st="land": w.add(n, m, storey=st, kind=kind, inferred=why); tin = lay
    def layer(n, m, dig, why=""):
        """paving 12 cm thick, earth under it"""
        low = m.translate((0, 0, -PAVE)) ^ S.prism(box(-99, -99, 199, 199), DEEP, 50); add(n, m - low - dig, "paving", why); add("earth under the " + n, low - dig, "ground")
    out = survey(bl); X.out = out
    plot = Polygon(q("3BE60")[:-1]) if False else Polygon([(0, 0), (0, 65.077), (50.888, 62.056), (49.648, 1.182)])
    ls = [LineString(s.curve(e)) for e in s.ents(layer="vaziyet-01_sgh", color=33, kind=["line", "poly", "arc"]) if e.handle not in ("3CC69", "3CC75", "3CC79", "3CC7A", "3CC78", "3CBFC")]
    ls += [LineString(s.pts(e)) for e in s.ents(layer="arsasiniri_sgh", kind="poly") if len(e.pts) == 7]; ls += [LineString(q("3C897"))]; ls = noded(ls, .012); fs = [f for f in polygonize(unary_union(noded(ls + caps(ls, .26, .012), .012))) if f.area > .01]; X.faces = fs
    slim = [f for f in fs if 2 * f.area / f.length < .30]; kerb = unary_union([f.buffer(1e-3) for f in slim]) & plot; wide = [f for f in fs if f not in slim]
    gw = prec(plot & box(-1, -1, .2, 70)); ge = prec((plot - shapely.affinity.translate(plot, -.20, 0)) & LineString([(49.648, 1.182), (50.888, 62.056)]).buffer(.25)); walls = unary_union([gw, ge]); kerb = prec(S.clean(kerb - walls.buffer(1e-3)))
    house = [f for f in X.houses]; ho = unary_union([box(*unary_union([f for f in house if (f.centroid.x < MX) == west]).bounds) for west in (True, False)]); X.ho = ho
    from projects.real12.core import slope_rail
    from projects.real12.floors import BODY, THIN, TOWER, span, twog
    from projects.real12.low import FRONT, PIT, PLATE, RAFT, floor_of
    from projects.real12.floors import B2
    bld = unary_union([BODY, twog(TOWER), box(20.244, 16.954, 29.944, 21.254)]); lift = PLATE; well = unary_union([o for o, _ in X.wells]); steps_ = box(20.244, 15.454, 28.644, 16.954); ramp = box(28.744, 10.404, 29.944, 19.804); rk = box(28.644, 10.404, 28.744, 19.804) | box(28.244, 19.704, 28.744, 19.804); re_ = box(29.944, 10.404, 30.044, 16.954)
    beds = unary_union([f for f in wide if f.area > 20 and any(f.contains(Point(p)) for p in ((4, 30), (4, 60), (46, 20), (46, 58), (12, 8), (36, 8), (25, 62.8), (48.5, 4)))]); beds = prec(beds - unary_union([bld, ho, well, walls]).buffer(1e-3) - kerb)
    pave = prec(S.clean(plot - beds - unary_union([bld, ho, well, walls, kerb, lift, steps_, ramp, rk, re_])))
    # ---- earth: everything of the basement is cut out
    E = lay(X.out2, roof_top, B2 - RAFT); R = S.union([p.solid for p in w.parts if p.name == "raft"]); dig = S.union([E, R, S.union([S.prism(o, floor_of(o) - THIN, 9) for o, _ in X.wells]), S.prism(ramp | rk, -1.25 - .32, 9), S.prism(PLATE, B2 - RAFT, 9), S.prism(bld, B2 - RAFT, 9)])
    dig = dig + S.prism(ho, -.60, 9) + S.prism(unary_union(list(X.esc.values())).buffer(.25, join_style=2) & ho, B2 - RAFT, 9); under = prec(S.clean(unary_union([kerb, walls, rk, re_, steps_, ho, well - X.out2]) & plot))
    add("earth under kerbs, walls and steps", tin(under, lambda x, y: Z(x, y) - .35) - dig - S.prism(walls.buffer(.006, join_style=2), -3.0, 5), "ground"); line = LineString(q("3CBFC")); c = np.array(line.coords); u = (c[-1] - c[0]) / np.linalg.norm(c[-1] - c[0]) * .20; cutter = LineString([c[0] - u, *c[1:-1], c[-1] + u]); far = unary_union([f for g in S.polys(pave) for f in split(g, cutter).geoms if f.representative_point().y > c[:, 1].min() and f.centroid.y > 57.5 and 10 < f.centroid.x < 40]).buffer(1e-4); add("beds", tin(beds, lambda x, y: Z(x, y) + LAWN) - dig, "ground"); layer("paths, drive and forecourt", tin(pave - far, Z), dig); layer("forecourt at the road", tin(pave & far, Z), dig); add("kerbs", lay(kerb, lambda x, y: Z(x, y) + KERB, -2.4) - dig, "wall", "double lines on the plan; 12 cm high", "garden")
    add("earth under the building", S.prism(prec(S.clean(plot - under - beds - pave)), DEEP, B2 - RAFT) - R - S.prism(twog(box(17.844, 16.954, 20.244, 21.254)), PIT, 0), "ground")
    # ---- garden walls west and east: 1.00 over the ground (south facade, detail sheet), coping 10 cm wider and 11.5 cm high
    top = lambda x, y: side(y) + 1.0; cap = prec(walls.buffer(.05, join_style=2) & Polygon([(-1, -.0238), (51, 1.2142), (51, 62.0494), (-1, 65.1364)]))          # 5 cm wider on both sides, as long as the wall
    m = S.tin(walls, lambda x, y: top(x, y) - .11, -3.0, step=1.6) + (S.tin(cap, top, -3, step=1.6) - S.tin(cap.buffer(.02), lambda x, y: top(x, y) - .115, -4, step=1.6)); add("garden walls", m - dig, "wall", "", "garden")
    # ---- entrance: six steps of 15 cm, ramp beside them, low walls of the ramp
    tr = [box(20.244, 15.454 + .30 * k, 28.644, 15.754 + .30 * k) for k in range(5)]; add("entrance steps", S.steps(tr, -.90, .15, base=-1.30), "stair", "", "garden")
    e0, e1 = span(s, "3BDD3", 1); lo = min(Z(41.3, e0 - .2), Z(43, e0 - .2)); n = int(np.ceil(-lo / .175)); r = -lo / n; land = box(41.194, e0 - .15, 42.294, e1 + .15); add("steps at the east door", S.prism(land, lo - .3, 0) + S.union([S.prism(box(42.294 + .30 * k, e0 - .15, 42.594 + .30 * k, e1 + .15), lo - .3, -r * (k + 1)) for k in range(n - 1)]), "stair", "the east door of office 2 stands about 70 cm over the garden; no sheet draws how one gets down: landing and steps are mine", "garden")
    G_ = lambda y: S.guard([(41.244, y), (42.274, y)], 0, h=.90, every=1.0) + slope_rail([(42.294, y, 0), (42.294 + .30 * (n - 1), y, -r * (n - 1))], h=.90); add("railings at the east door", G_(e0 - .12) + G_(e1 + .12), "guard", "as the steps", "garden")
    # the ramp: on the basement roof as far as the tower, then a slab of its own as thick as the floor (section B-B: nothing hangs under it)
    zr = lambda x, y: float(np.interp(y, [10.404, 19.804], [front(10.404), 0.0])); yard, hall = box(20, 10, 31, FRONT), box(20, FRONT, 31, 21); under_ = S.tin(box(28.0, FRONT - .001, 30.2, 19.9), lambda x, y: zr(x, y) - THIN, -3, step=1.0)
    add("ramp", S.tin(ramp & yard, zr, -1.25, step=1.0) + (S.tin(ramp & hall, zr, -2, step=1.0) - under_), "paving", "", "garden"); wl = box(28.644, 10.404, 28.744, 19.804); top_ = lambda x, y: zr(x, y) + .40          # both walls 40 cm over the ramp; the south facade draws both tops at +0.40, the east wall meets the tower 2.85 m before
    add("walls of the ramp", S.tin(wl & yard, lambda x, y: zr(x, y) + .40, -1.25, step=1.0) + (S.tin(wl & hall, lambda x, y: zr(x, y) + .40, -2, step=1.0) - under_) + S.tin(re_, top_, -1.25, step=1.0) + S.prism(box(28.244, 19.704, 28.644, 19.804), 0, .40), "wall", "", "garden")
    add("platform of the car lift", S.prism(PLATE.buffer(-.003, join_style=2), -1.52, side(6.456)), "paving", "level with the drive at its south edge", "garden")
    houses(w, bl, X, house, ho)
    # ---- outside: survey levels, pavements 3 m wide along both roads (line of the plan), roads
    n = [s.pts(e) for e in s.ents(layer="gor-2_sgh", kind="line") if len(e.pts) == 2 and np.ptp(s.pts(e)[:, 0]) > 15]; nl = max((p for p in n if p[0, 1] > 60), key=lambda p: np.ptp(p[:, 0])); sl = min(n, key=lambda p: p[:, 1].mean()); ext = lambda p, k=90: [tuple(p[0] - (p[1] - p[0]) / np.linalg.norm(p[1] - p[0]) * k), tuple(p[1] + (p[1] - p[0]) / np.linalg.norm(p[1] - p[0]) * k)]
    a, b = ext(nl); north = LIMIT & Polygon([a, b, (b[0], 200), (a[0], 200)]); a, b = ext(sl); south = LIMIT & Polygon([a, b, (b[0], -200), (a[0], -200)])
    bn, bs = ext(np.array([(0, 65.077), (50.888, 62.056)])), ext(np.array([(0, 0), (49.648, 1.182)])); pn = LIMIT & Polygon([*bn, (bn[1][0], 200), (bn[0][0], 200)]) - north; ps = LIMIT & Polygon([*bs, (bs[1][0], -200), (bs[0][0], -200)]) - south; nb = LIMIT - north - south - pn - ps - plot
    lvl = lambda x, y: out(x, y); near = lambda x, y: (lambda d, z: z + (Z(np.clip(x, 0, 50.8), np.clip(y, 0, 65)) - z) * float(np.clip(1 - d / 2.8, 0, 1)))(plot.distance(Point(x, y)), out(x, y))
    # cars cross the pavement to the forecourt and to the car lift: there it falls to 2 cm over the road
    edge = [LineString([(0, 65.077), (50.888, 62.056)]), LineString([(0, 0), (49.648, 1.182)])]; low_ = []
    for k, (e, pv) in enumerate(zip(edge, (pn, ps))):
        o, u = np.array(e.coords[0]), np.array(e.coords[1]); u = (u - o) / np.linalg.norm(u - o)
        for g in getattr(e.buffer(.02) & pave, "geoms", [e.buffer(.02) & pave]):
            t = (np.array(g.exterior.coords) - o) @ u; a, b = t.min(), t.max()
            if b - a < 2: continue          # openings between the kerbs; in the south the court in front of the entrance too: the only way to the ramp without a step
            v = np.array([-u[1], u[0]]) * (1 if k == 0 else -1); low_.append((k, Polygon([o + u * (a + .3) - v * .05, o + u * (b - .3) - v * .05, o + u * (b - .3) + v * 9, o + u * (a + .3) + v * 9]) & pv))
    drop = lambda k: lambda x, y: near(x, y) - (near(x, y) - (out(x, y) - .08)) * min(1.0, edge[k].distance(Point(x, y)) / 2.9); cross = unary_union([g for _, g in low_])
    none = S.prism(box(0, 0, 1, 1), -50, -49); layer("pavements", S.tin(prec((pn | ps) - cross), near, DEEP, step=1.6), none, "3 m wide as drawn; level with the plot at the border"); layer("pavement where cars cross", S.union([S.tin(prec(g), drop(k), DEEP, step=.8) for k, g in low_]), none, "lowered to 2 cm over the road; not drawn"); add("roads", S.tin(prec(north | south), lambda x, y: out(x, y) - .10, DEEP, step=3.0), "ground", "survey level; kerb 10 cm"); add("neighbour plots", S.tin(prec(nb), lvl, DEEP, step=2.4), "ground", "existing ground of the survey; nothing is drawn there")
    G = S.union([p.solid for p in w.parts if p.group == "site" and p.storey == "garden" and p.kind in ("wall", "stair", "paving")])
    for p in w.parts:
        if p.group == "site" and p.storey == "land": p.solid = p.solid - G
    X.update = dict(plot=plot, beds=beds)


def houses(w, bl, X, faces, ho):
    """the two small houses over the escape stairs: walls and doors from the plan; no sheet shows their height"""
    s = bl["ground"]; H = 2.60; D = [(g, q) for g, q in X.doors("ground") if ho.buffer(.1).intersects(g)]; why = "outline and door 100/220 are drawn; the height (2.60 clear) is mine"; m = P.openings(unary_union(faces), 0, H, [(g, 0, 2.20) for g, _ in D]); core = ho.buffer(-.05, join_style=2); base = S.prism(ho, -.60, 0) - S.prism(unary_union([g.buffer(.03) for g in X.esc.values()]) & core, -1, 1)          # the shaft of the east stair reaches 6 cm further than the house: its base stays closed outside
    w.add("walls of the escape houses", m + base, "building", "2 ground floor", "wall", why); roof = unary_union([p.buffer(.15, join_style=2) for p in S.polys(ho)]); w.add("roofs of the escape houses", S.prism(roof, H, H + .20), "building", "2 ground floor", "roof", why); w.add("doors of the escape houses", P.doors(D, 0, 2.20, fields=((.10, .95), (1.08, 2.02))), "building", "2 ground floor", "door")
    for k, e in X.esc.items():
        y0 = 53.106 if k else 50.726; w.add("floor of the escape house " + ("west" if k else "east"), S.prism(e & core & box(0, y0, 60, 60), -.15, 0), "building", "2 ground floor", "slab"); x0, x1 = e.bounds[0], e.bounds[2]
        w.add("floor in the escape stair " + ("west" if k else "east"), S.prism(e.buffer(-.012, join_style=2) & box(0, y0, 60, 60) & X.out2.buffer(-.1, join_style=2), -4.15, -4.0), "building", "1 first basement", "slab"); w.add("guard in the escape house " + ("west" if k else "east"), S.guard([(x0 + .02, y0 + .05), (x0 + 1.33, y0 + .05)], 0, h=.90, every=.7), "building", "2 ground floor", "guard")
