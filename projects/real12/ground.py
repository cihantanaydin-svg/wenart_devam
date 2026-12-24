"""real12: the plot. Finished levels are written: north +-0.00, foot of the steps -0.90, south edge -1.40; side gardens fall 3 %, the drive 5 %. Kerbs, paths, beds and light wells are the lines
of the ground floor plan (which is the site plan); outside the plot the ground is the survey (block *_plankote)"""
import re
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, split, unary_union
from clay import parts as P, solid as S
from clay.sheet import caps, noded

DEEP, KERB, SOIL = -12.0, .12, .04
LIMIT = box(-14, -15, 65, 81)
MX = 25.094
prec = lambda g: shapely.set_precision(g, 1e-4)
front = lambda y: float(np.interp(y, [5.60, 15.454], [-1.40, -.90]))                       # written: -1.40 at the drive, -0.90 at the foot of the steps
side = lambda y: float(np.interp(y, [5.10, 52.604], [-1.40, 0.0]))                         # both ends of the slope sign on the plan, 3 % (facades)


def Z(x, y):
    """finished level of the plot (the south face of the towers, y = 16.954, still belongs to the front)"""
    d = min(x, 2 * MX - x); t = float(np.clip((d - 7.394) / 3.0, 0, 1)) if y < 16.96 else 0.0; t = t * t * (3 - 2 * t); return side(y) * (1 - t) + front(y) * t


def roof_top(x, y):
    """top of the basement roof under garden, drive and forecourt: in front of the towers the line of section A-A, elsewhere 10 cm under the garden"""
    d = min(x, 2 * MX - x); z = Z(x, y)
    if y > 52.4: return z - .05
    t = float(np.clip((d - 7.394) / 3.0, 0, 1)) if y < 16.96 else 0.0; aa = float(np.interp(y, [5.463, 16.913], [-1.40, -.90])); return min((z - .10) * (1 - t) + aa * t, z - .008)


def survey(bl):
    """existing ground from the survey marks: a smooth level by y, tilted by x"""
    s = bl["survey"]; q = [(*s.pts(e)[0], float(e.text.replace(",", "."))) for e in s.ents(kind="text") if re.fullmatch(r"-?\d[.,]\d\d", e.text.strip()) and e.text.strip() != "-0.70" and abs(float(e.text.replace(",", "."))) < .8 or e.kind == "text" and re.fullmatch(r"-[01][.,]\d\d", e.text.strip()) and e.text.strip() != "-0.70"]
    q = np.array([p for p in q if p[2] < .5]); ys = np.arange(-15, 82, 4.0); w = lambda y: np.exp(-((q[:, 1] - y) / 4.0) ** 2) + 1e-12; z = [float((q[:, 2] * w(np.clip(y, 0, 72))).sum() / w(np.clip(y, 0, 72)).sum()) for y in ys]; return lambda x, y: float(np.interp(y, ys, z))


def build(w, bl, X):
    s = bl["ground"]; q = lambda h: s.pts(h); add = lambda n, m, kind="ground", why="", st="land": w.add(n, m, storey=st, kind=kind, inferred=why); tin = lambda g, f, st=1.6: S.tin(prec(g), f, DEEP, step=st); out = survey(bl); X.out = out
    plot = Polygon(q("3BE60")[:-1]) if False else Polygon([(0, 0), (0, 65.077), (50.888, 62.056), (49.648, 1.182)])
    ls = [LineString(s.curve(e)) for e in s.ents(layer="vaziyet-01_sgh", color=33, kind=["line", "poly", "arc"]) if e.handle not in ("3CC69", "3CC75", "3CC79", "3CC7A", "3CC78", "3CBFC")]
    ls += [LineString(s.pts(e)) for e in s.ents(layer="arsasiniri_sgh", kind="poly") if len(e.pts) == 7]; ls += [LineString(q("3C897"))]; ls = noded(ls, .012); fs = [f for f in polygonize(unary_union(noded(ls + caps(ls, .26, .012), .012))) if f.area > .01]; X.faces = fs
    slim = [f for f in fs if 2 * f.area / f.length < .30]; kerb = unary_union([f.buffer(1e-3) for f in slim]) & plot; wide = [f for f in fs if f not in slim]
    gw = prec(plot & box(-1, -1, .2, 70)); ge = prec((plot - shapely.affinity.translate(plot, -.20, 0)) & LineString([(49.648, 1.182), (50.888, 62.056)]).buffer(.25)); walls = unary_union([gw, ge]); kerb = prec(S.clean(kerb - walls.buffer(1e-3)))
    house = [f for f in X.houses]; ho = unary_union([box(*unary_union([f for f in house if (f.centroid.x < MX) == west]).bounds) for west in (True, False)]); X.ho = ho
    from projects.real12.floors import BODY, TOWER, span, twog
    from projects.real12.low import LIFT, PIT, RAFT
    from projects.real12.floors import B2
    bld = unary_union([BODY, twog(TOWER), box(20.244, 16.954, 29.944, 21.254)]); lift = box(42.403, 6.456, 46.403, 12.356); well = unary_union([o for o, _ in X.wells]); steps_ = box(20.244, 15.454, 28.644, 16.954); ramp = box(28.744, 10.404, 29.944, 19.804); rk = box(28.644, 10.404, 28.744, 19.804) | box(28.244, 19.704, 28.744, 19.804); re_ = box(29.944, 10.404, 30.044, 16.954)
    beds = unary_union([f for f in wide if f.area > 20 and any(f.contains(Point(p)) for p in ((4, 30), (4, 60), (46, 20), (46, 58), (12, 8), (36, 8), (25, 62.8), (48.5, 4)))]); beds = prec(beds - unary_union([bld, ho, well, walls]).buffer(1e-3) - kerb)
    pave = prec(S.clean(plot - beds - unary_union([bld, ho, well, walls, kerb, lift, steps_, ramp, rk, re_])))
    # ---- earth: everything of the basement is cut out
    E = S.tin(X.out2, lambda x, y: roof_top(x, y), B2 - RAFT, step=1.6); R = S.union([p.solid for p in w.parts if p.name == "raft"]); dig = S.union([E, R, S.union([S.prism(o, (-1.50 if o.centroid.y > 20 else -2.60) - .15, 9) for o, _ in X.wells]), S.prism(ramp | rk, -1.25 - .32, 9), S.prism(LIFT & X.out2, B2 - RAFT, 9), S.prism(bld, B2 - RAFT, 9)])
    dig = dig + S.prism(ho, -.60, 9) + S.prism(unary_union(list(X.esc.values())).buffer(.25, join_style=2) & ho, B2 - RAFT, 9); under = prec(S.clean(unary_union([kerb, walls, rk, re_, steps_, ho, well - X.out2]) & plot))
    add("earth under kerbs, walls and steps", tin(under, lambda x, y: Z(x, y) - .35) - dig, "ground"); soil = lambda x, y: Z(x, y) + SOIL; line = LineString(q("3CBFC")); c = np.array(line.coords); u = (c[-1] - c[0]) / np.linalg.norm(c[-1] - c[0]) * .20; cutter = LineString([c[0] - u, *c[1:-1], c[-1] + u]); far = unary_union([f for g in S.polys(pave) for f in split(g, cutter).geoms if f.representative_point().y > c[:, 1].min() and f.centroid.y > 57.5 and 10 < f.centroid.x < 40]).buffer(1e-4); add("beds", tin(beds, soil) - dig, "ground"); add("paths, drive and forecourt", tin(pave - far, Z) - dig, "paving"); add("forecourt at the road", tin(pave & far, Z) - dig, "paving"); add("kerbs", S.tin(kerb, lambda x, y: Z(x, y) + KERB, -2.4, step=1.6) - dig, "wall", "double lines on the plan; 12 cm high", "garden")
    add("earth under the building", S.prism(prec(S.clean(plot - under - beds - pave)), DEEP, B2 - RAFT) - R - S.prism(twog(box(17.844, 16.954, 20.244, 21.254)), PIT, 0), "ground")
    # ---- garden walls west and east: 1.00 over the ground (south facade, detail sheet), coping 10 cm wider and 11.5 cm high
    top = lambda x, y: side(y) + 1.0; cap = prec(LineString([(.1, .1), (.1, 64.95)]).buffer(.15, cap_style=2) | LineString([(49.55, 1.30), (50.784, 61.95)]).buffer(.15, cap_style=2))
    m = S.tin(walls, lambda x, y: top(x, y) - .11, -3.0, step=1.6) + (S.tin(cap, top, -3, step=1.6) - S.tin(cap.buffer(.02), lambda x, y: top(x, y) - .115, -4, step=1.6)); add("garden walls", m - dig, "wall", "", "garden")
    # ---- entrance: six steps of 15 cm, ramp beside them, low walls of the ramp
    tr = [box(20.244, 15.454 + .30 * k, 28.644, 15.754 + .30 * k) for k in range(5)]; add("entrance steps", S.steps(tr, -.90, .15, base=-1.30), "stair", "", "garden")
    e0, e1 = span(s, "3BDD3", 1); lo = min(Z(41.3, e0 - .2), Z(43, e0 - .2)); n = int(np.ceil(-lo / .175)); r = -lo / n; land = box(41.194, e0 - .15, 42.294, e1 + .15); add("steps at the east door", S.prism(land, lo - .3, 0) + S.union([S.prism(box(42.294 + .30 * k, e0 - .15, 42.594 + .30 * k, e1 + .15), lo - .3, -r * (k + 1)) for k in range(n - 1)]), "stair", "the east door of office 2 stands about 70 cm over the garden; no sheet draws how one gets down: landing and steps are mine", "garden")
    zr = lambda x, y: float(np.interp(y, [10.404, 19.804], [front(10.404), 0.0])); add("ramp", S.tin(ramp, zr, -1.25, step=1.0), "paving", "", "garden"); add("walls of the ramp", S.tin(box(28.644, 10.404, 28.744, 19.804) | re_, lambda x, y: zr(x, y) + .40, -1.25, step=1.0) + S.prism(box(28.244, 19.704, 28.644, 19.804), 0, .40), "wall", "", "garden")
    add("platform of the car lift", S.prism(box(42.413, 6.356, 46.393, 12.346), -1.52, side(6.456)), "paving", "level with the drive at its south edge", "garden")
    houses(w, bl, X, house, ho)
    # ---- outside: survey levels, pavements 3 m wide along both roads (line of the plan), roads
    n = [s.pts(e) for e in s.ents(layer="gor-2_sgh", kind="line") if len(e.pts) == 2 and np.ptp(s.pts(e)[:, 0]) > 15]; nl = max((p for p in n if p[0, 1] > 60), key=lambda p: np.ptp(p[:, 0])); sl = min(n, key=lambda p: p[:, 1].mean()); ext = lambda p, k=90: [tuple(p[0] - (p[1] - p[0]) / np.linalg.norm(p[1] - p[0]) * k), tuple(p[1] + (p[1] - p[0]) / np.linalg.norm(p[1] - p[0]) * k)]
    a, b = ext(nl); north = LIMIT & Polygon([a, b, (b[0], 200), (a[0], 200)]); a, b = ext(sl); south = LIMIT & Polygon([a, b, (b[0], -200), (a[0], -200)])
    bn, bs = ext(np.array([(0, 65.077), (50.888, 62.056)])), ext(np.array([(0, 0), (49.648, 1.182)])); pn = LIMIT & Polygon([*bn, (bn[1][0], 200), (bn[0][0], 200)]) - north; ps = LIMIT & Polygon([*bs, (bs[1][0], -200), (bs[0][0], -200)]) - south; nb = LIMIT - north - south - pn - ps - plot
    lvl = lambda x, y: out(x, y); near = lambda x, y: (lambda d, z: z + (Z(np.clip(x, 0, 50.8), np.clip(y, 0, 65)) - z) * float(np.clip(1 - d / 2.8, 0, 1)))(plot.distance(Point(x, y)), out(x, y))
    add("pavements", S.tin(prec(pn | ps), near, DEEP, step=1.6), "paving", "3 m wide as drawn; level with the plot at the border"); add("roads", S.tin(prec(north | south), lambda x, y: out(x, y) - .10, DEEP, step=3.0), "ground", "survey level; kerb 10 cm"); add("neighbour plots", S.tin(prec(nb), lvl, DEEP, step=2.4), "ground", "existing ground of the survey; nothing is drawn there")
    G = S.union([p.solid for p in w.parts if p.group == "site" and p.storey == "garden" and p.kind in ("wall", "stair", "paving")])
    for p in w.parts:
        if p.group == "site" and p.storey == "land": p.solid = p.solid - G
    X.update = dict(plot=plot, beds=beds)


def houses(w, bl, X, faces, ho):
    """the two small houses over the escape stairs: walls and doors from the plan; no sheet shows their height"""
    s = bl["ground"]; H = 2.60; D = [(g, q) for g, q in X.doors("ground") if ho.buffer(.1).intersects(g)]; why = "outline and door 100/220 are drawn; the height (2.60 clear) is mine"; m = P.openings(unary_union(faces), 0, H, [(g, 0, 2.20) for g, _ in D]); base = S.prism(ho, -.60, 0) - S.prism(unary_union([g.buffer(.03) for g in X.esc.values()]), -1, 1)
    w.add("walls of the escape houses", m + base, "building", "2 ground floor", "wall", why); roof = unary_union([p.buffer(.15, join_style=2) for p in S.polys(ho)]); w.add("roofs of the escape houses", S.prism(roof, H, H + .20), "building", "2 ground floor", "roof", why); w.add("doors of the escape houses", P.doors(D, 0, 2.20, fields=((.10, .95), (1.08, 2.02))), "building", "2 ground floor", "door")
    for k, e in X.esc.items():
        y0 = 53.106 if k else 50.726; w.add("floor of the escape house " + ("west" if k else "east"), S.prism(e & box(0, y0, 60, 60), -.15, 0), "building", "2 ground floor", "slab"); x0, x1 = e.bounds[0], e.bounds[2]
        w.add("floor in the escape stair " + ("west" if k else "east"), S.prism(e.buffer(-.012, join_style=2) & box(0, y0, 60, 60), -4.15, -4.0), "building", "1 first basement", "slab"); w.add("guard in the escape house " + ("west" if k else "east"), S.guard([(x0 + .02, y0 + .05), (x0 + 1.33, y0 + .05)], 0, h=.90, every=.7), "building", "2 ground floor", "guard")
