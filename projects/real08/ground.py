"""real08: the plot. Pavements and the yard of A and B are level at +-0.00, the yard of block C lies at -0.25 (written marks). Borders, kerbs, beds, bays, pool and roads
are the lines of the site plan; the ramp follows the car park plan (1:100, with dimensions)."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union, polygonize
from clay import parts as P, solid as S
from clay.sheet import noded
from projects.real08 import base as B
from projects.real08.block_c import YARD, LOW, PLACE

DEEP, KERB, SOIL, ROAD = -8.0, .12, .05, -.12                                       # kerbs, soil and road level are not written
LIMIT = box(-20, -29.5, 75, 74.8)
prec = lambda g: shapely.set_precision(g, 1e-4)


def build(w, sh, X):
    s = sh["site"]; q = lambda h: s.pts(h); add = lambda n, m, kind="ground", why="", st="land": w.add(n, m, storey=st, kind=kind, inferred=why)
    c = {h: q(h)[[0, -1]] for h in ("27252E", "27252F", "272530", "272531", "272532", "272535", "272536", "272537", "272540", "272534", "27253A")}
    plot = Polygon([c["27252E"][1], c["272530"][1], c["272530"][0], c["272531"][0], c["272532"][0], c["272535"][1], c["272536"][1], c["272536"][0], c["272537"][0]]); inner = plot.buffer(-.20, join_style=2)
    # ---- roads: the kerb lines cut the surroundings into roads and pavements
    ks = [LineString(s.curve(e)) for e in s.ents(layer="ARSA", color=40, kind=["line", "arc"]) if e.kind == "arc" or np.linalg.norm(np.ptp(s.pts(e), axis=0)) > 7]; ks = [l for l in ks if not plot.buffer(.3).contains(l) and l.distance(Point(63, 48)) > 9]
    fs = list(polygonize(unary_union(noded(ks + [LineString(LIMIT.exterior.coords)], .02)))); roads = unary_union([f for f in fs if f.contains(Point(20, -17)) or f.contains(Point(-14, 20)) or f.contains(Point(20, 62)) or f.contains(Point(-14, -17)) or f.contains(Point(66, 66.5))]); land = prec(LIMIT - roads - plot)
    bl = [LineString(s.pts(e)[[0, -1]]) for e in s.ents(layer="0", color=7, kind="line") if np.linalg.norm(np.ptp(s.pts(e), axis=0)) > 7]; bl = [l for l in bl if not inner.buffer(.1).contains(l)]        # borders of the neighbour plots: between them and the kerb lies the pavement
    ps = [f for f in polygonize(unary_union(noded(bl + ks + [LineString(LIMIT.exterior.coords), LineString(plot.exterior.coords)], .02))) if land.buffer(.05).contains(f)]; pave = prec(unary_union([f for f in ps if f.buffer(.03).intersection(roads.boundary).length > 8]) & land); land = prec(land - pave)
    # ---- what stands in the earth
    own, out, park = X["own"], X["out"], X["park"]; ramp_o = box(27.15, 22.15, 41.90, 25.40); ramp_i = box(27.15, 22.40, 41.90, 25.15); dig = lambda g, z0, z1=5: S.prism(g, z0, z1)
    house = S.union([dig(B.FULL, B.BAS - B.SLAB), dig(out, LOW - B.SLAB), dig(X["link"].buffer(.25, join_style=2), LOW - B.SLAB, YARD - .02), dig(park, LOW - B.SLAB), *[dig(g.buffer(.20, join_style=2), -1.75 - .01 if g.bounds[1] < 30 else LOW - B.SLAB) for g in X["wells"]], *[dig(g, -1.75) for g in X["pwells"]], *[dig(g, z - 1.50) for g, z in ((box(.10, 7.75, 1.75, 9.55), B.BAS), (B.mg(box(.10, 7.75, 1.75, 9.55)), B.BAS), (PLACE.geom(box(.10, 7.75, 1.75, 9.55)), LOW))]])
    pits = S.union([p.solid for p in w.parts if p.name == "raft"])
    # ---- the two levels of the plot
    cy = Polygon([(29, 32.76), (38.143, 32.76), (38.143, 35.40), (56.0, 35.40), (56.0, 27.0), (80, 27.0), (80, 80), (29, 80)]); path = box(X["wells"][0].bounds[0] - .20, 35.24, 50.08, 36.943) | box(48.18, 35.0, 50.08, 35.3)                  # line 272652, end of the car park roof, kerb 27254D; the landing in front of the house door lies level with path and door
    low = prec((plot & cy) - path); high = prec(plot - low); gate3 = box(45.63, 53.40, 50.63, 57); slope = prec(low & gate3); low = prec(low - slope); beds = []
    # ---- kerbs 20 cm wide (double lines), beds behind them
    k = {"west bed": [(-8.12, 19.0), (-1.68, 19.0)], "bed on the basement": [(31.07, 20.30), (40.85, 20.30), (40.85, -2.27), (46.32, -2.27), (46.32, -4.89)], "south bed": [(50.52, -4.89), (50.52, -2.27), (55.99, -2.27), (55.99, 32.76), (50.18, 32.76), (50.18, 35.24)], "bed west of C": [(48.08, 35.24), (48.08, 32.76), (30.42, 32.76)],
         "entrance of C": [(50.18, 35.24), (50.18, 36.943)], "bed east of C": [(38.78, 49.27), (38.78, 52.53), (58.02, 52.53), (58.02, 49.27)], "pool garden": [(59.58, 44.82), (63.45, 44.82), (63.45, 46.95), (67.39, 51.38)]}
    strip = lambda p: LineString(p).buffer(.10, cap_style=2, join_style=2); level = lambda g: YARD if low.contains(g.representative_point()) else 0.0
    kerbs = {n: strip(p) & plot for n, p in k.items()}; allk = unary_union(list(kerbs.values())); wall_o = plot - inner
    for n, g in kerbs.items():
        z = YARD if n in ("bed east of C", "pool garden") else 0.0; add("kerb " + n, S.prism(g - wall_o, (YARD if n == "bed west of C" else z) - .3, z + KERB), "wall", "double line on the site plan; 12 cm high", "garden")
    st = prec((inner - box(-20, -20, 80, 55.63)) & (box(36.14, 55, 45.63, 57) | box(50.63, 55, 58.27, 57))); add("narrow bed at the street wall", S.prism(st, YARD - .3, YARD + KERB), "wall", "one line beside the wall on the site plan; 12 cm high", "garden")
    foot = B.FULL | out | park; T_ = [box(-1.804, -1.80, 12.221, 19.10), box(26.33, -1.80, 40.354, 19.10)]; C_ = box(38.679, 35.243, 59.579, 49.268)
    bed = {"beds of A and B": prec(((inner & box(-9, -5, 40.75, 18.9)) - box(-1.9, -1.90, 40.75, 21)) | (inner & box(-9, -5, 46.22, -2.37)) - box(-1.9, -1.90, 40.75, 21)), "bed on the basement": box(31.08, 19.12, 40.75, 20.20), "south bed": prec((inner & (box(50.62, -4.89, 60, -2.37) | box(56.09, -5, 60, 27.9)))), "bed beside the path": prec((inner & (box(50.28, 32.86, 56.0, 35.24) | box(53.40, 35.23, 56.0, 35.40) | box(56.0, 32.80, 56.09, 35.40) | box(56.09, 27.9, 60, 32.86)))),
           "bed west of C": box(38.143, 32.86, 47.98, 35.24), "bed east of C": prec(box(38.88, 49.268, 57.92, 52.43)), "pool garden": prec((inner & Polygon([(56.0, 27.9), (68, 27.9), (68, 51.6), (67.32, 51.45), (63.35, 46.99), (63.35, 44.72), (59.60, 44.72), (59.60, 35.24), (56.0, 35.24)])) - box(56, 27.9, 60, 32.86))}
    allb = unary_union(list(bed.values())); tin = lambda g, z, top: S.prism(g, z, top)
    G = {"yard of A and B": (high - allb, 0.0, "paving"), "yard of block C": (low - allb, YARD, "paving"), "pavements": (pave, 0.0, "paving"), "neighbour plots": (land, 0.0, "ground")}
    gate = lambda x, y: -.10 * (1 - min(1.0, roads.distance(Point(x, y)) / .6)); drop = prec(roads.buffer(.6) & pave & unary_union([box(-20, 19.1, -8, 24.1), box(46.42, -30, 50.42, -5), box(45.63, 55, 50.63, 75)])); drop = unary_union([min(S.polys(drop & g), key=lambda f: f.distance(plot)) for g in (box(-20, 19, -8, 24.2), box(46.3, -30, 50.5, -5), box(45.5, 55, 50.7, 75))])
    G["pavements"] = (pave - drop, 0.0, "paving"); add("lowered pavement at the gates", S.tin(drop, gate, DEEP, step=.3), "paving", "the kerb is drawn as one line; cars need it lowered")
    for n, (g, z, kind) in G.items(): add(n, S.prism(prec(g), DEEP, z) - house, kind, "level with the pavement; nothing is drawn there" if n.startswith("neigh") else "")
    bed["pool garden"] = prec(bed["pool garden"] - bed["bed beside the path"].buffer(1e-3)); under = unary_union([park, B.FULL - (B.MAIN | B.WING)]) - unary_union([*X["pwells"], box(27, 22, 42.2, 25.5), *B.twog([box(-.10, 17.40, 1.60, 20.40)])]); fall = lambda x, y: SOIL + (float(np.interp(x, [53.5, 55.9], [0, YARD])) if y > 32.8 and x < 56 else float(np.interp(y, [28.0, 32.8], [0, YARD])))
    for n, g in bed.items():
        z = YARD if n in ("bed east of C", "pool garden") else 0.0; g = prec(g - allk - out); m = (S.tin(prec(g - park), fall, DEEP, step=.6) if n == "bed beside the path" else S.prism(g, DEEP, z + SOIL)) - house
        if not (g & under).is_empty: m = m + S.prism(prec(g & under), z, z + SOIL)                                          # on the roofs of car park and basement the same soil
        add("soil " + n, m, "ground", "planted on the site plan; soil 5 cm over the paving" + ("; it falls 25 cm to the garden of block C" if n == "bed beside the path" else ""))
    add("slope at the gate of block C", S.tin(slope, lambda x, y: float(np.interp(y, [53.40, 55.85], [YARD, 0.0])), DEEP, step=1.2) - house, "paving", "25 cm between pavement and yard; how they meet is not drawn"); add("roads", S.prism(prec(roads & LIMIT), DEEP, ROAD), "ground", "12 cm below the pavement; no level is written")
    # ---- ramp: 14.75 m long on both plans, from the yard down to the gate of the car park
    zr = lambda x, y: float(np.interp(x, [27.15, 41.90], [0.0, LOW])); add("ramp", S.tin(ramp_i, zr, LOW - .5, step=2.0), "paving", "", "ramp"); add("walls of the ramp", S.prism(box(27.15, 22.15, 41.90, 22.40) | box(27.15, 25.15, 41.90, 25.40), LOW - .4, .90) + S.prism(box(41.90, 22.15, 42.10, 25.40), 0, .90), "wall", "25 cm concrete on the car park plan; how high they rise over the yard (90 cm) is mine", "ramp")
    # ---- garden wall with the coping of the detail: 1.00 m high, 20 cm wide on the site plan
    g1, g2, g3 = box(-9, 19.1, -8, 24.1), box(46.42, -5.3, 50.42, -4.7), box(45.63, 55, 50.63, 57); cap = plot.buffer(.05, join_style=2) - plot.buffer(-.25, join_style=2); gates = unary_union([g1, g2, g3]); mid = plot.buffer(-.10, join_style=2).exterior
    zc = lambda x, y: 1.0 - .055 * float(np.clip((Point(x, y).distance(mid) - .08) / .07, 0, 1)); body = prec(wall_o - gates); flat = mid.buffer(.08, join_style=2); capg = prec(cap - gates)
    add("garden wall", S.prism(body, -.9, .83) + S.union([S.tin(p, zc, .83) for g in (capg & flat, capg - flat) for p in S.polys(prec(g)) if p.area > 1e-3]), "wall", "", "garden")
    for n, a, b in (("gate to the 10 m road", (-8.22, 19.1), (-8.12, 24.1)), ("gate to the 24 m road", (46.42, -5.0), (50.42, -5.0))): add(n, S.union([S.balustrade([a, tuple((np.array(a) + b) / 2 - (np.array(b) - a) * .002)], .05, rails=((.0, .05), (.80, .84), (.90, .95)), every=.12), S.balustrade([tuple((np.array(a) + b) / 2 + (np.array(b) - a) * .002), b], .05, rails=((.0, .05), (.80, .84), (.90, .95)), every=.12)]), "guard", "one line on the site plan (GİRİŞ); bars and height are mine", "garden")
    # ---- ornamental pool: two basins, rim 20 cm
    def basin(o, i, name, deep):
        o, i = (unary_union(list(polygonize(unary_union(noded([LineString(s.curve(h)) for h in hs] + ex, .012))))) for hs, ex in ((o, []), (i, []))); return o, i
    o1, i1 = basin("272675 272676 272677 272678 272679 27267A 27267B 27267C".split(), "272696 272697 272698 272699 27269A 27269B 27269C 27269D".split(), "", 0); ln = lambda a, b: LineString([a, b])
    o2 = max(polygonize(unary_union(noded([LineString(s.curve(h)) for h in "27267D 27267E 27267F 272680 272681 272679".split()], .012))), key=lambda g: g.area); i2 = max(polygonize(unary_union(noded([LineString(s.curve(h)) for h in "27269E 27269F 2726A0 2726A1 2726A2 272679".split()], .012))), key=lambda g: g.area)
    rim, zt = unary_union([o1, o2]), YARD + .15; ba = unary_union([o1, o2]).buffer(.02); add("ornamental pool", S.prism(rim - i1 - i2, YARD - .85, zt) + S.prism(i1, YARD - .85, YARD - .45) + S.prism(i2, YARD - .85, YARD - .30), "wall", "outline of the site plan; rim 15 cm, depth 60 and 45 cm are mine", "garden"); add("water", S.prism(i1, YARD - .45, YARD - .12) + S.prism(i2, YARD - .30, YARD - .05), "water", "water level not written", "garden")
    # ---- lines of the parking bays, covers of the septic tanks
    bays = [LineString(s.pts(e)[[0, -1]]) for e in s.ents(layer="ARSA", color=40, kind="line") if 3 < np.linalg.norm(np.ptp(s.pts(e), axis=0)) < 6.2]; ok = inner - allk.buffer(.02) - foot.buffer(0) * 1 if False else inner
    X["bays"] = bays; strips = [l.buffer(.04, cap_style=2) & inner for l in bays]; strips = [g - allk for g in strips if not allk.buffer(.03).contains(g)]; hi = prec(unary_union([g - low for g in strips])); lo = prec(unary_union([g & low for g in strips]))
    add("lines of the parking bays", S.prism(hi, -.02, .008) + S.prism(lo, YARD - .02, YARD + .008), "paint", "", "garden"); lids = [box(x, y, x + .7, y + .7) for x, y in ((20.6, -2.9), (24.4, -2.9), (64.0, 45.6), (64.9, 45.6))]
    add("covers of the septic tanks", S.union([S.prism(g, -.3, (YARD if g.bounds[1] > 30 else 0) + SOIL + .04) for g in lids]), "paving", "FOSEPTİK: buried tanks of 5.57 x 3.18 m; only the covers show", "garden")
    # ---- everything that stands in the earth cuts it
    x0 = X["wells"][0].bounds[0] - .20; add("step at the entrance of C", S.prism(box(x0 - .30, 35.24, x0, 36.943), YARD - .3, YARD / 2), "stair", "the landing before the house door lies 25 cm over the yard", "garden")
    E = S.union([p.solid for p in w.parts if p.group == "site" and p.storey in ("garden", "ramp") and p.kind in ("wall", "water", "stair")] + [pits, S.prism(ramp_i | box(41.8, 22.40, 41.95, 25.15), LOW - .5, 3), S.prism(ba, YARD - .85, 3)] + [p.solid for p in w.parts if p.group in ("base A-B", "block C", "car park") and p.kind in ("slab", "wall")]); r = next(p for p in w.parts if p.name == "ramp")
    slabs = S.union([p.solid for p in w.parts if p.group in ("base A-B", "car park") and p.kind == "slab"])
    for p in w.parts:
        if p.group == "site" and p.storey == "land": p.solid = p.solid - E
        elif p.name.startswith("kerb"): p.solid = p.solid - slabs
    X.update(plot=plot, inner=inner, roads=roads)
