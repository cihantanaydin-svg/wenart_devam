"""real08 for the renders: rooms and layout from the plans, garden, trees and cars from the site plan. The west flat on the third floor of tower A is furnished: its living room looks over the 24 m road to the evening sun"""
import re
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import Frame, polys
from projects.real08 import block_c as C, ground as G, model as M, tower as W
from dress import garden as K, site as D, tags as T
from dress.slope import Slope

_, SH = M.load(); BACK = "derelict_airfield_01"              # the photographed land and clouds behind it all
MAIN = "tower A"; TOWERS = {MAIN: Frame(), "tower B": Frame((38.55, 0), mirror=True), "tower C": C.PLACE}          # as placed in model.py: one type, three times
LAT, NORTH = 39.0, 90.0                                      # sun of the middle of Turkey; on the plans the compass points left: x looks south, y looks east
FLOOR = W.FLOORS[2]; FLAT = "floor3/west_"; SAMPLE = "floor4"          # the furnished flat; the floor whose curtains and lamps stand on all other floors too

RULES = [  # (part, side or space, finish)
    ("site/land/roads", None, "out/road"), ("site/land/pavements", None, "out/steps"), ("site/land/lowered pavement*", None, "out/steps"), ("site/garden/kerb*", None, "out/poolrim"), ("site/garden/narrow bed*", None, "out/poolrim"), ("site/garden/garden wall", None, "out/gardenwall"), ("site/ramp/walls*", None, "out/gardenwall"),
    ("site/garden/ornamental pool", "pool", "out/pool"), ("site/garden/ornamental pool", None, "out/poolrim"), ("site/garden/covers*", None, "out/metal"), ("site/garden/step*", None, "out/steps"),
    ("*/window sills", None, "out/trim"), ("*/chimneys", None, "out/chimney"), ("*/flues", None, "out/chimney"), ("*/roof plate", None, "out/trim")]

ROOMS = {"SALON": "salon", "OTURMA": "oturma", "YATAK ODASI": "yatak", "OCUK": "cocuk", "MUTFAK": "mutfak", "BANYO": "banyo", "W.C": "wc", "HOLÜ": "hol", "K.LER": "kiler", "KA.ISI": "escape"}


def text(k):
    """what is written in the rooms (D Ü K K A N with its gaps closed)"""
    return [(tuple(SH[k].pts(e)[0]), re.sub(r"(?<=\S) (?=\S)", "", e.text) if re.match(r"\S \S ", e.text) else e.text) for e in SH[k].ents(kind="text", layer="YAZI") if re.search("[A-ZÇĞİÖŞÜ] ?[A-ZÇĞİÖŞÜ]|W.C", e.text)]


def names(t):
    """two flats lie on each floor, west and east of the axis of the stair"""
    q = [(next((v for n, v in ROOMS.items() if re.search(n, w)), None), p) for p, w in t]; return {("" if n == "escape" else "west_" if p[1] < W.MID / 2 else "east_") + n: p for n, p in q if n}


def site():
    """the towers are one type, so their rooms are looked for once (also at 50 cm over the floor: no window recess is a corner of a room); the basements have no window to the outside and stay without rooms. Block C has no drawing below its first floor: its rooms there are just rooms with curtains"""
    t = text("floorA"); S = [T.Storey(f"floor{k + 1}", z, z + 3 - W.SLAB, t, names(t), high=(z + .5,)) for k, z in enumerate(W.FLOORS)]; s = D.assemble(M, TOWERS, S, RULES, along={FLAT + "salon": "y", FLAT + "oturma": "y"})
    b = D.assemble(M, {"base A-B": Frame(), "block C": C.PLACE}, {"base A-B": [T.Storey("ground", 0, 3 - W.SLAB, text("ground")), T.Storey("mezzanine", 3, 5.5 - W.SLAB, text("mezzanine"), high=(5.13,))], "block C": [T.Storey("low", 0, 3 - W.SLAB), T.Storey("upper", 3, 5.5 - W.SLAB, high=(5.13,))]}, same=False)
    X = W.Shape(SH); doors = [g for p, _ in W.DOORS + [((2.52, 11.77), 0)] for g in (X.gap(*p), W.fg(X.gap(*p)))]          # doors in thin walls leave no recess in the clay: their openings come from the plan
    for r in s["rooms"][MAIN]: r.reach = unary_union([r.reach, *(g.buffer(.004, join_style=2) for g in doors if g.distance(r.area) < .02 and (g & r.reach).area < .1 * g.area)])
    for g in TOWERS: s["rooms"][g] = [r for r in s["rooms"][g] if g == MAIN and r.storey in (FLAT[:6], SAMPLE)]          # 42 flats are one flat: curtains and lamps are made on one floor, outside() sets them up on all others
    for k in ("rooms", "kinds", "cover", "frames"): s[k].update(b[k])
    for r in b["rooms"]["base A-B"]: s["kinds"][r.key] = "shop" if r.area.area > 100 else s["kinds"][r.key]          # the shops and their mezzanines
    for k in s["kinds"]:                                     # stairs, corridors, lift and shafts: no curtains, no carpet
        if re.search("floor./(room|escape)|upper/room2|(ground|mezzanine)/(room|bosluk|pano)", k) and s["kinds"][k] != "shop": s["kinds"][k], s["cover"][k] = "hall", "ceramic"
    return s


def at(x, y, z): return x, y, z                              # tower A stands in the frame of the site


NEAR = G.LIMIT.buffer(34, join_style=2); GROUND = Slope(M.OUT, G.LIMIT, 0.0); level, on, carpet = GROUND.level, GROUND.on, GROUND.carpet          # height of the ground; a place on it by eye height; surfaces that follow it
PLANS = {}


def layout(site):
    """the drawn furniture of the flat: which piece it is; place and size come from its lines. Real sofas are 25 cm deeper than the drawn ones: they keep their wall, and what stands before them moves out by as much. The bath is 70 cm wide instead of 60; the washing machine beside the basin
    stands behind the fronts of one long cabinet; the squat pan of the WC is a seat, the kit has no other. No hob is drawn: it lies left of the sink"""
    from dress.layout import Plan
    p = Plan(SH["floorA"], "TEFRİŞ", FLOOR, site["rooms"][MAIN], "floor3", box=(-1.6, -1.6, 12.0, 7.6)); i = p.item
    i("sofa3", (1.40, -1.30, 3.21, -.40), "+y"); i("sofa2", (1.62, .85, 2.90, 1.70), "-y"); i("armchair", (.50, -.36, 1.28, .39), "+x"); i("armchair", (3.37, -.36, 4.12, .39), "-x"); i("coffee", (1.80, .02, 2.70, .52), "+y")
    i("tv", (.50, 4.18, 2.50, 4.63), "-y"); i("dining", "424396", "+x", seats=8); i("shelf", (.12, .62, .45, 1.19), "+x")
    i("sofa2", (4.97, -1.30, 6.25, -.45), "+y"); i("armchair", (4.45, -.27, 5.16, .48), "+x"); i("armchair", (6.41, -.27, 7.12, .48), "-x"); i("coffee", (5.34, -.05, 6.24, .45), "+y"); i("tv", (4.37, 3.20, 6.37, 3.65), "-y"); i("shelf", (7.27, .79, 7.62, 2.59), "-x")
    i("bed2", (9.73, 1.10, 11.77, 2.70), "-x"); i("night", (11.30, .60, 11.77, 1.08), "-x"); i("night", (11.30, 2.72, 11.77, 3.20), "-x"); i("closet", "422CE9", "+x")
    i("bed1", (10.78, 5.31, 11.77, 7.35), "-y"); i("night", (10.28, 6.88, 10.76, 7.35), "-y"); i("desk", (10.35, 3.85, 11.77, 4.56), "+y"); i("closet", "422A9F", "+x")
    i("run", (-1.40, 6.90, 1.75, 7.50), "-y", hob=.95, dish=1.90, sink=2.50, upper=[(0, 3.15)], still=[(.30, "coffee"), (1.45, "boards"), (3.00, "herbs")]); i("tall", (1.82, 6.20, 2.42, 6.85), "-x")
    i("vanity", (7.07, 5.01, 7.57, 6.43), "-x", bowls=(.32,)); i("wc", "22263C", "+x"); i("tub", (5.87, 6.45, 7.57, 7.15), "-y"); i("basin", "4226E1", "+x"); i("wc", "42272C", "-y"); i("closet", "42324B", "-x")
    PLANS.update(floor3=p); return p.items


FURNISHED = [FLAT + k for k in ("salon", "oturma", "yatak", "cocuk", "mutfak", "banyo", "wc", "hol")]


def others():
    """every other floor of the three towers -> (tower, how it lies in the world seen from the sample floor), without the floor of the furnished flat"""
    z0 = W.FLOORS[int(SAMPLE[-1]) - 1]
    for g, f in TOWERS.items():
        o, x, y = f.out([(0, 0), (1, 0), (0, 1)])
        for z in W.FLOORS:
            if g != MAIN or z not in (z0, FLOOR): yield g, z, K.mathutils.Matrix([[x[0] - o[0], y[0] - o[0], 0, o[0]], [x[1] - o[1], y[1] - o[1], 0, o[1]], [0, 0, 1, z - z0], [0, 0, 0, 1]])


def repeat(F):
    """curtains and lamps of the sample floor on the other floors: the same meshes in other places"""
    z0 = W.FLOORS[int(SAMPLE[-1]) - 1]; K.bpy.context.view_layer.update(); obs = [o for g in F.made if g.root and z0 - .1 < g.root.matrix_world.translation.z < z0 + 2.9 for o in g.obs]
    for g, z, M_ in others():
        for o in obs:
            c = o.copy(); c.parent = None; c.matrix_world = M_ @ o.matrix_world; [k.objects.link(c) for k in o.users_collection]


def outside(F):
    """on the balconies of the towers a pot here and there, on every second one of tower A chairs that look out; mat and lamps at the house door"""
    repeat(F)
    for k, z in enumerate(W.FLOORS):
        F.pot_out(-1.38, .95, z, k, 1.4, size=.75); F.pot_out(11.55, -1.10, z, k + 2, 1.35, size=.75)
        if k % 2 == 0: F.seat_out(-.62, .30, z, 285, w=.7); F.seat_out(8.95, -.62, z, 8, w=.7); F.seat_out(10.15, -.62, z, 352, w=.7); F.table_out(9.55, -.70, z, .20, .44, ("book",))
    for k, (x, y, z, n) in enumerate((*(M_ @ K.mathutils.Vector((*p, 0)))[:2], z, n) for g, z, M_ in others() for n, p in enumerate(((-1.38, .95), (11.55, -1.10), (-1.38, W.MID - .95))) if g != MAIN):
        if k * 5 % 7 < 4: F.pot_out(x, y, z, k, 1.3 + .1 * (k % 3), size=.75, grass=k % 5 == 0)
    F.doormat(-.55, 10.65, 0, 270); F.lamp_wall(-.10, 9.72, 2.35, 270); F.lamp_wall(-.10, 11.70, 2.35, 270)


def drawn():
    """the symbols of the site plan: trees with branches, trees with three crowns, bushes (dark, green), small flowers, cars -> middles; cars with their direction"""
    from dress.layout import pieces
    s = SH["site"]; P = lambda near=.05, **k: [(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), max(b[2] - b[0], b[3] - b[1]), np.vstack([s.pts(e) for e in es])) for b, es in pieces([e for e in s.ents(box=(-9, -6, 69, 63), **k) if e.kind in ("line", "arc", "poly", "ellipse", "circle")], s.pts, near)]
    trees = [q[0] for q in P(layer="BİTKİ", color=11)]; three = [q[0] for q in P(layer="0", kind=["poly", "arc"]) if 1.9 < q[1] < 2.3]; dark = [q[0] for q in P(.2, layer="BİTKİ", color=222) if q[1] > .6]; green = [q[0] for q in P(layer="BİTKİ", color=96, kind="poly") if 1 < q[1] < 1.2]; dots = [q[0] for q in P(.12, layer="BİTKİ", color=96, kind="line") if q[1] < .6]; cars = []
    for m, w, q in P(.06, layer="ARABA"):
        if w > 3.5: c = q - q.mean(0); u = np.linalg.svd(c[::3], full_matrices=False)[2][0]; cars.append((*m, float(np.degrees(np.arctan2(u[0], -u[1])))))
    return trees, three, dark, green, dots, cars


def garden():
    """lawn with the drawn trees, bushes and flowers; earth in the narrow beds; cars in two of three drawn bays. The streets go on where the clay ends, with lines on the 24 m road and grass on the plots around"""
    from projects.real08.views import VIEWS
    w = {p.name: p for p in D.kept(M.OUT + "/model.pkl").parts if p.group == "site"}; eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; plot = D.kept(M.OUT + "/model.pkl").notes["plot"]; limit = G.LIMIT.buffer(-.01)
    def on_from(part):
        """a street or pavement beyond the clay: its section at the edge of the clay, straight on"""
        g = T.cut_at([w[part]], -.2); x0, y0, x1, y1 = G.LIMIT.bounds; q = [b.bounds for b in polys(g & G.LIMIT.exterior.buffer(.05)) if b.area > .02]
        return unary_union([g] + [box(b[0] - 40 * (b[0] < x0 + .01), b[1], b[2] + 40 * (b[2] > x1 - .01), b[3]) for b in q if b[2] - b[0] < .2] + [box(b[0], b[1] - 40 * (b[1] < y0 + .01), b[2], b[3] + 40 * (b[3] > y1 - .01)) for b in q if b[3] - b[1] < .2]) & NEAR
    ways, walks = on_from("roads"), on_from("pavements"); street = ways | walks; land = NEAR - G.LIMIT - street
    carpet(ways - limit, 0, dict(kind="photo", tex="asphalt_04", val=.75), "streets", 2.0); carpet(walks - limit - ways, 0, dict(kind="tiles", size=[.3, .3], stone="concrete_floor_01", to="#a8a297", much=.45, gloss=.12, joint=.006, grout="#6f6a60", differ=.16, tilt=.006), "pavement", 2.0); carpet(land, 0, dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7), "land beside", 2.0)
    y0, y1 = LineString([(30, -40), (30, 0)]).intersection(ways).bounds[1::2]; m = (y0 + y1) / 2; x = np.arange(NEAR.bounds[0], NEAR.bounds[2] - 3, 6)          # two lanes each way
    carpet(unary_union([box(NEAR.bounds[0], m + e - .06, NEAR.bounds[2], m + e + .06) for e in (-.18, .18)] + [box(k, m + e * (y1 - y0) / 4 - .06, k + 3, m + e * (y1 - y0) / 4 + .06) for k in x for e in (-1, 1)]) & ways, .008, dict(kind="lacquer", colour="#e6e4dc", gloss=.2), "lines on the road", 2.0)
    trees, three, dark, green, dots, cars = drawn(); bed = lambda *n: unary_union([T.cut_at([w["soil " + k]], level(*w["soil " + k].solid.project().to_polygons()[0].mean(0)) - .02) for k in n])
    lawn = [(bed("beds of A and B"), .05), (bed("pool garden"), -.20), (T.cut_at([w["neighbour plots"]], -.05) | land, 0.0)]; soil = [(T.cut_at([w["soil " + k]], z - .02), z) for k, z in (("bed on the basement", .05), ("south bed", .05), ("bed west of C", .05), ("bed east of C", -.20))]
    view = unary_union([unary_union([box(-2, -2, 41, 20), box(38.6, 35.2, 59.6, 49.3), Point(e[:2])]).convex_hull for e in eyes]).buffer(4) - plot          # nothing high grows between a camera and the houses
    beds = [b for a, _ in lawn[:2] + soil for b in polys(a)] + [Polygon(max(w["soil bed beside the path"].solid.project().to_polygons(), key=len))]; keep = lambda Q, r: [K.kept_in((*q, r), beds)[:2] for q in Q]; trees, three, dark, green = keep(trees, .4), keep(three, .4), keep(dark, .42), keep(green, .5)          # a few symbols lie over the edge of their bed
    ground = unary_union(beds).buffer(-.2); low = []; [low.append(q) for q in dots if ground.contains(Point(q)) and all(np.hypot(q[0] - k[0], q[1] - k[1]) > .42 for k in low)]; g = np.random.default_rng(3); low = [(*q, .24, float(g.uniform(.35, .6)), level(*q)) for q in low]
    patch = unary_union([Point(q[:2]).buffer(.5) for q in low]).buffer(.3).buffer(-.3); soil = [(b, z) for a, z in soil + [(a & patch, z) for a, z in lawn[:2]] for b in polys(a) if b.area > .05]; lawn = [(a - patch, z) for a, z in lawn]          # flowers stand in earth
    K.lavender(low[::2]); K.tall_grass(low[1::4]); K.bushes([(*q[:3], q[2] * 1.4, q[4]) for q in low[3::4]], "low balls", seed=8, leaf_size=.55, dense=1.1, loose=.15); K.bushes([(*q, .50, .85, level(*q)) for q in green], "green bushes", seed=6, leaf_size=.8, dense=1.4, loose=.35)
    paint = ("white", "graphite", "silver", "white", "navy", "sand")
    return dict(plot=plot, road=street | view, pavement=False, z=0.0, hole=NEAR.buffer(-.05), levels=level, first=17, lawn=lawn, beds=soil, trees=[(*q, 1.14 if k < len(trees) else .95) for k, q in enumerate(trees + three)], shrubs=[(*q, .42) for q in dark], cars=[(x, y, a, paint[k % 6]) for k, (x, y, a) in enumerate(cars) if g.random() < .67])
