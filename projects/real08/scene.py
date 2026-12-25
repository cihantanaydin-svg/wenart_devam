"""real08 for the renders: rooms and layout from the plans, garden, trees and cars from the site plan. The west flat on the third floor of tower A is furnished: its living room looks over the 24 m road to the evening sun"""
import copy, ctypes, gc, math, re
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union
from clay.solid import Frame, polys
from projects.real08 import base as B, block_c as C, ground as G, model as M, tower as W
from dress import comfort, furnish, garden as K, site as D, tags as T
from dress.slope import Slope

BACK = "kloofendal_48d_partly_cloudy_puresky"          # the photographed clouds; the land to the horizon is ours
MAIN = "tower A"; TOWERS = {MAIN: Frame(), "tower B": Frame((38.55, 0), mirror=True), "tower C": C.PLACE}          # as placed in model.py: one type, three times
LAT, NORTH = 39.0, 90.0                                      # sun of the middle of Turkey; on the plans the compass points left: x looks south, y looks east
FLOOR = W.FLOORS[2]; FLAT = "floor3/west_"; SAMPLE = "floor4"          # the furnished flat; the floor whose curtains and lamps stand on all other floors too

RULES = [  # (part, side or space, finish)
    ("site/land/roads", None, "out/road"), ("site/land/pavements", None, "out/steps"), ("site/land/lowered pavement*", None, "out/steps"), ("site/garden/kerb*", None, "out/poolrim"), ("site/garden/narrow bed*", None, "out/poolrim"), ("site/garden/garden wall", None, "out/gardenwall"), ("site/ramp/walls*", None, "out/gardenwall"),
    ("site/garden/ornamental pool", "pool", "out/pool"), ("site/garden/ornamental pool", None, "out/poolrim"), ("site/garden/covers*", None, "out/metal"), ("site/garden/step*", None, "out/steps"), ("car park/*/roof slab", "out/floor", "out/drive"),
    ("*/window sills", None, "out/trim"), ("*/chimneys", None, "out/chimney"), ("*/flues", None, "out/chimney"), ("*/roof plate", None, "out/trim")]

ROOMS = {"SALON": "salon", "OTURMA": "oturma", "YATAK ODASI": "yatak", "OCUK": "cocuk", "MUTFAK": "mutfak", "BANYO": "banyo", "W.C": "wc", "HOLÜ": "hol", "K.LER": "kiler", "KA.ISI": "escape"}


SH = {}


def sheets():
    """the sheets of the drawing, loaded when they are needed: they weigh 1.3 GB, and this is the largest of the scenes"""
    SH or SH.update(M.load()[1]); return SH


def put_away(): SH.clear(); gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)


def text(k):
    """what is written in the rooms (D Ü K K A N with its gaps closed)"""
    s = sheets()[k]; return [(tuple(s.pts(e)[0]), re.sub(r"(?<=\S) (?=\S)", "", e.text) if re.match(r"\S \S ", e.text) else e.text) for e in s.ents(kind="text", layer="YAZI") if re.search("[A-ZÇĞİÖŞÜ] ?[A-ZÇĞİÖŞÜ]|W.C", e.text)]


def names(t):
    """two flats lie on each floor, west and east of the axis of the stair"""
    q = [(next((v for n, v in ROOMS.items() if re.search(n, w)), None), p) for p, w in t]; return {("" if n == "escape" else "west_" if p[1] < W.MID / 2 else "east_") + n: p for n, p in q if n}


def site():
    """the towers are one type, so their rooms are looked for once (also at 50 cm over the floor: no window recess is a corner of a room); the basements have no window to the outside and stay without rooms. Block C has no drawing below its first floor: its rooms there are just rooms with curtains"""
    t = text("floorA"); S = [T.Storey(f"floor{k + 1}", z, z + 3 - W.SLAB, t, names(t), high=(z + .5,)) for k, z in enumerate(W.FLOORS)]; s = D.assemble(M, dict(TOWERS), S, RULES, along={FLAT + "salon": "y", FLAT + "oturma": "y"})
    b = D.assemble(M, {"base A-B": Frame(), "block C": C.PLACE}, {"base A-B": [T.Storey("ground", 0, 3 - W.SLAB, text("ground")), T.Storey("mezzanine", 3, 5.5 - W.SLAB, text("mezzanine"), high=(5.13,))], "block C": [T.Storey("low", 0, 3 - W.SLAB), T.Storey("upper", 3, 5.5 - W.SLAB, high=(5.13,))]}, same=False)
    X = W.Shape(sheets()); doors = [g for p, _ in W.DOORS + [((2.52, 11.77), 0)] for g in (X.gap(*p), W.fg(X.gap(*p)))]          # doors in thin walls leave no recess in the clay: their openings come from the plan
    for r in s["rooms"][MAIN]: r.reach = unary_union([r.reach, *(g.buffer(.004, join_style=2) for g in doors if g.distance(r.area) < .02 and (g & r.reach).area < .1 * g.area)])
    for g in TOWERS: s["rooms"][g] = [r for r in s["rooms"][g] if g == MAIN and r.storey in (FLAT[:6], SAMPLE)]          # 42 flats are one flat: curtains and lamps are made on one floor, outside() sets them up on all others
    for k in ("rooms", "kinds", "cover", "frames", "hull"): s[k].update(b[k])
    basin = T.cut_at([p for p in s["world"].parts if p.kind == "water"], -.4).buffer(.03); s["zone"] = lambda c, g: "pool" if g == "site" and c[2] < -.2 and basin.contains(Point(c[:2])) else None
    for k in s["kinds"]:                                     # stairs, corridors, lift and shafts: no curtains, no carpet; the shops are fitted out by shops()
        if re.search("floor./(room|escape)|upper/room2|ground/|mezzanine/", k) and s["kinds"][k] != "bath": s["kinds"][k], s["cover"][k] = "hall", "ceramic"
    del X; put_away(); return s


def at(x, y, z): return x, y, z                              # tower A stands in the frame of the site


NEAR = G.LIMIT.buffer(34, join_style=2); GROUND = Slope(M.OUT, G.LIMIT, 0.0); under = GROUND.level; level = GROUND.level = lambda x, y: z if (z := under(x, y)) > -1 else 0.0; on, carpet = GROUND.on, GROUND.carpet          # height of the ground (over the car park its roof carries the yard); a place on it by eye height; surfaces that follow it
PLANS = {}


def layout(site):
    """the drawn furniture of the flat: which piece it is; place and size come from its lines. Real sofas are 25 cm deeper than the drawn ones: they keep their wall, and what stands before them moves out by as much. One armchair moves out of the way to the balcony door. The bath is 70 cm wide instead of 60; the washing machine beside the basin
    stands behind the fronts of one long cabinet; the squat pan of the WC is a seat, the kit has no other. No hob is drawn: it lies left of the sink"""
    from dress.layout import Plan
    p = Plan(sheets()["floorA"], "TEFRİŞ", FLOOR, site["rooms"][MAIN], "floor3", box=(-1.6, -1.6, 12.0, 7.6)); i = p.item
    i("sofa3", (1.40, -1.30, 3.21, -.40), "+y"); i("sofa2", (1.62, .85, 2.90, 1.70), "-y"); i("armchair", (.50, -.36, 1.28, .39), "+x"); i("armchair", (3.37, -.36, 4.12, .39), "-x"); i("coffee", (1.80, .02, 2.70, .52), "+y")
    i("tv", (.50, 4.18, 2.50, 4.63), "-y"); i("dining", "424396", "+x", seats=8); i("shelf", (.12, .62, .45, 1.19), "+x")
    i("sofa2", (4.97, -1.30, 6.25, -.45), "+y"); i("armchair", (4.62, -.27, 5.33, .48), "+x"); i("armchair", (6.50, .50, 7.21, 1.25), 300); i("coffee", (5.42, -.05, 6.30, .45), "+y"); i("tv", (4.37, 3.20, 6.37, 3.65), "-y"); i("shelf", (7.27, .79, 7.62, 2.59), "-x")
    i("bed2", (9.73, 1.10, 11.77, 2.70), "-x"); i("night", (11.30, .60, 11.77, 1.08), "-x"); i("night", (11.30, 2.72, 11.77, 3.20), "-x"); i("closet", "422CE9", "+x")
    i("bed1", (10.78, 5.31, 11.77, 7.35), "-y"); i("night", (10.28, 6.88, 10.76, 7.35), "-y"); i("desk", (10.35, 3.85, 11.77, 4.56), "+y"); i("closet", "422A9F", "+x")
    i("run", (-1.40, 6.90, 1.75, 7.50), "-y", hob=.95, dish=1.90, sink=2.50, upper=[(0, 3.15)], still=[(.30, "coffee"), (1.45, "boards"), (3.00, "herbs")]); i("tall", (1.82, 6.20, 2.42, 6.85), "-x")
    i("vanity", (7.07, 5.01, 7.57, 6.43), "-x", bowls=(.32,)); i("wc", "22263C", "+x"); i("tub", (5.87, 6.45, 7.57, 7.15), "-y"); i("free", (6.56, 5.01, 7.05, 5.16), "+y"); i("basin", "4226E1", "+x"); i("wc", "42272C", "-y"); i("closet", "42324B", "-x")
    p.sheet = copy.copy(p.sheet); p.sheet.d = None; PLANS.update(floor3=p); put_away(); return p.items


FURNISHED = [FLAT + k for k in ("salon", "oturma", "yatak", "cocuk", "mutfak", "banyo", "wc", "hol")]


def others():
    """every other floor of the three towers -> (tower, how it lies in the world seen from the sample floor), without the floor of the furnished flat"""
    z0 = W.FLOORS[int(SAMPLE[-1]) - 1]
    for g, f in TOWERS.items():
        o, x, y = f.out([(0, 0), (1, 0), (0, 1)])
        for z in W.FLOORS:
            if g != MAIN or z not in (z0, FLOOR): yield g, z, K.mathutils.Matrix([[x[0] - o[0], y[0] - o[0], 0, o[0]], [x[1] - o[1], y[1] - o[1], 0, o[1]], [0, 0, 1, z - z0], [0, 0, 0, 1]])


def again(obs, places):
    """things of the kit in other places: their meshes joined to one, so that forty flats and four shops weigh as much as one. Lamps stay lamps"""
    col = K.collection("furniture").objects; ops = K.bpy.ops.object; own = []
    for o in obs:
        if o.type == "MESH": c = o.copy(); c.data = o.data.copy(); c.parent = None; c.matrix_world = o.matrix_world; col.link(c); own.append(c)
    with K.bpy.context.temp_override(active_object=own[0], object=own[0], selected_objects=own, selected_editable_objects=own): ops.join()
    for M_ in places:
        for o in [own[0]] + [q for q in obs if q.type == "LIGHT"]: c = o.copy(); c.parent = None; c.matrix_world = M_ @ o.matrix_world; col.link(c)
    K.bpy.data.objects.remove(own[0])


def shops(F):
    """shelves with goods, a low table, a counter and ceiling lights in the two shops of half A, lights in their mezzanines; half B is the mirror image"""
    S = furnish.Furnish(F.s, "base A-B", [], F.st, seed=3); big = [r for r in S.rooms.values() if r.area.area > 100 and r.area.centroid.x < B.MID]; r0 = big[0]; Matrix = K.mathutils.Matrix; P = [[], [], [], []]; stand = lambda x, y, z, a: Matrix.Translation((x, y, z)) @ Matrix.Rotation(np.radians(a), 4, "Z")
    make = lambda q: comfort.goods(S, r0, *q[:2], 3.5, .38, q[3], 5), lambda q: comfort.display(S, r0, *q[:2], q[3], 5), lambda q: S.reception(r0, furnish.Item("reception", "", *q[:2], 2.0, .7, q[3], 0.0)), lambda q: S.spots(r0, [q[:2]], 3500)
    for r in big:
        x0, y0, x1, y1 = r.area.bounds; P[3] += [(x, y, r.z1, 0) for x in np.arange(x0 + 1.3, x1 - .4, 2.6) for y in np.arange(y0 + 1.3, y1 - .4, 2.6) if r.area.buffer(-.4).contains(Point(x, y))]
        if r.z0 == 0:
            for e, t0, t1 in [q for q in S.free_walls(r, 3.7) if abs(q[0][2][0]) > .9]: c = e[0] + (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]) * (t0 + t1) / 2 + e[2] * .21; P[0].append((*map(float, c), 0.0, float(np.degrees(np.arctan2(e[2][0], -e[2][1])))))
            P[1] += [((x0 + x1) / 2 + d, y0 + 2.6, 0.0, 0) for d in (-1.9, 1.9)]; P[2].append(((x0 + x1) / 2, y0 + 5.6, 0.0, 0))
    for f, Q in zip(make, P):
        n = len(S.made); f(Q[0]); K.bpy.context.view_layer.update(); first = stand(*Q[0]).inverted(); mirror = Matrix.Translation((2 * B.MID, 0, 0)) @ Matrix.Scale(-1, 4, (1, 0, 0)); again([o for g in S.made[n:] for o in g.obs], [m @ stand(*q) @ first for m in (Matrix.Identity(4), mirror) for q in Q][1:])


def repeat(F):
    """curtains and lamps of the sample floor on the other floors"""
    z0 = W.FLOORS[int(SAMPLE[-1]) - 1]; K.bpy.context.view_layer.update(); obs = [o for g in F.made if hasattr(g, "root") and g.name != "blind" and z0 - .1 < g.root.matrix_world.translation.z < z0 + 2.9 for o in g.obs if not o.get("sheer")]
    if obs: shops(F); again(obs, [M_ for _, _, M_ in others()]); comfort.life(F, [k for k in F.rooms if k.startswith(SAMPLE + "/")], [M_ for _, _, M_ in others()], seed=8)          # not for a picture of a room; the cloth behind the windows is another one in every flat


def outside(F):
    """on the balconies of the towers a pot here and there, on every second one of tower A chairs that look out; mat and lamps at the house door"""
    repeat(F)
    g_ = np.random.default_rng(21); same = K.mathutils.Matrix.Identity(4)
    for g, z, M_ in [(MAIN, z, same) for z in W.FLOORS] + [q for q in others() if q[0] != MAIN]:
        put = lambda x, y: (M_ @ K.mathutils.Vector((x, y, 0)))[:2]; face = lambda a: K.facing(M_.to_3x3() @ K.mathutils.Vector((math.sin(math.radians(a)), -math.cos(math.radians(a)), 0)))          # a direction in tower A -> the same one in this tower
        for n, (x, y) in enumerate(((-1.38, .95), (11.55, -1.10), (-1.38, W.MID - .95))):          # every flat has its own idea of a balcony: an olive, a low one, grasses, chairs, nothing
            if n == 2 and g == MAIN: continue
            what = str(g_.choice(["olive", "small", "grass", "two", "chairs", "none"], p=(.23, .16, .21, .14, .16, .10))); k = int(g_.integers(12)); dx, dy = g_.uniform(-.25, .25, 2)
            if what == "chairs" and n == 2: what = "grass"
            if what == "chairs":
                if n == 0: F.seat_out(*put(-.62, .30), z, face(285 + 8 * dx), w=.7); k % 2 and F.table_out(*put(-.95, .95), z, .20, .44, ("glass",))
                else: F.seat_out(*put(8.95, -.62), z, face(8 + 30 * dx), w=.7); k % 3 and F.seat_out(*put(10.15, -.62), z, face(352 + 30 * dy), w=.7); F.table_out(*put(9.55, -.70), z, .20, .44, ("book",) if k % 2 else ("glass",))
            elif what in ("olive", "small", "two"): F.pot_out(*put(x + dx * (n > 0), y + dy * (n != 1)), z, k, float(g_.uniform(1.25, 1.55)) if what != "small" else float(g_.uniform(.85, 1.05)), size=.75 if what != "small" else .58)
            if what in ("grass", "two"): F.pot_out(*put(x + (dx if what == "grass" else -1.3) * (n == 1), y + (dy if what == "grass" else -.8 if n == 0 else .8) * (n != 1)), z, k + 3, size=float(g_.uniform(.55, .85)), grass=True)
    F.doormat(-.55, 10.65, 0, 270); F.lamp_wall(-.10, 9.72, 2.35, 270); F.lamp_wall(-.10, 11.70, 2.35, 270)


def drawn():
    """the symbols of the site plan: trees with branches, trees with three crowns, bushes (dark, green), small flowers, cars -> middles; cars with their direction"""
    from dress.layout import pieces
    s = sheets()["site"]; P = lambda near=.05, **k: [(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), max(b[2] - b[0], b[3] - b[1]), np.vstack([s.pts(e) for e in es])) for b, es in pieces([e for e in s.ents(box=(-9, -6, 69, 63), **k) if e.kind in ("line", "arc", "poly", "ellipse", "circle")], s.pts, near)]
    trees = [q[0] for q in P(layer="BİTKİ", color=11)]; three = [q[0] for q in P(layer="0", kind=["poly", "arc"]) if 1.9 < q[1] < 2.3]; dark = [q[0] for q in P(.2, layer="BİTKİ", color=222) if q[1] > .6]; green = [q[0] for q in P(layer="BİTKİ", color=96, kind="poly") if 1 < q[1] < 1.2]; dots = [q[0] for q in P(.12, layer="BİTKİ", color=96, kind="line") if q[1] < .6]; cars = []
    for m, w, q in P(.06, layer="ARABA"):
        if w > 3.5: c = q - q.mean(0); u = np.linalg.svd(c[::3], full_matrices=False)[2][0]; cars.append((*m, float(np.degrees(np.arctan2(u[0], -u[1])))))
    del P, s; put_away(); return trees, three, dark, green, dots, cars


def garden():
    """lawn with the drawn trees, bushes and flowers; earth in the narrow beds; cars in every second of the drawn bays, none right before a camera. The streets go on where the clay ends, with lines on the 24 m road and grass on the plots around"""
    from projects.real08.views import VIEWS
    world = D.kept(M.OUT + "/model.pkl"); w = {p.name: p for p in world.parts if p.group == "site"}; eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; plot = world.notes["plot"]; limit = G.LIMIT.buffer(-.01)
    def on_from(part):
        """a street or pavement beyond the clay: its section at the edge of the clay, straight on"""
        g = T.cut_at([w[part]], -.2); x0, y0, x1, y1 = G.LIMIT.bounds; q = [b.bounds for b in polys(g & G.LIMIT.exterior.buffer(.05)) if b.area > .02]
        return unary_union([g] + [box(b[0] - 40 * (b[0] < x0 + .01), b[1], b[2] + 40 * (b[2] > x1 - .01), b[3]) for b in q if b[2] - b[0] < .2] + [box(b[0], b[1] - 40 * (b[1] < y0 + .01), b[2], b[3] + 40 * (b[3] > y1 - .01)) for b in q if b[3] - b[1] < .2]) & NEAR
    ways, walks = on_from("roads"), on_from("pavements"); street = ways | walks; land = NEAR - G.LIMIT - street
    carpet(ways - limit, 0, dict(kind="photo", tex="asphalt_04", val=.75), "streets", 2.0); carpet(walks - limit - ways, 0, K.SLABS, "pavement", 2.0); carpet(land, 0, dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7), "land beside", 2.0)
    wide = LineString([(30, -40), (30, 0)]) & ways; m, w4 = wide.centroid.y, wide.length / 4; (a, a_), (b, b_) = ((q.centroid.x, q.length) for q in (LineString([(-30, y), (0, y)]) & ways for y in (0, 50))); north = lambda y: (a + (b - a) * y / 50, y)          # middle of the 24 m road, width of its four lanes; middle line of the 10 m road
    x0, _, x1, _ = NEAR.bounds; line = lambda x, y, l: box(x, y - .06, x + l, y + .06); carpet(unary_union([line(x0, m + e, x1 - x0) for e in (-.18, .18)] + [line(k, m + e * w4, 3) for k in np.arange(x0, x1 - 3, 6) for e in (-1, 1)]) & ways, .008, dict(kind="lacquer", colour="#d5d3ca", gloss=.2), "lines on the road", 2.0)
    GROUND.wear(LineString([(x0, m), (x1, m)]), [w4 * q for q in (-1.5, -.5, .5, 1.5)], ways); GROUND.wear(LineString([north(-5), north(95)]), (-2.3, 2.3), ways, seed=3); GROUND.kerb((walks - limit).boundary & ways.buffer(.05) & NEAR.buffer(-.1), spec=K.KERBS); K.public("site/land/pavements", "site/land/lowered pavement*")
    trees, three, dark, green, dots, cars = drawn(); bed = lambda *names: [(T.cut_at([w["soil " + k]], z - .02), z) for k in names for z in (-.20 if k in ("pool garden", "bed east of C") else .05,)]          # levels of ground.py
    lawn = bed("beds of A and B", "pool garden") + [(T.cut_at([w["neighbour plots"]], -.05) | land, 0.0)]; soil = bed("bed on the basement", "south bed", "bed west of C", "bed east of C")
    view = unary_union([unary_union([box(-2, -2, 41, 20), box(38.6, 35.2, 59.6, 49.3), Point(e[:2])]).convex_hull for e in eyes]).buffer(4) - plot          # nothing high grows between a camera and the houses
    beds = [b for a, _ in lawn[:2] + soil for b in polys(a)] + [Polygon(max(w["soil bed beside the path"].solid.project().to_polygons(), key=len))]; inner = unary_union(beds).buffer(-.32); trees, three, dark, green = ([nearest_points(inner, Point(q))[0].coords[0] for q in Q] for Q in (trees, three, dark, green))          # a few symbols lie over the edge of their bed
    ground = unary_union(beds).buffer(-.2); low = []; [low.append(q) for q in dots if ground.contains(Point(q)) and all(np.hypot(q[0] - k[0], q[1] - k[1]) > .42 for k in low)]; g = np.random.default_rng(3); low = [(*q, .24, float(g.uniform(.35, .6)), level(*q)) for q in low]
    patch = unary_union([Point(q[:2]).buffer(.5) for q in low]).buffer(.3).buffer(-.3); soil = [(b, z) for a, z in soil + [(a & patch, z) for a, z in lawn[:2]] for b in polys(a) if b.area > .05]; lawn = [(a - patch, z) for a, z in lawn]          # flowers stand in earth
    K.lavender(low[::2]); K.tall_grass(low[1::4]); K.bushes([(*q[:3], q[2] * 1.4, q[4]) for q in low[3::4]], "low balls", seed=8, leaf_size=.55, dense=1.1, loose=.15); K.bushes([(*q, .50, .85, level(*q)) for q in green], "green bushes", seed=6, leaf_size=.8, dense=1.4, loose=.35)
    bars = w["gate to the 24 m road"].solid.bounding_box(); post = [np.array(q) for q in ((bars[0], bars[1]), (bars[3], bars[4]))]; seer = np.array(VIEWS["street"]["eye"][:2]); gate = Polygon([*post, *(q + (q - seer) / np.linalg.norm(q - seer) * 17 for q in post[::-1])]).buffer(2.4)          # no car right behind the gate: through its bars one sees a wheel that seems to hang on it
    paint = ("white", "compact graphite", "silver", "compact sand", "navy", "compact white", "compact silver", "graphite")
    return dict(plot=plot, road=street | view, pavement=False, gates=T.cut_at([w["lowered pavement at the gates"]], -.2).buffer(1.0), z=0.0, hole=NEAR.buffer(-.05), levels=level, first=17, floors=(3, 4, 4, 5), ways=[(K.onward(LineString([(0, m), (50, m)])), 4 * w4), (LineString([north(20), north(400)]), a_)], streets=street, lawn=lawn, beds=soil, trees=[(*q, 1.14 if k < len(trees) else .95) for k, q in enumerate(trees + three)], shrubs=[(*q, .42) for q in dark], cars=[(x, y, a, paint[k * 3 % 8]) for k, (x, y, a) in enumerate(cars) if g.random() < .5 and min(np.hypot(x - e[0], y - e[1]) for e in eyes) > 11 and not gate.contains(Point(x, y))])
