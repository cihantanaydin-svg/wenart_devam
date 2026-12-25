"""real14 for the renders: rooms and layout from the plans, ground and streets from the finished clay. The north-east flat on floor 4 of block A is furnished: its living room looks over the long balcony to the morning sun and has a south window"""
import re
import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import polys
from clay.world import mesh
from projects.real14 import block as B, ground as G, model as M
from dress import build, comfort, furnish, garden as K, site as D, tags as T
from dress.slope import Slope

_, SH = M.load(); FR = {f"block {b}": M.PLACE[b] for b in "AB"}; MAIN = "block A"; BACK = "kloofendal_48d_partly_cloudy_puresky"                 # the photographed clouds; the land to the horizon is ours
LAT, NORTH = 39.0, 0.0                                       # sun of the middle of Turkey (no place is named on the sheets); the site plan writes "north" and "south" on its roads: y is north
FLOOR = 12.5; FLAT = "floor4/east_"                          # the furnished flat
NEAR = G.LIMIT.buffer(26, join_style=2); FAR = .2            # how far the ground of the clay is carried on; level of the land behind it: between the corner levels of the plot

RULES = [  # (part, side or space, finish)
    ("*/panes of the * doors", None, "out/glass"), ("*/balcony doors", None, "out/frame"), ("*/terrace doors", None, "out/frame"), ("*/door to the common terrace", None, "out/frame"), ("*/walls and columns", "strip", "out/trim"), ("*/floor slab", "strip", "out/trim"), ("*/parapet", "out", "out/trim"), ("*/cap of the parapet", None, "out/fascia"),
    ("*/slab over the stair hall", None, "out/terrace"), ("*/gable roof", "in/slope", "bed/ceiling"), ("*/gable roof", "in/ceiling", "bed/ceiling"), ("*/chimneys", None, "out/chimney"), ("*/air shafts", "out", "out/chimney"), ("*/smoke flue", "out", "out/chimney"), ("*/rim of the smoke flue", None, "out/chimney"), ("*/solar collectors", None, "out/metal"), ("*/aerial", None, "out/metal"), ("*/hatch*", None, "out/metal"),
    ("*/fill under the ground slab", None, "out/gardenwall"), ("*/ground slab", "out/wall", "out/gardenwall"), ("*/terraces", "out/wall", "out/gardenwall"), ("*/ramp to the house door", "out/wall", "out/gardenwall"), ("*/kerb of the ramp", None, "out/gardenwall"),
    ("site/land/driveway and car park", None, "out/drive"), ("site/land/roads", None, "out/road"), ("site/land/south road", None, "out/road"), ("site/garden/kerbs*", None, "out/terrace"), ("site/garden/coping", None, "out/trim"), ("site/garden/garden wall", None, "out/gardenwall"), ("site/garden/covers*", None, "out/terrace"), ("shelter/*/roof slab", "out", "out/drive"), ("shelter/*wall*", "out", "out/gardenwall"), ("shelter/*/light well", None, "out/gardenwall")]


def text(k): return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="emsal&kolon|MEKAN ADI", box=(-2.6, -2.6, 22.9, 20.6)) if re.search("[A-ZÇĞİÖŞÜ]{2}", e.text)]


NAMES = [("E.YAT", "bed"), ("Ç.YAT", "child"), ("OTURMA", "sitting"), ("SALON", "salon"), ("MUTFAK", "kitchen"), ("Y.BANYO", "shower"), ("BANYO", "bath"), ("WC", "wc"), ("YANGIN", "fire"), ("MERD", "stair"), ("ASANS", "lift"), ("ANTRE", "hall"), ("KOR", "corridor"), ("ODA", "study")]
KINDS = dict(bed="bed", child="bed", sitting="living", salon="living", kitchen="kitchen", shower="bath", bath="bath", wc="bath", stair="hall", fire="hall", lift="store", hall="hall", corridor="hall", study="office", room="hall")


def names(k):
    """rooms by what the plan writes in them; three flats lie on each floor: west, east and south"""
    q = [(i, v, p) for p, t in text(k) for i, (n, v) in [next(((i, q) for i, q in enumerate(NAMES) if q[0] in t), (0, ("", None)))] if v]; return {("" if v in ("stair", "fire", "lift") else "south_" if p[1] < 8.7 else "west_" if p[0] < 10.15 else "east_") + v: p for i, v, p in sorted(q)}


def site():
    def storeys(b): return [T.Storey("ground", .5, 3.2, text(b + "_ground"), names(b + "_ground"))] + [T.Storey(f"floor{k}", .5 + 3 * k, 3.2 + 3 * k, text(f"{b}_floor{k}"), names(f"{b}_floor{k}")) for k in range(1, 7)] + [T.Storey("attic", B.ROOF, B.TOP, text(b + "_roof"), names(b + "_roof"))]
    S = {f"block {b}": storeys(b) for b in "AB"}; kinds = {f"{s}/{e}{n}{i}": v for s in ("ground", "attic", *(f"floor{k}" for k in range(1, 7))) for e in ("", "west_", "east_", "south_") for n, v in KINDS.items() for i in ("", 2, 3)}
    s = D.assemble(M, FR, S, RULES, kinds=kinds, same=False); w = s["world"]
    for g, R in s["rooms"].items():
        P = w.home(FR[g], g); low = [p for p in P if p.name == "hung ceilings"]; doors = [c.bounding_box() for p in P if p.kind == "door" and p.name in ("doors", "balcony doors", "terrace doors", "house door") for c in p.solid.decompose()]
        for r in R:
            if s["kinds"][r.key] == "bath" and T.cut_at(low, r.z0 + 2.22).buffer(.03).contains(r.area.representative_point()): r.z1 = r.z0 + 2.2          # wet rooms have a hung ceiling
            for x0, y0, z0, x1, y1, z1 in doors:             # doors fill the thin walls and leave no recess: their openings come from the doors themselves
                if abs(z0 - r.z0) < .1 and z1 - z0 > 1.9 and box(x0, y0, x1, y1).distance(r.area) < .12: r.reach = r.reach | (box(x0 + .012, y0 - .004, x1 - .012, y1 + .004) if x1 - x0 > y1 - y0 else box(x0 - .004, y0 + .012, x1 + .004, y1 - .012)); r.reach = max(polys(r.reach.buffer(.06, join_style=2).buffer(-.06, join_style=2)), key=lambda q: q.area)
    for k in [k for k in s["kinds"] if re.match(r"floor[1-6]/", k) and not k.startswith("floor4/")]: s["kinds"][k] = "store"          # floors 1 to 6 are one plan: the kit dresses the windows of floor 4, outside() copies them
    strips = unary_union([q.buffer(.004, join_style=2) for q in B.NICHE]); s["zone"] = lambda c, g: "strip" if g in FR and c[2] > 3 and strips.contains(Point(FR[g].into([c[:2]])[0])) else None; return s          # the window strips, set back 20 cm between the piers, in the second tone of the walls


def at(x, y, z, g=MAIN): return (*map(float, FR[g].out([(x, y)])[0]), z + FR[g].dz)


PLANS = {}
FURNISHED = [FLAT + k for k in ("salon", "sitting", "kitchen", "bed", "child", "hall", "bath", "shower", "wc")]
GROUND = Slope(M.OUT, G.LIMIT, FAR, carry=6, even=True); level, on, carpet, drape = GROUND.level, GROUND.on, GROUND.carpet, GROUND.drape          # height of the ground; a place on it by eye height; surfaces and plants that follow it


def layout(site):
    """the drawn furniture of the flat: which piece it is; place and size come from its lines. Moved because real ones are deeper than drawn: the short sofa and the armchair of the living room 45 and 35 cm to the left (a side table stands between the two sofas), the long one 7 cm off the window, its low table 30 cm,
    the dining table 18 cm off the wall, the beds 13 and 17 cm off their long wall, the sofa of the sitting room 17 cm. The drawn pan of the WC is one to squat over: the kit has none"""
    from dress.layout import Plan
    p = Plan(SH["A_floor4"], "tefriş|bacas", FLOOR, site["rooms"][MAIN], "floor4", box=(10.2, 8.8, 22.3, 19.9)); i = p.item
    by = lambda h, dx, dy=0: (lambda b: (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy))(p.box(h))
    i("sofa3", by("170F6C", -.07), "-x"); i("sofa2", by("170F6E", -.45), "-y"); i("armchair", by("170F6F", -.35), "-y"); i("coffee", by("170F6D", -.30), "-x"); i("tv", "170F6B", "+x"); i("dining", (15.70, 9.37, 17.54, 10.31), "-y", seats=6)
    i("sofa2", by("170F71", .17), "+x"); i("armchair", "170F73", "-y"); i("coffee", by("170F72", .25), "+x"); i("tv", "170F74", "+y")
    i("run", (20.99, 14.48, 21.64, 17.48), "-x", hob=.30, dish=.93, sink=2.08, upper=[(0, .95)], still=[(1.42, "boards"), (2.62, "kettle"), (2.85, "herbs")]); i("breakfast", (19.11, 15.87, 19.83, 17.33), "+x", seats=0)          # one long side stands at the wall (drawn 20 cm off it: moved there, so that 90 cm stay free before the cupboards): two chairs in chairs()
    i("bed2", (10.39, 17.29, 12.09, 19.19), "-y"); i("closet", "170F6A", "-x"); i("bed1", by("170F59", .17), "-y"); i("closet", "170F68", "-x")
    i("wc", "1710CA", "+x"); i("shower", "1710C9", "+x", glass=("front", "right")); i("vanity", "170CD7", "+y"); i("shower", (10.27, 15.27, 10.77, 15.80), "+x", glass=("front",)); i("basin", (10.28, 15.84, 10.58, 16.20), "+x"); i("wc", "1710C7", "+x"); i("basin", "1710C6", "-x")
    PLANS.update(floor4=p); return p.items


def chairs(F):
    """two chairs pushed in at the long side of the kitchen table: the ends stay free, one is beside the oven"""
    t = next((g for g in F.made if g.name == "table_small"), None); i = next(i for i in F.items if i.kind == "breakfast")
    if t: u, v = t.size[0] / 2, t.size[1] / 2 + .02; [F.piece("chair", x=i.x + v, y=i.y - .02 + y, z=FLOOR, face=f) for y, f in ((-u * .48, 273), (u * .46, 267))]


def outside(F):
    """chairs at the free sides of the kitchen table; pots, chairs and a small table on the balconies; a mat at each house door"""
    chairs(F)
    drapes = [g for g in F.made if g.name in ("curtains", "blind") or g.name.startswith("pendant")]
    if len(drapes) > 20:                                     # seen from outside: the windows of floor 4 stand for the same windows of the other floors
        build.bpy.context.view_layer.update(); c = build.bpy.data.collections.new("windows of a typical floor"); [c.objects.link(o) for g in drapes if g.name != "blind" for o in g.obs if o.type == "MESH" and not o.get("sheer") and FLOOR - .1 < o.matrix_world.translation.z - F.f.dz < FLOOR + 3]
        K.copies(c, [(*(FR[g].o - F.f.o), FR[g].dz - F.f.dz + 3 * (k - 4), 0, 1.0) for g in FR for k in range(1, 7) if k != 4], build.collection("furniture"), "typical floor")          # floor 4 of block B has its own
        kind = lambda k: F.s["kinds"].get("floor4/" + k.split("/")[1])
        for g in FR: Q = F if g == MAIN else furnish.Furnish(F.s, g, [], F.st, seed=2); comfort.life(Q, [k for k in Q.rooms if re.match(r"floor[1-6]/", k) and not k.startswith("floor4/")], seed=len(g) + ord(g[-1]), kind=kind)          # and the cloth behind each window is another one
    home = F.f
    F.seat_out(21.45, 12.45, FLOOR, 8); F.seat_out(21.45, 10.75, FLOOR, 172); F.table_out(21.62, 11.60, FLOOR, .20, .44, ("glass",))
    for n, g in enumerate(FR):
        F.f = FR[g]; F.doormat(5.70, 7.93, .5, 270); F.pot_out(-1.35, 13.0, .48, n, 1.5, size=1.1); F.pot_out(5.75, 6.55, .02, n + 1, 1.5, size=1.1); F.pot_out(13.2, -1.5, .48, n + 3, 1.45, size=1.05); F.pot_out(21.6, 9.3, .48, n + 2, 1.5, size=1.1)
        for k in range(1, 7):                                # the balconies: olives and grasses at their outer corners, not on every one
            z = .5 + 3 * k
            for j, (x, y) in enumerate(((-1.62, 8.62), (-1.62, 13.15), (21.92, 8.62), (21.92, 13.15), (-1.62, 19.5), (21.92, 19.5), (4.70, -1.62), (15.6, -1.62), (15.6, .30))):
                q = (k * 5 + j * 3 + n * 4) % 9
                if q < 4 and not (z == FLOOR and n == 0 and j in (2, 3)): F.pot_out(x, y, z, k + j, 1.15 + .1 * (q % 3), size=.82)
                elif q < 6: F.pot_out(x, y, z, k + j, size=.95, grass=True)
            for x, e in ((21.45, 1), (-1.15, -1)):           # chairs and a table on some of the long balconies
                if (k * 2 + n + (e > 0)) % 5 < 2 and not (z == FLOOR and n == 0 and e > 0): F.seat_out(x, 12.05, z, 8 * e); F.table_out(x + .17 * e, 11.25, z, .20, .44, ()); F.seat_out(x, 10.45, z, 172 * e) if k % 2 else None
    F.f = home; F.pot_out(21.85, 13.15, FLOOR, 2, 1.25, size=.85); F.pot_out(21.88, 8.68, FLOOR, 3, size=.8, grass=True)


def seen(*names):
    """what one sees of some parts of the ground from above"""
    out = []
    for p in D.kept(M.OUT + "/model.pkl").parts:
        if p.group == "site" and p.name in names: v, f = mesh(p.solid); t = v[f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); out += [Polygon(q[:, :2]).buffer(.002) for q in t[n[:, 2] > 1e-4]]
    return unary_union(out).buffer(-.002)


def cars():
    """on five of the 14 drawn cars a real one (they are drawn 3.5 m long, 1.7 m apart): the rows stand square to the slanted car park; the row at the drive stays free, it would stand before the house. One more at the kerb of the west road, along the garden wall"""
    from dress.layout import pieces
    s = SH["site"]; P = [b for b, _ in pieces(s.ents(layer="araba"), s.pts, .05) if max(b[2] - b[0], b[3] - b[1]) > 3]; mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2); row = sorted([mid(b) for b in P if b[3] - b[1] > b[2] - b[0]]); side = sorted([mid(b) for b in P if b[2] - b[0] > b[3] - b[1]], key=lambda q: q[1]); a = 5.1
    C = np.array(G.OUTER.exterior.coords); p, q = C[0], C[6]; u = (q - p) / np.linalg.norm(q - p); w = p + u * 82.0 + np.array([-u[1], u[0]]) * 3.15
    return [(float(x), float(y), d + a, c) for (x, y, d), c in zip([(*q, 180) for q in row[::2]] + [(*q, 270) for q in side if q[0] > 10][::2], ("compact white", "graphite", "compact silver", "sand", "compact navy"))] + [(float(w[0]), float(w[1]), 180 + a, "silver")]


def garden():
    """grass where the clay has garden and park, the drawn palms (low ones: their symbols are 1 to 1.2 m wide), a planted strip along the garden wall. Pavements along the plot and beside the south road; the streets go on where the clay ends"""
    from projects.real14.views import VIEWS
    eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; rest, south, park, blocks, neigh = G.roads(); C = np.array(G.OUTER.exterior.coords); W_ = np.array(park.exterior.coords); long = lambda a, b, k=90: (a - (b - a) / np.linalg.norm(b - a) * k, b + (b - a) / np.linalg.norm(b - a) * k)
    e0, e1 = (max(W_[f], key=lambda c: c[0]) for f in (W_[:, 1] < 9, W_[:, 1] > 80)); west = MultiPoint([*long(e0, e1), *long(C[0], C[6])]).convex_hull          # the west road between park and plot, carried on
    far, W = [], []                                           # each street beyond the clay: its section at the edge of the clay, straight on
    for side, v in ((((-24, -21), (-24, 98)), C[0] - C[1]), (((47, -21), (47, 98)), C[1] - C[0]), (((-24, 98), (47, 98)), C[6] - C[0]), (((-24, -21), (47, -21)), C[0] - C[6])):
        v = v / np.linalg.norm(v) * 40; Q = polys((rest | south) & LineString(side).buffer(.03, cap_style=2)); far += [MultiPoint([*q.exterior.coords, *(np.array(q.exterior.coords) + v)]).convex_hull for q in Q]
        for q in Q: c = np.asarray(q.centroid.coords[0]); W.append((LineString([c, c + v * 10]), float(np.ptp(np.asarray(q.exterior.coords) @ np.array([-v[1], v[0]]) / 40))))
    far = unary_union(far) & NEAR; street = unary_union([rest, south, far]); land = NEAR - G.LIMIT - street
    a, b = long(C[0], C[1]); walk = (rest & Polygon([a, b, b - (0, 80), a - (0, 80)])) - west; on_ = unary_union([MultiPoint([*q.exterior.coords, *(np.array(q.exterior.coords) + v)]).convex_hull for x, v in ((-24, C[0] - C[1]), (47, C[1] - C[0])) for v in [v / np.linalg.norm(v) * 40] for q in polys(walk & LineString([(x, -21), (x, 98)]).buffer(.03, cap_style=2))]) & far; carpet(on_ - G.LIMIT.buffer(-.01), .008, K.SLABS, "pavement", 1.6)          # the footpaths of the south road go on too
    carpet(far - G.LIMIT.buffer(-.01), .002, dict(kind="photo", tex="asphalt_04", val=.75), "streets", 1.6); carpet(land, 0, dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7), "land beside", 1.6)
    stone, kerb = K.SLABS, K.KERBS
    a, b = long(C[0], C[1]); below = Polygon([a, b, b - (0, 80), a - (0, 80)]); ring = (G.OUTER.buffer(1.7, join_style=2, mitre_limit=2) - G.OUTER.buffer(.003)) & rest - below; edge = ring - G.OUTER.buffer(1.56, join_style=2, mitre_limit=2); low = unary_union([LineString(q).buffer(1.9) for q in G.GATES.values()] + [Point(C[0]).buffer(2.4)]);
    for q, up, spec in ((walk - south.buffer(.14), .007, stone), (walk.buffer(.005) & south.buffer(.14), .009, kerb)): carpet(q, up, spec, "pavement", .8)
    carpet(ring - edge, .007, stone, "pavement", .45); carpet(edge, .009, kerb, "pavement", .45)
    green_ = unary_union([park, blocks, neigh, land]).buffer(.02).buffer(-.02); asphalt = unary_union([rest, south, far]) - walk - on_; rim = green_.boundary & asphalt.buffer(.06); GROUND.kerb(rim)          # one row of kerb stones where lawn and street meet
    back = green_.boundary & walk.buffer(.06); GROUND.kerb(back, wide=.08)
    d_ = (C[6] - C[0]) / np.linalg.norm(C[6] - C[0]); w_ = C[0] + np.array([-d_[1], d_[0]]) * 5.6; GROUND.wear(LineString([w_ + d_ * 2, w_ + d_ * 86]), (-1.5, 1.5), rest)
    S_ = np.array(south.exterior.coords); mid = [(x, np.mean([p[1] for p in S_ if abs(p[0] - x) < .1])) for x in (-24, 47)]; axis = LineString(long(*map(np.array, mid), 30)); dash = unary_union([LineString([axis.interpolate(k), axis.interpolate(k + 3)]).buffer(.06, cap_style=2) for k in np.arange(0, axis.length - 3, 6)]); carpet(dash & NEAR, .008, dict(kind="lacquer", colour="#d5d3ca", gloss=.2), "lines on the road", .8); GROUND.wear(axis, (-2.4, 2.4), south, seed=3)
    lawn = seen("garden").buffer(-.005); line = G.WALL_IN.buffer(-.50, join_style=2).exterior; strip = line.buffer(.42, cap_style=2, join_style=2) & lawn; strip = unary_union([q.buffer(-.1).buffer(.1) for q in polys(strip) if q.area > 2]); carpet(strip, .01, dict(kind="photo", tex="wood_chips", val=.8), "soil", .8)
    r = np.random.default_rng(5); lav, grass, ball = [], [], []; t = 0.0
    while t < line.length:
        k = int(r.choice([0, 1, 2, 3], p=[.26, .30, .26, .18]))
        for _ in range(int(r.integers(3, 7)) if k < 2 else int(r.integers(1, 4)) if k == 2 else 1):
            q = line.interpolate(min(t, line.length)); x, y = q.x + r.uniform(-.14, .14), q.y + r.uniform(-.14, .14)
            if strip.buffer(-.18).contains(Point(x, y)): z = level(x, y) + .01; (lav.append((x, y, .26, .45, z)) if k == 0 else grass.append((x, y, .24, r.uniform(.5, .8), z)) if k == 1 else ball.append((x, y, r.uniform(.28, .36), r.uniform(.42, .62), z)) if k == 2 else None)
            t += r.uniform(.42, .60) if k < 3 else r.uniform(.6, 1.4)
    K.lavender(lav, "wall lavender"); K.tall_grass(grass, "wall grasses"); K.bushes(ball, "wall balls", seed=6, loose=.15)
    drape(K.lawn(lawn - strip, 0, eyes=eyes, near=52, step=.13, high=.055)); drape(K.lawn(green_.buffer(-.14), 0, eyes=eyes, near=40, step=.19, seed=2, high=.07))
    col = build.collection("garden")
    for k, (x, y) in enumerate(G.PALMS): K.copies(K.palm(k % 3, .55, .66), [(x, y, level(x, y), 2.1 * k, float(r.uniform(.8, 1.1)))], col, f"low palm {k}")
    houses = [MultiPoint(FR[g].out(np.array(B.FULL.exterior.coords))).convex_hull for g in FR]; view = unary_union([unary_union([h, Point(e[:2])]).convex_hull for e in eyes for h in houses if h.distance(Point(e[:2])) < 42]); green = unary_union([park, (land & Polygon([(-24, 88), (-24, -2), (-60, -2), (-60, 88)]))])          # nothing high grows between a camera and the house; no houses in the park
    trees = []
    for _ in range(400):
        p = Point(r.uniform(-48, -9), r.uniform(-1, 88))
        if green.buffer(-1.5).contains(p) and view.buffer(5).disjoint(p) and all(p.distance(Point(q[:2])) > 6.5 for q in trees) and all(p.distance(Point(e[:2])) > 7 for e in eyes): trees.append((p.x, p.y, r.uniform(1.6, 2.6), level(p.x, p.y)))
    return dict(plot=G.OUTER, road=unary_union([street, view, green]), pavement=False, z=FAR, hole=NEAR.buffer(-.05), levels=level, first=17, trees=trees[:16], cars=cars(), ways=W, floors=(4, 5, 5, 6), streets=street, gates=low, lamps=[(axis, float(np.ptp([p[1] for p in S_ if abs(p[0] + 24) < .1]))), (LineString([w_ + d_ * 1, w_ + d_ * 90]), 7.8)])
