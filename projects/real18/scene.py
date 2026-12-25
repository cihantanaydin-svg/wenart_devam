"""real18 for the renders: rooms and layout from the plans, ground and street from the finished clay. The rear flat of floor 3 with its room under the roof is furnished: it looks to the garden (south) and to the morning sun (east)"""
import re
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import Frame, polys, tin
from clay.world import mesh
from projects.real18 import model as M, block as H, ground as G, top as R
from dress import build as B, garden as K, site as D, stuff, tags as T

_, SH = M.load(); MAIN = "block"; FR = {MAIN: Frame()}; BACK = "derelict_airfield_01"                 # the photographed land and clouds behind it all
LAT, NORTH = 39.0, 180.0                                     # sun of the middle of Turkey (no place is named on the sheets); the north arrow points down the sheet: the road lies in the north, y looks south
FLAT, FLOOR = "third/", H.F3                                 # the furnished flat
STOREYS = dict(base=H.BASE, ground=H.GROUND, first=H.F1, second=H.F2, third=H.F3)
NEAR = G.LIMIT.buffer(34, join_style=2); FAR = -2.92         # how far the ground of the clay is carried on; level of the land behind it = the lowest level of the road

RULES = [  # (part, side or space, finish)
    ("*/beams", "in/sill", "room/ceiling"), ("*/roof", "attic", "room/ceiling"), ("*/side dormers", "attic", "room/ceiling"), ("*/front and rear dormer", "attic", "room/ceiling"), ("*/floor slab", "out/floor", "out/terrace"), ("*/beams", "out/floor", "out/terrace"), ("*/window sills", "out", "out/trim"), ("*/chimney*", None, "out/chimney"), ("*/rafter ends", None, "out/fascia"), ("*/edge beam and eaves slab", "edge", "out/fascia"), ("*/side dormers", "out/wall", "out/wall"), ("*/front and rear dormer", "out/wall", "out/wall"),
    ("site/land/road", None, "out/road"), ("site/land/manhole", None, "out/metal"), ("site/garden/garden wall*", None, "out/gardenwall"), ("site/land/wall*", None, "out/gardenwall"), ("site/land/rim*", None, "out/gardenwall"), ("site/land/air shafts*", None, "out/gardenwall"), ("site/land/gratings*", None, "out/metal"), ("site/land/garage door", None, "out/metal")]


def text(k): return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="03_Yazı") if re.search("[A-ZÇĞİÖŞÜ]{2}", e.text)]


def site():
    """rooms are looked for under the beams (2.25 m over the floor), so that no beam cuts a room in two; then every room gets its real ceiling, 10 cm of slab under the next floor"""
    N = dict(third=dict(stair=(4, 6.2), living=(2, 11), kitchen=(5, 11), bed=(1.5, 8.6), bed_rear=(7.5, 12), hall=(5, 9), toilet=(8, 9), bath=(8, 7.5)), attic=dict(study=(4, 9.5), stair=(4, 6.2)))
    S = [T.Storey(n, F, F + 2.31, text(H.PLAN[F]), N.get(n, dict(stair=(4, 6.2))), high=(F + .5, F + 2.22)) for n, F in STOREYS.items()] + [T.Storey("attic", H.ATTIC, 13.87, text("attic"), N["attic"], high=(13.6,))]
    s = D.assemble(M, FR, S, RULES, kinds={FLAT + "bed": "bed", FLAT + "bed_rear": "bed", FLAT + "toilet": "bath", **{f"{n}/stair": "hall" for n in (*STOREYS, "attic")}}, along={FLAT + "living": "y", FLAT + "bed_rear": "y"})
    s["rooms"][MAIN] = [r for r in s["rooms"][MAIN] if r.storey == "attic" or ((H.HOUSE if r.z0 < H.F1 else H.BODY) - unary_union(H.KITCHEN)).intersection(r.area).area > .9 * r.area.area]          # balconies are no rooms
    s["zone"] = lambda c, g: "edge" if g == MAIN and c[2] > 12.3 and R.EAVES.exterior.distance(Point(c[:2])) < .02 else None          # the board round the roof: slab, rafter ends and covering are one band
    doors = {n: [g.bounds for g in H.Plan(SH[H.PLAN[F]]).gaps if H.BODY.buffer(-.3).contains(g) and all(g.distance(k) > .2 for k in H.KITCHEN)] for n, F in STOREYS.items()}          # the frames of the inner doors fill the wall: their openings come from the plan
    for r in s["rooms"][MAIN]:
        r.z1 = H.UP[r.z0] - H.SLAB if r.storey in STOREYS else 14.5          # under the roof: up to the ridge
        for x0, y0, x1, y1 in doors.get(r.storey, []):
            if box(x0, y0, x1, y1).distance(r.area) < .02: r.reach = r.reach | (box(x0 + .012, y0 - .004, x1 - .012, y1 + .004) if x1 - x0 > y1 - y0 else box(x0 - .004, y0 + .012, x1 + .004, y1 - .012))
    return s


def at(x, y, z): return x, y, z


def on(x, y, up=1.65): return x, y, level(x, y) + up         # a place on the ground, by eye height


_G = {}


def level(x, y):
    """height of the ground: the top of the clay, beyond its edge carried on and let down to the level of the land"""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    if "tree" not in _G:
        V, F, n = [], [], 0
        for p in D.kept(M.OUT + "/model.pkl").parts:
            if p.group == "site" and p.kind in ("ground", "paving"): v, f = mesh(p.solid); V.append(v); F.append(f + n); n += len(v)
        _G["tree"] = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True)
    a, b, c, d = G.LIMIT.bounds; p = np.clip([x, y], [a + .02, b + .02], [c - .02, d - .02]); h = _G["tree"].ray_cast(Vector((*map(float, p), 9)), Vector((0, 0, -1)))[0]; t = np.clip((np.hypot(*(p - [x, y])) - 7) / 26, 0, 1); z = h.z if h else FAR; return float(z + (FAR - z) * t * t * (3 - 2 * t))


def seen(*names):
    """what one sees of some parts from above"""
    out = []
    for p in D.kept(M.OUT + "/model.pkl").parts:
        if p.group == "site" and p.name in names: v, f = mesh(p.solid); t = v[f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); out += [Polygon(q[:, :2]).buffer(.002) for q in t[n[:, 2] > 1e-4]]
    return unary_union(out).buffer(-.002)


PLANS = {}
FURNISHED = [FLAT + k for k in ("living", "kitchen", "bed", "bed_rear", "hall", "toilet", "bath")] + ["attic/study"]


def layout(site):
    """kitchen, bath and WC as drawn; living room, bedrooms and the room under the roof have no drawn furniture: placed by their use, balcony doors and 80 cm ways stay free"""
    from dress.layout import Plan
    p = Plan(SH["floor3"], "M-TEF|Aks&Tefriş", FLOOR, site["rooms"][MAIN], "third", box=(-.2, 6.2, 9.2, 14.5)); i = p.item; b = p.box
    wall = lambda k: next(r for r in site["rooms"][MAIN] if r.key == k).area.buffer(-.1, join_style=2).buffer(.1, join_style=2).bounds          # the walls of a room: what is not drawn stands at them
    x0, y0, x1, y1 = wall(FLAT + "kitchen"); hob, fridge = b("59D01"), b("59CEF"); e = x1 - .15; w = y1 - .05 - hob[1]          # e: face of the column in the counter
    i("run", (e - .60, hob[1], e, hob[1] + w), "-x", hob=.44, sink=w - .33, upper=[(0, w)], still=[(.95, "boards")]); i("tall", (x1 - .62, fridge[1], x1, fridge[3]), "-x")
    x0, y0, x1, y1 = wall(FLAT + "bath"); tub = b("59599"); i("basin", "59F50", "-y"); i("tub", (tub[0] + .01, y0 + .09, tub[2] - .01, y0 + .71), "+y"); q = b("59EDC"); i("wc", (q[2] - .44, q[1] + .05, x1 - .01, q[3] - .05), "-x")          # the drawn pan is one to squat over: the kit has none
    x0, y0, x1, y1 = wall(FLAT + "living"); i("sofa3", (x0 + .24, y0 + .70, x0 + 1.19, y0 + 2.90), "+x"); i("coffee", (x0 + 1.65, y0 + 1.25, x0 + 2.25, y0 + 2.35), "+x"); i("tv", (x1 - .42, y0 + 1.0, x1 - .01, y0 + 2.6), "-x"); i("dining", (x1 - 1.53, y0 + 2.87, x1 - .73, y0 + 4.22), "-x", seats=4); i("free", (x0, y1 - .95, x0 + .8, y1 - .2), "+x")
    x0, y0, x1, y1 = wall(FLAT + "bed"); m = (x0 + x1) / 2 + .09; i("bed2", (m - .82, y0 + .03, m + .82, y0 + 2.10), "+y"); i("night", (m - 1.28, y0 + .03, m - .86, y0 + .45), "+y"); i("night", (m + .86, y0 + .03, m + 1.28, y0 + .45), "+y")          # a column stands at the left wall
    x0, y0, x1, y1 = wall(FLAT + "bed_rear"); i("bed1", (x0 + .11, y1 - 2.12, x0 + 1.05, y1 - .11), "-y"); i("night", (x0 + 1.11, y1 - .55, x0 + 1.53, y1 - .13), "-y"); i("closet", (x0 + .01, y0 + 1.0, x0 + .57, y0 + 2.2), "+x"); i("desk", (x1 - .61, y0 + 1.07, x1 - .02, y0 + 2.27), "-x"); i("free", (x1 - .8, y1 - 1.0, x1, y1 - .25), "-x")
    x0, y0, x1, y1 = R.REAR.bounds; i("desk", (x0 + .03, y0 + .82, x0 + .61, y0 + 2.02), "+x", room="attic/study").z = H.ATTIC; i("shelf", (x1 - .33, y0 + 1.15, x1 - .01, y0 + 2.55), "-x", room="attic/study").z = H.ATTIC
    PLANS.update(third=p); return p.items


def outside(F):
    """the room under the roof; chairs and pots on the balconies, lamp and mat at the house door"""
    r = F.rooms["attic/study"]; F.gap[r.key].clear()          # the opening to the dormer is a window over the desk, no door
    for i in F.items:
        if i.room == r.key: F.desk(r, i) if i.kind == "desk" else F.shelf(r, i, high=1.7)          # 1.87 m under the slope
    F.doormat(-.42, 6.15, H.GROUND, 270); F.lamp_wall(0, 5.40, 3.05, 270)
    for k, z in enumerate((H.F1, H.F2, H.F3)):               # the balconies are 90 cm wide inside: olives with their crown over the parapet, grasses, one chair that leaves the way free
        for n, (x, y) in enumerate(((-.45, 13.80), (-.45, -.95), (9.45, -.90), (9.45, 13.30))): F.pot_out(x, y, z, k + n, 1.2, size=.95, grass=(k + n) % 3 == 1)
        for n, (x, y) in enumerate(((-.45, 6.75), (-.45, 5.75), (9.45, 6.75), (9.45, 5.75))): F.pot_out(x, y, z, k + n + 4, size=.6, grass=True)
        F.seat_out(-.46, 12.4, z, 270, w=.7); F.seat_out(-.46, .35, z, 270, w=.7); F.seat_out(9.46, .35, z, 90, w=.7); F.seat_out(9.46, 12.3, z, 90, w=.7)
    F.pot_out(9.40, -.90, H.GROUND, 2, 1.25, size=.95); F.pot_out(.6, -.75, H.GROUND, 3, 1.25, size=.95); F.pot_out(4.2, -1.0, H.GROUND, 5, size=.7, grass=True); F.pot_out(-.45, 12.3, H.GROUND, 4, 1.2, size=.95); F.pot_out(-.72, 5.75, H.GROUND, 6, size=.55, grass=True)


def carpet(area, up, spec, name, step=1.0, at=None):
    """a surface that follows the ground, `up` metres over it, with its edges"""
    at = at or level; out = [mesh(tin(g, lambda x, y: at(x, y) + up, -6, step=step)) for g in polys(area)]; X = np.vstack([v[f] for v, f in out]); n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); flat = np.abs(n[:, 2]) > .3 * np.linalg.norm(n, axis=1)
    return B.mesh_object(name, X, np.where(flat[:, None, None], X[:, :, :2], np.stack([X[:, :, 0] + X[:, :, 1], X[:, :, 2]], 2)), np.zeros(len(X)), [stuff.make(spec)], col=B.collection("land"))


def drape(o):
    """plants scattered on a level field come down on the slope"""
    v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, 2] += [level(x, y) for x, y in v[:, :2]]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); return o


def garden():
    """no plant is drawn (the calculation asks for 12 trees, without a place): lawn, gravel under the balconies, low plants along street and house, small trees at the sides of the rear garden. The street goes on where the clay ends"""
    from projects.real18.views import VIEWS
    eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; x0, y0, x1, y1 = G.LIMIT.bounds; X0, Y0, X1, Y1 = NEAR.bounds; own = seen("front garden", "strip on the entrance side", "garden behind the house and over the garage"); beside = seen("neighbour left", "neighbour right", "behind the plot", "other side of the road")
    far, kerb = [], []                                       # the street beyond the clay: level across as at the edge of the clay, straight on
    for x, a, b in ((x0, X0, x0), (x1, x1, X1)):
        f = G.f1(x); lo, mid, hi = f - 10, f - G.WALK, f; far.append(box(a, lo, b, mid)); kerb.append(box(a, mid, b, hi)); inside = lambda p, q: (lambda x, y: level(x, float(np.clip(y, p + .02, q - .02))))
        carpet(far[-1], 0, dict(kind="photo", tex="asphalt_04", val=.75), "street", 1.6, inside(lo, mid)); carpet(kerb[-1], 0, dict(kind="tiles", size=[.3, .3], stone="concrete_floor_01", to="#a8a297", much=.45, gloss=.12, joint=.006, grout="#6f6a60", differ=.16, tilt=.006), "pavement", 1.6, inside(mid, hi))
    street = unary_union([*far, *kerb]); land = (NEAR - G.LIMIT - street).buffer(-.005); carpet(land, 0, dict(kind="photo", tex="leafy_grass", sat=.95, val=.62), "land beside", 1.8)
    over = unary_union([*H.BALC0, H.LANDING, H.HOUSE.buffer(.45, join_style=2)]); dry = (own & over).buffer(-.01); carpet(dry, .015, dict(kind="photo", tex="gravel_floor_04", val=1.0), "gravel", .8)
    front = LineString([(.45, G.f1(.45) + .50), (8.45, G.f1(8.45) + .50)]); low = front.buffer(.38, cap_style=2) & own; carpet(low, .02, dict(kind="photo", tex="wood_chips", val=.8), "soil", .8); r = np.random.default_rng(5); lav, grass, ball = [], [], []; s = .25
    while s < front.length - .2:
        q = front.interpolate(s); k = int(r.choice([0, 1, 2], p=[.40, .32, .28])); n = int(r.integers(2, 5)) if k < 2 else 1
        for _ in range(n):
            if s > front.length - .2: break
            q = front.interpolate(s); x, y = q.x, q.y + r.uniform(-.14, .14); z = level(x, y) + .01; (lav.append((x, y, .26, .45, z)) if k == 0 else grass.append((x, y, .24, r.uniform(.55, .8), z)) if k == 1 else ball.append((x, y, .27, r.uniform(.42, .55), z))); s += r.uniform(.34, .46)
    K.lavender(lav, "street lavender"); K.tall_grass(grass, "street grasses"); K.bushes(ball, "street balls", seed=6, loose=.12)
    drape(K.lawn((own - over - low).buffer(-.09), 0, eyes=eyes, near=60, step=.12, high=.05)); drape(K.lawn((beside | land).buffer(-.09), 0, eyes=eyes, near=40, step=.16, seed=2, high=.06))
    view = unary_union([unary_union([H.FULL, Point(e[:2])]).convex_hull for e in eyes]).buffer(5)          # nothing high grows between a camera and the house
    trees = [(10.6, 16.6, 1.25), (10.5, 21.6, 1.5)]; shrubs = [(x, 24.0, u) for x, u in ((1.2, .55), (2.3, .45), (6.2, .5), (7.3, .6), (8.4, .45))]
    return dict(plot=G.PLOT, road=unary_union([street, seen("road", "pavement", "mouth of the ramp"), view]), pavement=False, z=FAR, hole=NEAR.buffer(-.05), levels=level, first=24, trees=trees, shrubs=shrubs)
