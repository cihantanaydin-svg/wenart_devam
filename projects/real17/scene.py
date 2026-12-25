"""real17 for the renders: rooms and layout from the plans, ground and streets from the finished clay. The flat at the street corner on the second floor is furnished"""
import re
import numpy as np
from shapely.geometry import LineString, box
from shapely.ops import unary_union
from clay.solid import Frame, polys, tin
from clay.world import mesh
from projects.real17 import model as M, ground as G, openings as O
from dress import build as B, garden as K, site as D, stuff, tags as T

_, SH = M.load(); MAIN = "building"; FR = {MAIN: Frame()}; BACK = "derelict_airfield_01"                 # the photographed land and clouds behind it all
LAT, NORTH = 41.0, 0.0                                       # no north arrow on the sheets; the file stands in the numbers of the national grid (y = north, 41 degrees)
FLOOR = 6.5; FLAT = "second/"                                # the furnished flat
STREETS = box(-25, -90, -5, 90) | box(-25, -28, 90, -17.9)   # 20 m and 10 m wide, as written on the site plan
NEAR = G.LIMIT.buffer(24, join_style=2); FAR = -1.95         # how far the ground of the clay is carried on; level of the land behind it = the lowest written road level

RULES = [  # (part, side or space, finish)
    ("site/land/yard", "path", "out/drive"), ("site/land/yard", "skin", "out/gardenwall"), ("site/land/roads and pavement", None, "out/road"), ("site/garden/low walls*", None, "out/gardenwall"), ("site/garden/light well*", None, "out/gardenwall"), ("site/garden/cover*", None, "out/terrace"), ("site/garden/pump box", None, "out/gardenwall"),
    ("*/* slab", "out/floor", "out/terrace"), ("*/French window surround", None, "out/trim"), ("*/window bands", None, "out/trim"), ("*/window sills", "out", "out/trim"), ("*/air shaft", None, "out/chimney"), ("*/* air shaft", None, "out/chimney"), ("*/flat box*", None, "out/fascia"), ("*/lift tower roof", None, "out/fascia")]


def text(k): return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="mahal", box=(-1.9, -14.8, 14.9, 0)) if "6cm" not in e.text]


def site():
    S = [T.Storey(n, a, b, text(k), high=h) for n, a, b, k, *h in (("basement", -2.8, -.1, "basement"), ("ground", .2, 3.2, "ground"), ("first", 3.5, 6.2, "typical"), ("second", 6.5, 9.2, "typical"), ("third", 9.5, 12.2, "third"), ("attic", 12.5, 14.65, "attic", 12.8))]          # under the roof only the low walls close a flat
    own = {FLAT + "oda": "bed", FLAT + "s_odasi": "office", FLAT + "s_odasi2": "bed", "ground/dukkan": "store", "ground/dukkan2": "store", **{f"{s}/room": "hall" for s in ("ground", "first", "second", "third")}}
    s = D.assemble(M, FR, S, RULES, kinds=own); w = s["world"]; home = w.home; w.home = lambda f, g: [p for p in home(f, g) if p.name != "railing glass"]          # the pane of a railing is no second window
    doors = {k: [f for f in O.cells(SH[p])["holes"] if O.Hole(f, SH[p]).kind != "window"] for k, p in (("first", "typical"), ("second", "typical"), ("third", "third"))}                       # doors in thin walls leave no recess in the clay: their openings come from the plan
    s["rooms"][MAIN] = [r for r in s["rooms"][MAIN] if r.storey != "attic" or any("SALON" in t for t in r.texts)]           # terraces and gutters are no rooms
    for r in s["rooms"][MAIN]:
        if r.storey == "attic": inner = max(polys(r.area.buffer(-.12, join_style=2)), key=lambda q: q.area).buffer(.125, join_style=2); r.reach = r.reach - (r.area - inner); r.area = r.area & inner           # beside the terrace door only the roof box closes the wall
        r.reach = unary_union([r.reach, *(f.buffer(.004, join_style=2) for f in doors.get(r.storey, []) if f.distance(r.area) < .02)])
        r.area = r.area.buffer(.03, join_style=2).buffer(-.03, join_style=2)                                                # the casings of the windows are no corners of the room
    _, foot, park, _ = G.drawn(SH); walk = K.Polygon(foot).buffer(G.PATH + .01); bays = unary_union([K.Polygon(q) for q in park])
    s["zone"] = lambda c, g: None if g != "site" else "path" if walk.contains(K.Point(c[:2])) else "skin" if bays.distance(K.Point(c[:2])) < .001 else None; return s            # skin: a film of earth, 0.05 mm, on the low walls of the parking places (page.md)


def at(x, y, z): return x, y, z


def on(x, y, up=1.65): return x, y, level(x, y) + up         # a place on the ground, by eye height


_G = {}


def level(x, y):
    """height of the ground: the top of the clay, beyond its edge carried on and let down to the level of the land"""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    if not _G:
        V, F, n = [], [], 0
        for p in D.kept(M.OUT + "/model.pkl").parts:
            if p.group == "site" and p.kind in ("ground", "paving"): v, f = mesh(p.solid); V.append(v); F.append(f + n); n += len(v)
        _G["t"] = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True)
    a, b, c, d = G.LIMIT.bounds; p = np.clip([x, y], [a + .02, b + .02], [c - .02, d - .02]); h = _G["t"].ray_cast(Vector((*map(float, p), 9)), Vector((0, 0, -1)))[0]; t = np.clip((np.hypot(*(p - [x, y])) - 7) / 16, 0, 1); z = h.z if h else FAR; return float(z + (FAR - z) * t * t * (3 - 2 * t))


PLANS = {}


def layout(site):
    """kitchen, bath and WC as drawn; the living room and the sleeping rooms have no drawn furniture: placed by their use, 80 cm ways stay free"""
    from dress.layout import Plan
    s = SH["typical"]; R = {r.key: r.area.buffer(-.1).buffer(.1, join_style=2).bounds for r in site["rooms"][MAIN]}; p = Plan(s, "TEFRİŞ", FLOOR, site["rooms"][MAIN], "second", box=(-1.9, -14.8, 14.9, -7.1)); i = p.item
    def d(h): q = np.vstack([s.pts(e) for e in s.ents(layer="TEFRİŞ", box=(-1.9, -14.8, 14.9, -7.1)) if e.handle == h]); return (*map(float, q.min(0)), *map(float, q.max(0)))          # one drawn block: hob, sink and fridge touch the counter
    x0, y0, x1, y1 = R[FLAT + "mutfak"]; f, hob, bowl = d("B9E7"), d("B9E5"), d("B9E6"); e = f[0] - .01; mid = lambda b, t: e - b[0] - t * (b[2] - b[0])
    i("run", (x0 + .01, y0 + .05, e, hob[3] + .03), 179.0, sink=mid(bowl, .74), hob=mid(hob, .5), dish=mid(bowl, .74) - .58, upper=[(0, e - x0 - .01)], still=[(.30, "coffee"), (.62, "jars"), (2.35, "boards"), (3.85, "herbs")]); i("tall", (f[0], y0 + .01, f[2] + .03, f[3]), "+y")
    i("basin", "BA99", "+y"); b = p.box("BA98"); i("wc", (b[0], b[1], R[FLAT + "banyo"][2], b[3]), "-x"); i("shower", "BA97", "-x", glass=("front", "left"), door=.45); i("basin", "BA96", "+y"); w = p.box("BA95"); q = R[FLAT + "wc"]; i("wc", (q[2] - .55, w[1] + .05, q[2], w[3] - .05), "-x")
    q = R[FLAT + "dus"]; i("shower", (q[0], q[3] - .70, q[0] + .95, q[3]), "-y", glass=("front", "right"), door=.45)
    x0, y0, x1, y1 = R[FLAT + "salon2"]; x0 = min(q[0] for r in p.rooms if r.key == FLAT + "salon2" for q in r.area.exterior.coords if q[1] < y0 + .05); m = x0 + 2.75;          # the corner, not the window recess
    i("sofa3", (m - 1.12, y1 - 1.18, m + 1.12, y1 - .24), "-y"); i("coffee", (m - .5, y1 - 2.2, m + .5, y1 - 1.6), "-y"); i("tv", (m - 1.0, y0 + .01, m + 1.0, y0 + .43), "+y"); i("armchair", (x0 + .55, y0 + .62, x0 + 1.35, y0 + 1.42), 140); i("dining", (x1 - 1.75, y1 - 1.57, x1 - .35, y1 - .77), "-y", seats=4)
    x0, y0, x1, y1 = R[FLAT + "oda"]; i("bed2", (x1 - 2.36, y1 - 2.02, x1 - .88, y1 - .01), "-y"); i("night", (x1 - 2.82, y1 - .44, x1 - 2.40, y1 - .01), "-y"); i("free", (x1 - .85, y0 + .05, x1 - .05, y0 + .8), "+y")          # no plant beside the column
    x0, y0, x1, y1 = R[FLAT + "s_odasi2"]; i("bed1", (x1 - 2.25, y1 - 1.1, x1 - .22, y1 - .12), "-x"); i("desk", (x0 + .02, y1 - 1.3, x0 + .58, y1 - .1), "+x"); i("closet", (x0 + 1.15, y0 + .09, x0 + 2.65, y0 + .66), "+y"); q = R[FLAT + "antre"]; i("closet", (q[0] + .02, q[3] - .39, q[0] + 1.92, q[3] - .01), "-y")
    x0, y0, x1, y1 = R[FLAT + "s_odasi"]; i("desk", (x1 - 1.0, y0 + .2, x1 - .40, y0 + 1.4), "-x"); i("shelf", (x0 + .95, y0 + .01, x0 + 2.25, y0 + .31), "+y"); PLANS.update(second=p); return p.items


FURNISHED = [FLAT + k for k in ("salon2", "mutfak", "antre", "banyo", "wc", "oda", "dus", "s_odasi", "s_odasi2")]


def outside(F):
    """the dining table of the living room, shelves and light in the two shops, pots on the balconies"""
    from dress.furnish import _foot
    from dress.layout import Item
    r = F.rooms[FLAT + "salon2"]; i = next(q for q in F.items if q.kind == "dining"); t = F.table_set(r, i, "table", "chair", 4); F.lamp_over(i.x, i.y, r, "pendant_table"); F.style_top(i, t, "table")
    for g in F.made:                                         # paper roll and brush beside the pan need 80 cm of wall: here a wall and a shower stand closer
        for o in [o for o in g.obs if g.name == "wc" and max(abs((o.matrix_basis @ K.mathutils.Vector(v)).x) for v in o.bound_box) > .21]: g.obs.remove(o); K.bpy.data.objects.remove(o)
    for g in F.made:                                         # the middle of the hall lies in the way of the living room door: its lamp hangs a metre further on
        if g.name.startswith("pendant") and g.root.location.z > FLOOR and F.rooms[FLAT + "antre"].area.contains(K.Point(g.root.location[:2])): g.root.location.x += 1.0
    for k, key in enumerate(("ground/dukkan", "ground/dukkan2")):
        r = F.rooms[key]; x0, y0, x1, y1 = r.area.bounds; full = []
        for n, (e, t0, t1) in enumerate(F.free_walls(r, 1.6)):
            u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); c = e[0] + u * (t0 + t1) / 2 + e[2] * .21; it = Item("shelf", key, *map(float, c), min(t1 - t0 - .2, 4.2), .34, float(np.degrees(np.arctan2(e[2][0], -e[2][1]))), r.z0)
            if r.area.contains(_foot(it)) and all(LineString([q.a, q.b]).distance(K.Point(c)) > 1.5 for q in F.gap[key] if q.glass) and not any(_foot(it).intersects(q) for q in full): F.shelf(r, it, 7 * k + n); full.append(_foot(it).buffer(.7))
        F.spots(r, [(x, y) for x in np.arange(x0 + 1, x1, 1.9) for y in np.arange(y0 + 1, y1, 1.6) if r.area.buffer(-.4).contains(K.Point(x, y))], 3500)
    for z in (3.5, 6.5, 9.5): F.pot_out(-.75, -13.45, z, int(z), 1.45, size=.85); F.pot_out(.05, -13.6, z, 1, size=.6, grass=True); F.pot_out(13.6, -13.4, z, 2, 1.3, size=.8); F.pot_out(-.7, -.7, z, int(z) + 1, 1.35, size=.8)


def carpet(area, up, spec, name, step=1.0):
    """a surface that follows the ground, `up` metres over it, with its edges"""
    out = [mesh(tin(g, lambda x, y: level(x, y) + up, -5, step=step)) for g in polys(area)]; X = np.vstack([v[f] for v, f in out]); n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); flat = np.abs(n[:, 2]) > .3 * np.linalg.norm(n, axis=1)
    return B.mesh_object(name, X, np.where(flat[:, None, None], X[:, :, :2], np.stack([X[:, :, 0] + X[:, :, 1], X[:, :, 2]], 2)), np.zeros(len(X)), [stuff.make(spec)], col=B.collection("land"))


def drape(o):
    """plants scattered on a level field come down on the slope"""
    v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, 2] += [level(x, y) for x, y in v[:, :2]]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); return o


def garden():
    """no plant is drawn: grass on the banks and on the plots beside. The streets go on where the clay ends, with a pavement along the plot"""
    from projects.real17.views import VIEWS
    ring, foot, park, _ = G.drawn(SH); plot, house = K.Polygon(ring), K.Polygon(foot); eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; w = {p.name: p for p in D.kept(M.OUT + "/model.pkl").parts if p.group == "site"}; bays = [K.Polygon(q) for q in park]
    hard = unary_union([house.buffer(G.PATH + .02), *(q.buffer(.16, join_style=2) for q in bays), T.cut_at([w["steps to the shops"]], -3).buffer(.03), T.cut_at([w["cover of the buried water tank"]], .1).buffer(.06), T.cut_at([w["pump box"]], .5).buffer(.04)])
    B_ = G.LIMIT.buffer(-.01); road = dict(kind="photo", tex="asphalt_04", val=.75); carpet((NEAR & STREETS) - B_, 0, road, "streets", 1.6); carpet(NEAR - STREETS - B_, 0, dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7), "land beside", 1.6)
    e = ring[2]; block = unary_union([plot, box(ring[0][0], 0, 90, 90), box(e[0] - .5, e[1], 90, 90)]); way = (block.buffer(1.6, join_style=2, mitre_limit=2) - block) & NEAR.buffer(-.1); low = unary_union([q.buffer(.3) for q in bays]).buffer(1.7, join_style=2)
    stone = dict(kind="tiles", size=[.3, .3], stone="concrete_floor_01", to="#a8a297", much=.45, gloss=.12, joint=.006, grout="#6f6a60", differ=.16, tilt=.006); kerb = dict(kind="tiles", size=[1.0, .5], stone="concrete_floor_01", to="#b9b5ac", much=.4, gloss=.15, joint=.008, grout="#7d786f", differ=.1); edge = way - block.buffer(1.46, join_style=2, mitre_limit=2)
    for a, up, spec in ((way - edge - low, .11, stone), ((way - edge) & low, .03, stone), (edge - low, .12, kerb), (edge & low, .04, kerb)): carpet(a, up, spec, "pavement", .8)
    dash = [box(-15.06, y, -14.94, y + 3) for y in np.arange(-15.5, 26, 6)] + [box(-15.06, y - 3, -14.94, y) for y in (-30.5, -36.5, -42.5)] + [box(x, -23.05, x + 3, -22.95) for x in np.arange(-2, 42, 6)]; carpet(unary_union(dash) & NEAR, .008, dict(kind="lacquer", colour="#e6e4dc", gloss=.2), "lines on the road", .8)
    drape(K.lawn(plot - hard, 0, eyes=eyes, near=60, step=.12, high=.055)); drape(K.lawn((NEAR - STREETS - plot).buffer(-.1), 0, eyes=eyes, near=44, step=.20, seed=2, high=.07))
    view = unary_union([unary_union([house, K.Point(e[:2])]).convex_hull for e in eyes])          # nothing grows between a camera and the house
    return dict(plot=plot, road=STREETS | view, pavement=False, z=FAR, hole=NEAR.buffer(-.05), levels=level, first=17)
