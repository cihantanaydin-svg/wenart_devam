"""real17 for the renders: rooms and layout from the plans, ground and streets from the finished clay. The flat at the street corner on the second floor is furnished"""
import re
import numpy as np
from shapely.geometry import LineString, box
from shapely.ops import unary_union
from clay.solid import Frame, polys
from projects.real17 import model as M, ground as G, openings as O
from dress import garden as K, site as D, tags as T
from dress.slope import Slope

_, SH = M.load(); MAIN = "building"; FR = {MAIN: Frame()}; BACK = "kloofendal_48d_partly_cloudy_puresky"                 # the photographed clouds; the land to the horizon is ours
LAT, NORTH = 41.0, 0.0                                       # no north arrow on the sheets; the file stands in the numbers of the national grid (y = north, 41 degrees)
FLOOR = 6.5; FLAT = "second/"                                # the furnished flat
STREETS = box(-25, -90, -5, 90) | box(-25, -28, 90, -17.9)   # 20 m and 10 m wide, as written on the site plan
NEAR = G.LIMIT.buffer(24, join_style=2); FAR = -1.95         # how far the ground of the clay is carried on; level of the land behind it = the lowest written road level

RULES = [  # (part, side or space, finish)
    ("site/land/yard", "path", "out/drive"), ("site/land/yard", "skin", "out/gardenwall"), ("site/land/roads and pavement", None, "out/road"), ("site/garden/low walls*", None, "out/gardenwall"), ("site/garden/light well*", None, "out/gardenwall"), ("site/garden/cover*", None, "out/terrace"), ("site/garden/pump box", None, "out/gardenwall"),
    ("*/* slab", "out/floor", "out/terrace"), ("*/French window surround", None, "out/trim"), ("*/window bands", None, "out/trim"), ("*/window sills", "out", "out/trim"), ("*/air shaft", None, "out/chimney"), ("*/* air shaft", None, "out/chimney"), ("*/flat box*", None, "out/fascia"), ("*/lift tower roof", None, "out/fascia")]


def text(k): return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="mahal", box=(-1.9, -14.8, 14.9, 0)) if "6cm" not in e.text]


def site():
    S = [T.Storey(n, a, b, text(k), high=h) for n, a, b, k, *h in (("basement", -2.8, -.1, "basement"), ("ground", .2, 3.2, "ground"), ("first", 3.5, 6.2, "typical"), ("second", 6.5, 9.2, "typical"), ("third", 9.5, 12.2, "third"), ("attic", 12.5, 14.65, "attic", 12.8))]          # under the roof the low walls and the closed doors part the rooms
    own = {FLAT + "oda": "bed", FLAT + "s_odasi": "office", FLAT + "s_odasi2": "bed", "ground/dukkan": "shop", "ground/dukkan2": "shop", **{f"{s}/room": "hall" for s in ("ground", "first", "second", "third")}}
    s = D.assemble(M, FR, S, RULES, kinds=own); # doors in thin walls leave no recess in the clay
    doors = {k: [f for f in O.cells(SH[p])["holes"] if O.Hole(f, SH[p]).kind != "window"] for k, p in (("first", "typical"), ("second", "typical"), ("third", "third"), ("attic", "attic"))}                       # doors in thin walls leave no recess in the clay: their openings come from the plan
    top = T.cut_at([p for p in s["world"].parts if p.full == "building/6 attic/guard at the stair"], 13.0).buffer(.1)
    s["rooms"][MAIN] = [r for r in s["rooms"][MAIN] if r.storey != "attic" or any(re.search("SALON|ODA|ANTRE|BANYO", t) for t in r.texts) or r.area.intersects(top)]           # terraces, gutters and the lift tower are no rooms, the head of the stair is one
    for r in s["rooms"][MAIN]:
        if r.storey == "attic": r.z1 = 15.72          # up to the ridge
        if r.storey == "attic" and not r.texts: r.key = "attic/room"; s["kinds"][r.key], s["cover"][r.key] = "hall", "ceramic"
    for r in s["rooms"][MAIN]:
        if r.storey == "attic": inner = max(polys(r.area.buffer(-.12, join_style=2)), key=lambda q: q.area).buffer(.125, join_style=2); r.reach = r.reach - (r.area - inner); r.area = r.area & inner           # beside the terrace door only the roof box closes the wall
        r.reach = unary_union([r.reach, *(f.buffer(.004, join_style=2) for f in doors.get(r.storey, []) if f.distance(r.area) < .02)])
        r.area = r.area.buffer(.03, join_style=2).buffer(-.03, join_style=2)                                                # the casings of the windows are no corners of the room
    _, foot, park, _ = G.drawn(SH); walk = K.Polygon(foot).buffer(G.PATH + .01); bays = unary_union([K.Polygon(q) for q in park])
    s["zone"] = lambda c, g: None if g != "site" else "path" if walk.contains(K.Point(c[:2])) else "skin" if bays.distance(K.Point(c[:2])) < .001 else None; return s            # skin: a film of earth, 0.05 mm, on the low walls of the parking places (page.md)


def at(x, y, z): return x, y, z


PLANS = {}
DRAWN = {k: (SH[p], "TEFRİŞ") for k, p in (("first", "typical"), ("second", "typical"), ("third", "third"), ("attic", "attic"))}          # where the plans draw furniture: dress/whole.py looks there first
GROUND = Slope(M.OUT, G.LIMIT, FAR, carry=6, even=True); level, on, carpet, drape = GROUND.level, GROUND.on, GROUND.carpet, GROUND.drape          # height of the ground; a place on it by eye height; surfaces and plants that follow it


def layout(site):
    """kitchen, bath and WC as drawn (the basin of the WC is only 22 cm deep: the drawn one stands in the way of the door); the living room and the sleeping rooms have no drawn furniture: placed by their use, 80 cm ways stay free"""
    from dress.layout import Plan
    s = SH["typical"]; R = {r.key: r.area.buffer(-.1).buffer(.1, join_style=2).bounds for r in site["rooms"][MAIN]}; p = Plan(s, "TEFRİŞ", FLOOR, site["rooms"][MAIN], "second", box=(-1.9, -14.8, 14.9, -7.1)); i = p.item
    def d(h): q = np.vstack([s.pts(e) for e in s.ents(layer="TEFRİŞ", box=(-1.9, -14.8, 14.9, -7.1)) if e.handle == h]); return (*map(float, q.min(0)), *map(float, q.max(0)))          # one drawn block: hob, sink and fridge touch the counter
    x0, y0, x1, y1 = R[FLAT + "mutfak"]; f, hob, bowl = d("B9E7"), d("B9E5"), d("B9E6"); e = f[0] - .01; mid = lambda b, t: e - b[0] - t * (b[2] - b[0])
    i("run", (x0 + .01, y0 + .05, e, hob[3] + .03), 179.0, sink=mid(bowl, .74), hob=mid(hob, .5), dish=mid(bowl, .74) - .58, upper=[(0, e - x0 - .01)], still=[(.30, "coffee"), (.62, "jars"), (2.35, "boards"), (3.85, "herbs")]); i("tall", (f[0], y0 + .01, f[2] + .03, f[3]), "+y")
    i("basin", "BA99", "+y"); b = p.box("BA98"); i("wc", (b[0], b[1], R[FLAT + "banyo"][2], b[3]), "-x"); i("shower", "BA97", "-x", glass=("front", "left"), door=.45); b = p.box("BA96"); i("basin", (b[0], b[1], b[2], b[1] + .22), "+y"); w = p.box("BA95"); q = R[FLAT + "wc"]; i("wc", (q[2] - .55, w[1] + .05, q[2], w[3] - .05), "-x")
    q = R[FLAT + "dus"]; i("shower", (q[0], q[3] - .70, q[0] + .95, q[3]), "-y", glass=("front", "right"), door=.45)
    x0, y0, x1, y1 = R[FLAT + "salon2"]; x0 = min(q[0] for r in p.rooms if r.key == FLAT + "salon2" for q in r.area.exterior.coords if q[1] < y0 + .05); m = x0 + 2.75;          # the corner, not the window recess
    i("sofa3", (m - 1.12, y1 - 1.18, m + 1.12, y1 - .24), "-y"); i("coffee", (m - .5, y1 - 2.2, m + .5, y1 - 1.6), "-y"); i("tv", (m - 1.0, y0 + .01, m + 1.0, y0 + .43), "+y"); i("armchair", (x0 + .55, y0 + .62, x0 + 1.35, y0 + 1.42), 140); i("dining", (x1 - 1.56, y1 - 1.57, x1 - .16, y1 - .77), "-y", seats=4)          # 75 cm between the end of the table and the sofa
    x0, y0, x1, y1 = R[FLAT + "oda"]; i("bed2", (x1 - 2.60, y1 - 2.02, x1 - 1.12, y1 - .01), "-y"); i("night", (x1 - 1.08, y1 - .44, x1 - .66, y1 - .01), "-y"); i("free", (x1 - .85, y0 + .05, x1 - .05, y0 + .8), "+y"); i("free", (x0 + .02, y0 + .05, x0 + .9, y0 + 1.2), "+y")          # no plant beside the column nor before the door leaf at the left wall
    x0, y0, x1, y1 = R[FLAT + "s_odasi2"]; i("bed1", (x1 - 2.25, y1 - 1.1, x1 - .22, y1 - .12), "-x"); i("desk", (x0 + .02, y1 - 1.3, x0 + .58, y1 - .1), "+x"); i("closet", (x0 + 1.15, y0 + .09, x0 + 2.65, y0 + .66), "+y"); q = R[FLAT + "antre"]; i("closet", (q[0] + .02, q[3] - .39, q[0] + 1.92, q[3] - .01), "-y")
    x0, y0, x1, y1 = R[FLAT + "s_odasi"]; i("desk", (x1 - 1.0, y0 + .2, x1 - .40, y0 + 1.4), "-x"); i("shelf", (x0 + .95, y0 + .01, x0 + 2.25, y0 + .31), "+y"); PLANS.update(second=p); return p.items


FURNISHED = [FLAT + k for k in ("salon2", "mutfak", "antre", "banyo", "wc", "oda", "dus", "s_odasi", "s_odasi2")]


def outside(F):
    """pots and a chair on the balconies, on every floor something else"""
    for k, z in enumerate((3.5, 6.5, 9.5)):
        if k == 1: F.seat_out(-.66, -13.35, z, 270, w=.7); F.pot_out(13.6, -13.4, z, 4, size=.8, grass=True); F.pot_out(-.7, -.7, z, 7, 1.5, size=.85)
        else: F.pot_out(-.75, -13.45, z, int(z), 1.45 - .12 * k, size=.85 - .1 * k); F.pot_out(13.6, -13.4, z, 2 + k, 1.3, size=.8); F.pot_out(-.7, -.7, z, 5, size=.7, grass=True) if k else F.seat_out(-.66, -.72, z, 270, w=.7)
        if k == 2: F.pot_out(.05, -13.6, z, 1, size=.6, grass=True)


def garden():
    """no plant is drawn: grass on the banks and on the plots beside. The streets go on where the clay ends, with a pavement along the plot"""
    from projects.real17.views import VIEWS
    ring, foot, park, _ = G.drawn(SH); plot, house = K.Polygon(ring), K.Polygon(foot); eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; w = {p.name: p for p in D.kept(M.OUT + "/model.pkl").parts if p.group == "site"}; bays = [K.Polygon(q) for q in park]
    hard = unary_union([house.buffer(G.PATH + .02), *(q.buffer(.16, join_style=2) for q in bays), T.cut_at([w["steps to the shops"]], -3).buffer(.03), T.cut_at([w["cover of the buried water tank"]], .1).buffer(.06), T.cut_at([w["pump box"]], .5).buffer(.04)])
    corner = box(-5.02, -18.1, -2, -15) - plot          # where the two streets meet the plot has its corner cut off: street, no lawn
    B_ = G.LIMIT.buffer(-.01); road = dict(kind="photo", tex="asphalt_04", val=.75); carpet((NEAR & STREETS) - B_, 0, road, "streets", 1.6); carpet(NEAR - STREETS - corner - B_, 0, dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7), "land beside", 1.6)
    e = ring[2]; block = unary_union([plot, box(ring[0][0], 0, 90, 90), box(e[0] - .5, e[1], 90, 90)]); way = (block.buffer(1.6) - block) & NEAR.buffer(-.1) & (STREETS | corner).buffer(.01); low = unary_union([q.buffer(.3) for q in bays]).buffer(1.7, join_style=2)
    stone, kerb = K.SLABS, K.KERBS; edge = way - block.buffer(1.46)
    carpet(way - edge, .007, stone, "pavement", .45); carpet(edge, .009, kerb, "pavement", .45)          # let into the street: the clay is the truth, a raised path would hide the lowest steps
    dash = [box(-15.06, y, -14.94, y + 3) for y in np.arange(-15.5, 26, 6)] + [box(-15.06, y - 3, -14.94, y) for y in (-30.5, -36.5, -42.5)] + [box(x, -23.05, x + 3, -22.95) for x in np.arange(-2, 42, 6)]; carpet(unary_union(dash) & NEAR, .008, dict(kind="lacquer", colour="#d5d3ca", gloss=.2), "lines on the road", .8)
    asphalt = (STREETS | corner) & NEAR; asphalt = asphalt - way; axes = LineString([(-15, -90), (-15, 90)]), LineString([(-14, -23), (90, -23)]); [GROUND.wear(a & NEAR, l, asphalt, seed=k + 2) for k, (a, l) in enumerate(zip(axes, ((-6.2, -2.6, 2.6, 6.2), (-1.9, 1.9))))]
    beside = NEAR - STREETS - corner - plot; rim = beside.buffer(-.2).buffer(.2, join_style=2).boundary & (STREETS | corner).buffer(.05) & NEAR.buffer(-.1); near = way.buffer(.1); GROUND.kerb(rim & near, wide=.08); GROUND.kerb(rim - near)          # an edging behind the pavement, a kerb where the lawn meets the street
    drape(K.lawn(plot - hard, 0, eyes=eyes, near=60, step=.12, high=.055)); drape(K.lawn(beside.buffer(-.14), 0, eyes=eyes, near=44, step=.20, seed=2, high=.07))
    view = unary_union([unary_union([house, K.Point(e[:2])]).convex_hull for e in eyes])          # nothing grows between a camera and the house
    return dict(plot=plot, road=STREETS | view, cars=[(7.5, -21.0, 270, "graphite"), (-8.1, 13.5, 180, "compact silver")], pavement=False, gates=low | T.cut_at([w["steps to the shops"]], -3).buffer(1.2), z=FAR, hole=NEAR.buffer(-.05), levels=level, first=17, floors=(3, 4, 4, 5), ways=[(LineString([(-15.8, -400), (-15.8, 400)]), 18.4), (LineString([(-15.8, -23.75), (400, -23.75)]), 8.5)], streets=STREETS)          # the drawn places stay free, one car at the kerb of each street
