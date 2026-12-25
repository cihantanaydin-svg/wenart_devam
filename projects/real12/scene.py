"""real12 for the renders: rooms from the plans, ground and streets from the finished clay. Office 2 on the ground floor is furnished (lobby in the south, desks behind the high north glass) and one office of the first floor with a glass wall to the court"""
import re
from dataclasses import replace
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union
from clay.solid import Frame, polys, prism
from clay.world import mesh
from projects.real12 import model as M, ground as G, floors as H
from dress import garden as K, site as D, tags as T
from dress.slope import Slope

_, _, SH = M.load(); MAIN = "building"; FR = {MAIN: Frame()}; BACK = "kloofendal_48d_partly_cloudy_puresky"              # SH: the sheets from their blocks, they carry the room names. The photographed clouds stand behind it all, the land is ours
LAT, NORTH = 37.0, 0.0                                       # sun of the south coast of Turkey; the north arrow of the ground floor plan points along y
NEAR = G.LIMIT.buffer(30, join_style=2); FAR = -.8           # how far the ground of the clay is carried on; level of the land behind it: between the two roads

RULES = [  # (part, side or space, finish)
    ("site/land/roads", None, "out/road"), ("site/garden/garden walls", None, "out/poolrim"), ("site/garden/kerbs", None, "out/poolrim"), ("site/garden/walls of the ramp", None, "out/gardenwall"), ("site/garden/light well*", None, "out/gardenwall"), ("site/garden/grating*", None, "out/metal"), ("site/garden/platform of the car lift", None, "out/metal"),          # the detail of the garden wall names stone
    ("*/roof of the basement", None, "out/gardenwall"), ("*/vaults", None, "out/fascia"), ("*/roofs of the escape houses", None, "out/fascia"), ("*/coping of the towers", None, "out/trim"), ("*/sun breaker", None, "out/trim"), ("*/edge beam", "out", "out/trim"), ("*/band round*", None, "out/trim"),
    ("*/glass guards of the gallery", None, "out/glass"), ("*/lift doors", None, "out/metal"), ("*/court terrace", "in/sill", "office/ceiling"), ("*/* slab", "out/floor", "out/terrace")]


def text(k): return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="yazi-mahal.*") if re.search("[A-ZÇĞİÖŞÜ]{2}", e.text)]


BARE = ("north glass", "glass of the north corners", "south glass", "east glass", "glass walls inside", "posts of the glass walls inside", "glass in the doors")          # high fixed glass and glass walls inside: no curtains and no window handles


UNDER = H.COURT | H.GATE                                     # what lies under the terrace of the court


def site():
    """rooms: the clay leaves the joint between the twin columns open to the street, the wall between the offices ends 22 cm (south) and 4 cm (north) before the glass, the corners of the court glass stay open by 1 cm: closed here to find the rooms, not in the picture"""
    S = [T.Storey("ground", 0, 2.68, text("ground"), dict(office1="OFİS-1", office2="OFİS-2")), T.Storey("mezz", 3.0, 5.18, text("mezz"), high=(5.16,))] + [T.Storey(n, F, F + 2.68, text("f1"), dict(meeting=(28, 51.5))) for n, F in zip(("first", "second", "third"), H.FL)]
    s = D.assemble(M, FR, [], RULES); w = s["world"]; home = w.home; shut = lambda g, a, b: replace(w.parts[0], solid=prism(g, a, b), kind="wall")
    joints = [shut(H.twog(box(18.33, 52.01, 18.41, 52.59)) | box(22.85, 52.3, 23.08, 52.56) | box(22.85, 21.02, 23.08, 21.3), 0, 5.18), shut(H.twog(unary_union([Point(18.344, y).buffer(.02) for y in (30.46, 42.2)])), 6.98, H.ROOF)]
    R = s["rooms"][MAIN] = T.spaces(home(FR[MAIN], MAIN) + joints, S)[0]; s["kinds"] = {r.key: T.kind_of(r.texts) for r in R}; s["cover"] = {r.key: "ceramic" for r in R}          # section A-A names ceramic tiles on every floor
    for r in R:
        if r.storey == "mezz" and (r.area - UNDER).area > 1: r.z1 = 5.35          # beside the court the steel floor is the ceiling, 17 cm higher than the slab of the court terrace
    w.home = lambda f, g: [p for p in home(f, g) if p.name not in BARE]; return s


def at(x, y, z): return x, y, z


GROUND = Slope(M.OUT, G.LIMIT, FAR, 26, carry=6, even=True); level, on, carpet, drape = GROUND.level, GROUND.on, GROUND.carpet, GROUND.drape          # height of the ground; a place on it by eye height; surfaces and plants that follow it
PLANS = {}
FURNISHED = ["ground/office1", "ground/office2", "first/meeting"]


def layout(site):
    """no office furniture is drawn: placed by its use. Doors, stairs and the ways between them stay free (90 cm and more), desks stand with their side to the north glass"""
    from dress.layout import Plan
    R = site["rooms"][MAIN]; g, f = (Plan(SH[k], "tefris.*", z, R, n) for k, z, n in (("ground", 0, "ground"), ("f1", H.FL[0], "first"))); b = {r.key: r.area.buffer(-.3, join_style=2).buffer(.3, join_style=2).bounds for r in R}
    def desks(plan, x, y, n, w=1.6, d=.8):
        """a table of 2 x n desks, x: its middle, y: its south end; one half looks west, the other east"""
        for k in range(n): plan.item("worktop", (x - d, y + k * w, x, y + (k + 1) * w), "-x"); plan.item("worktop", (x, y + k * w, x + d, y + (k + 1) * w), "+x")
    x0, y0, x1, y1 = b["ground/office2"]; e = H.twog(H.BODY).bounds[2] - .25          # e: inner face of the east wall
    desks(g, 28.6, 43.0, 3); desks(g, 34.7, 43.0, 3); desks(g, 38.1, 43.0, 3); g.item("shelf", (e - .36, 41.2, e - .01, 43.8), "-x"); g.item("shelf", (e - .36, 46.4, e - .01, 49.0), "-x")
    g.item("meeting", (34.4, 50.35, 37.0, 51.4), "-y", seats=8)          # at the high glass
    g.item("reception", (23.95, 28.8, 26.75, 29.6), "-y"); g.item("sofa2", (30.40, 26.75, 31.30, 28.45), "-x"); g.item("coffee", (29.25, 27.1, 29.85, 28.1), "-x"); g.item("armchair", (27.95, 26.65, 28.75, 27.45), "+x"); g.item("armchair", (27.95, 27.85, 28.75, 28.65), "+x")
    desks(g, 13.0, 43.0, 2); desks(g, 13.0, 34.0, 2)
    x0, y0, x1, y1 = b["first/meeting"]; f.item("meeting", (26.85, 50.8, 29.35, 51.9), "-y", seats=8); f.item("shelf", (x0 + .01, 50.2, x0 + .36, 52.8), "+x"); PLANS.update(ground=g, first=f); return g.items + f.items


def room_of(F, g):
    """the room a placed thing stands or hangs in"""
    x, y, z = g.root.location; return min((r for r in F.rooms.values() if r.z0 - .01 < z < r.z1 + .01), key=lambda r: r.area.distance(Point(x, y)))


def outside(F):
    """on the terrace of the court sofas and olives, two large pots at the entrance; lamps in the corridors and offices one sees through the court glass, the high glass and round the gallery. Lamps go up to the ceiling that is really over them (the rooms behind the high glass are two storeys high) and hang nowhere in a stair; the curtains behind the other 60 windows do without their finest folds: nobody sees them from the street"""
    F.lounge(24.3, 39.0, 5.5, 180, w=2.0, chairs=((-1.7, -1.5, 90), (1.7, -1.5, 270)), table=(0, -1.5)); [F.pot_out(x, y, 5.5, k, 1.9, size=1.3) for k, (x, y) in enumerate(((21.8, 41.2), (28.4, 41.2), (28.4, 35.4), (21.8, 31.6)))]; F.pot_out(28.4, 38.3, 5.5, 5, size=1.2, grass=True); F.pot_out(21.8, 36.4, 5.5, 6, size=1.2, grass=True)
    for x, k in ((24.1, 1), (28.05, 2)): F.pot_out(x, 20.5, 0, k, 1.7, size=1.2)          # beside the two doors
    for r in [F.rooms["first/hol"], F.rooms["first/hol2"], *(r for r in F.rooms.values() if r.storey == "mezz" and r.area.intersection(UNDER).area > 5)]: x0, y0, x1, y1 = r.area.bounds; F.spots(r, [(x, y) for x in np.arange(x0 + 1.1, x1, 2.2) for y in np.arange(y0 + 1.4, y1, 2.8) if r.area.buffer(-.3).contains(Point(x, y))], 3600)
    r = F.rooms["ground/office2"]; [F.pot(r, x, y, n, k) for k, (x, y, n) in enumerate(((23.65, 30.9, "plant2"), (32.75, 27.6, "plant2"), (28.75, 33.3, "plant"), (32.85, 36.2, "plant2"), (30.2, 51.4, "plant2"), (39.9, 51.0, "plant2")))]
    gone = []
    for g in list(F.made):
        if g.name == "pendant_table" and g.root.location.z < H.MEZ: gone += g.obs; F.made.remove(g)          # over the table at the high glass: the ceiling is 5 m up
        elif g.name in ("spot", "pendant"):
            r = room_of(F, g); x, y = g.root.location[:2]; h = F.ray((x, y, r.z0 + 1.3), (0, 0, 1), 9)
            if h and h[0] > .8: g.root.location.z = r.z0 + 1.3 + h[0]
            else: gone += g.obs; F.made.remove(g)
        elif g.name == "picture" and any(i.kind == "shelf" and Point(i.x, i.y).distance(Point(g.root.location[:2])) < i.w / 2 for i in F.items): gone += g.obs; F.made.remove(g)          # it hung behind a bookcase
        elif g.name == "handle" and g.root.location.z < room_of(F, g).z0 + .1: gone += g.obs; F.made.remove(g)          # the pull of a glass door: the court glass is fixed
        elif g.name == "curtains" and room_of(F, g).key not in FURNISHED: [o.modifiers.clear() for o in g.obs]
    K.bpy.data.batch_remove([*gone, *{o.data for o in gone if o.type == 'MESH' and o.data.users == 1}])


def seen(*names):
    """what one sees of some parts from above"""
    out = []
    for p in D.kept(M.OUT + "/model.pkl").parts:
        if p.group == "site" and p.name in names: v, f = mesh(p.solid); t = v[f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); out += [Polygon(q[:, :2]).buffer(.002) for q in t[n[:, 2] > 1e-4]]
    return unary_union(out).buffer(-.002)


def garden():
    """the 61 trees of the site plan, lawn under them, a planted strip in front of each road; the two roads (10 m and 14.50 m between the plots) go on where the clay ends, with a pavement on their far side"""
    from projects.real12.views import VIEWS
    s = SH["ground"]; plot = Polygon(s.pts(next(e for e in s.ents(layer="arsasiniri_sgh", kind="poly") if len(e.pts) == 7))); eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; C = np.asarray(plot.exterior.coords); sw, nw, ne, se = (C[np.abs(C - q).sum(1).argmin()] for q in ((0, 0), (0, 65), (51, 62), (50, 1)))
    def along(a, b, d0, d1, ends=130):
        """a strip beside the line a-b, from d0 to d1 metres to its right hand"""
        u = (b - a) / np.linalg.norm(b - a); n = np.array([u[1], -u[0]]); return Polygon([a - u * ends + n * d0, b + u * ends + n * d0, b + u * ends + n * d1, a - u * ends + n * d1])
    sides = ((sw, se, 10.0), (ne, nw, 14.5)); clay = G.LIMIT.buffer(-.01); own = seen("beds"); street = unary_union([along(a, b, 0, w) for a, b, w in sides]); road = unary_union([along(a, b, 3, w - 1.6) for a, b, w in sides]); far = unary_union([along(a, b, w - 1.6, w) for a, b, w in sides]); near = unary_union([along(a, b, 0, 3) for a, b, w in sides])
    stone = K.SLABS; grass = dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7)
    carpet((road & NEAR) - clay, 0, dict(kind="photo", tex="asphalt_04", val=.75), "streets", 1.6); carpet((near & NEAR) - clay, 0, stone, "pavement", 1.6); carpet(far & NEAR, .007, stone, "pavement", .8); land = NEAR - street - plot; over = land - clay; carpet(over, 0, grass, "land beside", 1.6)
    behind = unary_union([along(a, b, w, w + 60) for a, b, w in sides]) & clay; carpet(behind, .006, grass, "land behind the roads", .8)
    K.public("site/land/pavements", "site/land/pavement where cars cross")
    line = unary_union([LineString([p + d * k * 6, p + d * (k * 6 + 3)]).buffer(.06, cap_style=2) for a, b, w in sides for d in [(b - a) / np.linalg.norm(b - a)] for p in [a + np.array([d[1], -d[0]]) * (w + 1.4) / 2] for k in range(-13, 22)]); carpet(line & NEAR, .008, dict(kind="lacquer", colour="#d5d3ca", gloss=.2), "lines on the road", .8)
    def axis(a, b, d, k): u = (b - a) / np.linalg.norm(b - a); n = np.array([u[1], -u[0]]); return LineString([a - u * k + n * d, b + u * k + n * d])
    for k, (a, b, w) in enumerate(sides): GROUND.kerb(axis(a, b, w - 1.6, 30), .009, within=NEAR, spec=K.KERBS); GROUND.kerb(axis(a, b, w, 30), wide=.08, within=NEAR); GROUND.wear(axis(a, b, (w + 1.4) / 2, 22), (-1.5, 1.5) if w < 12 else (-2.6, 2.6), road & NEAR, seed=k + 2)
    soil = unary_union([along(b, a, .35, 2.5, -.6) for a, b, w in sides] + [q for q in polys(own) if q.area < 40]) & own.buffer(-.05); carpet(soil, .01, dict(kind="photo", tex="wood_chips", val=.8), "soil", .8)
    trees = {}
    for e in s.ents(layer="agac.*"): trees.setdefault(e.handle, []).append(s.pts(e))
    inner = unary_union([q for q in polys((own & plot.buffer(-1.5, join_style=2)).buffer(-.65)) if q.area > .3]); trees = [(*nearest_points(inner, Point((q.min(0) + q.max(0)) / 2))[0].coords[0], 1.4) for q in (np.vstack(v) for v in trees.values())]          # the rows along the garden walls half a metre further in than drawn: no branch grows through a wall; every trunk stands with its whole foot in a bed, 60 cm from the kerbs
    r = np.random.default_rng(12); x0, y0, x1, y1 = soil.bounds; bed = soil.buffer(-.24); trunk = unary_union([Point(q[:2]).buffer(.3) for q in trees]); P = [[], [], []]          # groups of 1.8 m: lavender, grasses, box
    for x in np.arange(x0, x1, .44):
        for y in (*np.arange(y0, 3.8, .44), *np.arange(58, y1, .44)):
            p = np.array([x, y]) + r.uniform(-.09, .09, 2)
            if bed.contains(Point(p)) and not trunk.contains(Point(p)): k = int(np.random.default_rng(int(x // 1.8) * 7 + (y > 30)).choice(3, p=(.42, .33, .25))); P[k].append((*p, .25, (r.uniform(.40, .48), r.uniform(.55, .80), r.uniform(.40, .55))[k], level(*p) + .02))
    K.lavender(P[0], "street lavender"); K.tall_grass(P[1], "street grasses"); K.bushes(P[2], "street balls", seed=6, loose=.12)
    drape(K.lawn((own - soil).buffer(-.05), 0, eyes=eyes, near=60, step=.13, high=.05)); drape(K.lawn(land.buffer(-.1), 0, eyes=eyes, near=36, step=.20, seed=2, high=.07))
    view = unary_union([unary_union([box(8, 17, 42, 54), Point(e[:2])]).convex_hull for e in eyes]).buffer(4)          # nothing high grows between a camera and the building
    return dict(plot=plot, road=street | view, pavement=False, gates=seen("pavement where cars cross").buffer(.8), z=FAR, hole=NEAR.buffer(-.05), levels=level, first=30, trees=trees, floors=(3, 4, 4, 5), ways=[(axis(a, b, (w + 1.4) / 2, 400), w - 4.6) for a, b, w in sides], streets=street)
