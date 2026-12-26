"""real13 for the renders: rooms and layout from the plans, ground and streets from the finished clay. The west flat on the second floor is furnished: its living room looks through the great pointed arch"""
from dataclasses import replace
import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import Frame, polys, prism, union
from projects.real13 import building as H, ground as G, model as M, openings as O
from dress import garden as K, site as D, tags as T
from dress.slope import Slope

_, SH = M.load(); MAIN = "building"; FR = {MAIN: Frame()}; BACK = "kloofendal_48d_partly_cloudy_puresky"                 # the photographed clouds; the land to the horizon is ours
LAT, NORTH = 39.0, -30.2                                     # sun of the middle of Turkey (no place is named on the sheets); the north arrow of the site plans points 30.2 degrees to the right of y
FLOOR = 7.9; FLAT = "second/west_"                           # the furnished flat
NEAR = G.LIMIT.buffer(24, join_style=2); FAR = -.8           # how far the ground of the clay is carried on; level of the land behind it: between the two roads

RULES = [  # (part, side or space, finish)
    ("site/land/entrance yard", None, "out/drive"), ("site/land/forecourt of the shop", None, "out/terrace"), ("site/land/roads", None, "out/road"), ("site/garden/garden wall*", None, "out/gardenwall"), ("site/garden/retaining wall*", None, "out/gardenwall"), ("site/garden/wall between*", None, "out/gardenwall"), ("site/garden/side walls*", None, "out/gardenwall"),
    ("site/garden/light well*", "grate", "out/rail"), ("site/garden/light well*", None, "out/gardenwall"), ("site/garden/cover*", None, "out/terrace"),          # the cover of the septic tank lies in the forecourt: the same slabs, a black plate looks like something forgotten
   
    ("*/window bands", None, "out/trim"), ("*/pointed arch frame*", None, "out/trim"), ("*/window strip*", None, "out/trim"), ("*/tall round arched frames", None, "out/trim"), ("*/arch band*", None, "out/trim"), ("*/field over the south arch", None, "out/trim"), ("*/entrance canopy", "out/wall", "out/trim"), ("*/entrance canopy", "out/floor", "out/fascia"),
    ("*/* slab", "out/floor", "out/terrace"), ("*/* slab", "out/wall", "out/wall"), ("*/vaulted roof", "in/slope", "bed/ceiling"), ("*/vaulted roof", "in/ceiling", "bed/ceiling"), ("*/vaulted roof", None, "out/fascia"), ("*/dormer *", "out/wall", "out/wall"), ("*/dormer *", None, "out/fascia"),          # a vault carries no tiles: sheet metal
    ("*/chimney*", None, "out/chimney"), ("*/* shaft", None, "out/chimney"), ("*/rain and drain pipes", None, "out/trim")]


def text(k): return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="MAHAL", box=(-1.9, -9.2, 16.3, 0))]


NAMES = {"YATAK": "yatak", "ODASI": "oda", "SALON": "salon", "MUTFAK": "mutfak", "BANYO": "banyo", "ANTRE": "antre", "HOL": "antre", "ASANS": "lift", "NOLU": "hall", "D 1": "shop"}


def names(k):
    """rooms by what the plan writes in them; two flats lie on each floor: west and east of the axis of the building"""
    q = [(next((v for n, v in NAMES.items() if n in t), None), p) for p, t in text(k)]; return {(("west_" if p[0] < 7.2 else "east_") if n not in ("lift", "shop", "hall") else "") + n: p for n, p in q if n}


def site():
    S = [T.Storey(n, a, b, text(k), names(k)) for n, a, b, k in (("shop", -.5, 2.2, "b1"), ("ground", 2.5, 4.9, "ground"), ("first", 5.2, 7.6, "first"), ("second", 7.9, 10.3, "second"), ("third", 10.6, 13.0, "third"), ("attic", 13.3, 15.7, "attic"))]
    kinds = {"shop/shop": "shop", "shop/room": "hall", "attic/room": "hall", **{f"{s}/{e}_oda": "bed" for s in ("ground", "first", "second", "third") for e in ("west", "east")}, **{f"{s}/hall": "hall" for s in ("ground", "first", "second", "third")}}
    s = D.assemble(M, FR, S, RULES, kinds=kinds, along={FLAT + "salon": "y", FLAT + "yatak": "y"}); w = s["world"]; home = w.home
    s["rooms"][MAIN] = R = [r for r in s["rooms"][MAIN] if s["kinds"][r.key] != "balcony"]          # closed by the glass of their railings, but outside
    X = H.Shape(SH); doors = {n: [q[0] for q in O.doors(SH[k], X.G[k])] for n, k in (("ground", "ground"), ("first", "ground"), ("second", "ground"), ("third", "third"), ("attic", "attic"))}
    for r in R: r.reach = unary_union([r.reach, *(f.buffer(.004, join_style=2) for f in doors.get(r.storey, []) if f.distance(r.area) < .02)])          # doors in thin walls leave no recess in the clay: their openings come from the plan
    def parts(f, g):
        """what the kit looks at for windows: no railing glass, and the great arches cut into one window per storey, as wide as the opening of its wall"""
        out = []
        for p in home(f, g):
            if "railing glass" in p.name: continue
            if p.name.startswith("pointed arch glass"):
                x = p.solid.bounding_box()[0]; b = box(x - .35, -9, x + .35, -1); cut = lambda z: max(polys(b & box(-1.89, -9, 16.29, -1) - T.cut_at([q for q in home(f, g) if q.kind == "wall" and q.storey[:1] in "3456"], z)), key=lambda q: q.area).bounds
                p = replace(p, solid=union([p.solid ^ prism(box(x - 1, cut(z + 1.2)[1], x + 1, cut(z + 1.2)[3]), z, z + 2.4) for z in (2.5, 5.2, 7.9, 10.6)]))
            out.append(p)
        return out
    W_ = [(p.solid.bounding_box(), max(z for z in p.solid.bounding_box()[2::3])) for p in w.parts if p.full.startswith("site/garden/light well")]          # the bars of the gratings are steel, the walls under them are walls
    s["zone"] = lambda c, g: "grate" if g == "site" and any(b[0] + .19 < c[0] < b[3] - .19 and b[1] - .01 < c[1] < b[4] + .01 and t - .052 < c[2] < t - .003 for b, t in W_) else None
    w.home = parts; return s


def at(x, y, z): return x, y, z


GROUND = Slope(M.OUT, G.LIMIT, FAR, carry=6, even=True); level, on, carpet, drape = GROUND.level, GROUND.on, GROUND.carpet, GROUND.drape          # height of the ground; a place on it by eye height; surfaces and plants that follow it
PLANS = {}


def layout(site):
    """the drawn furniture of the flat: which piece it is; place and size come from its lines (boxes where one block holds several pieces). The long sofa stands 5 cm further from the window than drawn, the short one 4 cm further from it, the small desk 2 cm from its wall: real ones are deeper. In the living room, 3.85 m wide, the drawn pieces stand 48 cm apart: the short sofa is left out, the long one and its table stand 55 cm further from the balcony door, the dining table for four 40 cm to the right and 25 cm into the room: so there is room behind the chairs and before the door"""
    from dress.layout import Plan
    p = Plan(SH["second"], "tefriş|TEFRİŞ|TEFRIS", FLOOR, site["rooms"][MAIN], "second", box=(-1.9, -8.96, 7.2, -.1)); i = p.item
    i("sofa3", (-1.47, -7.08, -.79, -5.14), "+x"); i("coffee", (-.36, -6.81, .45, -6.15), "+x"); i("tv", (1.91, -7.52, 2.21, -5.31), "-x"); i("dining", (-.25, -5.03, 1.15, -4.23), "-y", seats=4)
    i("run", (3.95, -8.95, 4.55, -5.11), "-x", hob=.32, dish=1.03, sink=2.01, upper=[(0, 3.84)], still=[(1.45, "boards"), (2.85, "kettle"), (3.45, "jars")]); i("tall", "98E24A", "+x")
    i("closet", "98E249", "+y"); i("basin", "98E21E", "+x"); i("wc", (4.38, -2.01, 4.98, -1.56), "+x"); i("shower", (4.38, -1.00, 5.10, -.28), "+x", glass=("left",))          # one pane on the side of the WC; one steps in from the free floor at the right
    i("bed2", (1.09, -3.32, 2.69, -1.32), "+y"); i("night", (.62, -3.32, 1.07, -2.87), "+y"); i("night", (2.71, -3.32, 3.16, -2.87), "+y"); i("closet", "98E1ED", "-x"); i("desk", (.93, -.72, 1.93, -.28), "-y")
    i("bed1", (5.18, -8.67, 7.07, -7.77), "-x"); i("night", (6.52, -7.75, 7.07, -7.25), "-x"); i("desk", (4.68, -7.44, 5.13, -6.64), "+x"); i("closet", "98E1EF", "-x"); PLANS.update(second=p); return p.items


FURNISHED = [FLAT + k for k in ("salon", "mutfak", "antre", "banyo", "yatak", "oda")]


def outside(F):
    """a chair and a low table on some balconies, a pot on each; pots beside the steps of the shop and in the yard; lamps and a mat at the entrance door; the round window of the bath without a blind"""
    for g in [g for g in F.made if g.name == "blind" and F.rooms.get(FLAT + "banyo") and F.rooms[FLAT + "banyo"].area.buffer(.4).contains(Point(g.root.location[:2]))]:          # a round window of 44 cm carries no blind
        [K.bpy.data.objects.remove(o) for o in g.obs]; F.made.remove(g)
    for k, z in enumerate((2.5, 5.2, FLOOR, 10.6)):
        for x, e in ((-1.35, 1), (15.75, -1)):                    # outer end of the balcony, direction to its inner end
            what, dx, high, size = {(0, 1): ("olive", 0, 1.35, .62), (1, 1): ("grass", .3, 0, .62), (2, 1): ("", 0, 0, 0), (3, 1): ("olive", 1.1, 1.05, .55), (0, -1): ("grass", 0, 0, .70), (1, -1): ("olive", .1, 1.45, .66), (2, -1): ("grass", 1.5, 0, .55), (3, -1): ("", 0, 0, 0)}[k, e]          # no two flats have the same balcony
            if what: F.pot_out(x + e * dx, -9.42, z, 2 * k + (e < 0), high or 1.5, size=size, grass=what == "grass")
            if (k + (e < 0)) % 2 == 0: F.seat_out(x + e * 1.8, -8.62, z, 8 * e); F.table_out(x + e * 2.42, -8.72, z, .20, .44, ("glass",) if k == 2 else ("book",))
    for x, y in ((17.85, .62), (18.05, -6.05)): F.pot_out(x, y, level(x, y) + .01, 3, 1.7, size=1.15)          # both on the paving
    for q in plants()[0]:
        if q[1] > 0: F.pot_out(*q, G.DECK + .01, 5, 1.6)          # the two trees drawn in the yard: it is a slab over the car lift there
    for x in (9.45, 11.62): F.lamp_wall(x, 0, 1.35, 180)
    F.doormat(10.5, .42, level(10.5, .42), 180)


def streets(R):
    """the two roads carried on beyond the clay: the 10 m road along the south border up to its drawn far edge, the 25 m road along the east border"""
    s = SH["site"]; e = s.pts(next(e for e in s.ents(layer="TEFRIS", kind=["line", "poly"], box=(-14, -30, 34, -20)) if np.ptp(s.pts(e)[:, 0]) > 30)); e = e[np.argsort(e[:, 0])][[0, -1]]; u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); v = (R[1] - R[2]) / np.linalg.norm(R[1] - R[2]); o = np.array([v[1], -v[0]]); q = (R[3] - R[4]) / np.linalg.norm(R[3] - R[4])
    return Polygon([R[4] - q * 90, R[4] + q * 120, e[1] + u * 100, e[0] - u * 100]) | Polygon([R[1] + v * 90, R[2] - v * 90, R[2] - v * 90 + o * 25, R[1] + v * 90 + o * 25]) | MultiPoint([R[2], R[3], R[3] + q * 9, R[2] - v * 13]).convex_hull


def plants():
    """the drawn plants -> middles of the tree symbols, [(middle, radius)] of the shrubs. A tree symbol is 807 strokes one after the other; each shrub has a small cross in its middle"""
    from dress.layout import pieces
    t = [np.vstack([SH[k].pts(e) for e in E[i:i + 807]]) for k in ("site", "site2") for E in [SH[k].ents(layer="TEF", kind="line")] for i in range(0, len(E), 807)]; t = [(q.min(0) + q.max(0)) / 2 for q in t]
    s = SH["site2"]; P = pieces(s.ents(layer="AĞAÇ", kind="line"), s.pts, .06); ring = np.vstack([s.pts(e) for b, es in P if b[2] - b[0] > .3 for e in es])
    c = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b, _ in P if b[2] - b[0] < .2]); d = np.linalg.norm(ring[:, None] - c[None], axis=2); return t, [(q, float(np.median(d[d.argmin(1) == k, k]))) for k, q in enumerate(c)]


def garden():
    """grass in the south garden with the drawn trees and shrubs, grass on the plots beside (the tree symbol on the lane to the car lift would stand in the way of the cars: left out). The streets go on where the clay ends, with a pavement on both sides"""
    from projects.real13.views import VIEWS
    R = G.ring(SH); plot = Polygon(R); eyes = [v["eye"] for v in VIEWS.values() if not v.get("room")]; w = {p.name: p for p in D.kept(M.OUT + "/model.pkl").parts if p.group == "site"}; road = streets(R); limit = G.LIMIT.buffer(-.01)
    lawn = T.cut_at([w["south garden"]], -2.5) - unary_union([T.cut_at([p for n, p in w.items() if p.storey == "garden" and p.kind == "wall"], z) for z in (-1.8, -1.0, -.2)]).buffer(.04)
    carpet((NEAR & road) - limit, 0, dict(kind="photo", tex="asphalt_04", val=.75), "streets", 1.6); carpet(NEAR - road - limit, 0, dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7), "land beside", 1.6)
    side = NEAR - road; way = (side.buffer(1.8) & road & NEAR).buffer(-.02); edge = way - side.buffer(1.66); gates = LineString([R[4], (-3.3, R[4][1])]).buffer(1.9) | LineString([R[1], R[2]]).buffer(1.9)          # where cars drive in: the ramp and the yard
    stone, kerb = K.SLABS, K.KERBS
    carpet(way - edge, .007, stone, "pavement", .45); carpet(edge, .009, kerb, "pavement", .45)          # let into the street: the clay is the truth, a raised path would hide the foot of the piers
    axes = LineString([R[4] - (R[3] - R[4]) * 2, R[3]]).parallel_offset(5, "right"), LineString([R[1] + (R[1] - R[2]) * 9, R[2] - (R[1] - R[2]) * 9]).parallel_offset(12.5, "left"); dash = [LineString([a.interpolate(k), a.interpolate(k + 3)]).buffer(.06, cap_style=2) for a in axes for k in np.arange(0, a.length - 3, 6)]          # 10 m and 25 m wide, as written
    carpet(unary_union(dash) & road & NEAR, .008, dict(kind="lacquer", colour="#d5d3ca", gloss=.2), "lines on the road", .8)
    asphalt = (road & NEAR) - way; [GROUND.wear(a, l, asphalt, seed=k + 2) for k, (a, l) in enumerate(zip(axes, ((-1.6, 1.6), (-8.2, -4.4, 4.4, 8.2))))]; rim = (side - plot.buffer(.05)).buffer(-.2).buffer(.2, join_style=2).boundary & road.buffer(.05) & NEAR.buffer(-.1); GROUND.kerb(rim, wide=.08)          # an edging between pavement and lawn
    drape(K.lawn(lawn, 0, eyes=eyes, near=60, step=.12, high=.055)); drape(K.lawn((NEAR - road - plot).buffer(-.1), 0, eyes=eyes, near=44, step=.20, seed=2, high=.07))
    view = unary_union([unary_union([box(-2, -9.5, 17, 0), Point(e[:2])]).convex_hull.buffer(7) for e in eyes])          # nothing grows between a camera and the house
    v = (R[1] - R[2]) / np.linalg.norm(R[1] - R[2]); s = (R[3] - R[4]) / np.linalg.norm(R[3] - R[4]); s = np.array([s[1], -s[0]]); t, low = plants(); south = plot & box(-6, -20, 40, -9)
    return dict(plot=plot, trees=[(*q, 1.7, level(*q)) for q in t if south.contains(Point(q))], shrubs=[(*q, r, level(*q) - .1) for q, r in low], road=road | view, pavement=False, gates=gates, z=FAR, hole=NEAR.buffer(-.05), levels=level, first=17, floors=(3, 4, 4, 5), ways=[(K.onward(a), w) for a, w in zip(axes, (6.4, 21.4))], streets=road, cars=[(*(R[4] + (R[3] - R[4]) * .42 + s * 3.25), K.facing(R[4] - R[3]), "compact silver")])          # one car at the kerb of the 10 m road, before the south garden
