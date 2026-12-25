"""real04 for the renders: rooms and layout from the three plans, the garden from the site plan. The twin block (2 villas) is one type, placed twice on a slope; the south villa of the lower block is furnished."""
import math
import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union
from clay.sheet import rooms
from projects.real04 import model as M, house as H
from dress import furnish, garden as K, site as D, tags as T

_, SITE = M.load(); SH = H.sheets(_); FR = M.blocks(SITE); BACK = "kloofendal_48d_partly_cloudy_puresky"                 # the photographed clouds; the land to the horizon is ours
MAIN = "lower block"   # its garden front looks west over the valley, to the afternoon sun; a room key that ends in 2 is in its south villa
LAT, NORTH = 39.0, 0.0                                       # sun of the middle of Turkey (no place is named on the sheets); no north arrow is drawn: the top of the site plan is taken as north
L = H.L; LAND = M.edge_levels(SITE)[2]; POOL = unary_union([SITE.poly(h) for h in M.POOLS]); TOP = 8.94; UNDER = H.roof()[1]       # TOP: underside of the roof over the middle of the play room

furnish.Furnish.lamps = True                                 # the kit turns the lamps on in run() only; the second block has curtains and lamps without it

RULES = [  # (part, side, space or zone, finish)
    ("site/earth/*", "pool", "out/pool"), ("site/earth/*", None, "out/ground"), ("site/land/*", None, "out/ground"), ("site/paving/sun deck*", None, "out/deck"), ("site/paving/drive*", None, "out/drive"), ("site/paving/parking bay lines", None, "out/paint"), ("site/paving/*", None, "out/terrace"),
    ("site/retaining walls/*wall*", None, "out/gardenwall"), ("site/garden/garden divider*", None, "out/gardenwall"), ("site/garden/fire pit", None, "out/gardenwall"), ("site/garden/pergola", None, "out/gazebo"),
    ("*/back bedroom window", "pane", "out/glass"), ("*/back bedroom window", None, "out/frame"), ("*/1 basement/floor slab", "out", "out/wall"), ("*/2 ground floor/floor slab*", "out/floor", "out/terrace"), ("*/2 ground floor/floor slab*", "out/wall", "out/wall"),
    ("*/3 attic/floor slab*", "balcony", "out/eaves"), ("*/3 attic/floor slab*", "eaves", "out/eaves"), ("*/3 attic/floor slab*", "out/floor", "out/terrace"), ("*/3 attic/floor slab*", "out/wall", "out/trim"), ("*/4 roof/roof", "under", "living/ceiling")]


def text(k): return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text")]


def attic():
    """the doors of the attic reach up to the low roof, no lintel parts its rooms: they come from the plan, the drawn door openings closed. The terraces stay outside"""
    walls, _, doors = H.read(SH["cat"]); out = []
    for g in rooms(box(0, 0, L, H.D), walls, [o[0] for o in doors]):
        t = [w for q, w in text("cat") if g.contains(Point(q))]; k = next((v for a, v in (("OYUN", "oyun"), ("KOR", "koridor"), ("BANYO", "banyo")) if a in " ".join(t)), None)
        if k: out.append(T.Room(f"attic/{k}" + "2" * (g.centroid.x > L / 2), "attic", g, H.AF, TOP, t, g.buffer(.05, join_style=2)))
    return out


def zone(c, g):
    """walls and floors of the pools are cut into the earth; frame and pane of the back bedroom window are one part; the roof has tiles on top and a ceiling below; the top of the eaves is no terrace floor; the slab over the balconies is so thin that the attic
    rooms on it would claim its underside"""
    if g == "site": return "pool" if POOL.distance(Point(c[:2])) < .06 else None
    (x, y), z = FR[g].into([c[:2]])[0], c[2] - FR[g].dz; return "balcony" if abs(z - H.S2) < .002 and y < 1.5 else "pane" if abs(min(x, L - x) - .10) < .0105 else "under" if H.AF < z < min(p(x, y) for p in UNDER) + .05 else "eaves" if z > H.EAVES - .01 else None


def site():
    S = [T.Storey("basement", 0.0, H.S1, text("bas"), dict(salon="SALON", mutfak="MUTFAK", banyo="BANYO")), T.Storey("ground", H.GF, H.S2, text("zem"), dict(e_yatak="E.YATAK", e_banyo="E.BANYO", yatak_arka="17M2", yatak_on="16M2", koridor="KOR", banyo="BANYO"))]
    s = dict(D.assemble(M, FR, S, RULES, along={k + n: "y" for k in ("basement/salon", "ground/e_yatak", "ground/yatak_on") for n in ("", "2")}), zone=zone); A = attic(); s["rooms"] = {g: r + A for g, r in s["rooms"].items()}
    for r in A: s["kinds"][r.key] = "living" if "oyun" in r.key else T.kind_of(r.texts); s["cover"][r.key] = T.cover_of(r.texts, s["kinds"][r.key])
    for p in s["world"].parts:                               # only what the part is for the kit, no shape: that window is glass too, and earth with pool walls in it needs the map of a wall
        p.kind = "glass" if p.name == "back bedroom window" else "paving" if p.storey == "earth" else p.kind
    return s


def at(x, y, z, g=MAIN): return (*map(float, FR[g].out([(x, y)])[0]), FR[g].dz + z)          # z over the garden floor of the block


FURNISHED = [k + "2" for k in ("basement/salon", "basement/mutfak", "basement/banyo", "ground/koridor", "ground/e_yatak", "ground/e_banyo", "ground/yatak_on", "ground/yatak_arka", "ground/banyo", "attic/oyun")]
PLANS = {}


def layout(site):
    """the drawn furniture: which piece it is; place and size come from its lines. The kinds table, seat, round and the closets and shelves of a living room are set down by outside()"""
    from dress.layout import Plan
    LAYERS = "A-TEFRIS.*|Deko_.*|Piu_.*|VITR.*|DBM_in_.*|TIP 2_XREF.*|DEKOAKRILIK01|2D"; b, g, a = (Plan(SH[k], LAYERS, z, site["rooms"][MAIN], n, box=(L / 2, -.1, L, H.D)) for k, n, z in (("bas", "basement", 0.0), ("zem", "ground", H.GF), ("cat", "attic", H.AF)))
    # boxes: corners of the drawn lines (where one block holds several pieces, or a column stands in it). The drawn sofa is one long bent piece: its straight leg is a sofa for three, the short leg one for two. The box of the low table reaches on towards the television, because the rug follows it
    b.item("sofa3", (11.11, 2.95, 11.91, 5.46), "+x"); b.item("sofa2", (11.47, 1.08, 13.18, 1.89), "+y"); b.item("coffee", (11.91, 2.53, 13.82, 3.82), "+x"); b.item("tv", (14.52, 1.90, 14.97, 7.04), "-x"); b.item("seat", (12.05, 5.68, 13.07, 6.71), 37)
    b.item("table", (8.63, 2.55, 9.63, 5.90), "+x"); b.item("closet", (7.99, 6.92, 10.15, 7.44), "-y"); b.item("seat", (7.98, .64, 8.62, 1.29), "+x"); b.item("seat", (9.55, .64, 10.19, 1.29), "-x"); b.item("round", (8.77, .72, 9.34, 1.29), "-y")
    b.item("run", (14.37, 7.44, 14.97, 11.60), "-x", sink=1.35, dish=1.98, joint=(.40, 0), still=[(.72, "boards"), (2.75, "bowl"), (3.55, "vase")]); b.item("run", (12.65, 11.20, 14.37, 11.80), "-y", hob=.94, upper=[(0, 1.72)], still=[(.30, "jars"), (1.42, "kettle")])
    b.item("run", (12.05, 8.85, 12.65, 11.80), "+x", joint=(0, .60), upper=[(0, 2.35)], still=[(.45, "coffee"), (1.45, "plates")]); b.item("tall", (12.05, 8.25, 12.65, 8.85), "+x")
    b.item("vanity", (9.43, 9.93, 10.33, 10.48), "+y"); b.item("wc", "36A50", "+y"); b.item("shower", (7.79, 9.98, 8.59, 11.60), "+x", glass=("front",), door=.60)
    g.item("bed2", (7.79, 2.92, 9.79, 4.57), "+x"); g.item("night", (7.79, 2.41, 8.24, 2.91), "+x"); g.item("night", (7.79, 4.59, 8.24, 5.09), "+x"); g.item("closet", "2E1CE", "-x")
    g.item("basin", (9.45, 6.89, 10.15, 7.44), "-y"); g.item("wc", "2E19B", "-y"); g.item("shower", (7.79, 5.94, 8.59, 7.04), "+x", glass=("front",), door=.55)
    g.item("vanity", (9.43, 9.93, 10.33, 10.48), "+y"); g.item("wc", "2E1A7", "+y"); g.item("shower", (7.79, 9.98, 8.59, 11.60), "+x", glass=("front",), door=.60)
    g.item("bed1", (13.07, 2.78, 14.97, 3.78), "-x"); g.item("night", (14.53, 2.23, 14.97, 2.73), "-x"); g.item("desk", (14.37, 4.34, 14.97, 5.79), "-x"); g.item("closet", "2E1A5", "-y")
    g.item("bed1", (13.07, 9.73, 14.97, 10.73), "-x"); g.item("night", (14.53, 10.78, 14.97, 11.28), "-x"); g.item("desk", (14.37, 7.91, 14.97, 9.36), "-x"); g.item("closet", "2E1A4", "+y")
    a.item("sofa3", (8.47, 5.46, 10.57, 6.36), "-y"); a.item("sofa3", (10.51, 2.97, 11.41, 5.07), "-x"); a.item("coffee", "37A93", "+x"); a.item("tv", (7.79, 3.29, 8.18, 5.07), "+x"); a.item("shelf", "37B2C", "-y"); a.item("shelf", "37B2F", "-y")
    PLANS.update(basement=b, ground=g, attic=a); return b.items + g.items + a.items


def table(F, i):
    """the drawn table for ten, 3.35 m: longer than any table of the kit"""
    from dress import things as W
    from dress.shapes import Group, outline, pebble
    m, z, w, d = F.S["wood"], F.rooms[i.room].z0, i.d, i.w; g = Group("table"); g.loft(pebble(outline(w, d, .10, 8), .715, .755, .010), m); [g.tube([(x * (w / 2 - .12), y, .715), (x * (w / 2 - .08), y, 0)], .026, m) for x in (-1, 1) for y in (.22 - d / 2, d / 2 - .22)]; F.put(g, i.x, i.y, z)
    for k in range(-2, 3): [F.piece("chair", x=i.x + e * (w / 2 + .07), y=i.y + k * .59, z=z, face=e * 90 + 180 + 4 * (-1) ** k, seed=k) for e in (-1, 1)]
    from dress import comfort as C
    C.lamp(F, i, F.rooms[i.room], .755, 3); C.table_top(F, i, None, z + .755, None)          # a bowl and candles: the vase stands on the low table of the same room


def rise():
    """the kit lays its neighbourhood flat; this land falls to the west and climbs to the east: far ground, houses, trees, shrubs, fields, hills and the meadow follow the plane of the level marks up to 60 m from the middle of the plot"""
    import bpy
    from dress import build, stuff
    c = np.asarray(SITE.poly("2F894").centroid.coords[0]); edge = outline().exterior
    def level(p): d = np.asarray(p[:2]) - c; return LAND(*(c + d * min(1, 60 / max(np.hypot(*d), 1e-6))))
    for o in list(bpy.data.objects):
        if o.name.startswith("far land"): bpy.data.objects.remove(o)
        elif o.name.startswith("neighbour"): o.location.z += max(level(q) for q in o.bound_box)          # its plinth goes deep into the ground
        elif o.name.startswith("far "): o.location.z += level(o.location)
        elif o.name == "hills" or (o.name.startswith("country") or o.name.startswith("lawn") and len(o.data.vertices) and abs(o.data.vertices[0].co.z) < 1) and "scatter" in o.modifiers:                 # hills, hedgerows, the meadow; the two gardens have their level already
            v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, 2] += [level(q) for q in v]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); o.data.update()
            if o.name.startswith("lawn"): K.off_walls(o); K.lay(o)          # it leans with the slope and keeps clear of the walls
    P = []
    for a in np.linspace(0, 2 * math.pi, 361): u = np.array([math.cos(a), math.sin(a)]); r = LineString([c, c + u * 200]).intersection(edge).distance(Point(c)); P.append([(*(c + u * (r + k)), level(c + u * (r + k)) - .04) for k in (-.5, 2, 5, 9, 14, 20, 28, 40, 60, 100, 200, 1500)])
    P = np.array(P); A, B, C, E = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]; V = np.stack([A, B, C, A, C, E], 2).reshape(-1, 3, 3); build.mesh_object("open land", V, V[:, :, :2], np.zeros(len(V)), [stuff.make(K.LAND)], col=build.collection("land"))


def parked():
    """two ordinary cars in the drawn bays beside the climbing drive, high up, away from the cameras"""
    from dress.slope import Slope
    from dress.build import collection
    p = next(q for q in D.kept(M.OUT + "/model.pkl").parts if q.name == "parking bay lines"); rows = sorted((q.minimum_rotated_rectangle for q in T.polys(unary_union([q.buffer(.05) for q in seen(p)])) if q.minimum_rotated_rectangle.area > 25), key=lambda q: q.centroid.x); ground = Slope(M.OUT, box(*outline().bounds), 0.0).level; C = []
    for r, k, paint in ((rows[-1], .5, "graphite"), (rows[0], 2.5, "compact white")):          # the middle bay of the upper row, the last one of the lower row
        c = [np.array(q) for q in r.exterior.coords][:4]; a, b = (c[0], c[1]) if np.hypot(*(c[1] - c[0])) > np.hypot(*(c[2] - c[1])) else (c[1], c[2]); a, b = (a, b) if a[0] < b[0] else (b, a); u = (b - a) / np.hypot(*(b - a)); m = np.array(r.centroid.coords[0]) + u * (k - 1.5) * np.hypot(*(b - a)) / 3; C.append((*m, ground(*m), K.facing(u), paint))
    K.cars(C, collection("garden"), ground)


def seen(p):
    """what one sees of a part from above"""
    from clay.world import mesh
    v, f = mesh(p.solid); t = v[f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); return [Polygon(q[:, :2]) for q in t[n[:, 2] > 1e-6]]


def outside(F):
    """the drawn hedges, seats under the pergola and on the balconies; two loungers and a pot on each sun deck, lamps and mats at the doors; and in the living rooms the pieces the kit has no place for"""
    rise(); parked(); low = M.site_areas(SITE)["low"]; C = [(p.min(0) + p.max(0)) / 2 for p in (SITE.pts(e) for e in SITE.ents(layer="BS_09.*", kind="circle"))]; C = [c for k, c in enumerate(C) if all(np.hypot(*(c - q)) > .34 for q in C[:k])]
    clear = SITE.poly("2F894").buffer(-.24, join_style=2); B = []                                  # a bush beside the wall on the plot line is slimmer and stands clear of it, as in the clay
    for c in C: q = np.asarray(clear.exterior.interpolate(clear.exterior.project(Point(c))).coords[0]); d = np.hypot(*(c - q)) * (1 if clear.contains(Point(c)) else -1); e = max(0, .36 - d) / 2; B.append((*(c + (c - q) / d * e), .36 - e, .68, (M.LOW if low.contains(Point(c)) else M.MID) - .03))
    K.mixed(B, "hedges")          # the plan draws circles, no kind: loose shrubs that grow into each other, low enough for the windows behind them
    pit = next(p for p in D.kept(M.OUT + "/model.pkl").parts if p.name == "fire pit").solid.bounding_box(); (px, py), = FR[MAIN].into([((pit[0] + pit[3]) / 2, (pit[1] + pit[4]) / 2)])          # the stone ring in the middle of the pergola: sofa and chairs stand 65 cm from it on its two open sides, there is no room towards the railing
    F.seat_out(px - 1.47, py, 3.0, 90, 1.55, "outdoor sofa", pillow=1); [F.seat_out(px + 1.50, py + e * .50, 3.0, 270 + 6 * e) for e in (-1, 1)]; F.table_out(px - 1.50, py + 1.06, 3.0, .22, .42)
    x, y, z = (pit[0] + pit[3]) / 2, (pit[1] + pit[4]) / 2, pit[5]; K.soil(Point(x, y).buffer(.338), z - .05, name="earth in the stone ring"); K.bushes([(x + .13 * math.cos(a), y + .13 * math.sin(a), .17, .17 + .03 * k, z - .06) for k, a in enumerate((.4, 2.5, 4.6))], "low plants in the ring", seed=9, leaf_size=.5, dense=1.1, loose=.3)          # planted: an empty ring looks unfinished, and nobody makes a fire under timber
    for g in FR:
        z = FR[g].dz - FR[MAIN].dz; p = lambda x, y: FR[MAIN].into(FR[g].out([(x, y)]))[0]
        for x in (4.93, 8.51): F.lounge(*p(x, .75), z + 3.0, 90, w=.8, chairs=((0, -1.73, 180),), table=(0, -.86))
        F.pot_out(*p(.62, .52), z + 3.0, 2, 1.35, size=.80); F.pot_out(*p(L - .62, .52), z + 3.0, 4, size=.85, grass=True); F.pot_out(*p(L - 1.25, .50), z + 3.0, 6, .95, size=.58)          # the outer two balconies are lived on as well
        for x in (4.13, 11.04): F.lamp_wall(*p(x + .62, 12.0), z + 5.0, 180); F.doormat(*p(x, 12.36), z + 3.0, 180)
        F.lamp_wall(*p(L / 2, 0), z + 2.2, 0)
        for s, f in ((lambda x: x, 1), (lambda x: L - x, -1)):
            for k, x in enumerate((16.45, 17.65)): F.lounger(*p(s(x), 10.35), z, 0, seed=k)
            F.pot_out(*p(s(18.45), 11.30), z, k, 1.5, size=.9); [F.lamp_wall(*p(s(L), y), z + 2.2, f * 90) for y in (1.6, 6.2)]
    for i in F.items:
        r = F.rooms[i.room]
        if i.kind == "table": table(F, i)
        elif i.kind == "seat": F.piece("armchair", i)
        elif i.kind == "round": F.piece("side", i)


def outline():
    """the edge of the modelled land"""
    from clay.world import mesh
    return MultiPoint(mesh(next(p for p in D.kept(M.OUT + "/model.pkl").parts if p.storey == "land").solid)[0][:, :2]).convex_hull


def garden():
    """two lawns 3 cm under their paving, and the meadow around the plot (level 0: rise() lays it on the slope). No tree is drawn; the hedges stand in outside(), they are lower than the kit's shrubs"""
    w = {p.name: p for p in D.kept(M.OUT + "/model.pkl").parts if p.group == "site"}; plot = SITE.poly("2F894")
    return dict(plot=plot, lawn=[(T.cut_at([w[f"earth and lawn {z:.2f}"]], z - .04), z - .03) for z in (M.LOW, M.MID)] + [(outline() - plot.buffer(.05), 0.0)])
