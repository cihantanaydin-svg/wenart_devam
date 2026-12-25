"""real07 for the renders: rooms and layout from the plans, the garden from the site plan. The villa is one type, placed twice."""
import re
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from projects.real07 import model as M, ground as G, villa as V
from dress import garden as K, site as D, tags as T

_, SH = M.load(); FR = M.places(SH); BACK = "derelict_airfield_01"                               # the photographed land and clouds behind it all
MAIN = "B block"       # the villa that is furnished and shown: its garden front looks to the morning sun
LAT, NORTH = 39.0, 0.0                                       # sun of the middle of Turkey (no place is named on the sheets); y of the site plan is north

RULES = [  # (part, side or space, finish)
    ("*/raised walk and pool deck", "street", "out/terrace"), ("*/raised walk and pool deck", None, "out/deck"), ("*/gazebo floor", None, "out/deck"), ("*/terrace floor and step", "out/floor", "out/terrace"), ("*/terrace floor and step", None, "out/terrace"), ("*/porch floor and steps", None, "out/terrace"), ("*/steps at the laundry door", None, "out/terrace"),
    ("*/garage ramp", None, "out/drive"), ("site/paving/*", None, "out/drive"), ("site/land/roads", None, "out/road"), ("site/garden wall/*", None, "out/gardenwall"),
    ("*/pool shell", None, "out/pool"), ("*/pool rim*", None, "out/poolrim"), ("*/pool overflow grating", None, "out/grating"), ("*/surrounds*", "out", "out/trim"), ("*/rosette*", None, "out/trim"), ("*gutter", None, "out/gutter"), ("*/lean-to gable*", None, "out/wall"), ("*/chimney*", None, "out/chimney"), ("*/porch roof", "out/wall", "out/trim"),
    ("*/gazebo posts and arches", None, "out/gazebo"), ("*/flower beds", None, "out/gardenwall"), ("*/first floor slab", "out/floor", "out/terrace"), ("*/first floor slab", "out", "out/eaves")]


def text(k):
    return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="TEXT", box=(-.2, -.3, 16.3, 15)) if re.search("[A-ZÇĞİÖŞÜ][a-zA-ZÇĞİÖŞÜ]{2}", e.text)]


def site():
    S = [T.Storey("ground", .5, 3.4, text("ground"), high=(3.0,)), T.Storey("first", 3.5, 6.4, text("first"))]
    return dict(D.assemble(M, FR, S, RULES, along={"ground/yasam_alani": "y", "ground/yemek_bolumu": "y"}), zone=lambda c, g: "street" if g in FR and FR[g].into([c[:2]])[0][1] < 7.0 else None)


def at(x, y, z, g=MAIN): return (*map(float, FR[g].out([(x, y)])[0]), z)


def layout(site):
    """the drawn furniture: which piece it is; place and size come from its lines"""
    from dress.layout import Plan
    R = site["rooms"][MAIN]; g = Plan(SH["ground"], "TEFRIŞ|S-TEF", .5, R, "ground", box=(-.2, -.3, 16.3, 14.9)); f = Plan(SH["first"], "TEFRIŞ|S-TEF", 3.5, R, "first", box=(-.2, -.3, 16.3, 14.9))
    g.item("sofa3", "77226", "+x"); g.item("sofa2", "77590", "-y"); g.item("armchair", "7785F", "-x"); g.item("armchair", "7788B", "-x"); g.item("coffee", "7758C", "+x"); g.item("tv", (7.10, 5.74, 9.50, 6.20), "+y")
    g.item("dining", (13.01, 7.87, 14.02, 9.88), "+x", seats=8); g.item("breakfast", (14.07, 3.97, 15.37, 4.72), "-y", seats=4); g.item("closet", "44B5A", "-x")
    g.item("run", (12.24, 1.95, 15.75, 2.54), "+y", sink=1.46, dish=2.66, still=[(.40, "boards"), (.86, "plates"), (2.22, "cloth"), (2.62, "vase"), (3.10, "jars")]); g.item("run", (11.62, 2.20, 12.24, 4.00), "+x", hob=.74, joint=(.34, 0), upper=[(.14, 1.64)], still=[(1.45, "kettle"), (1.66, "herbs")]); g.item("tall", (11.85, 5.70, 13.25, 6.38), "-y"); g.item("run", (13.30, 5.76, 15.71, 6.38), "-y", upper=[(0, 2.41)], still=[(.45, "coffee"), (1.9, "bowl")])
    g.item("car", "74E74", "-y")
    g.item("vanity", "441EB", "-x", bowls=(-.31, .31)); g.item("wc", "767CD", "+x"); g.item("shower", "76869", "+x", glass=("left",)); g.item("laundry", (3.84, 3.34, 4.44, 6.45), "+x"); g.item("iron", "4432E", "-x")
    f.item("bed2", (7.44, 9.29, 9.44, 10.87), "+x"); f.item("night", (7.44, 8.81, 7.90, 9.27), "+x"); f.item("night", (7.44, 10.89, 7.90, 11.35), "+x"); f.item("desk", "793C0", "-x"); f.item("dresser", "4462F", "-x", tv=True); f.item("closet", (6.72, 8.61, 7.26, 11.46), "-x"); f.item("closet", (5.79, 10.93, 6.70, 11.46), "-y")
    f.item("bed2", (13.34, 7.34, 14.92, 9.34), "+y"); f.item("night", (12.85, 7.34, 13.31, 7.80), "+y"); f.item("night", (14.94, 7.34, 15.39, 7.80), "+y"); f.item("closet", "7935B", "+x"); f.item("dresser", "447BA", "-y", tv=True); f.item("desk", "793E7", "-x")
    f.item("bed1", "7912E", "-y"); f.item("bed1", "79150", "-y"); f.item("night", "79143", "-y"); f.item("closet", (11.79, 3.57, 12.37, 5.45), "+x"); f.item("desk", (15.17, 1.99, 15.76, 3.09), "-x")
    f.item("vanity", (6.50, 5.64, 7.70, 6.18), "+y", bowls=(0.0,)); f.item("wc", "77DA1", "+y"); f.item("shower", (8.70, 5.64, 9.58, 7.36), "-x", glass=("front",), door=.62)
    f.item("vanity", "52200", "+x", bowls=(-.02,), still=.42); f.item("tub_corner", "76A3F", "-y"); f.item("wc", "76B25", "-x"); f.item("shower", "76A5D", "-x", glass=("left",))
    f.item("basin", "79291", "+y"); f.item("wc", "791EB", "+y"); f.item("shower", (14.85, 5.64, 15.74, 7.16), "-x", glass=("front",), door=.55); return g.items + f.items


def outside(F):
    """terrace and pool deck: a seat before the closed wall between the two garden doors, two loungers beside the pool, pots in the free corners, lamps at doors"""
    F.lounge(11.58, 12.22, .5, 180, w=1.55, chairs=((-.25, -1.62, 172),), table=(.15, -.86)); [F.lounger(5.05, y, .15, 0, seed=k) for k, y in enumerate((16.6, 18.9))]
    F.pot_out(15.25, 14.0, .5, 0, 1.55); F.pot_out(14.75, 14.1, .5, 1, size=.62, grass=True); F.pot_out(6.2, 14.0, .5, 2, 1.35, size=.9)
    for x in (10.92, 12.24): F.lamp_wall(x, 11.7, 2.45, 180)
    F.lamp_wall(7.15, 11.7, 2.45, 180); F.lamp_wall(8.75, 11.7, 5.45, 180); F.lamp_wall(9.45, 0, 2.45, 0); F.lamp_wall(4.05, 0, 2.45, 0); F.doormat(10.75, -.42, .5, 0); F.pot_out(9.35, -.42, .5, 3, size=.75, grass=True); F.pot_out(8.05, -.40, .15, 4, 1.25, size=.85)


def garden():
    """places from the drawn symbols; what grows there is the kit's choice"""
    s = SH["site"]; P = G.plants(s); plot = G.plot_of(s); w = {p.full: p for p in D.kept(M.OUT + "/model.pkl").parts}
    from dress.tags import cut_at
    lawn = cut_at([w["site/land/garden"]], -.01); bed = [(*f.out([(x, y)])[0], r, h) for f in FR.values() for x, y, r, h in G.bed_plants(SH["ground"])]; beds = [h for g in FR for h in K.holes(w[f"{g}/4 garden/flower beds"])]
    road = cut_at([w["site/land/roads"]], -.01); return dict(lawn=lawn - unary_union([b.buffer(.1) for b in beds]) - cut_at([w["site/garden wall/garden wall"]], .5).buffer(.03), drives=[cut_at([w["site/paving/drives and paths"]], -.05)], land=cut_at([w["site/land/land around"]], -.01), plot=plot, road=road, trees=P["tree"], palms=P["palm"], shrubs=P["ball"] + P["star"], bed=bed, beds=beds)


def around(views, style):
    """everything outside the walls: the same in every style. The lawn is thick where a camera stands in the garden"""
    g = garden(); r = np.random.default_rng(7); col = K.collection("garden"); out = [v for v in views if v.get("room") is None]
    if out: K.lawn(g["lawn"], eyes=[v["eye"] for v in out], near=38)
    else: K.lawn(g["lawn"], eyes=[views[0]["eye"]], near=30, step=.22)
    K.soil(unary_union(g["beds"])); B = g["bed"]
    K.lavender(B[::2]); K.tall_grass(B[1::4]); K.bushes([(*q[:3], q[3]) for q in B[3::4]], "box balls", seed=6)
    K.bushes([(x, y, rad * 1.05, 1.25) for x, y, rad in g["shrubs"]], "shrubs", seed=3, leaf_size=.95, dense=1.7)
    for i, (x, y, rad) in enumerate(g["trees"]):
        c, s = K.plant(("island_tree_01", "island_tree_02", "tree_small_02")[i % 3]); k = 2 * rad / max(s[0], s[1]) * 1.12; K.copies(c, [(x, y, 0, r.uniform(0, 6.28), k)], col, f"tree {i}")
    for i, (x, y, rad) in enumerate(g["palms"]): K.copies(K.palm(i % 3), [(x, y, 0, r.uniform(0, 6.28), r.uniform(.94, 1.08))], col, f"palm {i}")
    K.pavement(g["plot"], g["road"], g["drives"]); K.ground_plane(hole=g["plot"].buffer(13.9, join_style=2, mitre_limit=2)); K.quarter(g["plot"], unary_union([g["plot"].buffer(3), g["road"]]), first=14)
