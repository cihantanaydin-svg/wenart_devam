"""real07 for the renders: rooms and layout from the plans, the garden from the site plan. The villa is one type, placed twice."""
import re
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from projects.real07 import model as M, ground as G, villa as V
from dress import garden as K, site as D, tags as T

_, SH = M.load(); FR = M.places(SH); BACK = "kloofendal_48d_partly_cloudy_puresky"               # the photographed sky; the land to the horizon is ours
MAIN = "B block"       # the villa that is furnished and shown: its garden front looks to the morning sun
LAT, NORTH = 39.0, 0.0                                       # sun of the middle of Turkey (no place is named on the sheets); y of the site plan is north

RULES = [  # (part, side or space, finish)
    ("*/raised walk and pool deck", "street", "out/terrace"), ("*/raised walk and pool deck", None, "out/deck"), ("*/gazebo floor", None, "out/deck"), ("*/terrace floor and step", "out/floor", "out/terrace"), ("*/terrace floor and step", None, "out/terrace"), ("*/porch floor and steps", None, "out/terrace"), ("*/steps at the laundry door", None, "out/terrace"),
    ("*/garage ramp", None, "out/drive"), ("site/paving/*", None, "out/drive"), ("site/land/roads", None, "out/road"), ("site/garden wall/*", None, "out/gardenwall"),
    ("*/pool shell", None, "out/pool"), ("*/pool rim*", None, "out/poolrim"), ("*/pool overflow grating", None, "out/grating"), ("*/surrounds*", "out", "out/trim"), ("*/rosette*", None, "out/trim"), ("*gutter", None, "out/gutter"), ("*/lean-to gable*", None, "out/wall"), ("*/chimney*", None, "out/chimney"), ("*/porch roof", "out/wall", "out/trim"),
    ("*/gazebo posts and arches", None, "out/gazebo"), ("*/flower beds", None, "out/gardenwall"), ("*/first floor slab", "out/floor", "out/terrace")]


def text(k):
    return [(tuple(SH[k].pts(e)[0]), e.text) for e in SH[k].ents(kind="text", layer="TEXT", box=(-.2, -.3, 16.3, 15)) if re.search("[A-ZÇĞİÖŞÜ][a-zA-ZÇĞİÖŞÜ]{2}", e.text)]


def site():
    S = [T.Storey("ground", .5, 3.4, text("ground"), high=(3.0,)), T.Storey("first", 3.5, 6.4, text("first"))]
    return dict(D.assemble(M, FR, S, RULES, along={"ground/yasam_alani": "y", "ground/yemek_bolumu": "y"}), zone=lambda c, g: "street" if g in FR and FR[g].into([c[:2]])[0][1] < 7.0 else None)


def at(x, y, z, g=MAIN): return (*map(float, FR[g].out([(x, y)])[0]), z)


PLANS = {}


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
    f.item("basin", "79291", "+y"); f.item("wc", "791EB", "+y"); f.item("shower", (14.85, 5.64, 15.74, 7.16), "-x", glass=("front",), door=.55); PLANS.update(ground=g, first=f); return g.items + f.items


def outside(F):
    """terrace and pool deck: a sofa on the closed wall between the two garden doors looks to the pool, two chairs with a small table in the free bay, so that both doors stay open; two loungers one behind the other along the pool, 1.1 m of deck stay free; pots at closed walls, 80 cm of terrace free before the step;
    two chairs on the balcony; lamps at doors, lanterns and low garden lights for the evening"""
    F.lounge(11.58, 12.22, .5, 180, w=1.55, chairs=(), table=(0, -1.02)); F.seat_out(6.28, 13.40, .5, 187); F.seat_out(7.34, 13.40, .5, 173); F.table_out(6.81, 13.52, .5, .19, .42, ("book",)); [F.lounger(4.66, y, .15, 174, seed=k) for k, y in enumerate((16.55, 19.15))]; F.table_out(4.58, 17.85, .15, .20, .40, ("glass",))
    F.pot_out(15.30, 12.15, .5, 0, 1.5, size=.95); F.pot_out(6.35, 12.35, .5, 2, 1.45); F.pot_out(7.02, 12.10, .5, 1, size=.62, grass=True)
    F.seat_out(12.02, 13.35, 3.5, 188); F.seat_out(11.02, 13.35, 3.5, 172); F.table_out(11.52, 13.45, 3.5, .20, .44, ("glass",)); F.pot_out(12.12, 12.15, 3.5, 4, 1.45, size=.8)
    F.lantern(12.42, 11.95, .5); F.lantern(14.98, 12.0, .5, .75); F.lantern(5.86, 14.98, .15); F.lantern(5.62, 14.80, .15, .7); [F.pool_light(x, y, -.55, a) for x, y, a in ((6.70, 17.4, 90), (6.70, 21.4, 90), (14.70, 17.4, 270), (14.70, 21.4, 270))]; [F.path_light(16.98, y, 0) for y in (2.6, 6.6, 10.6, 14.6)]; [F.path_light(3.95, y, 0) for y in (10.4, 14.0)]
    for x in (10.92, 12.24): F.lamp_wall(x, 11.7, 2.45, 180)
    F.lamp_wall(7.15, 11.7, 2.45, 180); F.lamp_wall(8.75, 11.7, 5.45, 180); F.lamp_wall(9.45, 0, 2.45, 0); F.lamp_wall(4.05, 0, 2.45, 0); F.doormat(10.75, -.42, .5, 0); F.pot_out(9.35, -.42, .5, 3, size=.75, grass=True); F.pot_out(5.75, -.42, .15, 4, 1.35, size=.9)


def garden():
    """places from the drawn symbols; what grows there is the kit's choice"""
    s = SH["site"]; P = G.plants(s); plot = G.plot_of(s); w = {p.full: p for p in D.kept(M.OUT + "/model.pkl").parts}
    from dress.tags import cut_at
    lawn = cut_at([w["site/land/garden"]], -.01); bed = [(*f.out([(x, y)])[0], r, h) for f in FR.values() for x, y, r, h in G.bed_plants(SH["ground"])]; beds = [h for g in FR for h in K.holes(w[f"{g}/4 garden/flower beds"])]
    road = cut_at([w["site/land/roads"]], -.01); return dict(lawn=lawn - unary_union([b.buffer(.1) for b in beds]) - cut_at([w["site/garden wall/garden wall"]], .5).buffer(.03), drives=[cut_at([w["site/paving/drives and paths"]], -.05)], land=cut_at([w["site/land/land around"]], -.01), plot=plot, border=.95, road=road, trees=P["tree"], palms=P["palm"], shrubs=P["ball"] + P["star"], bed=bed, beds=beds)
