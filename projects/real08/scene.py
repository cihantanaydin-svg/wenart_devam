"""real08 for the renders: rooms and layout from the plans, garden, trees and cars from the site plan. The west flat on the third floor of tower A is furnished: its living room looks over the 24 m road to the evening sun"""
import re
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import Frame, polys
from projects.real08 import block_c as C, ground as G, model as M, tower as W
from dress import garden as K, site as D, tags as T
from dress.slope import Slope

_, SH = M.load(); BACK = "derelict_airfield_01"              # the photographed land and clouds behind it all
MAIN = "tower A"; TOWERS = {MAIN: Frame(), "tower B": Frame((38.55, 0), mirror=True), "tower C": C.PLACE}          # as placed in model.py: one type, three times
LAT, NORTH = 39.0, 90.0                                      # sun of the middle of Turkey; on the plans the compass points left: x looks south, y looks east
FLOOR = W.FLOORS[2]; FLAT = "floor3/west_"                   # the furnished flat

RULES = [  # (part, side or space, finish)
    ("site/land/roads", None, "out/road"), ("site/land/pavements", None, "out/steps"), ("site/land/lowered pavement*", None, "out/steps"), ("site/garden/kerb*", None, "out/poolrim"), ("site/garden/narrow bed*", None, "out/poolrim"), ("site/garden/garden wall", None, "out/gardenwall"), ("site/ramp/walls*", None, "out/gardenwall"),
    ("site/garden/ornamental pool", "pool", "out/pool"), ("site/garden/ornamental pool", None, "out/poolrim"), ("site/garden/covers*", None, "out/metal"), ("site/garden/step*", None, "out/steps"),
    ("*/window sills", None, "out/trim"), ("*/chimneys", None, "out/chimney"), ("*/flues", None, "out/chimney"), ("*/roof plate", None, "out/trim")]

ROOMS = {"SALON": "salon", "OTURMA": "oturma", "YATAK ODASI": "yatak", "OCUK": "cocuk", "MUTFAK": "mutfak", "BANYO": "banyo", "W.C": "wc", "HOLÜ": "hol", "K.LER": "kiler", "KA.ISI": "escape"}


def text(k):
    """what is written in the rooms (D Ü K K A N with its gaps closed)"""
    return [(tuple(SH[k].pts(e)[0]), re.sub(r"(?<=\S) (?=\S)", "", e.text) if re.match(r"\S \S ", e.text) else e.text) for e in SH[k].ents(kind="text", layer="YAZI") if re.search("[A-ZÇĞİÖŞÜ] ?[A-ZÇĞİÖŞÜ]|W.C", e.text)]


def names(t):
    """two flats lie on each floor, west and east of the axis of the stair"""
    q = [(next((v for n, v in ROOMS.items() if re.search(n, w)), None), p) for p, w in t]; return {("" if n == "escape" else "west_" if p[1] < W.MID / 2 else "east_") + n: p for n, p in q if n}


def site():
    """the towers are one type, so their rooms are looked for once; the basements have no window to the outside and stay without rooms. Block C has no drawing below its first floor: its rooms there are just rooms with curtains"""
    t = text("floorA"); S = [T.Storey(f"floor{k + 1}", z, z + 3 - W.SLAB, t, names(t)) for k, z in enumerate(W.FLOORS)]; s = D.assemble(M, TOWERS, S, RULES, along={FLAT + "salon": "y", FLAT + "oturma": "y"})
    b = D.assemble(M, {"base A-B": Frame(), "block C": C.PLACE}, {"base A-B": [T.Storey("ground", 0, 3 - W.SLAB, text("ground")), T.Storey("mezzanine", 3, 5.5 - W.SLAB, text("mezzanine"), high=(5.13,))], "block C": [T.Storey("low", 0, 3 - W.SLAB), T.Storey("upper", 3, 5.5 - W.SLAB, high=(5.13,))]}, same=False)
    for k in ("rooms", "kinds", "cover", "frames"): s[k].update(b[k])
    for r in b["rooms"]["base A-B"]: s["kinds"][r.key] = "shop" if r.area.area > 100 else s["kinds"][r.key]          # the shops and their mezzanines
    for k in s["kinds"]:                                     # stairs, corridors, lift and shafts: no curtains, no carpet
        if re.search("floor./(room|escape)|upper/room2|(ground|mezzanine)/(room|bosluk|pano)", k) and s["kinds"][k] != "shop": s["kinds"][k], s["cover"][k] = "hall", "ceramic"
    return s


PLANS = {}


def layout(site):
    from dress.layout import Plan
    p = Plan(SH["floorA"], "TEFRİŞ", FLOOR, site["rooms"][MAIN], "floor3", box=(-1.6, -1.6, 12.0, 7.6)); i = p.item
    PLANS.update(floor3=p); return p.items


FURNISHED = [FLAT + k for k in ("salon", "oturma", "yatak", "cocuk", "mutfak", "banyo", "wc", "hol")]
