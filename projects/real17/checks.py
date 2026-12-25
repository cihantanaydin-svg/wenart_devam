"""real17: the model laid over every sheet, both ways, with a written reason for every drawn line that is not in the model"""
import os, re, sys
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box as bx
from projects.real17 import model as M
from clay import check as C, solid as S

L = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
SYMB = "drafting symbol (dimension, level mark, axis, section line, text box)"
COMMON = [
    (dict(layer="DIM|OLCU.*|olculer|ölçü.*|Defpoints|KOTLAR|AKS.*|Standart|DIŞ.*|ASIK|alan|mahal|YAZI.*|.*-yazi|GÖRÜNÜŞLER|GOR1|A_50_DİM|0|MIMARI"), SYMB),
]
flat = lambda p: np.ptp(p[:, 1]) < 2e-3
up = lambda p: np.ptp(p[:, 0]) < 2e-3
PLAN = COMMON + [
    (dict(layer="TEFRİŞ|TEFRIJ_|tefris"), "furniture, kitchen and bathroom fittings, numbers of the flats"), (dict(layer="Y-IMAR", color=15), "building line of the zoning plan, 6 cm joint to the neighbour"),
    (dict(layer="kapi", test=lambda p: len(p) > 8 or L(p) > .6 and len(p) == 3), "door swing: the block draws the leaf closed in its frame as well, and so it is built"), (dict(layer="duvar-kesim", test=lambda p: len(p) == 2), "lines that close a wall across an opening"),
    (dict(layer="MERDIVEN", test=lambda p: len(p) in (3, 4) or len(p) > 20 or L(p) < .5), "walking line and arrow of the stair, slope arrows, rain pipes"),
    (dict(layer="MERDIVEN", block="G\\$C086A00F8|G\\$CF8BF0782"), "slope arrows of the roof"), (dict(layer="ince"), "door frame of the lift, inner lines"), (dict(layer="A_ÇATI|soğuksu"), "water tank and pump: built where the site plan draws them, 30 cm nearer to the house"),
]
SIGNS = [
    (dict(layer="TEFRİŞ"), "numbers of the flats"), (dict(layer="MERDIVEN", block="G\\$C086A00F8"), "slope arrows"), (dict(layer="pencere", color=251), "sign how a window opens"), (dict(layer="kapı", color=8), "sign how a door opens"),
    (dict(layer="pencere", test=lambda p: len(p) == 2 and .4 < L(p) < .55 and abs(np.diff(p, axis=0)).min() > .2), "sign for glass"),
]
FLUSH = "line between slab and wall: both lie in one plane (sections), so there is no edge"
FACADE = COMMON + SIGNS + [
    (dict(layer="ince|DUVAR", test=lambda p: len(p) == 2 and flat(p) and L(p) > 1.5), FLUSH), (dict(layer="ince", test=lambda p: p[:, 1].max() < .56), "parts below the ground"), (dict(layer="SOKAK_ADI"), "ground line drawn level beyond the corners of the building"),
    (dict(layer="DUVAR", test=lambda p: up(p) and p[:, 1].max() < .56), "parts below the ground"),
]
SECTION = COMMON + SIGNS + [(dict(layer="kapı|duvar-kesim"), "doors: the sections use one block 84 cm wide for all; width and place come from the plans"), (dict(layer="SOKAK_ADI"), "ground at the section: levels of the corners copied (plans: the ground slopes between them)")]
long = lambda a, b: (lambda p: len(p) == 2 and a < L(p) < b)
LEAD = (dict(layer="pencere", color=7, test=lambda p: len(p) in (2, 3) and p[:, 1].max() < 1.7 and (p[:, 0].max() < -12.8 or p[:, 0].min() > -.1)), "leader of a level mark")
STEP = (dict(layer="MERDIVEN", test=lambda p: len(p) == 2 and .9 < L(p) < 1.6, box=(5.6, -9.3, 8.1, -6.5)), "main stair: second line of each step (nosing, 3 cm in front of the riser)")
WALK = (dict(layer="MERDIVEN", test=lambda p: len(p) > 8 or len(p) in (3, 5)), "walking line, its start and arrow")
OPEN = (dict(layer="DUVAR", test=lambda p: len(p) == 2 and np.ptp(p[:, 0]) < .02 and L(p) > 1), "wall line drawn through an opening (French windows, lift door)")
RAIL = (dict(layer="MERDIVEN", test=lambda p: len(p) > 40), "handrail drawn as a closed band; built with posts and rails")
HIP = (dict(layer="Y-IMAR", color=6), "ridge and hips drawn on through lift tower, terrace and gutter")
DORMER = (dict(layer="duvar-kesim", block="güvercinli"), "dormer symbol: side lines of its small roof; section A-A and the facades give the real ridge, which runs further back")
SASH = (dict(layer="pencere", color=7, test=lambda p: len(p) in (2, 4, 5)), "profile lines inside frame and sash; the outer frame, the panes and the bands are compared")
FRONTEDGE = "balcony: the facade draws the opening, the plan a parapet that goes 5 cm further on each side; the slab reaches the parapet (back facade), so its edge stands 20 cm further out"
OWN = dict(
    ground=[STEP, WALK, (dict(layer="DUVAR", handle=("C174", "C18E", "C18F")), "wall line drawn through the opening of the entrance door"), (dict(layer="MERDIVEN", kind="circle"), "start of the walking line")],
    typical=[STEP, OPEN, RAIL, WALK, (dict(layer="pencere", color=202), "leaves of the French window drawn open; built closed as on the front facade")],
    third=[STEP, OPEN, RAIL, WALK, (dict(layer="pencere", color=202), "leaves of the French window drawn open; built closed as on the front facade")],
    attic=[STEP, RAIL, WALK, HIP, DORMER, (dict(layer="kapi", handle=("D03E",)), "leaf of the terrace door drawn open"), (dict(layer="DUVAR", handle=("CF8B",)), "end of the terrace wall under the raised parapet")],
    roof=[HIP, DORMER, (dict(layer="DUVAR", handle=("217DD",)), "inner face of the gable wall: flush with the tiles (section B-B)"), (dict(layer="DUVAR", handle=("21712", "2177C", "217A4", "217A6")), "walls under the flat box and the small roof over the terrace doors, which this sheet does not draw (facades do)")],
    front=[(dict(layer="ÇATI", handle=("1427C",)), "gable wall and tiles are flush"), (dict(layer="ÇATI"), "foot of the tower and hip drawn up to 7 cm higher than the roof planes give; the back facade fits"), (dict(handle=("142D4", "142D5")), "north air shaft 22 cm higher here; +16.00 on the back facade"),
           (dict(layer="pencere", test=lambda p: p[:, 1].max() < .25), "steps of shop 8: the front of the lowest one is flush with the wall"), SASH, (dict(layer="pencere", box=(11.2, 4.5, 12.3, 12)), "balcony door 5 to 9 cm to the side; its place on the plan is dimensioned (90 - 17 - 50)"), (dict(layer="DUVAR", test=lambda p: up(p) and p[:, 1].min() > 13.4), "inner faces of the side walls of terrace 6, drawn through its front"), (dict(layer="DUVAR"), FRONTEDGE), (dict(layer="color8"), "foot of the dormer and end of the small roof, hidden behind the parapet")],
    side=[SASH, (dict(layer="color8"), "dormer 24 cm nearer to the street here than on the attic and roof plan"), (dict(layer="ÇATI"), "roof line 2 to 4 cm lower than the plane from eaves to ridge"), (dict(layer="ince"), "foot of the air shaft and of the tower drawn level; the tiles slope there"),
          (dict(layer="DUVAR", box=(-1.6, 12.3, 15, 13.6)), "end of the raised parapet: 4.23 here, 4.43 on the plans (outer face of the terrace wall)"), (dict(layer="DUVAR"), FRONTEDGE)],
    back=[LEAD, (dict(layer="pencere|DVAR", box=(-4.8, 3.5, -2.7, 12.4)), "second window drawn 19 cm nearer to the neighbour than the dimensions of the plan (85-150-85-150)"), SASH, (dict(layer="KP"), "entrance door drawn 1.34 wide; the plan has 1.50, so its pattern is stretched"), (dict(layer="kapı", box=(-9.2, .2, -1.9, 2.8)), "emergency exits drawn 80 cm wide; the plan has 100/210"),
          (dict(layer="kapı"), "head of the balcony door, hidden line"), (dict(layer="ince", color=251), "roof edge drawn through the lift tower"), (dict(handle=("15093", "15094")), "south air shaft: +15.13 and 88 cm wide here; +14.76 and 70 cm on the side facade, 77 cm on the plans"), (dict(layer="color8"), "dormer drawn 5 cm to the side"), (dict(layer="DUVAR"), FRONTEDGE)],
    aa=[(dict(handle=("12285",)), "bed of lean concrete under the raft: the section is 9 cm longer than the cut"), (dict(test=lambda p: p[:, 0].min() > 12.2), "back wall: the section has the length of the side facade (13.09), the cut is 13.00 long because the back wall is slanted"), (dict(box=(-.1, .1, .4, 3.3)), "shop front drawn as glass up to the slab; +2.60 on both facades"),
        (dict(layer="ÇATI|DUVAR|GÖRÜNÜŞ", box=(-1.7, 12.4, 15, 16.1)), "roof drawn as if the cut went through the ridge; it goes through the hip face to the side street, where the tiles are at +14.24"), (dict(layer="merdv"), "steps of the shop stair seen from behind: the sloping underside and the column stand in front of them"), (dict(layer="pencere", kind="line", handle=("1575F",)), SYMB), (dict(layer="DOGRAMA_"), "leader of the floor build-up"), (dict(layer="kolon"), "slab end 8 cm further out: length of the side facade")],
    bb=[LEAD, (dict(layer="DUVAR", test=lambda p: up(p) and L(p) > 1.5), "walls without the entrance doors of the flats; all floor plans have the doors 100/210 at the section line"), (dict(layer="DUVAR|pencere", box=(-14, 4.8, -13.5, 12)), "bathroom window 1.50 to 2.00 over the floor here; 1.70 to 2.30 on the side facade, as the label 50/60 says"),
        (dict(layer="DUVAR|ÇATI", box=(-3.4, 12.4, .1, 16)), "roof drawn at the height of the ridge; the cut stands 1.86 m behind it, the tiles are at +14.96 there"), (dict(layer="MERDIVEN", box=(-10.3, .1, -6.5, 3.3)), "ground floor stair: the 17.64 cm stair of the upper floors copied; the plan writes 19 x 17.36"), (dict(layer="MERDIVEN"), "stair railing drawn as a closed band seen end-on; built as a rail with posts"),
        (dict(layer="ÇATI"), "roof line 2 to 4 cm off"), (dict(layer="DUVAR"), "wall end behind the entrance door")],
    site=[(dict(layer="ÖLÇÜ.*|İÇOLÇÜ|tefris"), SYMB), (dict(layer="DUVAR", test=lambda p: p[:, 0].max() < -7 or p[:, 1].max() < -19.5), "sign of the road width"), (dict(layer="5CELIKTAR", test=lambda p: len(p) == 2), SYMB), (dict(layer="5CELIKTAR"), "outer edge of a parking place, drawn up to 6 cm beyond the plot line"),
          (dict(layer="DUVAR", color=4), "plot line inside the 6 cm joint between the houses"), (dict(layer="DUVAR", color=102), "ground floor outline under the upper floors"), (dict(layer="A_ÇATI", box=(14.2, -4, 15.6, -3.3)), "symbol of the pumps"), (dict(layer="A_ÇATI"), "inner face of the buried tank, dimension lines")],
)
EXTRA = [("*window sills", "sill plates: plans, section A-A"), ("site/*", "ground and roads: site plan"), ("*eaves plate", "sections"), ("*doors", "casing, leaf and field of a door"), ("*window frames", "frames of the plan"), ("*railing*", "railing seen behind"), ("*guard*", "guard seen behind"), ("*stair*", "stair seen behind"),
         ("*dormer*", "ridge of a dormer: section A-A"), ("*lift door", "section B-B")]


def run(only=None, out=None):
    out = out or M.OUT; os.makedirs(out + "/overlays", exist_ok=True); d, sh = M.load(); w = M.build(); R = []
    png = lambda n: f"{out}/overlays/{n}.png"; want = lambda k: only in (None, k); Z = (0, 0, 1); b = [p for p in w.parts if p.group != "site"]
    pick = lambda *n, st="*": [p for q in n for p in w.pick(group="building", storey=st, name=q)]; P = lambda z, *n, st="*": (pick(*n, st=st), C.View.plan(z))
    cmp = lambda n, k, parts, view, box, rules, **q: R.append(C.compare(n, sh[k], parts, view, box, OWN.get(k, []) + rules, EXTRA, **{"joints": False, **q}, out=png(n.replace(" ", "_"))))
    B = (-1.8, -14.7, 14.9, .1)
    # what a plan draws although it lies above the cut (whole stairs) or under the roof (walls of the attic, terraces)
    whole = dict(basement=[P(99, "stair of shop*"), P(-.35, "window*", "glass", st="1*")], ground=[P(99, "main stair", st="2*"), P(99, "stair of shop*")], typical=[P(99, "main stair", st="3*"), P(99, "stair railing", st="3*"), P(4.3, "walls and columns", st="3*")], third=[P(99, "main stair", st="5*"), P(99, "stair railing", st="5*"), P(10.3, "walls and columns", st="5*"), P(99, "inner stair*")],
                 attic=[P(12.99, "walls", "lift tower walls", "doors", "terrace*", st="6*"), P(99, "main stair", st="5*"), P(99, "stair railing", st="5*"), P(99, "inner stair*"), P(99, "tiled roof"), (pick("walls", st="6*"), C.View.plan(13.4))], roof=[P(12.99, "walls", st="6*"), P(99, "dormer*")])
    for k, z in (("basement", -.8), ("ground", 2.2), ("typical", 5.5), ("third", 11.5), ("attic", 14.0), ("roof", 30)):
        if want(k): cmp(f"{k} plan", k, b, C.View.plan(z), B, PLAN, also=whole[k])
    for k, u, x0, x1 in (("front", (0, -1, 0), -.3, 14.6), ("side", (1, 0, 0), -1.8, 15.0), ("back", (0, 1, 0), -14.8, .3)):
        if want(k): cmp(f"{k} facade", k, w.parts, C.View(u, Z), (x0, -1.6, x1, 16.4), FACADE, also=[(pick("French windows"), C.View(u, Z))] if k == "front" else ())
    if want("aa"): cmp("section AA", "aa", w.parts, C.View((1, 0, 0), Z, near=-M.CUT_AA), (-1.8, -3.7, 15.0, 16.2), SECTION)
    if want("bb"): cmp("section BB", "bb", w.parts, C.View((0, 1, 0), Z, near=M.CUT_BB), (-14.8, -3.7, .3, 16.2), SECTION)
    if want("site"): cmp("site plan", "site", w.parts, C.View.plan(80), (-10.5, -23, 17, 1.5), COMMON, joints=True, also=[(pick("walls and columns", st="2*"), C.View.plan(3.1))])
    if want("levels"): levels(sh, w, b)
    return R


def levels(sh, w, b):
    """every written level and every written room area against the model"""
    from clay import shots; from clay.sheet import written_areas; from projects.real17 import openings as O
    r = []; Z = (0, 0, 1)
    for k, v in dict(front=C.View((0, -1, 0), Z), side=C.View((1, 0, 0), Z), back=C.View((0, 1, 0), Z), aa=C.View((1, 0, 0), Z, near=-M.CUT_AA), bb=C.View((0, 1, 0), Z, near=M.CUT_BB)).items():
        r += C.marks_side(sh[k], w.parts, v)
    for k, z in (("ground", 2.2), ("attic", 13.9), ("roof", 30), ("site", 3.0)):
        s = sh[k]; ps = w.parts if k in ("site", "ground") else b; cut = shots.cut(shots.sub(w, ps), (0, 0, z), (0, 0, 1)).parts; r += C.marks_plan(s, cut, s.ents(layer="KOTLAR", kind="circle"), reach=4.0 if k == "site" else 1.2, near=(0, .15, .3, .5, 1.0) if k != "site" else (0, .02, .1, .3))
    r = [x for x in r if not (x[0] == "site" and C.number(x[1]) < -2)]           # small copies of the sections stand on the site plan
    ok = [x for x in r if x[3]]; print(f"  level marks: {len(ok)} of {len(r)} agree within 4 cm"); [print("   level", *x[:3], "<<<") for x in r if not x[3]]
    a = []
    for k in ("basement", "ground", "typical", "third", "attic"):
        a += [(k, *x) for x in written_areas(sh[k], O.cells(sh[k])["rooms"], pattern=r"a:\s*([\d.,]+)\s*m2")]
    bad = [x for x in a if abs(x[2] - x[3]) > max(.25, .03 * x[2])]; print(f"  room areas: {len(a) - len(bad)} of {len(a)} agree within 3 %"); [print("   area", *x, "<<<") for x in bad]


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
