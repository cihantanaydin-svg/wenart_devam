"""real13: the model laid over every sheet, both ways, with a written reason for every drawn line that is not in the model"""
import os, re, sys
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box as bx
from projects.real13 import model as M
from projects.real13 import openings as O
from clay import check as C, solid as S

L = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
SYMB = "drafting symbol (dimension, level mark, axis, section line, text box)"
COMMON = [(dict(layer="OLCU|İÇ ÖLÇÜ|OLÇÜ|AKS|YAZI|SEMBOL|Defpoints|MERBAS|MAHAL_|doğrama|AĞAÇ|Yazı.*|0"), SYMB), (dict(kind="hatch"), "hatch")]
flat = lambda p: np.ptp(p[:, 1]) < 2e-3
up = lambda p: np.ptp(p[:, 0]) < 2e-3
SMALL = (dict(test=lambda p: L(p) < .30), "small strokes of symbols and hatches")
PLASTER = (dict(layer="SIVA|SıVA|ADAKENARI"), "plaster line 3 cm outside wall and slab; the clay shows the faces of the structure")
FURN = [(dict(layer="tefriş|TEFRİŞ", color=(12, 9, 8, 250, 251)), "furniture, kitchen and bathroom fittings"), (dict(layer="tefriş"), "furniture, kitchen and bathroom fittings")]
LIP = "outer edge hidden under the lip of the upstand"
PLAN = COMMON + [PLASTER] + FURN + [
    (dict(layer="KAPI-GOR"), "edges of sills and thresholds across an opening, seen below the cut"), (dict(layer="MERD.*", box=(5.7, -1.95, 7.5, -.2)), "lift cabin and its rail"), (dict(layer="MERD.*", kind=["arc", "circle"]), "walking line of a stair"), (dict(layer="MAHAL|TEFRIS", box=(7.3, -.1, 11.6, 1.5)), LIP),
    (dict(layer="kapı", color=3, test=lambda p: len(p) == 2 and L(p) > 2), LIP), (dict(layer="kapı"), "sliding door: sill lines and leaf profile; built closed at the same place"), (dict(layer="TEFRIS", test=lambda p: p[:, 0].min() < -5.5 or p[:, 0].max() > 17), "plot border and garden wall (site plans)"),
    (dict(layer="P"), "window labels and how a leaf opens; outline of the shop below"), (dict(layer="KAPI-ACILIM1|KAPI-ACILIM11", kind=["arc", "ellipse"]), "door swing"), (dict(layer="KAPI-ACILIM.*"), "leaf drawn open, handle, thresholds; built closed"), (dict(layer="KAPI-KASA"), "door frame profile: built 5 cm wide, 1 cm in front of the wall"),
    (dict(layer="MERD.*", test=lambda p: len(p) in (2, 3, 4) and L(p) > .3 or L(p) < .3), "walking line, arrow and break line of a stair, second line of the handrail"), (dict(layer="MAHAL|SEMBOL|KOLON", test=lambda p: L(p) < .55), "arrows and section marks"), (dict(layer="tar"), "flues, hatches"), (dict(layer="DUVAR", test=lambda p: L(p) < .35), "small steps at door and window jambs"), (dict(layer="TEFRIS", box=(-7, -10, 18.5, .3)), "wardrobes, television; gate and border of the site plan"), SMALL]
SIGN = (dict(layer="tar|SIVA|MAHAL", test=lambda p: len(p) in (2, 4) and abs(np.diff(p, axis=0)).min() > .005 or L(p) < .36 or len(p) == 4), "sign for glass, sliding arrows")
FLUSH = "line between storeys or panels: both lie in one plane (plans, sections), so there is no edge"
PIPES = (dict(layer="tar", test=lambda p: up(p) or L(p) < .7), "rain pipes: at the corner of the older shop front here, on the balconies on every floor plan")
RAILS = (dict(layer="MAHAL", test=lambda p: up(p)), "end of a balcony railing: drawn at the edge of the slab here, 5 cm inside on every floor plan")
LEVELS = (dict(layer="KAPI-ACILIM1"), "floor level lines and outline of the storeys below the ground; the vault behind the gable wall; older ramps (hidden lines)")
OPENS = (dict(layer="P|SIVA"), "sign how a leaf opens, level marks")
FACADE = COMMON + [LEVELS, OPENS, SIGN]
SECTION = COMMON + [PLASTER, OPENS, (dict(layer="KAPI-ACILIM1", test=lambda p: L(p) < .3), "stair seen behind: nosing of the steps")]
SOIL = "ground line of an older scheme and soil band 20 cm below it (see the page: ground)"
OLDDOOR = "terrace door 75 cm wide from an older scheme; the attic plan writes 100/210"
NEAR = "what lies on the near side of the cut (stair flights, railings, west bay, vault over it), drawn as if seen"
BLOCK = "every line of the two site plans sits in one block"
SITE = COMMON + [(dict(layer="KAPI-ACILIM1", test=lambda p: L(p) > 1.2 or L(p) < 1.2), "building limits (İNŞ.YAK.SIN.), outlines of other storeys, stair flight above the cut, doors drawn open"), (dict(layer="KAPI-GOR"), "sign of the road width"), (dict(layer="MAHAL|KOLON|SıVA|SIVA|P", test=lambda p: L(p) < 1.9 or len(p) > 4), "arrows, section marks, outlines of chimneys inside their caps"),
    (dict(layer="tar"), "course of the ramp and arrows"), (dict(layer="DUVAR", test=lambda p: up(p) and L(p) > 7), "ridge of the vault: a round surface has no edge there"), (dict(layer="TEFRIS", test=lambda p: L(p) > 9 or p[:, 0].min() < -8.3 or p[:, 1].max() > 2.5 or p[:, 1].min() < -10), "plot border and garden wall under its coping; far edge of the road, level with its surface; gate drawn open"),
    (dict(layer="MERD.*"), "parapets under their coping; the south terraces as an older scheme draws them (4.40 long; the attic plan writes 6 m2); lift, walking lines"), (dict(layer="tefriş|TEFRİŞ"), LIP + "; lift"), (dict(layer="TEFRIS"), LIP + "; outline of the flats over the shop"), (dict(layer="OLÇÜ|P"), SYMB), (dict(layer="KAPI-KASA"), "doors")]
OWN = dict(
    aa=[(dict(layer="KAPI-ACILIM1"), NEAR), (dict(layer="KAPI-GOR", box=(9.5, -.6, 11.6, 1.8)), "entrance door 1.43 wide here; the plan writes 150 (100 + 50) at 9.75"), (dict(layer="KAPI-GOR"), "bedroom windows 1.30 wide here and 30 cm higher on the third floor; plans 1.20, north facade +12.70"), (dict(layer="CAM"), PLASTER[1]), (dict(layer="MAHAL"), "hung ceilings of the baths (gypsum), left out"),
        (dict(layer="DUVAR", handle=("968448", "968449")), "bath wall of the third floor copied from the storeys below; the plan has 1.50 instead of 1.30"), (dict(layer="DUVAR", test=lambda p: p[:, 0].max() < -1.5), "older shop: west wall 55 cm further out than on both plans with dimensions"), (dict(layer="DUVAR|ÇATI", handle=("9698AE", "969935")), "parapet 25 cm thick and west wall 20 cm further out here; plans 20 cm and x = 0.30"),
        (dict(layer="MERDIVEN", box=(4.2, 13.2, 5.8, 15.9)), "last bay of the truss: the bath of flat 8 stands there (attic plan, section B-B)"), (dict(layer="KOLON|DUVAR|MERDIVEN"), "slab tip in front of the windows, small steps of the frame"), (dict(layer="MERD"), "short pieces")],
    bb=[(dict(layer="MAHAL", test=lambda p: flat(p) and p[:, 0].max() > -4), "hung ceilings of the baths (gypsum), left out"), (dict(layer="MAHAL|tar"), "balcony seen behind: railing 5 cm further out than on the plans, parapet drawn to +14.50 (written +14.20)"), (dict(layer="CAM|KAPEN"), PLASTER[1]), (dict(layer="KOLON"), "slab tip 17 cm in front of the wall at the windows: the window frames stand there"), (dict(layer="KAPI-GOR", box=(-9, 14, -7, 15.8)), OLDDOOR),
        (dict(layer="MERDIVEN", test=lambda p: L(p) > 5), "underside of the vault 6 cm lower than the circle of section A-A and both facades"), (dict(layer="KAPI-ACILIM1"), "ridge and floor lines behind the cut"), (dict(layer="DUVAR"), "plaster edge")],
    third=[(dict(layer="DUVAR", handle=("991129", "99112E", "99114C", "99114F")), "wall lines drawn on into the window frames of the two bays")],
    b1=[(dict(layer="TEFRIS", handle=("9C59D4",)), "edge of the ramp as this sheet draws it; the ramp follows the two site plans (see the page)"), (dict(layer="MERDIVEN", handle=("94E4A2",)), "handrail round the stair well: one side of its double line")],
    attic=[(dict(layer="DUVAR", test=lambda p: L(p) < .65), "small steps at door jambs; ends of wall lines in the parapet of the south terraces"), (dict(layer="MERDIVEN", test=lambda p: L(p) < 1), "slanted line of the break between roof and attic")],
    roof=[(dict(layer="DUVAR", test=lambda p: up(p) and L(p) > 8), "ridge of the vault: a round surface has no edge there"), (dict(layer="MERDIVEN", handle=("99FEDC",)), "inner face of the north gable: 20 cm here, 25 on the attic plan"), (dict(layer="DUVAR"), "end of a line")],
    site=SITE, site2=SITE,
    south=[(dict(layer="DUVAR|KOLON", test=lambda p: flat(p) and abs(p[0, 1] - 2.2) < .01), FLUSH), (dict(layer="DUVAR|KOLON", test=lambda p: p[:, 1].min() < -.55), SOIL), PIPES, RAILS, (dict(layer="KAPI-GOR"), "sliding door behind the railing: inner line of the rear leaf"), (dict(layer="MERDIVEN"), "threshold under the railing")],
    north=[(dict(layer="DUVAR|KOLON", test=lambda p: p[:, 1].max() < .01), SOIL), (dict(layer="MERD"), "coping behind the parapet"), (dict(layer="DUVAR", test=lambda p: L(p) < 2.2 or p[:, 1].min() < 0), "short bits of the window frames beside the wall corner; wall line drawn below the ground"), (dict(layer="KOLON", test=lambda p: p[:, 1].min() < 0), "corner of the older shop, 55 cm further out")],
    east=[(dict(layer="DUVAR|1-UYGULAMA", test=flat), FLUSH), (dict(layer="KAPI-GOR", box=(-9.4, 14.1, -7.4, 15.7)), OLDDOOR), (dict(layer="MERD", box=(-6.1, 15.6, -5.1, 16.5)), "foot of the air shaft drawn lower than the vault at its place"), PIPES, RAILS,
          (dict(layer="KAPI-GOR", box=(-3.2, 14, -2, 15.7)), "door to the common terrace 8 cm higher here; plan 90/210"), (dict(layer="KAPI-GOR", test=lambda p: flat(p) and L(p) < 1.7 or L(p) < 2.6 and len(p) == 3), "kitchen door 2.10 high here on three floors; the plans write 80/240 and the third floor has 2.40"), (dict(layer="KAPI-GOR", box=(-4.5, -.1, -2.2, 2.3)), "shop door: its foot stands at -0.50 behind the steps, drawn at 0.00"), (dict(layer="KAPI-GOR|tar", box=(-9.3, -.1, -6.6, 2.2)), "slanted shop window: its frame stands 6 cm back, which shifts it sideways in this view; the hanging pillar is left over from the older front"),
          (dict(layer="MERDIVEN", box=(-3.6, 14, -.0, 15.8)), "wall at the common terrace 11 cm further south here; attic and roof plan 295 + 20 from the parapet"), (dict(layer="MERDIVEN"), "gable parapets 20 cm wide here, 25 cm walls on the attic plan; pieces hidden behind the railing side walls")],
    west=[(dict(layer="DUVAR|KOLON", test=lambda p: p[:, 1].max() < .01), SOIL), (dict(layer="KOLON", handle=("95D37D", "95D37E")), "wall over the north-west terrace drawn level at +14.20 here; north facade and section A-A let it rise with the vault to +14.87"), (dict(layer="DUVAR|1-UYGULAMA|KOLON", test=lambda p: flat(p) and L(p) < 2 or p[:, 1].min() < 2.21), "stands behind the upstand of the north-west terrace, which this facade leaves out; joints that are flush"), (dict(layer="KAPI-GOR", box=(7.4, 14.1, 9.4, 15.7)), OLDDOOR),
          (dict(layer="MERD", box=(5.1, 15.6, 6.1, 16.5)), "foot of the air shaft drawn lower than the vault at its place"), PIPES, RAILS, (dict(layer="KAPI-GOR", test=lambda p: flat(p) and L(p) < 1.7 or L(p) < 2.6 and len(p) == 3), "kitchen door 2.10 high here on three floors; the plans write 80/240 and the third floor has 2.40"), (dict(layer="KAPI-GOR|tar", box=(7.8, -.1, 9.3, 2.2)), "slanted shop window: starts at y = -8.15 here, at -8.73 on the plan"),
          (dict(layer="MERDIVEN"), "mirror copy of the east facade: coping 15.64 and walls 25 cm wide; at x = 4.10 the vault is higher (15.90)")],
)
EXTRA = [("*railing*", "railing seen behind"), ("*guard*", "guard seen behind"), ("*stair*", "stair seen behind"), ("site/*", "ground, garden walls and ramp: site plans"), ("*window frames", "frames of the plan"), ("*glass*", "glass"), ("*doors", "door frames and fields: section B-B"), ("*pipes", "places of the plans")]


def run(only=None, out=None):
    out = out or M.OUT; os.makedirs(out + "/overlays", exist_ok=True); d, sh = M.load(); w = M.build(); R = []
    png = lambda n: f"{out}/overlays/{n}.png"; want = lambda k: only in (None, k); Z = (0, 0, 1); b = [p for p in w.parts if p.group != "site"]
    pick = lambda *n, st="*": [p for q in n for p in w.pick(group="building", storey=st, name=q)]; P = lambda z, *n, st="*": (pick(*n, st=st), C.View.plan(z))
    cmp = lambda n, k, parts, view, box, rules, **q: R.append(C.compare(n, sh[k], parts, view, box, OWN.get(k, []) + rules, EXTRA, **{"joints": False, **q}, out=png(n.replace(" ", "_"))))
    B = (-6.0, -10.2, 17.2, 1.6)
    whole = dict(b3=[P(99, "store stair", st="0*"), P(99, "car lift platform")], b2=[P(99, "store stair", "main stair", "stair railing", "railing*", st="1*"), P(99, "light well*"), (w.pick(name="light well*"), C.View.plan(99))], b1=[P(99, "store stair", st="1*"), P(99, "main stair", "stair railing", st="2*"), P(99, "entrance canopy"), (w.pick(name="light well*"), C.View.plan(99))],
                 ground=[P(99, "main stair", "stair railing", st="3*"), P(99, "window strip*", "pointed arch*", "tall*")], third=[P(99, "main stair", "stair railing", "inner stair*", st="6*")], attic=[P(99, "main stair", "stair railing", "inner stair*", st="6*"), P(99, "chimney*", "air shaft")], roof=[P(99, "vaulted roof", "chimney*", "air shaft", "bath shaft")])
    for k, z, n in (("b3", -3.6, "third basement"), ("b2", -1.2, "second basement"), ("b1", 1.0, "shop floor"), ("ground", 3.9, "ground floor"), ("first", 6.6, "first floor"), ("third", 12.0, "third floor"), ("attic", 14.6, "attic"), ("roof", 30, "roof")):
        if want(k): cmp(f"{n} plan", k, b if k not in ("b1", "b2", "b3") else w.parts, C.View.plan(z), B if k != "b1" else (-6, -10.2, 18, 1.6), PLAN, also=whole.get(k, whole["ground"] if k == "first" else ()))
    front = dict(north=("garden wall north", "neighbour plot north"), south=("garden wall south",), west=("garden wall west", "neighbour plot west"), east=())      # the facades are drawn without the garden wall in front of them
    for k, u, x0, x1 in (("north", (-1, 0, 0), -17.6, 3.2), ("south", (1, 0, 0), -3.2, 17.6), ("east", (0, 1, 0), -10.6, .8), ("west", (0, -1, 0), -.8, 10.6)):
        if want(k): cmp(f"{k} facade", k, [p for p in w.parts if p.name not in front[k]], C.View(u, Z), (x0, -3.2, x1, 16.6), FACADE, moved=[(b_, (lambda q, a=a, c=c: np.c_[c[0] + (q[:, 0] - a[0]) * (c[1] - c[0]) / (a[1] - a[0]), q[:, 1]]), "openings stand at the place and width of the plans, up to 15 cm beside the facade") for sd, b_, a, c in w.notes["moves"] if sd == k])
    if want("aa"): cmp("section AA", "aa", w.parts, C.View((1, 0, 0), Z, near=-M.CUT_AA), (-6.2, -6.8, 17.6, 16.6), SECTION)
    if want("bb"): cmp("section BB", "bb", w.parts, C.View((0, 1, 0), Z, near=M.CUT_BB), (-10.6, -6.8, .6, 16.6), SECTION)
    if want("site"): cmp("site plan", "site", w.parts, C.View.plan(80), (-10.5, -26, 26, 4), [], joints=True)
    if want("site2"): cmp("site layout plan", "site2", w.parts, C.View.plan(1.0), (-10.5, -26, 26, 4), [], joints=True)
    if want("levels"): levels(sh, w, b)
    return R


def levels(sh, w, b):
    """every written level and every written room area against the model"""
    from clay import shots; from clay.sheet import written_areas, rooms; from projects.real13 import building as B
    r = []; Z = (0, 0, 1)
    for k, v in dict(north=C.View((-1, 0, 0), Z), south=C.View((1, 0, 0), Z), east=C.View((0, 1, 0), Z), west=C.View((0, -1, 0), Z), aa=C.View((1, 0, 0), Z, near=-M.CUT_AA), bb=C.View((0, 1, 0), Z, near=M.CUT_BB)).items():
        r += C.marks_side(sh[k], w.parts, v)
    for k, z in (("b1", 1.0), ("ground", 3.9), ("third", 12.0), ("attic", 14.6), ("roof", 30), ("site2", 1.0)):
        s = sh[k]; cut = shots.cut(w, (0, 0, z), (0, 0, 1)).parts; r += C.marks_plan(s, cut, s.ents(layer="SEMBOL", kind="circle"), reach=1.6, near=(0, .15, .3, .5, 1.0))
    known = {"-2.50": "drawn at -3.00 on the same sheets", "+16.00": "attic plan; sections and terrace marks +13.30", "-3.50": "plan of the 2nd basement; drawn -3.00", "-3.00": "title", "+3.40": "sill"}
    ok = [x for x in r if x[3]]; print(f"  level marks: {len(ok)} of {len(r)} agree within 4 cm"); [print("   level", *x[:3], "<<<", known.get(x[1], "")) for x in r if not x[3]]
    X = B.Shape(sh); B.prepare(X); a = []
    for k, out in (("b3", X.b3), ("b2", X.b2 - bx(-5.6, -4.05, -1.30, 0)), ("b1", X.b1), ("ground", X.floor), ("third", X.floor), ("attic", bx(4.10, -9.2, 11.55, 0))):
        G = [q[0] for q in X.G[k] if q[1] < 1.06 or not X.floor.buffer(-.5).contains(q[0].centroid)] + ([bx(4.76, -3.45, 5.56, -3.35), bx(4.60, -5.55, 5.50, -5.45), bx(4.10, -8.6, 4.35, -7.6)] if k == "attic" else []); G += [X.store] if k == "b1" else []; a += [(k, *x) for x in written_areas(sh[k], rooms(out, X.W[k] + X.C[k], G), pattern=r"([\d.,]+)\s*m²")]
    bad = [x for x in a if abs(x[2] - x[3]) > max(.25, .03 * x[2])]; print(f"  room areas: {len(a) - len(bad)} of {len(a)} agree within 3 %"); [print("   area", *x, "<<<") for x in bad]


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
