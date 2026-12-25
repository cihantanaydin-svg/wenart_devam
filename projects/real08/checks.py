"""real08: the model laid over every sheet, both ways, with a written reason for every drawn line that is not in the model"""
import os, re, sys
import numpy as np
from shapely.geometry import box as bx
from projects.real08 import model as M
from clay import check as C

L = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
flat = lambda p: np.ptp(p[:, 1]) < .004
up = lambda p: np.ptp(p[:, 0]) < .004
slant = lambda p: not flat(p) and not up(p)
Z = (0, 0, 1)

SYMB = "dimensions, levels, texts, axes, section marks"
COMMON = [(dict(layer="ICOL|YAZI|AKS|KESİT|Defpoints|OLCU|ÖLÇÜ"), SYMB), (dict(layer="TARAMA"), "hatches and tiles"), (dict(kind=["hatch", "text", "point"]), SYMB)]
EARTH = (dict(handle="398EC8 39902D 399362 39949C 39961C 398EDA 39928A 398C4A 399499 398DFE 39949A 39949B 39961E 399618 399613 39951B 399621 399620 39902E 39961D 39961B 399617 399616 399612 399611 399514 39950F".split()), "edge of the 90 cm of compacted earth round the basement, drawn on the wall layer; no wall"); BED = (dict(handle=("2FBB86", "2FBB87", "2FC839", "2FC83A", "2FC566")), "concrete under the paving, section A-A draws it on where the site plan has a bed of plants"); PLASTER = (dict(layer="SIVA"), "plaster line 2.5 cm outside wall and slab; the clay shows the faces of the structure")
FURN = (dict(layer="TEFRİŞ"), "furniture, kitchen and bathroom fittings, cars")
PLAN = COMMON + [PLASTER, FURN, (dict(layer="ASANSÖR"), "lift cabin, its doors and rails"), (dict(layer="KAPI", kind=["arc"]), "door swing"), (dict(layer="İZ DÜŞÜM"), "projection of another storey, area line 20 cm inside the wall face"), (dict(layer="0"), "outline of another storey"), (dict(layer="BİTKİ"), "plants")]
SHADE = (dict(layer="DUVAR|BALKON", test=lambda p: up(p) and L(p) < .85), "shading lines for the round balcony corners (every 5 to 25 cm); the bars there stand closer on the facade than on the plan")
MOVED = "openings stand at the place and width of the plans, up to 20 cm beside the facade"
def carry(a, b): return lambda q: np.c_[b[0] + (q[:, 0] - a[0]) * (b[1] - b[0]) / (a[1] - a[0]), q[:, 1]]
def moves(side):
    """every opening whose place differs between plan and facade: (box on the facade, how the model moved it, reason)"""
    out = []; F = [7.30 + 3 * k for k in range(7)]; tw = lambda a, b: [((a, b)), ((38.55 - b, 38.55 - a))]
    if side in ("west", "east"):
        sg = 1 if side == "west" else -1; P_ = [((5.176, 7.126), (5.026, 6.925), .84, 2.42), ((8.40, 9.96), (8.395, 10.055), .84, 2.42), ((10.92, 11.76), (11.011, 11.851), -.1, 2.42)]
        for f in F:
            for a, b, z0, z1 in P_:
                for m in (lambda v: v, lambda v: (38.55 - v[1], 38.55 - v[0])):
                    x, y = (sorted(sg * np.array(m(v))) for v in (a, b)); x, y = (x, y); out.append(((x[0] - .04, f + z0, x[1] + .04, f + z1), carry(x if True else x, y), MOVED))
        for m in (lambda v: v, lambda v: (38.55 - v[1], 38.55 - v[0])):
            x, y = (sorted(sg * np.array(m(v))) for v in ((6.252, 8.202), (6.235, 8.265))); out.append(((x[0] - .06, -.05, x[1] + .06, 2.62), carry(x, y), MOVED)) if side == "west" else None
            x, y = (sorted(-np.array(m(v))) for v in ((4.51, 7.14), (4.525, 7.175))); out.append(((x[0] - .05, -.05, x[1] + .05, 5.12), carry(x, y), MOVED)) if side == "east" else None
    else:
        for f in F + [28.30]:
            for a, b, z0, z1 in (((-12.242, -10.442), (-12.275, -10.475), -.1, 2.42), ((-12.642, -9.882), (-12.675, -10.075), -.05, 1.02)):
                for m in (lambda v: v, lambda v: (-17.30 - v[1], -17.30 - v[0])):
                    x, y = (np.array(m(v)) for v in (a, b)); x, y = (x, y) if side == "north" else (sorted(-x), sorted(-y)); out.append(((x[0] - .04, f + z0, x[1] + .04, f + z1), carry(x, y), MOVED))
    return out


FACADE = COMMON + [PLASTER, SHADE, (dict(layer="PENCERE|KAPI|BALKON|BİTKİ", test=lambda p: L(p) < .30), "small strokes of railings, panes and ornaments"), (dict(layer="PENCERE|KAPI|BALKON|ICOL", test=slant), "sign for glass and how a leaf opens")]
CARS = (dict(layer="ARABA"), "cars")
LEAF = (dict(layer="KAPI", test=lambda p: L(p) < 1.10 and len(p) == 2), "door leaf drawn open, frame profile; built closed at the same place")
STEPS = (dict(layer="MERDİVEN"), "walking line, second line 3 cm behind each step edge, break lines, double line of the handrail")
LABEL = (dict(layer="PENCERE", test=lambda p: len(p) == 2), "leader line of a window label, inner lines of the window block")
def on_cut(p):
    """does a line lie on a section line of the site plan (A and B, block C)?"""
    from shapely.geometry import LineString, MultiLineString
    g = MultiLineString([[(-9, 8.1), (8.4, 8.1), (8.4, 6.85), (30.2, 6.85), (30.2, 8.1), (46, 8.1)], [(5.27, 24), (5.27, 10.6), (8.1, 10.6), (8.1, 6.85), (5.4, 6.85), (5.4, -5)], [(33.28, 24), (33.28, 10.6), (30.45, 10.6), (30.45, 6.85), (33.15, 6.85), (33.15, -5)], [(36.5, 42.31), (47.17, 42.31), (47.17, 45.16), (50.94, 45.16), (50.94, 42.48), (63, 42.48)], [(49.68, 31), (49.68, 45.39), (50.85, 45.39), (50.85, 55)]])
    return LineString(p).within(g.buffer(.20))


OWN = dict(
    floorA=[LEAF, STEPS, LABEL, (dict(layer="CAM TUĞLA"), "glass brick screen beside the bath tub; no height drawn"), (dict(layer="DUVAR", test=lambda p: up(p) and L(p) < 1.0), "sign beside the list of levels")],
    basement=[LEAF, STEPS, LABEL, (dict(layer="DUVAR", handle=("2EA4B6", "2EA4C5")), "wall between air shaft and light well drawn in half B only; open as in half A, the shaft gets its air there"), (dict(layer="DUVAR", handle=("1C8A04", "1C8A05", "1C8B6D", "1C8B6E")), "wall line drawn on across the lift door")], ground=[LEAF, STEPS, LABEL, (dict(layer="DUVAR", handle=("1C8408",)), "wall line drawn on across the lift door")], mezzanine=[LEAF, STEPS, LABEL], serviceA=[LEAF, STEPS, LABEL], terraceA=[LEAF, STEPS, LABEL, (dict(layer="DUVAR", test=lambda p: p[:, 0].min() < -.5 or p[:, 0].max() > 39), "outer wall of the machine room 65 cm out over the lift notch; section A-A, site plan and the dimensions of this sheet (20-150-20) put it at the shaft"),
              (dict(layer="BALKON", test=lambda p: L(p) > 3), "parapet drawn straight across the open lift notch; the site plan turns it into the notch"), (dict(layer="DUVAR", test=lambda p: flat(p) and L(p) < 2), "chimney 70 cm deep; written 50 + 10, facades 60"), (dict(layer="DUVAR|KOLON|BALKON", test=lambda p: L(p) < 6), "ends of these lines")], low=[CARS, LEAF, STEPS, LABEL, (dict(layer="DUVAR", handle=()), ""), (dict(layer="DUVAR", test=lambda p: slant(p) and 33 < p[:, 0].mean() < 37), "break line across the ramp"), (dict(layer="KAPI"), "sliding gate: guide lines of the two leaves"), (dict(layer="DUVAR", test=lambda p: p[:, 0].max() < 39.3 and p[:, 1].max() < 21), "basement of A and B at 1:100: see the 1:50 sheet"), (dict(layer="KOLON", test=lambda p: L(p) < 3), "basement of A and B at 1:100: see the 1:50 sheet")], site=[CARS, (dict(layer="BİTKİ"), "plants"), (dict(layer="ÇEKME MESAFESİ"), "building limits"), (dict(layer="SIVA"), "sign for water, level marks"), (dict(layer="BALKON", test=lambda p: L(p) < 2.3), "level marks"), (dict(box=(61, -30, 75, -1)), "garden wall detail beside the plan"), (dict(layer="DUVAR", test=lambda p: L(p) < 1.4 or on_cut(p)), "section lines and their arrows"), (dict(layer="DUVAR", test=lambda p: L(p) < 5), "roof edge of the stair tower, 2.5 cm outside its walls"), (dict(layer="0", kind=["poly"]), "plants"), (dict(handle=("272679", "2725C2")), "end of a kerb and joint between the two basins, under their rim"),
          (dict(layer="DUVAR", test=lambda p: min(np.abs(p.mean(0) - c).max() for c in ((22.83, -2.55), (63.5, 44.96))) < 3), "septic tanks (FOSEPTİK) below the ground; the clay shows their covers")])
NEAR = "drawn although it lies on the near side of the cut or behind another wall (the section shows the glass fronts, doors and stair tower like a facade)"
FRONT = [(dict(layer="PENCERE", test=lambda p: up(p) and .5 < abs(abs(p[0, 0]) - 8.1) and abs(abs(p[0, 0]) - 8.65) < .03), "middle bar of the lift glass: drawn on to +29.06; at the floors the joint of two lines"), (dict(layer="KAPI", handle=("3C57A7", "3C57B2", "3C57DC", "3C57E7")), "shop door of tower A 5 cm narrower on this facade: its left leaf"), (dict(layer="0"), "ground line"), (dict(layer="PENCERE", test=lambda p: up(p) and p[:, 1].min() > 7 and (p[:, 1].min() - 7.30) % 3 < 1.02), "lower end of a window line behind the balcony railing"), (dict(layer="BALKON", color=20), "ground line"), (dict(layer="BALKON", test=lambda p: flat(p) and abs(p[0, 1]) < .02), "ground line"), (dict(layer="DUVAR|BALKON", test=lambda p: p[:, 1].min() > 28.9), "stair tower: this facade leaves out the machine room beside it (terrace plan, site plan and both sections show it)"), (dict(layer="PENCERE", test=lambda p: p[:, 1].min() > 28.2), "chimney 32 cm wide on the west and east facade, 1.60 on terrace plan and site plan; lift glass drawn on to +29.20, section A-A ends it at +28.30"),
         (dict(layer="İZ DÜŞÜM"), "lift glass drawn on to +29.20"), (dict(layer="DUVAR", test=lambda p: up(p) and 2.2 < L(p) < 2.7), "side of the balcony opening behind the railing")]
OWN.update({k: FRONT for k in ("west", "east", "north", "south")})
OWN.update(aa=[(dict(layer="BALKON", test=lambda p: flat(p) and abs(p[0, 1] - 6.95) < .02), "lower edge of the tower +6.95 here, +6.90 on all facades"), (dict(layer="BALKON", box=(.2, -6, 1.7, 30.2)), "lift cabin, cable and motor"), (dict(layer="BALKON", box=(36.85, -6, 38.35, 30.2)), "lift cabin, cable and motor"), (dict(layer="BALKON", box=(6.1, 4.6, 7.6, 5.8)), "steps of the winding part, 2 to 5 cm higher here"), (dict(layer="BALKON", box=(30.95, 4.6, 32.5, 5.8)), "steps of the winding part, 2 to 5 cm higher here"), (dict(layer="KAPI", box=(6.2, 5.6, 7.2, 7.1)), "small door to the technical storey: frame lines and diagonals"), (dict(layer="KAPI", box=(31.4, 5.6, 32.4, 7.1)), "small door to the technical storey: frame lines and diagonals"),
               (dict(layer="BİTKİ", test=flat), "coping of the terrace parapet"), (dict(layer="KAPI", box=(10.5, -4.6, 13.8, -1.8)), "hall door of half A: one side light only here, two on the plan"), (dict(layer="KAPI", box=(50, -3.3, 52, -.9)), "door to block C 2.23 high here; plan 100/210"), (dict(layer="KAPI", box=(.5, 29.8, 2.2, 30.8)), "window of the machine room: it lies in the west wall, behind the viewer (terrace plan)"), (dict(layer="KAPI", box=(36.3, 29.8, 38.1, 30.8)), "window of the machine room: it lies in the west wall, behind the viewer (terrace plan)"), (dict(layer="KAPI", box=(2.2, 7.2, 3.8, 30.6)), "flat door 36 cm nearer to the lift here; typical plan"), (dict(layer="KAPI", box=(34.8, 7.2, 36.4, 30.6)), "flat door 36 cm nearer to the lift here; typical plan"),
               (dict(layer="KAPI|BİTKİ", box=(7, -.1, 31.6, 5.3)), NEAR), (dict(layer="KAPI", box=(22, -4.6, 29, -1.8)), "hall door of half B: mirrored here, 1.5 m further on the basement plan (closed dimension chain)"), (dict(layer="KAPI", box=(18.8, -4.6, 19.8, -.2)), "shading lines of the round column"), (dict(layer="BALKON", test=lambda p: slant(p)), "underside of the flight behind, 3 cm plaster; diagonals"), (dict(layer="BALKON", test=lambda p: up(p) and L(p) < 1), "end posts and bars of the stair railing"),
               (dict(layer="İZ DÜŞÜM"), "inner face of the lift glass"), (dict(layer="DUVAR", test=lambda p: up(p) and (p[:, 1].max() < .05 or p[:, 1].min() > 29.4)), "end wall of the lift 25 cm thick here, 20 cm on the plans"), (dict(layer="DUVAR", test=lambda p: L(p) < 2.6 and slant(p)), "underside of the first flight")],
           bb=[(dict(layer="KAPI", box=(-20, 6.9, 3, 28.3), test=lambda p: p[:, 1].ptp() < .4 if hasattr(p[:, 1], "ptp") else np.ptp(p[:, 1]) < .4), "hung ceilings (ASMA TAVAN) of WC and bath, left out"), (dict(layer="DUVAR", test=lambda p: up(p) and L(p) < .3), "box of the roller shutter in the lintel; built solid"), (dict(layer="KAPI", handle=("3216E6",)), "loose line from the foundation to +29.75: no part"), (dict(layer="KAPI", test=lambda p: up(p) and L(p) > 25), "loose line from the foundation to +29.75: no part"), (dict(layer="KAPI", test=lambda p: up(p) and p[:, 1].max() < 0), "columns of the hall 15 cm beside their place on all plans"), (dict(layer="MERDİVEN"), "end of the parapet line"), (dict(layer="DUVAR", test=lambda p: flat(p) and (p[:, 0].max() < -20.3 or p[:, 0].min() > -.05 or p[0, 1] < 0)), "ground line (site plan) and a 20 cm layer outside the basement wall; the plans end at axis I + 10"), (dict(layer="KAPI|PENCERE", box=(-20.6, -.1, .3, 5.3)), NEAR), (dict(layer="KAPI|DUVAR", box=(-12, 28.2, -5.4, 31.4)), NEAR), (dict(layer="DUVAR", test=lambda p: up(p) and p[:, 1].max() < 7.1), NEAR)])
OWN.update(floorB=OWN["floorA"], serviceB=OWN["serviceA"], terraceB=OWN["terraceA"])
EXTRA = [("*railing*", "railing seen behind"), ("*guard*", "guard seen behind"), ("*stair*", "stair seen behind"), ("site/*", "ground: site plan"), ("*glass*", "glass"), ("*frames", "frames"), ("*door*", "door frames and fields")]


def run(only=None, out=None):
    out = out or M.OUT; os.makedirs(out + "/overlays", exist_ok=True); d, sh = M.load(); w = M.build(); R = []; T = [p for p in w.parts if p.group == "tower A"]; TB = [p for p in w.parts if p.group == "tower B"]; AB = [p for p in w.parts if p.group in ("base A-B", "tower A", "tower B")]; G = [p for p in w.parts if p.group != "site"]
    png = lambda n: f"{out}/overlays/{n}.png"; want = lambda k: only in (None, k); st = lambda ps, *s: [p for p in ps if any(re.match(q, p.storey) for q in s)]
    cmp = lambda n, k, parts, view, box, rules, **q: R.append(C.compare(n, sh[k], parts, view, box, OWN.get(k, []) + rules, EXTRA, **{"joints": False, **q}, out=png(n.replace(" ", "_"))))
    P = lambda ps, *names, s=".*", z=99: ([p for p in ps if re.match(s, p.storey) and any(re.search(n, p.name) for n in names)], C.View.plan(z)); base = [p for p in w.parts if p.group == "base A-B"]; big = (-.6, -.7, 39.2, 20.9); one = (-2.6, -2.4, 12.9, 19.7)
    if want("basement"): cmp("basement plan", "basement", base, C.View.plan(-2.60), big, PLAN, also=[P(base, "stairs", "railings of the hall", s="0|1")])
    if want("ground"): cmp("ground floor plan", "ground", base, C.View.plan(1.50), big, PLAN, also=[P(base, "stair", "railing", s="[012]")])
    if want("mezzanine"): cmp("mezzanine plan", "mezzanine", base, C.View.plan(4.40), big, PLAN, also=[P(base, "stair", "railing", s="[012]")])
    for k, m, x in (("serviceA", 0, (-.6, -.6, 12.4, 17.9)), ("serviceB", 1, (26.1, -.6, 39.1, 17.9))):
        if want(k): cmp(f"technical storey plan {k[-1]}", k, base, C.View.plan(6.60), x, PLAN, also=[P(base, "stair", "railing", "wall at", s="[23]")])
    for k, ps, x in (("floorA", T, one), ("floorB", TB, (25.6, -2.4, 41.2, 19.7))):
        if want(k): cmp(f"typical floor plan {k[-1]}", k, st(ps, "5 "), C.View.plan(11.80), x, PLAN, also=[P(st(ps, "5 "), "stair", "railing"), P(st(ps, "5 "), "sill")])
    for k, ps, x in (("terraceA", T, one), ("terraceB", TB, (25.6, -2.4, 41.2, 19.7))):
        if want(k): cmp(f"roof terrace plan {k[-1]}", k, st(ps, "11 "), C.View.plan(29.70), x, PLAN, also=[P(st(ps, "10 "), "stair", "railing"), P(st(ps, "11 "), "chimney", "plate", "steps", "platform")])
    if want("low"): cmp("basements of block C and car park", "low", [p for p in w.parts if p.group in ("block C", "car park", "site", "base A-B")], C.View.plan(-1.10), (26.5, -.5, 60, 48), PLAN + [EARTH], also=[P(base, "walls"), P([p for p in G if p.group == "block C"], "stair", "railing", s="0")])
    for k, u, x0, x1 in (("west", (1, 0, 0), -2.4, 41.0), ("east", (-1, 0, 0), -41.0, 2.4), ("north", (0, -1, 0), -20.7, 2.1), ("south", (0, 1, 0), -2.1, 20.7)):
        if want(k): cmp(f"{k} facade", k, AB, C.View(u, Z), (x0, -.02, x1, 31.6), FACADE, moved=moves(k))
    for k, cuts in (("aa", M.CUT_AA), ("bb", M.CUT_BB)):
        for i, (a, b, c) in enumerate(cuts):
            if want(k) or want(f"{k}{i}"):
                v, box = (C.View((1, 0, 0), Z, near=-c), (a, -6.6, b, 31.6)) if k == "aa" else (C.View((0, -1, 0), Z, near=-c), (-b, -6.6, -a, 31.6)); cmp(f"section {k.upper()} part {i + 1}", k, AB if k == "bb" else [p for p in w.parts if p.group not in ("block C", "tower C")], v, box, COMMON + [PLASTER, BED], tol=.036)
    if want("site"): cmp("site plan", "site", w.parts, C.View.plan(99), (-18, -28, 74, 74), COMMON, joints=True, px=3200, known=[w.notes["plot"], w.notes["inner"], *w.notes["bays"]], also=[P(base, "floor slab", "walls", "glass", s="1|2"), P([p for p in w.parts if p.group == "block C"], "floor slab", "walls", s="1|2|3"), P([p for p in w.parts if p.group.startswith("tower")], "walls", s="11")])
    if want("levels"): levels(sh, w)
    return R


def levels(sh, w):
    """every written level and every written room area against the model"""
    from clay import shots; from clay.sheet import written_areas, rooms; from projects.real08 import tower as T; r = []
    AB = [p for p in w.parts if p.group in ("base A-B", "tower A", "tower B")]
    for k, v in dict(west=C.View((1, 0, 0), Z), east=C.View((-1, 0, 0), Z), north=C.View((0, -1, 0), Z), south=C.View((0, 1, 0), Z)).items(): r += C.marks_side(sh[k], AB, v)
    r += C.marks_side(sh["aa"], [p for p in w.parts if p.group not in ("block C", "tower C")], C.View((1, 0, 0), Z, near=-8.1)); r += C.marks_side(sh["bb"], AB, C.View((0, -1, 0), Z, near=-5.43))
    for k, z in (("basement", -2.6), ("ground", 1.5), ("mezzanine", 4.4), ("serviceA", 6.6), ("serviceB", 6.6), ("floorA", 8.6), ("floorB", 8.6), ("terraceA", 29.7), ("terraceB", 29.7), ("low", -1.1), ("site", 99)):
        s = sh[k]; cut = shots.cut(w, (0, 0, z), (0, 0, 1)).parts; r += C.marks_plan(s, cut, s.ents(kind="circle"), reach=1.6, near=(0, .15, .3, .5, 1.0))
    ok = [x for x in r if x[3]]; print(f"  level marks: {len(ok)} of {len(r)} agree within 4 cm"); [print("   level", *x[:3], "<<<") for x in r if not x[3]]


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
