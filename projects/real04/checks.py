"""real04: the model laid over every sheet, both ways, with a written reason for every drawn line that is not in the model"""
import os, sys, json
import numpy as np
from shapely.geometry import LineString, Point, box as bx
from projects.real04 import model as M, house as H
from clay import check as C, solid as S, parts as P
from clay.sheet import Sheet
from clay.solid import Frame
from clay.world import Part

FURN = "furniture, kitchen and bathroom fittings (you asked for none)"
SYMB = "drafting symbol (level mark, arrow, dimension, cut line)"
PLAN = [
    (dict(kind="arc", block="eeere"), "door swing, not an object"),
    (dict(layer="0", block="eeere"), "leaf of an outer door drawn open; the model shows outer doors closed"),
    (dict(layer="A-TEFRIS.*|Deko_.*|Piu_.*|VITR.*|DBM_in_.*|TIP 2_XREF.*|DEKOAKRILIK01|DTM-AXIS|A-DUVAR-GOR0.2|Defpoints|2D"), FURN),
    (dict(layer="A-merdiven görünüş|A-MERDIVEN", block="merdiven", kind="circle"), SYMB),
]
STAIR = [(dict(layer="A-MERDIVEN|A-merdiven.*", block="merdiven"), "stair: riser face 5 cm behind each nosing, walking line, arrow and cut line"),
         (dict(layer="A-CELIK2", block="merdiven"), "stair: outline of the well, carried by the balustrade")]
SECTION = [
    (dict(layer="0", block=r"\*DIM.*"), SYMB), (dict(layer="0", color=8), "ground lines 40.00 and 43.00 drawn outside the building (checked as levels)"),
    (dict(box=(-1, 6.2, 1.8, 8.6)), "steep roof face over the end terrace: the attic plan has an open terrace there"),
    (dict(box=(13.4, 6.2, 16.2, 8.6)), "steep roof face over the end terrace: the attic plan has an open terrace there"),
    (dict(box=(0.05, -0.2, 0.3, 6.1)), "inner face of the outer wall: 15 cm in the section, 20 cm in all plans"),
    (dict(box=(14.8, -0.2, 15.1, 6.1)), "inner face of the outer wall: 15 cm in the section, 20 cm in all plans"),
    (dict(box=(7.2, -0.2, 8.0, 9.8)), "party wall: 30 cm in the section, 40 cm in all plans"),
    (dict(box=(4.5, 6, 4.7, 9.5)), "edge of the bathroom block seen behind the cut"), (dict(box=(10.4, 6, 10.7, 9.5)), "edge of the bathroom block seen behind the cut"),
]
SECTION_ONLY = [("*1 basement/walls*", "plans: 20 cm outer walls, 40 cm party wall"), ("*2 ground floor/*", "bedroom walls of the plan: the section leaves inner walls out"),
                ("*3 attic/*", "attic walls, windows and terraces of the plan: the section leaves them out"), ("*4 roof/*", "end of the roof over the terrace")]
SITE = [
    (dict(layer="BS_09.*"), "plant symbols (built as hedge balls, taken off for this check because they cover the lines below)"),
    (dict(layer="VAZİYET PLANI KOT SEMBOL.*|_P10_İ_GirişBina"), SYMB),
    (dict(handle=("2FBA2",)), "setback line, a legal line"),
    (dict(layer="_P3_S_Duvar_Ç", block="ard"), FURN),
    (dict(handle=("2F8C9",)), "single line across the NW pool at 60 % depth: nothing else explains it, left over"),
    (dict(kind="hatch", handle=("2F88A", "2F889")), "white rectangle in the paving: left over from an older scheme, paved"),
    (dict(kind="hatch"), "edge of a colour fill that misses the line beside it by a few cm"),
    (dict(handle=("2FA31", "2FA24")), "garden and path outlines overlap by up to 20 cm at two corners; one of the two lines is built"),
    (dict(handle=("2F8CB",)), "stub of the path line running 50 cm into the deck"),
    (dict(layer="_P3_S_Duvar_Ç", handle=("2F8AB",)), "26 cm of this wall drawn inside the building"),
]
SITE_ONLY = [("site/paving/drive 46.00", "line where the 46.00 drive starts to slope"), ("site/paving/court*", "paved area without an outline (colour fill only)"),
             ("site/retaining walls/*", "top edge of the retaining walls and their railings"), ("site/outdoor stairs/*", "railing"), ("site/garden/*", "thickness of things drawn as one line"),
             ("site/paving/parking*", "painted lines are 10 cm wide"), ("site/paving/drive and*", "change of slope"), ("site/planting/*", "hedge balls"),
             ("site/paving/path*", "inner face of the boundary wall, which is inferred"), ("site/earth/*", "inner face of the boundary wall, which is inferred")]


def levels(w, site):
    """each written level mark of the site plan against the model: the surface nearest to it within 1.6 m of the middle of its symbol
    (some symbols stand on an edge); a mark on a pool means its rim, so it may look 2.5 m far"""
    import re
    sym = [(lambda p: (p.min(0) + p.max(0)) / 2)(site.pts(e)) for e in site.ents(layer="VAZİYET PLANI KOT SEMBOL.*", kind="circle")]
    out = []; pools = [site.poly(h) for h in M.POOLS]
    for e in site.ents(kind="text"):
        m = re.fullmatch(r"\s*(\d\d[.,]\d\d)\s*", e.text or "")
        if m and sym:
            p = site.pts(e)[0]; q = min(sym, key=lambda c: np.hypot(*(c - p)))
            if np.hypot(*(q - p)) < 4:
                want = float(m.group(1).replace(",", "."))
                zs = [C.height(w, *(q + r * np.array([np.cos(t), np.sin(t)]))) for r in (0, 0.4, 0.8, 1.2, 1.6) + ((2.0, 2.5) if any(g.contains(Point(q)) for g in pools) else ()) for t in np.arange(0, 6.28, 0.39)]
                z = min((v for v in zs if v is not None), key=lambda v: abs(v - want)); out.append((want, round(z, 2), tuple(np.round(q, 1).tolist())))
    return out


def run(only=None, out=None):
    out = out or M.OUT; os.makedirs(out + "/overlays", exist_ok=True)
    d, site = M.load(); h = H.build(d); sh = H.sheets(d); R = []
    Q = lambda *st: [p for p in h.parts if p.storey in st]
    box = (-0.7, -0.7, H.L + 0.7, H.D + 0.7)
    B, G, A, Rf = "1 basement", "2 ground floor", "3 attic", "4 roof"
    stair = lambda st: [p for p in h.parts if p.storey == st and p.kind == "stair"]
    holes = lambda k: [o[0] for o in H.read(sh[k])[2]] + [P.through(H.read(sh[k])[0], *g) for g in H.read(sh[k])[1]]
    rail = [("*balcony guards", "guard 4 cm behind the slab edge"), ("*entrance doors", "outer door, shown closed"), ("*doors", "terrace door, shown closed"), ("*eaves*", "inner edge of the 20 cm fascia (section)")]
    want = lambda k: only in (None, k)
    if want("bas"):
        R.append(C.compare("basement plan", sh["bas"], Q(B), C.View.plan(1.40), box, PLAN + STAIR, rail, holes("bas"), out=out + "/overlays/basement_plan.png"))
    if want("zem"):
        R.append(C.compare("ground floor plan", sh["zem"], Q(G) + stair(B), C.View.plan(H.GF + 1.40), box, PLAN + STAIR, rail, holes("zem"), out=out + "/overlays/ground_floor_plan.png"))
    if want("cat"):
        roof = [(dict(handle=("2F87A",)), "break line of the roof above (checked on the roof overlay)")]
        R.append(C.compare("attic plan", sh["cat"], Q(A) + stair(G), C.View.plan(H.AF + 0.45), box, PLAN + STAIR + roof, rail, holes("cat"), out=out + "/overlays/attic_plan.png"))
    if want("roof"):
        only_roof = Sheet(d, sh["cat"].f, sh["cat"].box, "roof lines"); keep = {"2F87A", "304CA"}
        ents = only_roof.ents; only_roof.ents = lambda **k: [e for e in ents(**k) if e.handle in keep]
        R.append(C.compare("roof lines of the attic plan", only_roof, Q(Rf, A), C.View.plan(20), box,
                           [(dict(handle=("2F87A",)), "break at the ends: 1.70 m in the plan, 1.50 m in the section; section taken")],
                           [("*", "terraces, guards and faces that the attic plan does not draw as roof lines")], out=out + "/overlays/roof_lines.png"))
    if want("sec"):
        sec = Sheet(d, Frame((724157.2, 4486498.07), scale=100), (723200, 4486440, 726600, 4487520), "section")
        R.append(C.compare("section", sec, h.parts, C.View((1, 0, 0), (0, 0, 1), near=-6.0, far=-6.15), (-1, -0.6, H.L + 1, 10.4), SECTION, SECTION_ONLY, out=out + "/overlays/section.png"))
    if want("site"):
        w = M.build(); lv = levels(w, site)
        for a, z, p in lv:
            print(f"   level mark {a:.2f}  model {z}  {'ok' if z is not None and abs(z - a) <= 0.065 else '<<<'}  at {p}")
        w.parts = [p for p in w.parts if p.group == "site" and p.storey not in ("land", "planting")]
        for n, hs in (("lower block", ("2F890", "2FB7C")), ("upper block", ("2F8C8", "2FB7D"))):
            w.parts += [Part("villa outline", n, "plan", S.prism(site.poly(x), 34, 47), "wall") for x in hs]
        bays = [LineString(site.pts(x)) for x in ("2F89D", "2F89E", "2F89F", "2F8A0", "2F8A1", "2FB42", "2F8A2", "2F8A4", "2F89B", "2F89C")]
        r = C.compare("site plan", site, w.parts, C.View.plan(80), (-1.5, -1.5, 45, 39), SITE, SITE_ONLY, bays, out=out + "/overlays/site_plan.png",
                      kinds=("line", "poly", "arc", "circle", "ellipse", "spline", "hatch"))
        r["levels"] = lv; R.append(r)
    return R


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
